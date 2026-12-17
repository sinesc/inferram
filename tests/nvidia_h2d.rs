//! NVIDIA expert-upload cost study (P5e).
//!
//! Steady-state nsys profiling showed the H2D copy stream busy ~26 ms per
//! step moving ~82 MB/token at only ~3 GB/s, far below PCIe. This test
//! isolates why, for an expert-blob-sized transfer, by timing four variants:
//!
//!   1. current path: async H2D from the trunk mmap slice (pageable), fresh
//!      DeviceBuffer allocation per upload
//!   2. same but into a preallocated DeviceBuffer (no per-upload malloc)
//!   3. async H2D from a *pinned* host buffer, fresh allocation
//!   4. pinned source into a preallocated DeviceBuffer
//!
//! and a bulk (64 MiB) transfer for the asymptotic rate.
//!
//!   CUDA_VISIBLE_DEVICES=1 INFERRAM_NVIDIA_TEST=1 \
//!     cargo test --release --features nvidia --test nvidia_h2d -- --nocapture

#[cfg(feature = "nvidia")]
use std::path::Path;

#[cfg(feature = "nvidia")]
const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

/// Fraction (0..1) of the slice's pages currently resident, from
/// /proc/self/pagemap (bit 63 = present). -1.0 if unavailable.
#[cfg(feature = "nvidia")]
fn resident_fraction(ptr: *const u8, len: usize) -> f64 {
    use std::io::{Read, Seek, SeekFrom};
    const PAGE: usize = 4096;
    let start = (ptr as usize / PAGE) * PAGE;
    let end = (ptr as usize + len).div_ceil(PAGE) * PAGE;
    let npages = (end - start) / PAGE;
    if npages == 0 {
        return 0.0;
    }
    let mut f = match std::fs::File::open("/proc/self/pagemap") {
        Ok(f) => f,
        Err(_) => return -1.0,
    };
    if f.seek(SeekFrom::Start((start / PAGE) as u64 * 8)).is_err() {
        return -1.0;
    }
    let mut buf = vec![0u8; npages * 8];
    if f.read_exact(&mut buf).is_err() {
        return -1.0;
    }
    let mut res = 0usize;
    for i in 0..npages {
        let word = u64::from_le_bytes(buf[i * 8..i * 8 + 8].try_into().unwrap());
        if word >> 63 & 1 == 1 {
            res += 1;
        }
    }
    res as f64 / npages as f64
}

#[cfg(feature = "nvidia")]
fn gbps(bytes: usize, secs: f64) -> f64 {
    bytes as f64 / secs / 1e9
}

#[cfg(feature = "nvidia")]
#[test]
fn expert_upload_cost() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1");
        return;
    }
    use cuda_core::{DeviceBuffer, PinnedHostBuffer};
    use inferram::backend::nvidia::device::Gpu;
    use inferram::gguf::GgufFile;

    let p = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    assert!(Path::new(&p).exists(), "trunk GGUF missing at {p}");
    let trunk = GgufFile::open(Path::new(&p)).expect("open trunk");
    let gpu = Gpu::new(0, 512).expect("gpu");
    let mib = 1024.0 * 1024.0;

    // one layer's real expert geometry (Q4_K gate/up + Q5_K down range)
    let layer: u32 = 16;
    let tensors = [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ];
    let n_expert = trunk.meta().get_int("qwen4exp.expert_count").unwrap_or(256) as usize;
    let experts: Vec<u32> = vec![1, 29, 57, 83, 111, 139, 167, 193, 221, 249];

    let mut sizes = [0usize; 3];
    for (i, name) in tensors.iter().enumerate() {
        let t = trunk.tensor(&format!("blk.{layer}.{name}")).expect(name);
        sizes[i] = t.byte_size().expect("byte_size") as usize / n_expert;
    }
    let blob: usize = sizes.iter().sum();
    eprintln!(
        "=== expert blob: {:.2} MiB (3 tensors) ===",
        blob as f64 / mib
    );

    // gather slices, and touch them so the page cache is warm (steady state)
    let mut slices: Vec<Vec<&[u8]>> = Vec::new();
    for &e in &experts {
        let mut parts = Vec::new();
        for (i, name) in tensors.iter().enumerate() {
            let t = trunk.tensor(&format!("blk.{layer}.{name}")).expect(name);
            parts.push(
                trunk
                    .tensor_data_range(t, (e as usize * sizes[i]) as u64, sizes[i] as u64)
                    .expect("range"),
            );
        }
        slices.push(parts);
    }
    // warm the pages (this is what a warm run looks like)
    let mut sink = 0u64;
    for parts in &slices {
        for d in parts {
            sink = sink.wrapping_add(d[0] as u64);
        }
    }
    eprintln!(
        "warm-up sink {sink}; resident before uploads: {:.2}",
        resident_fraction(slices[0][0].as_ptr(), slices[0][0].len())
    );

    // 1. current path: pageable mmap source, fresh allocation per upload
    let mut t1 = 0.0;
    for parts in &slices {
        let t0 = std::time::Instant::now();
        let mut bs = Vec::new();
        for d in parts.iter() {
            bs.push(
                unsafe { DeviceBuffer::from_host_async_unchecked(&gpu.copy_stream, d) }
                    .expect("h2d"),
            );
        }
        gpu.copy_stream.synchronize().expect("sync");
        t1 += t0.elapsed().as_secs_f64();
        drop(bs);
    }

    // 2. pageable source, preallocated device buffers (no cudaMalloc churn)
    let mut pre: Vec<DeviceBuffer<u8>> = Vec::new();
    for &sz in &sizes {
        pre.push(unsafe {
            DeviceBuffer::uninitialized_async(&gpu.copy_stream, sz).expect("alloc")
        });
    }
    gpu.copy_stream.synchronize().expect("sync");
    let mut t2 = 0.0;
    for parts in &slices {
        let t0 = std::time::Instant::now();
        for (b, d) in pre.iter_mut().zip(parts.iter()) {
            unsafe { b.copy_from_host_async_unchecked(&gpu.copy_stream, d) }.expect("cpy");
        }
        gpu.copy_stream.synchronize().expect("sync");
        t2 += t0.elapsed().as_secs_f64();
    }
    drop(pre);

    // pinned staging buffer, reused
    let mut pin = PinnedHostBuffer::<u8>::zeroed(&gpu.ctx, blob).expect("pin");
    for parts in &slices {
        for (i, d) in parts.iter().enumerate() {
            let off = sizes[..i].iter().sum::<usize>();
            pin.as_mut_slice()[off..off + d.len()].copy_from_slice(d);
        }
    }

    // 3. pinned source, fresh allocation
    let mut t3 = 0.0;
    for _ in &slices {
        let t0 = std::time::Instant::now();
        let b = unsafe { DeviceBuffer::from_pinned_host(&gpu.copy_stream, &pin) }.expect("h2d");
        gpu.copy_stream.synchronize().expect("sync");
        t3 += t0.elapsed().as_secs_f64();
        drop(b);
    }

    // 4. pinned source, preallocated buffer
    let mut b4 =
        unsafe { DeviceBuffer::uninitialized_async(&gpu.copy_stream, blob) }.expect("alloc");
    gpu.copy_stream.synchronize().expect("sync");
    let mut t4 = 0.0;
    for _ in &slices {
        let t0 = std::time::Instant::now();
        unsafe { b4.copy_from_pinned_host_async(&gpu.copy_stream, &pin) }.expect("cpy");
        gpu.copy_stream.synchronize().expect("sync");
        t4 += t0.elapsed().as_secs_f64();
    }
    drop(b4);

    // 5. bulk: 64 MiB pinned, one transfer (asymptotic rate)
    let bulk = 64usize * 1024 * 1024;
    let mut pinbig = PinnedHostBuffer::<u8>::zeroed(&gpu.ctx, bulk).expect("pin big");
    for v in pinbig.as_mut_slice().iter_mut() {
        *v = 1;
    }
    let mut bb =
        unsafe { DeviceBuffer::uninitialized_async(&gpu.copy_stream, bulk) }.expect("alloc big");
    gpu.copy_stream.synchronize().expect("sync");
    let t0 = std::time::Instant::now();
    for _ in 0..8 {
        unsafe { bb.copy_from_pinned_host_async(&gpu.copy_stream, &pinbig) }.expect("cpy");
    }
    gpu.copy_stream.synchronize().expect("sync");
    let t_bulk = t0.elapsed().as_secs_f64();
    drop(bb);
    drop(pinbig);

    let n = experts.len() as f64;
    eprintln!(
        "--- per blob ({:.2} MiB), warm page cache ---",
        blob as f64 / mib
    );
    eprintln!(
        "1 pageable mmap  + alloc (current) : {:.3} ms  {:5.2} GB/s",
        t1 / n * 1e3,
        gbps(blob, t1 / n)
    );
    eprintln!(
        "2 pageable mmap  + prealloc buf    : {:.3} ms  {:5.2} GB/s",
        t2 / n * 1e3,
        gbps(blob, t2 / n)
    );
    eprintln!(
        "3 pinned buffer  + alloc           : {:.3} ms  {:5.2} GB/s",
        t3 / n * 1e3,
        gbps(blob, t3 / n)
    );
    eprintln!(
        "4 pinned buffer  + prealloc buf    : {:.3} ms  {:5.2} GB/s",
        t4 / n * 1e3,
        gbps(blob, t4 / n)
    );
    eprintln!(
        "5 bulk 64 MiB pinned, prealloc     : {:.3} ms  {:5.2} GB/s",
        t_bulk / 8.0 * 1e3,
        gbps(bulk, t_bulk / 8.0)
    );
}
