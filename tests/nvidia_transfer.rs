//! Expert transfer path microbenchmarks (P13): how long one demand miss takes
//! from "job posted" to "bytes are in VRAM", and where that time goes.
//!
//! Measures the two halves separately - file read into pinned staging, and the
//! pinned copy to the device - both as one uploader worker does it today (three
//! parts in sequence) and as three parallel reads feeding one copy stream.
//!
//!   CUDA_VISIBLE_DEVICES=1 INFERRAM_NVIDIA_TEST=1 \
//!     cargo test --release --features nvidia --test nvidia_transfer -- --nocapture

#[cfg(feature = "nvidia")]
fn bench_env() -> bool {
    std::env::var("INFERRAM_NVIDIA_TEST").is_ok()
}

#[cfg(feature = "nvidia")]
const MODEL: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

#[cfg(feature = "nvidia")]
#[test]
fn expert_transfer_latency() {
    if !bench_env() {
        eprintln!("skipped: set INFERRAM_NVIDIA_TEST=1 (and CUDA_VISIBLE_DEVICES)");
        return;
    }
    use inferram::backend::nvidia::cuda::{DeviceBuffer, PinnedHostBuffer};
    use inferram::backend::nvidia::device::Gpu;
    use std::os::unix::fs::FileExt;
    use std::time::Instant;

    let gpu = Gpu::new(0, 512).expect("gpu");
    eprintln!("device: {}", gpu.device_name);
    let file = std::fs::File::open(MODEL).expect("open model");
    let fref: &std::fs::File = &file;
    // a real Q4_K layer: gate 557056, up 557056, down 720896
    let parts: [(u64, usize); 3] = [
        (2_000_000_000, 557_056),
        (2_000_557_056, 557_056),
        (2_001_114_112, 720_896),
    ];
    let total: usize = parts.iter().map(|p| p.1).sum();
    let mb = total as f64 / 1e6;

    let mut pinned = [
        PinnedHostBuffer::<u8>::zeroed(&gpu.ctx, 720_896).expect("pinned"),
        PinnedHostBuffer::<u8>::zeroed(&gpu.ctx, 720_896).expect("pinned"),
        PinnedHostBuffer::<u8>::zeroed(&gpu.ctx, 720_896).expect("pinned"),
    ];
    let dst = DeviceBuffer::<u8>::zeroed(&gpu.stream, total).expect("dst");
    let d0 = dst.cu_deviceptr();
    let offsets = [0usize, 557_056, 1_114_112];
    let n = 40;
    let cs = gpu.copy_stream.cu_stream();

    macro_rules! stat {
        ($label:expr, $ws:expr) => {{
            let mut best = f64::MAX;
            let mut sum = 0.0;
            for us in $ws {
                best = best.min(us);
                sum += us;
            }
            eprintln!(
                "{:34} mean {:8.1} us  best {:8.1} us  ({:6.1} GB/s best)",
                $label,
                sum / n as f64,
                best,
                mb / (best * 1e-3)
            );
        }};
    }

    // 1. sequential reads only
    let mut ws = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        for (i, (off, len)) in parts.iter().enumerate() {
            file.read_exact_at(&mut pinned[i].as_mut_slice()[..*len], *off)
                .expect("read");
        }
        ws.push(t.elapsed().as_secs_f64() * 1e6);
    }
    stat!("read seq (1 thread)", ws);

    // 2. parallel reads only (three scoped threads sharing the file handle)
    let mut ws = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        std::thread::scope(|s| {
            for (p, (off, len)) in pinned.iter_mut().zip(parts.iter()) {
                s.spawn(move || {
                    fref.read_exact_at(&mut p.as_mut_slice()[..*len], *off)
                        .expect("read");
                });
            }
        });
        ws.push(t.elapsed().as_secs_f64() * 1e6);
    }
    stat!("read par (3 threads)", ws);

    // 3. copies only, sequential issue (pinned -> device)
    let mut ws = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        for (i, (_, len)) in parts.iter().enumerate() {
            unsafe {
                inferram::backend::nvidia::cuda::memory::memcpy_htod_async(
                    d0 + offsets[i] as u64,
                    pinned[i].as_ptr(),
                    *len,
                    cs,
                )
            }
            .expect("h2d");
        }
        gpu.copy_stream.synchronize().expect("sync");
        ws.push(t.elapsed().as_secs_f64() * 1e6);
    }
    stat!("h2d 3 parts seq (wall, synced)", ws);

    // 4. one worker's job today: per part read then copy, then wait for the copy
    let mut ws = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        for (i, (off, len)) in parts.iter().enumerate() {
            file.read_exact_at(&mut pinned[i].as_mut_slice()[..*len], *off)
                .expect("read");
            unsafe {
                inferram::backend::nvidia::cuda::memory::memcpy_htod_async(
                    d0 + offsets[i] as u64,
                    pinned[i].as_ptr(),
                    *len,
                    cs,
                )
            }
            .expect("h2d");
        }
        gpu.copy_stream.synchronize().expect("sync");
        ws.push(t.elapsed().as_secs_f64() * 1e6);
    }
    stat!("job: read+copy interleaved", ws);

    // 5. parallel reads, then 3 copies (all reads done before issuing copies)
    let mut ws = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        std::thread::scope(|s| {
            for (p, (off, len)) in pinned.iter_mut().zip(parts.iter()) {
                s.spawn(move || {
                    fref.read_exact_at(&mut p.as_mut_slice()[..*len], *off)
                        .expect("read");
                });
            }
        });
        for (i, (_, len)) in parts.iter().enumerate() {
            unsafe {
                inferram::backend::nvidia::cuda::memory::memcpy_htod_async(
                    d0 + offsets[i] as u64,
                    pinned[i].as_ptr(),
                    *len,
                    cs,
                )
            }
            .expect("h2d");
        }
        gpu.copy_stream.synchronize().expect("sync");
        ws.push(t.elapsed().as_secs_f64() * 1e6);
    }
    stat!("job: par read then copy", ws);

    // 6. parallel reads pipelined into copies (each thread issues its own copy)
    let mut ws = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        let stream = &gpu.copy_stream;
        std::thread::scope(|s| {
            for ((p, (off, len)), i) in pinned.iter_mut().zip(parts.iter()).zip(0usize..) {
                s.spawn(move || {
                    fref.read_exact_at(&mut p.as_mut_slice()[..*len], *off)
                        .expect("read");
                    unsafe {
                        inferram::backend::nvidia::cuda::memory::memcpy_htod_async(
                            d0 + offsets[i] as u64,
                            p.as_ptr(),
                            *len,
                            stream.cu_stream(),
                        )
                    }
                    .expect("h2d");
                });
            }
        });
        gpu.copy_stream.synchronize().expect("sync");
        ws.push(t.elapsed().as_secs_f64() * 1e6);
    }
    stat!("job: par read+copy pipelined", ws);

    // 7. four "workers" concurrently doing distinct 3-part reads (no copies)
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Arc;
        let jobs = 100usize;
        let read_ns = Arc::new(AtomicU64::new(0));
        let done = Arc::new(AtomicU64::new(0));
        let t = Instant::now();
        let fref = &file;
        std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for w in 0..4usize {
                let read_ns = read_ns.clone();
                let done = done.clone();
                let mut bufs: Vec<Vec<u8>> = (0..3).map(|_| vec![0u8; 720_896]).collect();
                hs.push(sc.spawn(move || {
                    for j in 0..jobs {
                        let base = 3_000_000_000u64 + ((w * 1000 + j) as u64) * 4_000_000;
                        let s = Instant::now();
                        for (i, (o, len)) in parts.iter().enumerate() {
                            fref.read_exact_at(&mut bufs[i][..*len], base + o % 1000)
                                .expect("read");
                        }
                        read_ns.fetch_add(s.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                }));
            }
            for h in hs {
                h.join().expect("join");
            }
        });
        let n = done.load(Ordering::Relaxed);
        eprintln!(
            "4 concurrent workers:      mean job read {:8.1} us over {n} jobs ({:.1} GB/s aggregate)",
            read_ns.load(Ordering::Relaxed) as f64 / 1e3 / n as f64,
            (n as f64 * 1.900544) / t.elapsed().as_secs_f64() / 1000.0
        );
    }
}

#[cfg(feature = "nvidia")]
#[test]
fn page_cache_probe() {
    if !bench_env() {
        eprintln!("skipped");
        return;
    }
    use std::os::unix::fs::FileExt;
    use std::time::Instant;
    let f = std::fs::File::open(MODEL).expect("open");
    let len = f.metadata().expect("meta").len();
    let mut buf = vec![0u8; 1_900_544];
    let n = 300usize;
    // distinct offsets spread over the file (pseudo-random strides, ~44 MB apart)
    let stride = (len - 2_000_000) / n as u64;
    let mut times = Vec::new();
    for pass in 0..2 {
        times.clear();
        for i in 0..n {
            let off = 1_000_000 + stride * i as u64;
            let t = Instant::now();
            f.read_exact_at(&mut buf, off).expect("read");
            times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let total_us: f64 = times.iter().sum();
        let mean = total_us / n as f64;
        eprintln!(
            "pass {pass}: distinct 1.9MB reads mean {:7.1} us p50 {:7.1} p90 {:7.1} max {:7.1} -> {:.2} GB/s",
            mean,
            times[n / 2],
            times[n * 9 / 10],
            times[n - 1],
            300.0 * 1.900544 * 1000.0 / total_us
        );
    }
    // and the same slice repeated (guaranteed page-cache hit)
    let mut t = Vec::new();
    for i in 0..200 {
        let off = 5_000_000_000u64 + (i % 4) as u64 * 2_000_000;
        let s = Instant::now();
        f.read_exact_at(&mut buf, off).expect("read");
        t.push(s.elapsed().as_secs_f64() * 1e6);
    }
    let mean = t.iter().sum::<f64>() / t.len() as f64;
    eprintln!("hot repeated 4 offsets: mean {mean:7.1} us");
    eprintln!("file len {len} bytes");
}
