//! Does the *backing* of the weight bytes cost throughput?
//!
//! Weights are a plain read-only `Mmap::map` (demand-paged, 4 KiB pages, no
//! MADV_HUGEPAGE, no MAP_POPULATE). This bench runs the SAME kernel over the
//! SAME bytes in three backings so only the page table differs:
//!
//!   1. mmap  - the live GGUF mapping (file page cache, 4 KiB)
//!   2. anon  - private copy in malloc'd memory (4 KiB)
//!   3. huge  - private copy in a 2 MiB-aligned region with MADV_HUGEPAGE
//!
//! All three are fully resident and warm when timed, so this isolates TLB /
//! page-walk cost from first-touch fault cost (measured separately as
//! `cold first pass` vs `warm pass` on the mmap slice).
//!
//! Informational only - no assertions. Run with:
//!   cargo test --release --test mmap_bench -- --ignored --nocapture
//!
//! Measured result (2026-12-15, 3 runs at reps=25, Ryzen 7 7800X3D):
//!   mmap 4K 4.22 ms | anon 4K 4.24 ms | anon 2M 4.16 ms  (matvec_q, 255 MB)
//!   -> within noise (+-3%): a read-only file mapping costs NOTHING versus a
//!      private copy once the pages are resident. The kernel is DRAM-bound
//!      (~60 GB/s) so page-walk/TLB cost is hidden behind memory latency.
//!      Batched matmul_q showed no difference at all (+-1%) because each
//!      column is reused b times out of cache.
//!   mmap cold (first touch by this process) 8.3-10.5 ms for the same 255 MB
//!      -> ~75-100 ns per 4 KiB minor fault, ~2.3x the warm pass. Scaling:
//!      about 19 ms per GB touched, ~0.5 s to fault in a 24 GB model.
//! Hence: no reason to copy weights into RAM, and THP/madvise tuning buys
//! nothing here (file-backed mappings get no THP with this kernel config
//! anyway - transparent_hugepage=always is not set, only [madvise]).

use std::time::Instant;

extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
}
const MADV_HUGEPAGE: i32 = 14;
const HUGE: usize = 2 * 1024 * 1024;

/// A 2 MiB-aligned, MADV_HUGEPAGE'd copy of `src`.
///
/// The buffer is deliberately created *untouched* (`with_capacity` + `set_len`):
/// madvise(MADV_HUGEPAGE) only influences faults that happen after it, so a
/// `vec![0; n]` would pre-fault the whole range with 4 KiB pages and the test
/// would measure nothing. We madvise, then write - so the fault path itself
/// picks 2 MiB pages.
///
/// # Safety
/// `set_len` on uninitialized memory is sound here because we immediately
/// overwrite the full `src.len()` bytes with `copy_nonoverlapping` before
/// handing the slice back, and we only ever expose that initialised prefix.
fn huge_copy(src: &[u8]) -> (Vec<u8>, usize, usize, bool) {
    let len = src.len();
    let mut buf: Vec<u8> = Vec::with_capacity(len + 2 * HUGE);
    let raw = buf.as_mut_ptr() as usize;
    let start = (raw + HUGE - 1) & !(HUGE - 1);
    let mad_len = (len + HUGE - 1) & !(HUGE - 1);
    // SAFETY: start >= raw and start + mad_len <= raw + len + 2*HUGE = the
    // capacity, by construction of the alignment slack above.
    let rc = unsafe {
        madvise(start as *mut std::ffi::c_void, mad_len, MADV_HUGEPAGE);
        std::ptr::copy_nonoverlapping(src.as_ptr(), start as *mut u8, len);
        buf.set_len(len + 2 * HUGE);
        // Touch one byte per 2 MiB to be sure every huge page in the range is
        // faulted in before we time it.
        let mut i = 0usize;
        while i < len {
            std::ptr::write_volatile((start + i) as *mut u8, *src.get(i).unwrap_or(&0));
            i += HUGE;
        }
        std::ptr::read_volatile(start as *const u8)
    };
    let _ = rc;
    // Truth check is AnonHugePages in smaps, not this return code.
    (buf, start - raw, len, true)
}

/// AnonHugePages currently mapped by this process, from /proc/self/smaps_rollup.
fn anon_huge_pages_mb() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/smaps_rollup") else {
        return 0;
    };
    for line in s.lines() {
        if line.starts_with("AnonHugePages:") {
            let kb: u64 = line
                .split_whitespace()
                .nth(1)
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            return kb / 1024;
        }
    }
    0
}

#[allow(clippy::too_many_arguments)]
fn run(
    label: &str,
    dtype: u32,
    w: &[u8],
    x: &[f32],
    y: &mut [f32],
    n_in: usize,
    n_out: usize,
    reps: usize,
) {
    // Warm the mapping (touches every page) and the branch predictor.
    for _ in 0..3 {
        inferram::backend::cpu::kernels::matvec_q(dtype, w, x, y, n_in, n_out).unwrap();
    }
    let t = Instant::now();
    for _ in 0..reps {
        inferram::backend::cpu::kernels::matvec_q(dtype, w, x, y, n_in, n_out).unwrap();
    }
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    let bytes = w.len() as f64;
    println!(
        "  {:<12} {:9.3} ms/rep  {:6.2} GB/s",
        label,
        dt * 1e3,
        bytes / dt / 1e9
    );
}

#[test]
#[ignore]
fn weight_backing_effect() {
    let path = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    let Ok(gg) = inferram::gguf::GgufFile::open(std::path::Path::new(path)) else {
        eprintln!("skip: cannot open {path}");
        return;
    };

    // A 256 MB window of real weight bytes, treated as a Q8_0 [n_in x n_out]
    // matrix. Large enough that neither L2 nor the 32 MB L3 holds it, so we
    // are measuring the memory/TLB path, not cache.
    let n_in = 2048usize;
    let col_bytes = n_in / 32 * 34; // Q8_0: 32 elems/block, 34 bytes/block
    let want = 256 * 1024 * 1024usize;
    let n_out = want / col_bytes;
    let bytes = n_out * col_bytes;

    let mut tensors = gg.tensors().to_vec();
    tensors.sort_by_key(|t| t.offset);
    let big = tensors
        .iter()
        .find(|t| t.byte_size().unwrap_or(0) as usize >= bytes)
        .expect("no tensor big enough");
    let mmap_slice = gg
        .tensor_data_range(big, 0, bytes as u64)
        .expect("tensor_data_range");
    assert_eq!(mmap_slice.len(), bytes);
    println!(
        "region: {} dtype={} dims={:?}, {:?} MB as Q8_0 [{} x {}] ({} MB)",
        big.name,
        big.dtype,
        big.dims,
        bytes / 1024 / 1024,
        n_in,
        n_out,
        bytes / 1024 / 1024
    );

    let x = vec![0.01f32; n_in];
    let mut y = vec![0.0f32; n_out];
    let reps = 25;

    println!("matvec_q Q8_0 over {bytes} bytes (single-threaded kernel path, pool default):");

    // Cold first pass: every page of this window faults in. Compared with the
    // warm passes below this gives the first-touch cost (and, if the window is
    // not already in the page cache, the read + dm-crypt decrypt cost).
    let t = Instant::now();
    inferram::backend::cpu::kernels::matvec_q(8, mmap_slice, &x, &mut y, n_in, n_out).unwrap();
    let cold = t.elapsed().as_secs_f64();
    println!(
        "  {:<12} {:9.3} ms/rep  {:6.2} GB/s   (first touch)",
        "mmap cold",
        cold * 1e3,
        bytes as f64 / cold / 1e9
    );

    run("mmap 4K", 8, mmap_slice, &x, &mut y, n_in, n_out, reps);

    let anon: Vec<u8> = mmap_slice.to_vec();
    run("anon 4K", 8, &anon, &x, &mut y, n_in, n_out, reps);

    let (hbuf, off, region, ok) = huge_copy(mmap_slice);
    let hslice = &hbuf[off..off + region];
    println!(
        "  (MADV_HUGEPAGE region {:?} MB (rc={}); process AnonHugePages = {} MB)",
        region / 1024 / 1024,
        if ok { "sent" } else { "failed" },
        anon_huge_pages_mb()
    );
    run("anon huge", 8, hslice, &x, &mut y, n_in, n_out, reps);

    // Same comparison on the batched (prefill) path.
    let b = 64usize;
    let cols = n_out.min(4096);
    let xb: Vec<f32> = vec![0.01f32; n_in * b];
    let mut yb: Vec<f32> = vec![0.0f32; cols * b];
    println!("matmul_q Q8_0 b={b}, cols={cols}:");
    inferram::backend::cpu::kernels::matmul_q(8, mmap_slice, &xb[..], &mut yb[..], b, n_in, cols)
        .unwrap();
    for (lbl, w) in [
        ("mmap 4K", mmap_slice),
        ("anon 4K", &anon[..]),
        ("anon huge", hslice),
    ] {
        for _ in 0..2 {
            inferram::backend::cpu::kernels::matmul_q(8, w, &xb[..], &mut yb[..], b, n_in, cols)
                .unwrap();
        }
        let t = Instant::now();
        for _ in 0..reps {
            inferram::backend::cpu::kernels::matmul_q(8, w, &xb[..], &mut yb[..], b, n_in, cols)
                .unwrap();
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        // Each of the b rows streams the whole column set, so traffic is b *
        // cols * col_bytes.
        println!(
            "  {:<12} {:9.3} ms/rep  {:6.2} GB/s",
            lbl,
            dt * 1e3,
            (b * cols * col_bytes) as f64 / dt / 1e9
        );
    }
}
