//! NVIDIA backend P1 integration test: loads the real artifact pair onto a
//! GPU (resident upload + expert cache + device session) and checks the
//! budget accounting. Requires the `nvidia` cargo feature, a CUDA GPU, and
//! INFERRAM_NVIDIA_TEST=1 (the resident upload is ~5 GB H2D, ~1 min).
//!
//!   cargo test --features nvidia --test nvidia_load -- --nocapture
//! Run with CUDA_VISIBLE_DEVICES set to a free GPU (e.g. =1).

#[cfg(feature = "nvidia")]
use std::path::Path;

#[cfg(feature = "nvidia")]
const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
#[cfg(feature = "nvidia")]
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

#[cfg(feature = "nvidia")]
#[test]
fn nvidia_load_and_cache() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU; ~1 min upload)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    use inferram::backend::nvidia::weights::NvWeights;

    let t0 = std::time::Instant::now();
    let w = NvWeights::load(Path::new(&trunk), Some(Path::new(&engram)), 512).expect("load");
    let load_s = t0.elapsed().as_secs_f64();

    let mib = 1024.0 * 1024.0;
    eprintln!(
        "device: {} | total VRAM {:.0} MiB | budget {:.0} MiB",
        w.gpu.device_name,
        w.gpu.total_vram as f64 / mib,
        w.gpu.budget_bytes as f64 / mib
    );
    eprintln!(
        "resident: {:.0} MiB in {:.1}s | expert cache cap {:.0} MiB (free-measured)",
        w.resident_bytes as f64 / mib,
        load_s,
        w.cache_cap() as f64 / mib
    );
    assert!(
        w.resident_bytes < w.gpu.budget_bytes,
        "resident {} exceeds budget {}",
        w.resident_bytes,
        w.gpu.budget_bytes
    );

    // expert blobs: fetch a few, sizes must match the artifact geometry
    let n_expert = w.arch.n_expert;
    let mut first_size = 0usize;
    for e in 0..4 {
        let blob = w.expert_blob(0, e).expect("expert blob");
        let sz = blob.gate.num_bytes() + blob.up.num_bytes() + blob.down.num_bytes();
        if e == 0 {
            first_size = sz;
            eprintln!(
                "expert blob: gate {} + up {} + down {} = {} bytes",
                blob.gate.num_bytes(),
                blob.up.num_bytes(),
                blob.down.num_bytes(),
                sz
            );
        }
        assert_eq!(sz, first_size, "expert blob sizes differ");
    }
    let s = w.cache_stats();
    assert_eq!((s.hits, s.misses, s.evictions), (0, 4, 0));
    // re-fetch: hits, no new allocations
    for e in 0..4 {
        let _ = w.expert_blob(0, e).expect("expert blob hit");
    }
    assert_eq!(w.cache_stats().hits, 4);

    // session allocation shrinks the cache: the cap follows the memory the
    // driver reports free, not an arithmetic budget off the card total
    let before = w.cache_used();
    let sess_bytes = inferram::backend::nvidia::session::session_bytes(&w.arch, 16384);
    let free = w.gpu.free_bytes().expect("free vram");
    eprintln!(
        "session(16384) needs {:.0} MiB | cache used {:.0} MiB, cap {:.0} MiB, free {:.0} MiB",
        sess_bytes as f64 / mib,
        before as f64 / mib,
        w.cache_cap() as f64 / mib,
        free as f64 / mib
    );
    assert!(
        w.cache_cap() <= free,
        "cap {} exceeds the free {} the cache was sized from",
        w.cache_cap(),
        free
    );
    assert!(
        free > w.gpu.reserve_bytes,
        "nothing left for the cache on a card with {} free",
        free
    );
    w.resize_cache(sess_bytes, false);
    assert!(
        w.cache_used() <= w.cache_cap(),
        "cache {} over shrunk cap {}",
        w.cache_used(),
        w.cache_cap()
    );

    // out-of-range expert is a clean error
    assert!(w.expert_blob(0, n_expert as u32).is_err());

    // First the degenerate cap: a reservation larger than the card must saturate
    // to zero and still serve blobs. Nothing can be pooled here - `insert` evicts
    // the blob it was just given, and that blob is still borrowed by its consumer,
    // so recycling it would free memory that is in use. Correct behaviour, but it
    // proves nothing about the pool, which is why the real check follows.
    w.resize_cache(usize::MAX / 4, false);
    assert_eq!(w.cache_cap(), 0, "a huge reservation must saturate the cap");
    let _ = w.expert_blob(1, 0).expect("expert blob with a zero cap");

    // recycling: hold the cache to a couple of blobs and stream 48 experts through
    // it, so every load evicts the *previous* blob - which by then has no other
    // reference. Upload buffers must come back off the free list instead of being
    // allocated per upload; that allocator churn is what the pool exists to remove.
    let one = first_size;
    // measure the unreserved capacity, then reserve all but two blobs of it
    w.resize_cache(0, false);
    let open_cap = w.cache_cap();
    w.resize_cache(open_cap.saturating_sub(2 * one), false);
    let cap = w.cache_cap();
    assert!(
        cap >= one && cap < 12 * one,
        "expected a cap of a few blobs, got {cap} (blob {one})"
    );
    for e in 0..48 {
        let _ = w.expert_blob(1, e).expect("expert blob under pressure");
    }
    let ps = w.pool_stats();
    let cs = w.cache_stats();
    eprintln!(
        "pool after {} evictions: {} reuses, {} allocs, {} refused, {:.0} MiB held",
        cs.evictions,
        ps.reuses,
        ps.allocs,
        ps.drops,
        ps.held_bytes as f64 / mib
    );
    assert!(cs.evictions > 0, "expected evictions under the tiny cap");
    // every evicted blob hands back 3 buffers, so at least half of the 144 uploads
    // should have been served from the pool rather than the allocator
    assert!(
        ps.reuses >= 3 * 24,
        "pool recycled only {} of {} uploads",
        ps.reuses,
        48 * 3
    );
    assert!(
        ps.allocs < 48 * 3 / 2,
        "allocator churn survived pooling ({} of {})",
        ps.allocs,
        48 * 3
    );

    eprintln!("PASS nvidia_load_and_cache");
}

/// Where does the driver actually refuse memory? The expert-cache budget is
/// derived from `cuMemGetInfo`'s free bytes, so the gap between what the driver
/// reports and what it really hands out is what the headroom has to cover. Gated
/// probe:
///
///   INFERRAM_VRAM_PROBE=1 CUDA_VISIBLE_DEVICES=1 \
///     cargo test --release --features nvidia --test nvidia_load -- --nocapture
///
/// Measured on an RTX 5070 Ti (16 GiB card): `cuMemGetInfo` total 15842 MiB while
/// nvidia-smi says 16303, so ~460 MiB is reserved before any context exists; a
/// fresh context costs ~230 MiB; 8 MiB allocations then succeed down to ~240 MiB
/// reported free, for synchronous `cuMemAlloc` and stream-ordered pool
/// allocations alike. Memory freed by the probe is not all back in `free`
/// immediately (cuda-core defers the free to a worker, and the async pool keeps
/// what it handed out), which is why the cache budget keeps a fixed overhead
/// allowance instead of chasing the free number token by token.
#[cfg(feature = "nvidia")]
#[test]
fn nvidia_vram_wall() {
    if std::env::var("INFERRAM_VRAM_PROBE").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_VRAM_PROBE=1 (fills the card with probe allocations)");
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;

    let mib = 1024.0 * 1024.0;
    let g = Gpu::new(0, 512).expect("gpu");
    eprintln!(
        "{} | total {:.0} MiB | free at context start {:.0} MiB",
        g.device_name,
        g.total_vram as f64 / mib,
        g.free_bytes().unwrap() as f64 / mib
    );

    let step = 8 * 1024 * 1024;
    let probe = |name: &str, async_alloc: bool| {
        let mut keep: Vec<DeviceBuffer<u8>> = Vec::new();
        let mut bytes = 0usize;
        let mut err = String::new();
        loop {
            let r = if async_alloc {
                unsafe { DeviceBuffer::<u8>::uninitialized_async(&g.copy_stream, step) }
            } else {
                DeviceBuffer::<u8>::zeroed(&g.stream, step)
            };
            match r {
                Ok(b) => {
                    keep.push(b);
                    bytes += step;
                }
                Err(e) => {
                    err = format!("{e:?}");
                    break;
                }
            }
            if bytes > g.total_vram {
                err.push_str("(stopped at the probe guard)");
                break;
            }
        }
        let free_at_wall = g.free_bytes().unwrap_or(0);
        // the async pool keeps what it handed out until the stream syncs, so
        // what is free again right after the drop says what the pool retained
        keep.clear();
        let _ = g.stream.synchronize();
        let _ = g.copy_stream.synchronize();
        eprintln!(
            "{name}: allocated {:.0} MiB before refusing | free at wall {:.0} MiB | free after release {:.0} MiB | {err}",
            bytes as f64 / mib,
            free_at_wall as f64 / mib,
            g.free_bytes().unwrap_or(0) as f64 / mib
        );
        (bytes, free_at_wall)
    };

    let (sync_bytes, sync_free) = probe("sync cuMemAlloc", false);
    let (async_bytes, async_free) = probe("stream-ordered pool", true);

    // the numbers the budget code needs: how far below `total` the first
    // refusal lands (context + driver reservation + allocation rounding)
    let slack_sync = g.total_vram.saturating_sub(sync_bytes);
    let slack_async = g.total_vram.saturating_sub(async_bytes);
    eprintln!(
        "unusable at the wall: sync {:.0} MiB, async {:.0} MiB (free reported {:.0} / {:.0} MiB)",
        slack_sync as f64 / mib,
        slack_async as f64 / mib,
        sync_free as f64 / mib,
        async_free as f64 / mib
    );
    assert!(
        sync_bytes > 12 * 1024 * 1024 * 1024,
        "probe allocated only {:.0} MiB, the card was not really exercised",
        sync_bytes as f64 / mib
    );
}
