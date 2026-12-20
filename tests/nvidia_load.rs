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
    let w = NvWeights::load(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        512,
        false,
        false,
    )
    .expect("load");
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

    // No expert cache exists until a session sizes it: the per-layer slabs are
    // carved out of what free VRAM is left after the session buffers.
    assert_eq!(
        w.cache_slots(),
        0,
        "slabs must not be allocated before a session"
    );

    let free_before = w.gpu.free_bytes().expect("free vram");
    w.resize_cache(0).expect("resize_cache");
    let slots = w.cache_slots();
    assert!(slots > 0, "no expert slots fit on this card");
    eprintln!(
        "expert cache: {slots} slots per layer | cap {:.0} MiB of {:.0} MiB free",
        w.cache_cap() as f64 / mib,
        free_before as f64 / mib
    );
    assert!(
        w.cache_cap() <= free_before,
        "slab cap {} exceeds the free {} it was sized from",
        w.cache_cap(),
        free_before
    );

    // expert blobs: fetch a few, sizes must match the artifact geometry
    let n_expert = w.arch.n_expert;
    let first_size;
    {
        let (g, u, d) = w.expert_bytes(0).expect("expert bytes");
        first_size = g + u + d;
        eprintln!("expert blob: gate {g} + up {u} + down {d} = {first_size} bytes");
    }
    for e in 0..4u32 {
        w.expert_resident(0, &[e]).expect("expert resident");
    }
    let s = w.cache_stats();
    assert_eq!((s.hits, s.misses, s.evictions), (0, 4, 0));
    // re-fetch: hits, no new uploads
    for e in 0..4u32 {
        w.expert_resident(0, &[e]).expect("expert resident hit");
    }
    assert_eq!(w.cache_stats().hits, 4);

    // the slot table is the kernels' view: every resident expert has its entry,
    // every upload is published with it, and the entry is live (non-zero)
    // slot-table writes (publication *and* invalidation) live on the copy stream,
    // so a reader has to sync that stream - the compute stream is ordered behind a
    // given expert's event, not behind every copy-stream op
    w.gpu.copy_stream.synchronize().expect("sync copy stream");
    let table_now = w
        .slot_table()
        .to_host_vec(&w.gpu.stream)
        .expect("d2h table");
    let entry = |t: &[u64], layer: usize, e: usize| t[(layer * n_expert + e) * 3];
    for e in 0..4usize {
        assert!(
            entry(&table_now, 0, e) != 0,
            "resident expert {e} has no slot-table entry"
        );
    }
    assert_eq!(entry(&table_now, 0, 5), 0, "unfetched expert has an entry");

    // out-of-range expert is a clean error
    assert!(w.expert_resident(0, &[n_expert as u32]).is_err());

    // eviction pressure: ask for a tiny cap (2, floored to one routing's worth of
    // slots = n_expert_used) and stream 48 experts through layer 1, so every load
    // past the eighth evicts. The evicted expert's doorbell and slot-table entry must be
    // cleared, and the table must agree with the cache (one live entry per resident
    // expert, no stale ones).
    let full_cap = w.cache_cap();
    w.set_slot_capacity(2).expect("shrink");
    let cap = w.cache_cap();
    // the slab allocation stays fixed; only the logical capacity shrinks
    assert_eq!(w.cache_slots(), slots, "slab allocation must not move");
    assert!(
        cap > 0 && cap < full_cap / 10,
        "expected a cap of a few slots per layer, got {cap} of {full_cap}"
    );
    for e in 0..48u32 {
        w.expert_resident(1, &[e]).expect("expert under pressure");
    }
    let cs = w.cache_stats();
    let (resident_n, inflight_n) = w.cache_entries();
    eprintln!(
        "after {} evictions: {resident_n} resident entries, {inflight_n} in flight",
        cs.evictions
    );
    assert!(cs.evictions > 0, "expected evictions under the tiny cap");
    assert_eq!(inflight_n, 0, "no upload may be left reserved");

    w.gpu.copy_stream.synchronize().expect("sync copy stream");
    let table = w
        .slot_table()
        .to_host_vec(&w.gpu.stream)
        .expect("d2h table");
    let mut live = 0usize;
    for l in 0..w.arch.n_layer {
        for e in 0..n_expert {
            if entry(&table, l, e) != 0 {
                live += 1;
            }
        }
    }
    let mut live_list = String::new();
    for l in 0..w.arch.n_layer {
        let row: Vec<usize> = (0..n_expert)
            .filter(|&e| entry(&table, l, e) != 0)
            .collect();
        if !row.is_empty() {
            live_list.push_str(&format!(" L{l}:{row:?}"));
        }
    }
    eprintln!("slot table: {live} live entries, {resident_n} resident experts:{live_list}");
    assert_eq!(
        live, resident_n,
        "slot table and cache disagree: {live} live entries vs {resident_n} resident:{live_list}"
    );
    // the most recent layer-1 experts are still there
    for e in [40u32, 46, 47] {
        assert!(entry(&table, 1, e as usize) != 0);
    }
    assert_eq!(entry(&table, 1, 0), 0, "evicted entry was not cleared");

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
