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
        "resident: {:.0} MiB in {:.1}s | cache cap {:.0} MiB",
        w.resident_bytes as f64 / mib,
        load_s,
        (w.gpu.budget_bytes - w.resident_bytes) as f64 / mib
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

    // session allocation shrinks the cache budget
    let before = w.cache_used();
    let sess_bytes = inferram::backend::nvidia::session::session_bytes(&w.arch, 16384);
    eprintln!(
        "session(16384) would need {:.0} MiB; cache used {:.0} MiB before shrink",
        sess_bytes as f64 / mib,
        before as f64 / mib
    );
    w.shrink_cache_for_session(sess_bytes);
    let cap = w.gpu.budget_bytes - w.resident_bytes - sess_bytes;
    assert!(
        w.cache_used() <= cap,
        "cache {} over shrunk cap {}",
        w.cache_used(),
        cap
    );

    // out-of-range expert is a clean error
    assert!(w.expert_blob(0, n_expert as u32).is_err());

    // recycling: shrink the cache until it can only hold a handful of blobs,
    // then stream experts through it so every load evicts. Upload buffers must
    // come back off the free list instead of being allocated per upload -
    // that allocator churn is what the pool exists to remove.
    let tiny = w.gpu.budget_bytes - w.resident_bytes - (20 * 1024 * 1024);
    w.shrink_cache_for_session(tiny);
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
    assert!(ps.reuses > 0, "evicted buffers were never recycled");
    assert!(
        ps.allocs < 48 * 3,
        "pool absorbed no allocations ({} of {})",
        ps.allocs,
        48 * 3
    );

    eprintln!("PASS nvidia_load_and_cache");
}
