//! NVIDIA backend P3 forward test: runs the same token sequence through the
//! CPU and GPU backends in lockstep and compares greedy tokens + logit
//! deltas. Requires the `nvidia` cargo feature, a CUDA GPU,
//! INFERRAM_NVIDIA_TEST=1, and the model artifacts (CPU load ~1 min, GPU
//! upload ~1 min).
//!
//!   cargo test --features nvidia --test nvidia_forward -- --nocapture
//! Run with CUDA_VISIBLE_DEVICES set to a free GPU (e.g. =1).

#[cfg(feature = "nvidia")]
use std::path::Path;

#[cfg(feature = "nvidia")]
const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
#[cfg(feature = "nvidia")]
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

/// One model load per GPU at a time: a test binary runs its tests on parallel
/// threads, and two backends sized to the free VRAM of the same card do not fit.
#[cfg(feature = "nvidia")]
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "nvidia")]
fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0
}

#[cfg(feature = "nvidia")]
#[test]
fn forward_matches_cpu() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    use inferram::backend::cpu::model::{Model as CpuModel, Session as CpuSession};
    use inferram::backend::nvidia;
    use inferram::backend::{Backend, LoadOpts};

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let t0 = std::time::Instant::now();
    let cpu = CpuModel::open(Path::new(&trunk), Some(Path::new(&engram))).expect("cpu load");
    let nv = nvidia::open_backend(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts::default(),
    )
    .expect("nvidia open");
    eprintln!("loads done in {:.1}s", t0.elapsed().as_secs_f64());
    assert_eq!(cpu.arch().n_layer, nv.arch().n_layer);

    // Lockstep decode: both sessions see the same token ids, both advance
    // their own state. Greedy argmax must agree at every step (the acceptance
    // metric); logit deltas are reported for the record.
    let prompt: Vec<u32> = vec![1, 28745, 374, 279, 6722, 315];
    let steps = 8;

    let mut cs = CpuSession::new(cpu.arch(), 1024).expect("cpu session");
    let mut ns = nv.new_session(1024).expect("nv session");

    let mut tok = prompt[0];
    let mut max_delta = 0.0f32;
    let mut gpu_ms = 0.0f64;
    for i in 0..steps + prompt.len() - 1 {
        let cpu_l = cpu.forward(&mut cs, &[tok]).expect("cpu fwd");
        let t0 = std::time::Instant::now();
        let gpu_l = nv.forward(&mut *ns, &[tok]).expect("nv fwd");
        gpu_ms += t0.elapsed().as_secs_f64() * 1e3;

        assert_eq!(cpu_l.len(), gpu_l.len(), "logit length mismatch");
        let delta = cpu_l
            .iter()
            .zip(gpu_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        max_delta = max_delta.max(delta);

        let cpu_next = argmax(&cpu_l) as u32;
        let gpu_next = argmax(&gpu_l) as u32;
        eprintln!(
            "step {i}: tok {tok} -> cpu {cpu_next} gpu {gpu_next} (max|dlogit| {:.4})",
            delta
        );
        assert_eq!(cpu_next, gpu_next, "greedy token {i} diverges");
        tok = gpu_next;
    }
    eprintln!(
        "OK: {} steps agree, max|dlogit| {:.4}, gpu {:.1} ms/token",
        steps + prompt.len() - 1,
        max_delta,
        gpu_ms / (steps + prompt.len() - 1) as f64
    );
    if inferram::backend::nvidia::forward::graph_enabled() {
        assert!(
            nv.weights().graph_launches() > 0,
            "dense decode did not use the captured graph"
        );
    }
}

/// P10d gate (the plan's miss-injection test): hold each layer's slab to one
/// routing's worth of slots plus a little (12), so nearly every expert must be
/// uploaded - and the previous token's experts evicted - *while the token is in
/// flight*. That exercises the device-side wait and the eviction pin rule (an
/// expert the token selected must never be the victim) on every layer. Output must
/// still match the CPU token for token: a wrong victim or a premature wait exit
/// would change the logits.
#[cfg(feature = "nvidia")]
#[test]
fn tiny_cache_lockstep_matches_cpu() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    use inferram::backend::cpu::model::{Model as CpuModel, Session as CpuSession};
    use inferram::backend::nvidia;
    use inferram::backend::{Backend, LoadOpts};

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let cpu = CpuModel::open(Path::new(&trunk), Some(Path::new(&engram))).expect("cpu load");
    let nv = nvidia::open_backend(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts::default(),
    )
    .expect("nvidia open");
    let mut cs = CpuSession::new(cpu.arch(), 1024).expect("cpu session");
    let mut ns = nv.new_session(1024).expect("nv session");
    // one routing is 8 experts; 12 slots leaves 4 spare, so a token's selection
    // fits while everything else in the layer is evictable
    nv.weights().set_slot_capacity(12).expect("shrink cache");

    let prompt: Vec<u32> = vec![1, 28745, 374, 279, 6722, 315];
    let steps = 4;
    let mut tok = prompt[0];
    let mut max_delta = 0.0f32;
    for i in 0..steps + prompt.len() - 1 {
        let cpu_l = cpu.forward(&mut cs, &[tok]).expect("cpu fwd");
        let gpu_l = nv.forward(&mut *ns, &[tok]).expect("nv fwd");
        let delta = cpu_l
            .iter()
            .zip(gpu_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        max_delta = max_delta.max(delta);
        let (cn, gn) = (argmax(&cpu_l) as u32, argmax(&gpu_l) as u32);
        eprintln!("tiny-cache step {i}: tok {tok} -> cpu {cn} gpu {gn} (max|dlogit| {delta:.4})");
        assert_eq!(cn, gn, "greedy token {i} diverges under a tiny cache");
        tok = gn;
    }
    let s = nv.weights().cache_stats();
    eprintln!(
        "tiny-cache OK: {} steps agree, max|dlogit| {:.4}, hits {} misses {} evictions {}",
        steps + prompt.len() - 1,
        max_delta,
        s.hits,
        s.misses,
        s.evictions
    );
    assert!(
        s.evictions > 0,
        "the shrunken cache never had to evict - the test did not force waits"
    );
    if inferram::backend::nvidia::forward::graph_enabled() {
        assert!(
            nv.weights().graph_launches() > 0,
            "tiny-cache lockstep did not use the captured graph"
        );
    }
}

/// Fast GPU-only check of the select-regime segment graphs: two sessions with
/// identical (zeroed) state at pos 2051, one using the captured QSA segment
/// graphs and one forced onto the eager path, must agree at the crossover.
#[cfg(feature = "nvidia")]
#[test]
fn segment_graphs_match_eager_at_crossover() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    if !inferram::backend::nvidia::forward::graph_enabled() {
        eprintln!("SKIP: INFERRAM_NVIDIA_GRAPH disables the graph path");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    use inferram::backend::nvidia;
    use inferram::backend::nvidia::forward::MAX_DENSE_CELLS;
    use inferram::backend::nvidia::session::NvSession;
    use inferram::backend::{Backend, LoadOpts};

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut nv = nvidia::open_backend(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts::default(),
    )
    .expect("nvidia open");
    // Two 4096-ctx sessions with the default 2048-token prefill scratch do not
    // fit a 16 GiB card (this test only forwards single tokens).
    nv.set_prefill_batch(512);
    let mut graph_sess = nv.new_session(4096).expect("session");
    let mut eager_sess = nv.new_session(4096).expect("session");
    let (gs, es) = (
        (&mut *graph_sess as &mut dyn std::any::Any)
            .downcast_mut::<NvSession>()
            .expect("NvSession"),
        (&mut *eager_sess as &mut dyn std::any::Any)
            .downcast_mut::<NvSession>()
            .expect("NvSession"),
    );
    gs.pos = MAX_DENSE_CELLS;
    es.pos = MAX_DENSE_CELLS;
    es.graph_disabled = true;

    // four tokens cover all indexer block residues (complete + tail pools)
    let toks = [271u32, 1919, 3296, 7225];
    for (i, &tok) in toks.iter().enumerate() {
        let graph_l = nv.forward(&mut *graph_sess, &[tok]).expect("graph forward");
        let eager_l = nv.forward(&mut *eager_sess, &[tok]).expect("eager forward");
        assert_eq!(graph_l.len(), eager_l.len());
        let maxd = graph_l
            .iter()
            .zip(&eager_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let ga = argmax(&graph_l);
        let ea = argmax(&eager_l);
        eprintln!(
            "segment vs eager step {i} (pos {}): argmax {ga} vs {ea}, max|dlogit| {maxd:.3e}",
            MAX_DENSE_CELLS + i
        );
        assert_eq!(
            ga, ea,
            "segment graph argmax differs from eager at step {i}"
        );
        assert!(
            maxd <= 2e-4,
            "segment graph logits diverge at step {i}: {maxd}"
        );
    }
    assert!(
        nv.weights().graph_launches() >= toks.len() as u64,
        "select-regime forward did not use segment graphs"
    );
}

/// The 2051-cell crossover, CPU vs GPU: the QSA selection path against the dense
/// one, on the same token stream. Gated separately because it is slow on both sides
/// (a ~2100-token prompt has to be walked token by token on the GPU):
///
///   INFERRAM_NVIDIA_TEST=1 INFERRAM_NVIDIA_CROSSOVER=1 INFERRAM_STATS=1 \
///     cargo test --release --features nvidia --test nvidia_forward -- --nocapture
///
/// about 5 minutes. `INFERRAM_CROSSOVER_TOKENS` sets how many tokens to generate
/// past the threshold (default 8).
#[cfg(feature = "nvidia")]
#[test]
fn qsa_crossover_matches_cpu() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1")
        || std::env::var("INFERRAM_NVIDIA_CROSSOVER").ok().as_deref() != Some("1")
    {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 and INFERRAM_NVIDIA_CROSSOVER=1 (~5 min)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());

    use inferram::backend::cpu::model::{Model as CpuModel, Session as CpuSession};
    use inferram::backend::nvidia;
    use inferram::backend::nvidia::forward::{qsa_stats, MAX_DENSE_CELLS};
    use inferram::backend::{Backend, LoadOpts};

    let gen = std::env::var("INFERRAM_CROSSOVER_TOKENS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8);
    // a filler prefix long enough that the last positions sit past the selection
    // width; ids are arbitrary, in-vocabulary and non-control
    let prompt: Vec<u32> = (0..MAX_DENSE_CELLS + 60)
        .map(|i| 1000 + ((i * 7919) % 40000) as u32)
        .collect();
    let cap = prompt.len() + gen + 32;

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let cpu = CpuModel::open(
        std::path::Path::new(&trunk),
        Some(std::path::Path::new(&engram)),
    )
    .expect("cpu load");
    let nv = nvidia::open(
        std::path::Path::new(&trunk),
        Some(std::path::Path::new(&engram)),
        &LoadOpts::default(),
    )
    .expect("nvidia open");
    if nv.context_limit().is_some() {
        eprintln!("SKIP: backend still reports a context limit");
        return;
    }
    let mut cs = CpuSession::new(cpu.arch(), cap).expect("cpu session");
    let mut ns = nv.new_session(cap).expect("nv session");
    let (sel0, _) = qsa_stats();

    let mut tok = prompt[0];
    let mut max_delta = 0.0f32;
    let mut crossed = 0usize;
    for i in 0..prompt.len() + gen {
        let cpu_l = cpu.forward(&mut cs, &[tok]).expect("cpu fwd");
        let gpu_l = nv.forward(&mut *ns, &[tok]).expect("nv fwd");
        let delta = cpu_l
            .iter()
            .zip(gpu_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        max_delta = max_delta.max(delta);
        let (cn, gn) = (argmax(&cpu_l) as u32, argmax(&gpu_l) as u32);
        if i > MAX_DENSE_CELLS {
            crossed += 1;
        }
        if cn != gn {
            // the evidence that decides tie vs bug: how close the selection cut was,
            // and how close the greedy choice was
            let (n_sel, min_margin) = qsa_stats();
            let mut sorted = cpu_l.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            eprintln!(
                "step {i}: DIVERGES cpu {cn} gpu {gn} | max|dlogit| {delta:.5} | cpu top1-top2 {:.5} | {} selections | min boundary margin {:.3e}",
                sorted[0] - sorted[1],
                n_sel - sel0,
                min_margin
            );
            panic!("greedy token {i} diverges across the QSA crossover");
        }
        // both sessions see the same next id (the generated tail feeds the GPU's
        // argmax to both, exactly like the short lockstep test above)
        tok = gn;
    }
    let (n_sel, min_margin) = qsa_stats();
    eprintln!(
        "crossover OK: {crossed} steps past {MAX_DENSE_CELLS}, {} device selections, smallest boundary margin {:.3e}, max|dlogit| {:.5}",
        n_sel - sel0,
        min_margin,
        max_delta
    );
}

/// Prefix-cache reuse must leave the session in the same state as a fresh
/// forward of the whole prompt. Short dense-regime case; the long QSA rewind
/// case is opt-in below.
#[cfg(feature = "nvidia")]
#[test]
fn prefix_cache_reuse_matches_fresh() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    use inferram::backend::nvidia;
    use inferram::backend::{Backend, LoadOpts};

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let nv = nvidia::open_backend(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts::default(),
    )
    .expect("nvidia open");

    let p: Vec<u32> = vec![248045, 8678, 198, 3313, 670, 498, 198, 248068, 248045, 8678];
    let g: Vec<u32> = vec![3313, 670, 498, 198, 248068];
    let q: Vec<u32> = vec![1017, 0, 59720, 233, 2500];

    let mut s = nv.new_session(512).expect("session");
    s.enable_prefix_cache();
    nv.forward(&mut *s, &p).expect("prefill P");
    s.save_prompt_checkpoint();
    for &tok in &g {
        nv.forward(&mut *s, &[tok]).expect("decode G");
    }
    let mut new_prompt = p.clone();
    new_prompt.extend_from_slice(&q);
    let reuse = nv.reuse_prefix(&mut *s, &new_prompt).expect("reuse prefix");
    eprintln!("gpu reuse {reuse} of {}", new_prompt.len());
    assert_eq!(reuse, p.len());
    let got = nv
        .forward(&mut *s, &new_prompt[reuse..])
        .expect("reused suffix forward");

    let mut fresh = nv.new_session(512).expect("fresh session");
    let want = nv.forward(&mut *fresh, &new_prompt).expect("fresh forward");
    let maxd = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("gpu prefix reuse max|dlogit| {maxd:.3e}");
    assert_eq!(argmax(&got), argmax(&want), "prefix reuse argmax differs");
    assert!(maxd <= 2e-4, "prefix reuse logits diverge: {maxd}");

    // A decode after the reused prompt must still work through the captured
    // graph path (if enabled).
    let before = nv.weights().graph_launches();
    let next = nv.forward(&mut *s, &[q[0]]).expect("decode after reuse");
    assert!(next.iter().all(|x| x.is_finite()));
    if inferram::backend::nvidia::forward::graph_enabled() {
        assert!(
            nv.weights().graph_launches() > before,
            "decode after prefix reuse did not use the graph"
        );
    }
}

/// Host-backed KV with a small VRAM ring: fp16 rows are bit-identical to the
/// device-only path, ring fallback works past the ring size, and prefix
/// restore/replay rebuilds the ring and raw indexer rings correctly.
#[cfg(feature = "nvidia")]
#[test]
fn host_kv_fp16_ring_and_prefix_reuse_match_fresh() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    use inferram::backend::nvidia;
    use inferram::backend::nvidia::kv::KvCache;
    use inferram::backend::{Backend, LoadOpts};

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let nv = nvidia::open_backend(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts {
            kv_cache: KvCache::Fp16,
            kv_resident: 16,
            ..LoadOpts::default()
        },
    )
    .expect("nvidia open");

    let base: [u32; 10] = [9419, 0, 353, 2688, 491, 310, 411, 11509, 321, 353];
    let mut prompt = Vec::with_capacity(21);
    for _ in 0..2 {
        prompt.extend_from_slice(&base);
    }
    // 21 tokens: a partial indexer block at the checkpoint (ratio 4), and
    // past the 16-cell ring so old rows read through the host fallback.
    prompt.push(base[0]);
    let mut s = nv.new_session(512).expect("session");
    s.enable_prefix_cache();
    nv.forward(&mut *s, &prompt).expect("prefill");
    s.save_prompt_checkpoint();
    for _ in 0..3 {
        nv.forward(&mut *s, &[2688]).expect("decode");
    }
    let mut changed = prompt.clone();
    changed.extend_from_slice(&[9001, 9002, 9003]);
    let reuse = nv.reuse_prefix(&mut *s, &changed).expect("reuse");
    eprintln!("host kv prefix reuse {reuse} of {}", changed.len());
    assert_eq!(reuse, prompt.len(), "expected prompt checkpoint reuse");
    let got = nv
        .forward(&mut *s, &changed[reuse..])
        .expect("reused forward");

    let mut fresh = nv.new_session(512).expect("fresh");
    let want = nv.forward(&mut *fresh, &changed).expect("fresh forward");
    let maxd = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("host kv prefix reuse max|dlogit| {maxd:.3e}");
    assert_eq!(argmax(&got), argmax(&want), "host kv prefix argmax differs");
    assert!(maxd <= 2e-4, "host kv prefix logits diverge: {maxd}");
}

/// Decode staging vs direct mapped-host fallback at the select regime: with a
/// small ring, old selected cells are copied into VRAM staging blocks on the
/// KV stream; a second session with staging disabled must produce the same
/// logits. Opt-in because it prefills 2200 tokens.
#[cfg(feature = "nvidia")]
#[test]
fn host_kv_staging_matches_direct_fallback_at_select() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    if std::env::var("INFERRAM_KV_STAGE_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_KV_STAGE_TEST=1 (2200-token prompt)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    use inferram::backend::nvidia;
    use inferram::backend::nvidia::kv::{self, KvCache};
    use inferram::backend::nvidia::session::{KvStorage, NvSession};
    use inferram::backend::{Backend, LoadOpts};

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let nv = nvidia::open_backend(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts {
            kv_cache: KvCache::Int8,
            kv_resident: 2048,
            ..LoadOpts::default()
        },
    )
    .expect("nvidia open");

    let base: [u32; 10] = [9419, 0, 353, 2688, 491, 310, 411, 11509, 321, 353];
    let mut prompt: Vec<u32> = Vec::with_capacity(2200);
    for _ in 0..220 {
        prompt.extend_from_slice(&base);
    }

    let before = kv::staging_stats();
    let mut staged = nv.new_session(8192).expect("staged session");
    staged.enable_prefix_cache();
    let staged_logits = nv.forward(&mut *staged, &prompt).expect("staged prefill");
    staged.save_prompt_checkpoint();
    let mut staged_dec = Vec::new();
    for tok in [2688u32, 491u32] {
        staged_dec.push(nv.forward(&mut *staged, &[tok]).expect("staged decode"));
    }

    let mut fallback = nv.new_session(8192).expect("fallback session");
    fallback.enable_prefix_cache();
    let fb = (&mut *fallback as &mut dyn std::any::Any)
        .downcast_mut::<NvSession>()
        .expect("NvSession");
    fb.stage_enabled = false;
    let fallback_logits = nv
        .forward(&mut *fallback, &prompt)
        .expect("fallback prefill");
    fallback.save_prompt_checkpoint();
    let mut fallback_dec = Vec::new();
    for tok in [2688u32, 491u32] {
        fallback_dec.push(nv.forward(&mut *fallback, &[tok]).expect("fallback decode"));
    }

    let after = kv::staging_stats();
    eprintln!(
        "staging stats delta: miss_cells {} blocks {} bytes {} fallback {}",
        after.0 - before.0,
        after.1 - before.1,
        after.2 - before.2,
        after.3 - before.3
    );
    assert!(after.0 > before.0, "no selected cells outside the ring");
    assert!(after.1 > before.1, "no blocks were staged");
    assert_eq!(after.3 - before.3, 0, "unexpected host fallback cells");

    // On the narrow-link GPU the prefill CPU-share path may route a different
    // set of experts between the two passes (shared expert cache); accept the
    // same tolerance the other prefill parity tests use there. Wide-link GPUs
    // take the pure GPU path and must match bit for bit.
    let narrow = {
        let h = nv.weights().gpu.h2d_gbs;
        h > 0.0 && h < 15.0
    };
    let check = |name: &str, a: &[f32], b: &[f32]| {
        let maxd = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let (d2, r2) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(d2, r2), (x, y)| {
            let d = (*x - *y) as f64;
            (d2 + d * d, r2 + (*y as f64) * (*y as f64))
        });
        let rel = (d2 / r2.max(1e-30)).sqrt();
        eprintln!(
            "{name}: argmax {} vs {}, max|dlogit| {maxd:.3e}, rms_rel {rel:.3e}",
            argmax(a),
            argmax(b)
        );
        assert_eq!(argmax(a), argmax(b), "{name}: argmax differs");
        if narrow {
            // different CPU-share expert split between the two passes; keep a
            // loose sanity bound rather than the exact GPU0 gate
            assert!(rel <= 0.5, "{name}: rms_rel {rel}");
        } else {
            assert!(maxd <= 2e-4, "{name}: max|dlogit| {maxd}");
        }
    };
    check("prefill", &staged_logits, &fallback_logits);
    for (i, (a, b)) in staged_dec.iter().zip(&fallback_dec).enumerate() {
        check(&format!("decode {i}"), a, b);
    }

    // prefix restore invalidates staged blocks and replays the changed suffix
    let mut changed = prompt.clone();
    changed.extend_from_slice(&[9001, 9002, 9003]);
    let reuse = nv
        .reuse_prefix(&mut *staged, &changed)
        .expect("staged prefix reuse");
    assert_eq!(reuse, prompt.len(), "expected prompt checkpoint reuse");
    let got = nv
        .forward(&mut *staged, &changed[reuse..])
        .expect("staged prefix suffix");
    let reuse2 = nv
        .reuse_prefix(&mut *fallback, &changed)
        .expect("fallback prefix reuse");
    assert_eq!(reuse2, reuse, "prefix reuse differs between sessions");
    let want = nv
        .forward(&mut *fallback, &changed[reuse2..])
        .expect("fallback prefix suffix");
    check("prefix restore", &got, &want);

    // reset must drop every staged block and restore the empty directory
    staged.reset();
    {
        let ns = (&mut *staged as &mut dyn std::any::Any)
            .downcast_mut::<NvSession>()
            .expect("NvSession");
        for layer in &ns.kv {
            if let KvStorage::Host { stage, .. } = &layer.storage {
                assert!(
                    stage
                        .table_host
                        .as_slice()
                        .iter()
                        .all(|&s| s == kv::KV_STAGE_EMPTY),
                    "reset left staged blocks mapped"
                );
            }
        }
    }
    drop(staged);
    drop(fallback);

    // Direct planner exercise: > slots needed blocks hit the host fallback on
    // the first call, then a second disjoint set evicts the first.
    let mut evict = nv.new_session(16384).expect("evict session");
    let ns = (&mut *evict as &mut dyn std::any::Any)
        .downcast_mut::<NvSession>()
        .expect("NvSession");
    ns.pos = 16383;
    ns.kv_ring_start = u32::MAX;
    ns.kv_ring_end = 0;
    let cells: Vec<u32> = (0..256u32).map(|b| b * 64).collect();
    let gpu = nv.weights().gpu.as_ref();
    let covered = ns
        .ensure_blocks(gpu, 0, &cells, 16383)
        .expect("oversubscribed stage");
    assert_eq!(covered, 128, "expected half the blocks staged");
    let mid = kv::staging_stats();
    assert!(mid.3 - after.3 >= 128, "missing host fallback count");
    let covered = ns
        .ensure_blocks(gpu, 0, &cells[..128], 16383)
        .expect("evicting stage");
    assert_eq!(covered, 128, "expected all blocks staged after eviction");
    assert_eq!(
        kv::staging_stats().3,
        mid.3,
        "second call should not fall back"
    );
    if let KvStorage::Host { stage, .. } = &ns.kv[0].storage {
        let t = stage.table_host.as_slice();
        assert!(t[..128].iter().all(|&s| s != kv::KV_STAGE_EMPTY));
        assert!(t[128..].iter().all(|&s| s == kv::KV_STAGE_EMPTY));
    } else {
        panic!("expected host KV");
    }
}

/// Opt-in long-context rewind test across the 2051-cell QSA select boundary.
///   INFERRAM_NVIDIA_TEST=1 INFERRAM_LONG_PREFIX=1 cargo test --features nvidia \
///     --test nvidia_forward prefix_cache_long -- --nocapture
#[cfg(feature = "nvidia")]
#[test]
fn prefix_cache_long_rewind_matches_fresh() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    if std::env::var("INFERRAM_LONG_PREFIX").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_LONG_PREFIX=1 (2060-token prompt)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    use inferram::backend::nvidia;
    use inferram::backend::{Backend, LoadOpts};

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let nv = nvidia::open_backend(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts::default(),
    )
    .expect("nvidia open");

    let base: [u32; 10] = [9419, 0, 353, 2688, 491, 310, 411, 11509, 321, 353];
    let mut prompt: Vec<u32> = Vec::with_capacity(2060);
    for _ in 0..206 {
        prompt.extend_from_slice(&base);
    }
    let mut s = nv.new_session(4096).expect("session");
    s.enable_prefix_cache();
    nv.forward(&mut *s, &prompt).expect("long prefill");
    s.save_prompt_checkpoint();
    // Decode a few tokens so history is longer than the prompt, then ask for a
    // shorter prefix (2053 is not a multiple of the QSA ratio 4).
    for _ in 0..4 {
        nv.forward(&mut *s, &[2688]).expect("decode");
    }
    let mut changed = prompt[..2053].to_vec();
    changed.extend_from_slice(&[9001, 9002, 9003]);
    let reuse = nv
        .reuse_prefix(&mut *s, &changed)
        .expect("long reuse prefix");
    eprintln!("long gpu reuse {reuse} of {}", changed.len());
    assert!((2048..=2053).contains(&reuse), "unexpected reuse {reuse}");
    let got = nv
        .forward(&mut *s, &changed[reuse..])
        .expect("reused suffix");

    let mut fresh = nv.new_session(4096).expect("fresh");
    let want = nv
        .forward(&mut *fresh, &changed)
        .expect("fresh long forward");
    let (mut d2, mut r2) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(&want) {
        let d = (*g - *w) as f64;
        d2 += d * d;
        r2 += (*w as f64) * (*w as f64);
    }
    let rel = (d2 / r2.max(1e-30)).sqrt();
    eprintln!(
        "long prefix reuse rms_rel {rel:.3e}, argmax {} vs {}",
        argmax(&got),
        argmax(&want)
    );
    assert_eq!(
        argmax(&got),
        argmax(&want),
        "long prefix reuse argmax differs"
    );
    assert!(rel <= 0.2, "long prefix reuse rms_rel {rel} > 0.2");
}
