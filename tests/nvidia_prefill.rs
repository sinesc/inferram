//! Batched prefill (P11) tests: the chunked prefill path must produce the same
//! logits as the per-token path (`forward` with one token at a time) and leave
//! the session state at the same position. Requires the `nvidia` cargo
//! feature, a CUDA GPU, INFERRAM_NVIDIA_TEST=1, and the model artifacts.
//!
//!   CUDA_VISIBLE_DEVICES=1 INFERRAM_NVIDIA_TEST=1 \
//!     cargo test --release --features nvidia --test nvidia_prefill -- --nocapture
//!
//! The long-context (QSA selection) case is opt-in: INFERRAM_LONG_PREFILL=1.

#[cfg(feature = "nvidia")]
use std::path::Path;

#[cfg(feature = "nvidia")]
const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
#[cfg(feature = "nvidia")]
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

#[cfg(feature = "nvidia")]
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Max abs logit diff between two vectors, plus how many entries are bit-equal.
#[cfg(feature = "nvidia")]
fn compare(got: &[f32], want: &[f32]) -> (f32, usize) {
    assert_eq!(got.len(), want.len(), "logit length");
    let mut maxd = 0.0f32;
    let mut eq = 0usize;
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite() && w.is_finite(), "non-finite logit {g} / {w}");
        maxd = maxd.max((g - w).abs());
        if g.to_bits() == w.to_bits() {
            eq += 1;
        }
    }
    (maxd, eq)
}

#[cfg(feature = "nvidia")]
fn rms_rel(got: &[f32], want: &[f32]) -> f64 {
    let (mut d2, mut r2) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = (g - w) as f64;
        d2 += d * d;
        r2 += (w as f64) * (w as f64);
    }
    (d2 / r2.max(1e-30)).sqrt()
}

#[cfg(feature = "nvidia")]
fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0
}

#[cfg(feature = "nvidia")]
fn assert_tc_close(got: &[f32], want: &[f32], what: &str) {
    let (maxd, eq) = compare(got, want);
    let rel = rms_rel(got, want);
    eprintln!(
        "{what}: max|d|={maxd:.3e}, rms_rel={rel:.3e}, bit-equal {eq}/{}",
        got.len()
    );
    assert_eq!(argmax(got), argmax(want), "{what}: argmax differs");
    assert!(rel <= 2e-1, "{what}: rms_rel {rel} > 2e-1");
}

#[cfg(feature = "nvidia")]
#[test]
fn prefill_batch_matches_per_token_decode() {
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
    let mut nv = nvidia::open_backend(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts::default(),
    )
    .expect("nvidia open");
    eprintln!("default prefill_batch = {}", nv.prefill_batch());
    assert!(nv.prefill_batch() >= 2, "expected a batched default");

    // 80-token prompt: a plausible token sequence repeated eight times, so
    // batch 64 runs a full chunk plus a tail chunk and exercises multi-token
    // expert tiles.
    let base: [u32; 10] = [9419, 0, 353, 2688, 491, 310, 411, 11509, 321, 353];
    let mut prompt: Vec<u32> = Vec::with_capacity(80);
    for _ in 0..8 {
        prompt.extend_from_slice(&base);
    }

    // Reference: per-token path (`forward` with a single token at a time)
    let mut s_ref = nv.new_session(512).expect("ref session");
    let mut want = Vec::new();
    for &tok in &prompt {
        want = nv.forward(&mut *s_ref, &[tok]).expect("ref fwd");
    }
    // one more decode step after the prompt, to check the session state is at
    // the same position (KV/GDN/indexer/PLE all advanced by the prompt length)
    let next_tok = 2688u32;
    let want_next = nv.forward(&mut *s_ref, &[next_tok]).expect("ref decode");

    for bs in [16usize, 7, 64] {
        nv.set_prefill_batch(bs);
        let mut s = nv.new_session(512).expect("session");
        let got = nv.forward(&mut *s, &prompt).expect("batched fwd");
        if bs < 32 {
            let (maxd, eq) = compare(&got, &want);
            eprintln!(
                "batch={bs}: prompt logits max|d|={maxd:.3e}, bit-equal {eq}/{}",
                got.len()
            );
            assert_eq!(eq, got.len(), "batch={bs} scalar prefill not bit-equal");
            let got_next = nv
                .forward(&mut *s, &[next_tok])
                .expect("decode after batch");
            let (maxd_n, eq_n) = compare(&got_next, &want_next);
            eprintln!(
                "batch={bs}: decode-after-prefill max|d|={maxd_n:.3e}, bit-equal {eq_n}/{}",
                got_next.len()
            );
            assert_eq!(
                eq_n,
                got_next.len(),
                "batch={bs} scalar state not bit-equal"
            );
        } else {
            // bt >= 32 and large rows take the BF16 tensor-core GEMM path.
            assert_tc_close(&got, &want, &format!("batch={bs} prompt"));
            let got_next = nv
                .forward(&mut *s, &[next_tok])
                .expect("decode after batch");
            assert_tc_close(
                &got_next,
                &want_next,
                &format!("batch={bs} decode-after-prefill"),
            );
        }
    }
    // Force the wave split inside a layer (32 slots < unique experts of a
    // 64-token chunk) so the per-wave tile staging path is exercised too.
    // Shrink before new_session so warm_up's background prefetch is sized
    // against the same capacity.
    nv.set_prefill_batch(64);
    nv.weights().set_slot_capacity(32).expect("shrink cache");
    let mut s_tiny = nv.new_session(512).expect("tiny session");
    let got = nv.forward(&mut *s_tiny, &prompt).expect("tiny-wave fwd");
    assert_tc_close(&got, &want, "batch=64 tiny-wave prompt");
    nv.set_prefill_batch(16);
    eprintln!("PASS prefill_batch_matches_per_token_decode");
}

/// Opt-in: a prompt past the QSA selection width (2051 cells) exercises the
/// per-position selection path during batched prefill.
#[cfg(feature = "nvidia")]
#[test]
fn prefill_long_context_matches_per_token() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    if std::env::var("INFERRAM_LONG_PREFILL").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_LONG_PREFILL=1 (2100-token prompt, ~30-60 s)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    use inferram::backend::nvidia;
    use inferram::backend::LoadOpts;

    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let nv = nvidia::open(
        Path::new(&trunk),
        Some(Path::new(&engram)),
        &LoadOpts::default(),
    )
    .expect("nvidia open");
    let base: [u32; 10] = [9419, 0, 353, 2688, 491, 310, 411, 11509, 321, 353];
    let mut prompt: Vec<u32> = Vec::with_capacity(2100);
    while prompt.len() < 2100 {
        prompt.extend_from_slice(&base);
    }
    prompt.truncate(2100);
    let mut s_ref = nv.new_session(4096).expect("ref session");
    let mut want = Vec::new();
    for &tok in &prompt {
        want = nv.forward(&mut *s_ref, &[tok]).expect("ref fwd");
    }
    let mut s = nv.new_session(4096).expect("session");
    let got = nv.forward(&mut *s, &prompt).expect("batched fwd");
    assert_tc_close(
        &got,
        &want,
        &format!("long-context default batch={}", nv.prefill_batch()),
    );
    eprintln!("PASS prefill_long_context_matches_per_token");
}
