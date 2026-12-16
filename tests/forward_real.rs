//! Runtime forward-pass test. Requires ~46 GB of free RAM (45.4 GB of weights
//! plus state), so it is SKIPPED unless INFERRAM_RUN_FORWARD=1 is set.
//!
//! Run manually when enough RAM is available:
//!   INFERRAM_RUN_FORWARD=1 cargo test --test forward_real -- --nocapture
//!
//! Parity against the reference is a separate step (M7):
//!   Strata/engine-q4lite/strata generate --pack <pack> --tokens <ids> --ple-gguf <engram>

use std::path::Path;

use inferram::backend::cpu::model::{Model, Session};

const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

#[test]
fn forward_small_prompt() {
    if std::env::var("INFERRAM_RUN_FORWARD").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_RUN_FORWARD=1 (needs ~46 GB free RAM)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    let t0 = std::time::Instant::now();
    let m = Model::open(Path::new(&trunk), Some(Path::new(&engram))).expect("model open");
    eprintln!("model loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // "Hello world"-ish prompt: a few plausible ids; exact choice does not
    // matter for the smoke check, finiteness and a sane argmax do.
    let ids: Vec<u32> = vec![248045, 8678, 198, 3313, 670, 498, 198, 248068];
    let mut s = Session::new(&m.arch, 2048).expect("session");

    let t1 = std::time::Instant::now();
    let logits = m.forward(&mut s, &ids).expect("forward");
    let dt = t1.elapsed().as_secs_f64();
    eprintln!(
        "forward {} tokens in {:.2}s ({:.2} tok/s)",
        ids.len(),
        dt,
        ids.len() as f64 / dt
    );

    assert_eq!(logits.len(), m.arch.vocab);
    for (i, &l) in logits.iter().enumerate() {
        assert!(l.is_finite(), "logit {} is not finite", i);
    }
    let argmax = logits
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .map(|(i, _)| i)
        .expect("non-empty");
    eprintln!("argmax token: {}", argmax);
    // after a generation-prompt-ish prefix the model should propose a
    // continuation token, not a control token
    assert!(argmax < 248044, "argmax {} is a control token", argmax);

    // decode one more token and check state advanced
    let logits2 = m.forward(&mut s, &[argmax as u32]).expect("decode step");
    assert!(logits2.iter().all(|l| l.is_finite()));
    assert_eq!(s.pos, ids.len() + 1);
}

/// Anonymous resident memory (kB) of this process, or 0 when unavailable.
fn rss_anon_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("RssAnon:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}

/// Per-token memory growth guard.
///
/// The MoE step used to hand its expert-contribution scratch to the pool via
/// Box::leak and only *re-borrow* it afterwards, so every token leaked
/// n_expert_used x n_embd f32 per layer - measured ~2.6 MB/token, gigabytes per
/// minute in a running server. The box is reclaimed now; this asserts the
/// forward path stays roughly allocation-neutral per token.
#[test]
fn no_per_token_memory_leak() {
    if std::env::var("INFERRAM_RUN_FORWARD").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_RUN_FORWARD=1");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    let m = Model::open(Path::new(&trunk), Some(Path::new(&engram))).expect("model open");
    let mut s = Session::new(&m.arch, 2048).expect("session");
    let ids: Vec<u32> = vec![248045, 8678, 198, 3313, 670, 498, 198, 248068];
    let mut logits = m.forward(&mut s, &ids).expect("prefill");

    // warm the allocator so first-touch arena growth is not counted
    for _ in 0..3 {
        logits = m.forward(&mut s, &[707]).expect("decode");
    }
    let n = 8;
    let before = rss_anon_kb();
    for _ in 0..n {
        logits = m.forward(&mut s, &[707]).expect("decode");
    }
    let after = rss_anon_kb();
    let per_token = (after.saturating_sub(before)) as f64 / n as f64;
    eprintln!(
        "RssAnon {} -> {} kB over {} tokens = {:.0} kB/token",
        before, after, n, per_token
    );
    assert!(
        per_token < 256.0,
        "{:.0} kB of anonymous memory grows per token (leak?)",
        per_token
    );
    assert!(logits.iter().all(|l| l.is_finite()));
}
