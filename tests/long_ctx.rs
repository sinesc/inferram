//! Long-context smoke test for the QSA path. Gated behind
//! INFERRAM_LONG_CTX=1 (prefill is slow in the prototype: ~9 tok/s).
//!
//! Default prompt length is 2100 tokens - just past the QSA activation
//! threshold (selection width 2051) so the pruning path runs with minimal
//! prefill time. Override with INFERRAM_LONG_TOKENS (e.g. 16384 for the
//! full default-context run; expect ~30 min prefill at prototype speeds).
//!
//! Run:  INFERRAM_LONG_CTX=1 cargo test --release --test long_ctx -- --nocapture

use std::path::Path;

use inferram::backend::cpu::model::{Model, Session};
use inferram::gguf::GgufFile;
use inferram::tokenizer::Tokenizer;

const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

#[test]
fn long_context_qsa_smoke() {
    if std::env::var("INFERRAM_LONG_CTX").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_LONG_CTX=1 (slow prefill in the prototype)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    let n_tokens: usize = std::env::var("INFERRAM_LONG_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2100);

    let g = GgufFile::open(Path::new(&trunk)).expect("trunk");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");

    // build a prompt of at least n_tokens tokens: encode a repeated sentence
    let mut ids: Vec<u32> = Vec::with_capacity(n_tokens + 16);
    let mut round = 0;
    while ids.len() < n_tokens {
        let text = format!(
            "The quick brown fox jumps over the lazy dog number {}. \
             Some longer filler words to reach the target token count faster. ",
            round
        );
        let piece = tok.encode(&text, false).expect("encode");
        ids.extend_from_slice(&piece);
        round += 1;
    }
    ids.truncate(n_tokens);
    assert!(ids.len() >= 2052, "prompt must exceed the QSA threshold");
    eprintln!("prompt: {} tokens", ids.len());

    let m = Model::open(Path::new(&trunk), Some(Path::new(&engram))).expect("model open");
    let ctx = m.arch.context_length.max(ids.len() + 8);
    let mut s = Session::new(&m.arch, ctx).expect("session");

    // prefill in chunks so progress is visible and a failure localises
    let chunk = 256;
    let t0 = std::time::Instant::now();
    let mut logits = Vec::new();
    for piece in ids.chunks(chunk) {
        logits = m.forward(&mut s, piece).expect("prefill chunk");
    }
    let prefill_dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "prefill {} tokens in {:.1}s ({:.2} tok/s)",
        ids.len(),
        prefill_dt,
        ids.len() as f64 / prefill_dt
    );

    assert_eq!(logits.len(), m.arch.vocab);
    assert!(
        logits.iter().all(|l| l.is_finite()),
        "prefill logits not finite"
    );

    // decode steps with QSA active (selection prunes above 2051 cells)
    let t1 = std::time::Instant::now();
    for step in 0..4 {
        let argmax = logits
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i as u32)
            .expect("non-empty");
        assert!(argmax < 248044, "step {}: control token {}", step, argmax);
        logits = m.forward(&mut s, &[argmax]).expect("decode step");
        assert!(
            logits.iter().all(|l| l.is_finite()),
            "step {}: non-finite",
            step
        );
    }
    let decode_dt = t1.elapsed().as_secs_f64();
    eprintln!(
        "4 QSA decode steps in {:.2}s ({:.2} tok/s) at {}-token context",
        decode_dt,
        4.0 / decode_dt,
        ids.len()
    );
}
