//! MTP speculative decoding integration test: speculative output (greedy and
//! fixed-seed sampled) must equal plain decoding, and the session state after
//! speculative rounds must agree with plain decoding.
//!
//!   CUDA_VISIBLE_DEVICES=0 INFERRAM_NVIDIA_TEST=1 \
//!     cargo test --release --features nvidia --test nvidia_spec -- --nocapture

#![cfg(feature = "nvidia")]

use std::path::Path;

use inferram::backend::{Backend, BackendSession, LoadOpts};

const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn skip() -> bool {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return true;
    }
    if !Path::new(TRUNK).exists() || !Path::new(ENGRAM).exists() {
        eprintln!("SKIP: real model artifacts not present");
        return true;
    }
    false
}

fn prompt_ids() -> Vec<u32> {
    let base: [u32; 10] = [9419, 0, 353, 2688, 491, 310, 411, 11509, 321, 353];
    let mut v = Vec::new();
    for _ in 0..5 {
        v.extend_from_slice(&base);
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn plain_tokens(
    model: &dyn Backend,
    sess: &mut dyn BackendSession,
    logits: &[f32],
    n: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    stop_ids: &[u32],
) -> (Vec<u32>, Vec<f32>) {
    use inferram::sampler::{sample_step, SplitMix64};
    let mut rng = SplitMix64::new(seed);
    let mut cur = logits.to_vec();
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let Some(tok) = sample_step(&cur, temp, top_k, top_p, &mut rng, stop_ids) else {
            break;
        };
        out.push(tok);
        cur = model.forward(sess, &[tok]).expect("plain forward");
    }
    (out, cur)
}

#[allow(clippy::too_many_arguments)]
fn spec_tokens(
    model: &dyn Backend,
    sess: &mut dyn BackendSession,
    logits: &[f32],
    n: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    stop_ids: &[u32],
) -> Vec<u32> {
    use inferram::sampler::{sample_step, SplitMix64};
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(n);
    let Some(pending) = sample_step(logits, temp, top_k, top_p, &mut rng, stop_ids) else {
        return out;
    };
    out.push(pending);
    let mut pending_tok = pending;
    while out.len() < n {
        let remain = n - out.len();
        let round = inferram::spec::spec_round(
            model,
            sess,
            pending_tok,
            model.spec_drafts_max(),
            temp,
            top_k,
            top_p,
            &mut rng,
            stop_ids,
            remain,
            |t| {
                out.push(t);
                out.len() < n
            },
        )
        .expect("spec round");
        if round.stopped {
            break;
        }
        pending_tok = match round.next_pending {
            Some(t) => t,
            None => break,
        };
    }
    out
}

#[test]
fn spec_decode_matches_plain() {
    if skip() {
        return;
    }
    use inferram::backend::nvidia;
    let _serial = gpu_test_lock();
    let opts = LoadOpts {
        spec: 3,
        ..LoadOpts::default()
    };
    let model = nvidia::open(Path::new(TRUNK), Some(Path::new(ENGRAM)), &opts).expect("open");
    assert_eq!(model.spec_drafts_max(), 3);
    let prompt = prompt_ids();

    // --- greedy: tokens and post-round state must match plain decoding -----
    let mut sess = model.new_session(4096).expect("session");
    let logits_plain = model.forward(sess.as_mut(), &prompt).expect("plain prompt");
    let (want, final_plain_logits) = plain_tokens(
        model.as_ref(),
        sess.as_mut(),
        &logits_plain,
        24,
        0.0,
        0,
        1.0,
        0,
        &[],
    );
    let logits_plain_next = inferram::sampler::argmax(&final_plain_logits).unwrap();

    sess.reset();
    let logits_spec = model.forward(sess.as_mut(), &prompt).expect("spec prompt");
    let got = spec_tokens(
        model.as_ref(),
        sess.as_mut(),
        &logits_spec,
        24,
        0.0,
        0,
        1.0,
        0,
        &[],
    );
    assert_eq!(got, want, "greedy speculative tokens differ from plain");
    let got_next = {
        let l = model
            .forward(sess.as_mut(), &[got[got.len() - 1]])
            .expect("spec extra");
        inferram::sampler::argmax(&l).unwrap()
    };
    assert_eq!(
        got_next, logits_plain_next,
        "spec session state diverges after rounds"
    );
    let stats = model.spec_stats(sess.as_ref()).unwrap_or_default();
    eprintln!("greedy spec: {stats}");
    assert!(
        stats.contains("drafts proposed"),
        "missing spec stats: {stats}"
    );

    // --- fixed-seed sampled: exact same draws as plain ---------------------
    sess.reset();
    let lp2 = model
        .forward(sess.as_mut(), &prompt)
        .expect("plain2 prompt");
    let (want_s, _) = plain_tokens(
        model.as_ref(),
        sess.as_mut(),
        &lp2,
        12,
        0.8,
        20,
        0.95,
        7,
        &[],
    );
    sess.reset();
    let ls2 = model.forward(sess.as_mut(), &prompt).expect("spec2 prompt");
    let got_s = spec_tokens(
        model.as_ref(),
        sess.as_mut(),
        &ls2,
        12,
        0.8,
        20,
        0.95,
        7,
        &[],
    );
    assert_eq!(
        got_s, want_s,
        "sampled speculative tokens differ from plain"
    );
    let stats2 = model.spec_stats(sess.as_ref()).unwrap_or_default();
    eprintln!("sampled spec: {stats2}");

    // --- long-context QSA select-regime verify graphs (pos > dense_limit) ----
    let base: [u32; 10] = [9419, 0, 353, 2688, 491, 310, 411, 11509, 321, 353];
    let long_prompt: Vec<u32> = (0..2200).map(|i| base[i % base.len()]).collect();
    sess.reset();
    let lp3 = model
        .forward(sess.as_mut(), &long_prompt)
        .expect("plain3 prompt");
    let (want_l, _) = plain_tokens(model.as_ref(), sess.as_mut(), &lp3, 8, 0.0, 0, 1.0, 0, &[]);
    sess.reset();
    let ls3 = model
        .forward(sess.as_mut(), &long_prompt)
        .expect("spec3 prompt");
    let got_l = spec_tokens(model.as_ref(), sess.as_mut(), &ls3, 8, 0.0, 0, 1.0, 0, &[]);
    assert_eq!(
        got_l, want_l,
        "long-context select-regime speculative tokens differ from plain"
    );
    eprintln!("PASS spec_decode_matches_plain (incl. select-regime graphs)");
}
