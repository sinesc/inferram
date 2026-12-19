//! CPU prefix-cache validation on the real model. Skipped unless
//! INFERRAM_RUN_FORWARD=1 is set (~46 GB free RAM required).
//!
//!   INFERRAM_RUN_FORWARD=1 cargo test --test prefix_cache -- --nocapture

use std::path::Path;

use inferram::backend::cpu::model::{Model, Session};
use inferram::backend::{Backend, BackendSession};

const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

fn maxd(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    let d = maxd(got, want);
    eprintln!("{what}: max|dlogit| {d:.3e}");
    assert_eq!(argmax(got), argmax(want), "{what}: argmax differs");
    assert!(d <= 1e-3, "{what}: logits diverge: {d}");
}

#[test]
fn prefix_cache_reuse_matches_fresh_forward() {
    if std::env::var("INFERRAM_RUN_FORWARD").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_RUN_FORWARD=1 (needs ~46 GB free RAM)");
        return;
    }
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    assert!(Path::new(&trunk).exists(), "trunk GGUF missing");
    assert!(Path::new(&engram).exists(), "engram GGUF missing");

    let m = Model::open(Path::new(&trunk), Some(Path::new(&engram))).expect("model open");

    // Use a prompt whose length is not a multiple of the QSA block ratio (4).
    let p: Vec<u32> = vec![248045, 8678, 198, 3313, 670, 498, 198, 248068, 248045, 8678];
    let g: Vec<u32> = vec![3313, 670, 498, 198, 248068];
    let q: Vec<u32> = vec![1017, 0, 59720, 233, 2500];

    // 1) Prompt-boundary checkpoint: new prompt shares P then diverges.
    let mut s = Session::new(&m.arch, 512).expect("session");
    s.enable_prefix_cache();
    m.forward(&mut s, &p).expect("prefill P");
    s.save_prompt_checkpoint();
    for &tok in &g {
        m.forward(&mut s, &[tok]).expect("decode G");
    }
    let mut new_prompt = p.clone();
    new_prompt.extend_from_slice(&q);
    let reuse = m.reuse_prefix(&mut s, &new_prompt).expect("reuse prefix");
    eprintln!("case 1: reused {reuse} of {}", new_prompt.len());
    assert_eq!(
        reuse,
        p.len(),
        "expected reuse to stop at the diverging token"
    );
    let got = m
        .forward(&mut s, &new_prompt[reuse..])
        .expect("reused suffix forward");
    let mut fresh = Session::new(&m.arch, 512).expect("fresh session");
    let want = m.forward(&mut fresh, &new_prompt).expect("fresh forward");
    assert_close(&got, &want, "prompt checkpoint");

    // 2) Rewind inside previously generated tokens, to a position not a
    // multiple of the QSA ratio, with a changed suffix.
    let mut changed = new_prompt[..13].to_vec();
    changed.push(9001);
    changed.push(9002);
    let reuse2 = m
        .reuse_prefix(&mut s, &changed)
        .expect("reuse mid-decode prefix");
    eprintln!("case 2: reused {reuse2} of {}", changed.len());
    assert_eq!(reuse2, 13);
    let got2 = m
        .forward(&mut s, &changed[reuse2..])
        .expect("reused changed suffix");
    let mut fresh2 = Session::new(&m.arch, 512).expect("fresh session 2");
    let want2 = m.forward(&mut fresh2, &changed).expect("fresh forward 2");
    assert_close(&got2, &want2, "mid-decode rewind");

    // 3) Fallback: divergence happens before any checkpoint -> full reset.
    let mut s3 = Session::new(&m.arch, 512).expect("session 3");
    s3.enable_prefix_cache();
    m.forward(&mut s3, &p).expect("prefill P (fallback)");
    s3.save_prompt_checkpoint();
    let mutated = vec![p[0], p[1], 1234, 5678, 9012];
    let reuse3 = m.reuse_prefix(&mut s3, &mutated).expect("fallback reuse");
    eprintln!("case 3: reused {reuse3}");
    assert_eq!(reuse3, 0, "no checkpoint <= target must reset");
    assert_eq!(s3.pos, 0);
    let got3 = m.forward(&mut s3, &mutated).expect("fresh after fallback");
    let mut fresh3 = Session::new(&m.arch, 512).expect("fresh session 3");
    let want3 = m.forward(&mut fresh3, &mutated).expect("fresh forward 3");
    assert_close(&got3, &want3, "fallback reset");
}
