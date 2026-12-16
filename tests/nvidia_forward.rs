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

    let t0 = std::time::Instant::now();
    let cpu = CpuModel::open(Path::new(&trunk), Some(Path::new(&engram))).expect("cpu load");
    let nv = nvidia::open(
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
}
