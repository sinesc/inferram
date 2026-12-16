//! NVIDIA CUDA backend.
//!
//! Tracks NVIDIA/cuda-rust (host runtime crates `cuda-core`/`cuda-bindings`,
//! device kernels via cuda-oxide; verified usable on this machine - see
//! `dev/plans/nvidia-backend-plan.md` P0). Weight placement: non-expert
//! tensors resident in VRAM, routed experts in a byte-budgeted LRU cache over
//! the mmap, PLE table sparse on CPU (see `weights.rs`).
//!
//! Status: P1 - loading, residency, expert cache and device session
//! allocation work; the forward pass itself is P2 (`forward` errors below).
//! The whole CUDA side is behind the `nvidia` cargo feature so default builds
//! stay bindgen/libclang-free; without the feature `open` fails with a clear
//! error.

use std::path::Path;

#[cfg(feature = "nvidia")]
use crate::arch::Arch;
use crate::backend::{Backend, LoadOpts, R};
#[cfg(feature = "nvidia")]
use crate::backend::{BackendKind, BackendSession};

/// The CUDA runtime the backend is built on (re-exported for tests/tools).
#[cfg(feature = "nvidia")]
pub use cuda_core as cuda;

pub mod expert_cache;

#[cfg(feature = "nvidia")]
pub mod device;
#[cfg(feature = "nvidia")]
pub mod forward;
#[cfg(feature = "nvidia")]
pub mod kernels;
#[cfg(feature = "nvidia")]
pub mod session;
#[cfg(feature = "nvidia")]
pub mod weights;

#[cfg(feature = "nvidia")]
pub struct NvidiaBackend {
    weights: weights::NvWeights,
    kernels: kernels::NvKernels,
}

#[cfg(feature = "nvidia")]
pub fn open(trunk: &Path, engram: Option<&Path>, opts: &LoadOpts) -> R<Box<dyn Backend>> {
    let weights = weights::NvWeights::load(trunk, engram, opts.vram_reserve_mib)?;
    let kernels = kernels::NvKernels::load(&weights.gpu)?;
    Ok(Box::new(NvidiaBackend { weights, kernels }))
}

#[cfg(feature = "nvidia")]
impl Backend for NvidiaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Nvidia
    }
    fn arch(&self) -> &Arch {
        &self.weights.arch
    }
    fn prefill_batch(&self) -> usize {
        256
    }
    fn set_prefill_batch(&mut self, _n: usize) {
        // batched prefill is a P5 concern; single-token chunks for now
    }
    fn new_session(&self, cap: usize) -> R<Box<dyn BackendSession>> {
        let sess = session::NvSession::new(&self.weights.arch, cap, &self.weights.gpu)?;
        self.weights
            .shrink_cache_for_session(session::session_bytes(&self.weights.arch, cap));
        Ok(Box::new(sess))
    }
    fn forward(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<Vec<f32>> {
        let any: &mut dyn std::any::Any = sess;
        let s = any.downcast_mut::<session::NvSession>().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia backend: wrong session type".into())
        })?;
        if tokens.is_empty() {
            return Err(crate::backend::cpu::model::ModelError(
                "forward: empty token list".into(),
            ));
        }
        if s.pos + tokens.len() > s.cap {
            return Err(crate::backend::cpu::model::ModelError(format!(
                "context limit exceeded: pos {} + {} tokens > cap {}",
                s.pos,
                tokens.len(),
                s.cap
            )));
        }
        let mut fwd = forward::Forward::new(&self.weights.gpu, &self.kernels, &self.weights)?;
        let mut last = Vec::new();
        for &tok in tokens {
            last = fwd.forward_token(s, tok)?;
        }
        Ok(last)
    }
}

/// Feature-off placeholder so `--backend nvidia` fails cleanly without the
/// `nvidia` cargo feature.
#[cfg(not(feature = "nvidia"))]
pub struct NvidiaBackend;

#[cfg(not(feature = "nvidia"))]
pub fn open(_trunk: &Path, _engram: Option<&Path>, _opts: &LoadOpts) -> R<Box<dyn Backend>> {
    Err(crate::backend::cpu::model::ModelError(
        "nvidia backend is not compiled in; rebuild with --features nvidia".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn backend_kind_parse_roundtrips() {
        use crate::backend::BackendKind;
        assert_eq!(BackendKind::parse("cpu").unwrap(), BackendKind::Cpu);
        assert_eq!(BackendKind::parse("nvidia").unwrap(), BackendKind::Nvidia);
        assert!(BackendKind::parse("metal").is_err());
    }

    #[test]
    fn nvidia_load_fails_cleanly() {
        // no feature: "not compiled in"; feature on: loading proceeds and the
        // missing GGUF fails. Either way it must be a clean error, not a panic.
        let e = match crate::backend::load(
            crate::backend::BackendKind::Nvidia,
            Path::new("/nonexistent.gguf"),
            None,
            &LoadOpts::default(),
        ) {
            Ok(_) => panic!("nvidia backend load should fail"),
            Err(e) => e,
        };
        #[cfg(not(feature = "nvidia"))]
        assert!(e.0.contains("nvidia"), "unexpected error: {}", e.0);
        #[cfg(feature = "nvidia")]
        assert!(!e.0.is_empty());
    }
}
