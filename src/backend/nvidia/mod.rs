//! NVIDIA CUDA backend - STUB.
//!
//! The real implementation will track NVIDIA/cuda-rust (crates `cuda-bindings`,
//! `cuda-core`, `cuda-async`; verified usable on this machine - see
//! `dev/plans/backend-gpu-plan.md`): upload the quantized weights to device
//! memory and run the forward pass on GPU. Building those crates requires
//! libclang at build time, so the dependency will be gated behind an
//! optional `nvidia` cargo feature; the CPU build stays clean without it.
//!
//! For now `open` fails with a clear error and the `Backend` impl exists only
//! to keep the intended shape compile-checked.

use std::path::Path;

use crate::arch::Arch;
use crate::backend::{Backend, BackendKind, BackendSession, R};

pub struct NvidiaBackend;

pub fn open(_trunk: &Path, _engram: Option<&Path>) -> R<Box<dyn Backend>> {
    Err(crate::backend::cpu::model::ModelError(
        "nvidia backend is a stub (not implemented yet); use --backend cpu".into(),
    ))
}

impl Backend for NvidiaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Nvidia
    }
    fn arch(&self) -> &Arch {
        unreachable!("stub backend never loads")
    }
    fn prefill_batch(&self) -> usize {
        256
    }
    fn set_prefill_batch(&mut self, _n: usize) {}
    fn new_session(&self, _cap: usize) -> R<Box<dyn BackendSession>> {
        Err(stub_err())
    }
    fn forward(&self, _sess: &mut dyn BackendSession, _tokens: &[u32]) -> R<Vec<f32>> {
        Err(stub_err())
    }
}

fn stub_err() -> crate::backend::cpu::model::ModelError {
    crate::backend::cpu::model::ModelError("nvidia backend is a stub (not implemented yet)".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendKind;
    use std::path::Path;

    #[test]
    fn backend_kind_parse_roundtrips() {
        assert_eq!(BackendKind::parse("cpu").unwrap(), BackendKind::Cpu);
        assert_eq!(BackendKind::parse("nvidia").unwrap(), BackendKind::Nvidia);
        assert!(BackendKind::parse("metal").is_err());
    }

    #[test]
    fn nvidia_load_is_a_clean_stub_error() {
        let e =
            match crate::backend::load(BackendKind::Nvidia, Path::new("/nonexistent.gguf"), None) {
                Ok(_) => panic!("nvidia backend load should fail"),
                Err(e) => e,
            };
        assert!(e.0.contains("stub"), "unexpected error: {}", e.0);
    }

    #[test]
    fn stub_backend_methods_error() {
        struct DummySession;
        impl BackendSession for DummySession {
            fn reset(&mut self) {}
        }
        let b = NvidiaBackend;
        assert_eq!(b.kind(), BackendKind::Nvidia);
        assert!(b.new_session(16).is_err());
        let mut s = DummySession;
        assert!(b.forward(&mut s, &[1]).is_err());
    }
}
