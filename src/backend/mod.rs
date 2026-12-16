//! Compute backends. One backend per process: it is selected once at startup
//! (`--backend cpu|nvidia`) and never switched. Shared code (GGUF parsing,
//! dequant, sampler, ...) lives at the crate root; backends may use it but no
//! shared module may reference a backend.

use std::path::Path;

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;

pub mod cpu;
pub mod nvidia;

pub type R<T> = Result<T, ModelError>;

/// Which backend a process should run on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BackendKind {
    Cpu,
    Nvidia,
}

impl BackendKind {
    /// Parse a `--backend` value.
    pub fn parse(s: &str) -> R<Self> {
        match s {
            "cpu" => Ok(BackendKind::Cpu),
            "nvidia" => Ok(BackendKind::Nvidia),
            other => err(format!(
                "unknown backend '{other}' (expected 'cpu' or 'nvidia')"
            )),
        }
    }
}

/// Backend-specific decode state (on CPU: KV/GDN/PLE caches; on GPU: device
/// buffers and streams). The `Any` supertrait lets concrete backend
/// implementations downcast the session in their `Backend::forward`.
pub trait BackendSession: std::any::Any + Send {
    fn reset(&mut self);
}

/// A loaded model plus the compute it performs on it. Weight placement
/// (mmap on CPU, device upload on GPU) is backend-internal.
pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn arch(&self) -> &Arch;
    fn prefill_batch(&self) -> usize;
    fn set_prefill_batch(&mut self, n: usize);
    /// Allocate fresh decode state for a `cap`-token session; validates the
    /// cap against the model's context length.
    fn new_session(&self, cap: usize) -> R<Box<dyn BackendSession>>;
    /// Run `tokens` (non-empty), advancing the session state; returns the
    /// logits of the last token.
    fn forward(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<Vec<f32>>;
}

/// Factory: construct and load the weights for `kind`.
pub fn load(kind: BackendKind, trunk: &Path, engram: Option<&Path>) -> R<Box<dyn Backend>> {
    match kind {
        BackendKind::Cpu => Ok(Box::new(cpu::model::Model::open(trunk, engram)?)),
        BackendKind::Nvidia => nvidia::open(trunk, engram),
    }
}

fn err<T>(msg: impl Into<String>) -> R<T> {
    Err(ModelError(msg.into()))
}
