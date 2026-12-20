//! Compute backends. One backend per process: it is selected once at startup
//! (`--backend cpu|nvidia`) and never switched. Shared code (GGUF parsing,
//! dequant, sampler, ...) lives at the crate root; backends may use it but no
//! shared module may reference a backend.

use std::path::Path;

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;

pub mod cpu;
pub mod layout;
pub mod nvidia;
pub mod prefix;
pub mod qsa_select;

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

    /// Allocate the host prefix-checkpoint rings and start recording the token
    /// history. Called once by the server worker; the default keeps the cache
    /// disabled (CLI paths and tests pay nothing).
    fn enable_prefix_cache(&mut self) {}

    /// Save the current position as a prompt-boundary checkpoint.
    fn save_prompt_checkpoint(&mut self) {}

    /// One diagnostic line for INFERRAM_STATS (None without a prefix cache).
    fn prefix_stats(&self) -> Option<String> {
        None
    }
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
    /// Restore `sess` to the longest prefix of `tokens` already in its token
    /// history and return that length (always < tokens.len(), so the caller
    /// still forwards at least one token for logits). Default: reset, reuse 0.
    fn reuse_prefix(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<usize> {
        let _ = tokens;
        sess.reset();
        Ok(0)
    }
    /// Optional one-line-per-entry diagnostic (printed by `generate` when
    /// INFERRAM_STATS=1). Backends without counters return None.
    fn stats_lines(&self) -> Option<Vec<String>> {
        None
    }
    /// A ceiling the backend imposes on the session length below the model's own
    /// context length, with the reason. `serve`/`generate`/`forward` clamp
    /// `--ctx` to it and say so up front, which turns "the answer stops
    /// mid-sentence on a backend error" into a clean stop at a known limit.
    fn context_limit(&self) -> Option<(usize, &'static str)> {
        None
    }
    /// Persist any learned backend state (nvidia: the expert routing profile).
    /// Only meaningful when LoadOpts::expert_profile named a file.
    fn persist(&self) -> R<()> {
        Ok(())
    }
    /// Maximum speculative drafts configured for this backend (0 = plain).
    fn spec_drafts_max(&self) -> usize {
        0
    }
    /// Propose up to `k` draft tokens after the pending target token. The
    /// backend's session must hold the target residual of the last forwarded
    /// token (updated by `forward`). Unsupported backends return an error.
    fn spec_drafts(&self, _sess: &mut dyn BackendSession, _pending: u32, _k: usize) -> R<Vec<u32>> {
        err("speculative decoding is not supported by this backend")
    }
    /// Run the target over a verify window `tokens`, returning logits for
    /// every row. The session is left advanced; `spec_commit` restores the
    /// accepted prefix.
    fn spec_verify(&self, _sess: &mut dyn BackendSession, _tokens: &[u32]) -> R<Vec<Vec<f32>>> {
        err("speculative decoding is not supported by this backend")
    }
    /// Commit `accepted` rows of the verified window and set `next` as the
    /// pending target token for the next round.
    fn spec_commit(
        &self,
        _sess: &mut dyn BackendSession,
        _tokens: &[u32],
        _accepted: usize,
        _next: u32,
    ) -> R<()> {
        err("speculative decoding is not supported by this backend")
    }
    /// Optional one-line speculation counters for INFERRAM_STATS.
    fn spec_stats(&self, _sess: &dyn BackendSession) -> Option<String> {
        None
    }
}

/// Load-time options. Backends ignore what does not apply to them.
#[derive(Clone, Debug)]
pub struct LoadOpts {
    /// MiB of VRAM to leave unallocated (nvidia only).
    pub vram_reserve_mib: usize,
    /// File holding the routing-frequency profile (nvidia only). Loaded at
    /// open when it exists - that is what makes background prefill useful from
    /// the first token of a later run - and written back by `generate`.
    pub expert_profile: Option<String>,
    /// Stream profile-ranked experts into VRAM during decode (nvidia only).
    pub expert_prefill: bool,
    /// Load every expert part into one stable pinned host allocation at model
    /// open (nvidia only). `auto` semantics: enabled when it fits host RAM,
    /// file-backed uploads otherwise.
    pub expert_host_arena: bool,
    /// KV cache format selection (nvidia only); auto = fp16 device-only, int8 host-backed.
    pub kv_cache: crate::backend::nvidia::kv::KvCache,
    /// KV cells kept in the VRAM ring per full-attention layer (nvidia only).
    pub kv_resident: usize,
    /// Maximum MTP speculative drafts (nvidia only; 0 = disabled).
    pub spec: usize,
}

impl Default for LoadOpts {
    fn default() -> Self {
        // matches Strata's default --vram-reserve-mib 512
        LoadOpts {
            vram_reserve_mib: 512,
            expert_profile: None,
            expert_prefill: true,
            expert_host_arena: true,
            kv_cache: crate::backend::nvidia::kv::KvCache::Auto,
            kv_resident: crate::backend::nvidia::kv::DEFAULT_KV_RESIDENT,
            spec: 0,
        }
    }
}

/// Factory: construct and load the weights for `kind`.
#[cfg_attr(not(feature = "nvidia"), allow(unused_variables))]
pub fn load(
    kind: BackendKind,
    trunk: &Path,
    engram: Option<&Path>,
    opts: &LoadOpts,
) -> R<Box<dyn Backend>> {
    match kind {
        BackendKind::Cpu => Ok(Box::new(cpu::model::Model::open(trunk, engram)?)),
        #[cfg(feature = "nvidia")]
        BackendKind::Nvidia => nvidia::open(trunk, engram, opts),
        #[cfg(not(feature = "nvidia"))]
        BackendKind::Nvidia => err(
            "nvidia backend is not compiled in; rebuild with --features nvidia (or use --backend cpu)",
        ),
    }
}

fn err<T>(msg: impl Into<String>) -> R<T> {
    Err(ModelError(msg.into()))
}
