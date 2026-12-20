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
#[cfg(feature = "nvidia")]
use crate::backend::prefix;
use crate::backend::{Backend, LoadOpts, R};
#[cfg(feature = "nvidia")]
use crate::backend::{BackendKind, BackendSession};

/// The CUDA runtime the backend is built on (re-exported for tests/tools).
#[cfg(feature = "nvidia")]
pub use cuda_core as cuda;

pub mod expert_cache;
pub mod profile;

/// cuBLAS prompt GEMMs are on by default; `INFERRAM_CUBLAS=0|off|false`
/// disables them for A/B measurements and fallback debugging.
#[cfg(feature = "nvidia")]
pub fn cublas_enabled() -> bool {
    !matches!(
        std::env::var("INFERRAM_CUBLAS").ok().as_deref(),
        Some("0" | "off" | "false" | "FALSE")
    )
}

#[cfg(feature = "nvidia")]
pub mod cublas;
#[cfg(feature = "nvidia")]
pub mod device;
#[cfg(feature = "nvidia")]
pub mod forward;
#[cfg(feature = "nvidia")]
pub mod graph;
#[cfg(feature = "nvidia")]
pub mod kernels;
pub mod kv;
#[cfg(feature = "nvidia")]
pub mod prefill;
#[cfg(feature = "nvidia")]
pub mod session;
#[cfg(feature = "nvidia")]
pub mod uploader;
#[cfg(feature = "nvidia")]
pub mod weights;

/// Default prefill chunk size (tokens per batched forward chunk). 512 keeps
/// small-context sessions/scratch compact; long prompts benefit from
/// `--prefill-batch 1024` (fewer MoE expert uploads per token), and
/// `scripts/run.sh` selects that for the server.
pub const DEFAULT_PREFILL_BATCH: usize = 512;
/// Sanity cap for `--prefill-batch` (bounds the per-session prefill scratch,
/// ~409 KiB/token). Larger values trade session VRAM for fewer MoE uploads per
/// token; B=1024 is the recommended long-prompt setting on 16 GiB cards.
pub const MAX_PREFILL_BATCH: usize = 4096;

#[cfg(feature = "nvidia")]
pub struct NvidiaBackend {
    weights: weights::NvWeights,
    kernels: kernels::NvKernels,
    /// prefill chunk size in tokens (1 = per-token decode path only)
    batch: usize,
    /// where `persist` writes the learned routing profile, if configured
    profile_path: Option<String>,
    kv_cache: kv::KvCache,
    kv_resident: usize,
}

#[cfg(feature = "nvidia")]
pub fn open(trunk: &Path, engram: Option<&Path>, opts: &LoadOpts) -> R<Box<dyn Backend>> {
    Ok(Box::new(open_backend(trunk, engram, opts)?))
}

/// The concrete backend type, for callers that need its handles (tests shrink
/// the expert cache to force evictions inside a token).
#[cfg(feature = "nvidia")]
pub fn open_backend(trunk: &Path, engram: Option<&Path>, opts: &LoadOpts) -> R<NvidiaBackend> {
    let weights = weights::NvWeights::load(trunk, engram, opts.vram_reserve_mib)?;
    weights.set_prefill_enabled(opts.expert_prefill);
    if let Some(p) = opts.expert_profile.as_deref() {
        // A missing file is the normal first run; a mismatched or corrupt one
        // is worth reporting but must not stop the load, because the profile is
        // a cache hint and not model data.
        if std::path::Path::new(p).exists() {
            match weights.load_expert_profile(std::path::Path::new(p)) {
                Ok(()) => eprintln!("nvidia: expert profile loaded from {p}"),
                Err(e) => eprintln!("nvidia: ignoring expert profile {p}: {e}"),
            }
        }
    }
    let kernels = kernels::NvKernels::load(&weights.gpu)?;
    Ok(NvidiaBackend {
        weights,
        kernels,
        batch: DEFAULT_PREFILL_BATCH,
        profile_path: opts.expert_profile.clone(),
        kv_cache: opts.kv_cache,
        kv_resident: opts.kv_resident,
    })
}

#[cfg(feature = "nvidia")]
impl NvidiaBackend {
    /// The loaded weights (expert cache, profile, device handles).
    pub fn weights(&self) -> &weights::NvWeights {
        &self.weights
    }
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
        self.batch
    }
    fn set_prefill_batch(&mut self, n: usize) {
        let clamped = n.clamp(1, MAX_PREFILL_BATCH);
        if clamped != n {
            eprintln!(
                "nvidia: --prefill-batch {n} clamped to {clamped} (valid 1..{MAX_PREFILL_BATCH})"
            );
        }
        self.batch = clamped;
    }
    fn new_session(&self, cap: usize) -> R<Box<dyn BackendSession>> {
        let sess = session::NvSession::new(
            &self.weights.arch,
            cap,
            &self.weights.gpu,
            self.batch,
            self.kv_cache,
            self.kv_resident,
        )?;
        // The session just took its VRAM, so the expert cache ceiling has to be
        // re-measured against what the driver reports free now. The old rule
        // derived the cap from `total - reserve` and overcommitted the card, and
        // the first upload that could not be served ended the request (and every
        // one after it) with CUDA_ERROR_OUT_OF_MEMORY.
        self.weights.resize_cache(0)?;
        // Warm the expert cache from the routing profile right here, on the upload
        // threads: without it the first tokens of a run each pay for ~85 cold demand
        // misses and the GPU sits idle while the decode thread copies bytes (the P9
        // measurement was 60.7 of 65.9 ms/token on a 32-token run). This returns
        // immediately; the workers stream at link speed meanwhile.
        self.weights.warm_up();
        let mib = 1024.0 * 1024.0;
        let host_backed = kv::is_host_backed(cap, self.kv_resident);
        let kv_format = self.kv_cache.resolve(host_backed);
        let host_mib =
            kv::kv_host_bytes(&self.weights.arch, cap, host_backed, kv_format) as f64 / mib;
        let slots = self.weights.logical_cap();
        let sess_mib = session::session_vram_bytes(
            &self.weights.arch,
            cap,
            self.batch,
            self.kv_cache,
            self.kv_resident,
        ) as f64
            / mib;
        eprintln!(
            "nvidia: {} | resident {:.0} MiB | session({}) {:.0} MiB VRAM + {:.0} MiB host KV ({:?}) | free now {:.0} MiB | expert cache cap {:.0} MiB | {} slots/layer",
            self.weights.gpu.device_name,
            self.weights.resident_bytes as f64 / mib,
            cap,
            sess_mib,
            host_mib,
            kv_format,
            self.weights.gpu.free_bytes().unwrap_or(0) as f64 / mib,
            self.weights.cache_cap() as f64 / mib,
            slots
        );
        if sess_mib > 2048.0 && slots < 100 {
            eprintln!(
                "nvidia: warning: --ctx {cap} leaves only {slots} expert slots per layer ({sess_mib:.0} MiB session); decode will repeatedly re-upload experts. Use a smaller --ctx for faster decode."
            );
        }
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
        // The scratch buffers live in the session: allocating them here would
        // mean ~50 synchronous allocs (and their deferred frees) per token.
        let mut scratch = s.scratch.take().ok_or_else(|| {
            crate::backend::cpu::model::ModelError(
                "nvidia backend: session has no decode scratch".into(),
            )
        })?;
        // Decode (one token) and `--prefill-batch 1` use the per-token path; a
        // multi-token prompt with a batched session uses the chunked prefill
        // path (which needs the session's prefill scratch, sized for `self.batch`).
        let mut pb = s.pbatch.take();
        let use_batch = self.batch >= 2 && tokens.len() > 1 && pb.is_some();
        let mut last = Vec::new();
        let mut res: R<()> = Ok(());
        if use_batch {
            let ps = pb.as_mut().expect("pbatch");
            let chunk = self.batch.min(ps.bt);
            let mut pos = s.pos;
            let mut i = 0usize;
            let mut last_bt = 0usize;
            while i < tokens.len() {
                let end = (i + chunk).min(tokens.len());
                if let Err(e) = prefill::forward_chunk(
                    &self.weights.gpu,
                    &self.kernels,
                    &self.weights,
                    s,
                    ps,
                    &tokens[i..end],
                    pos,
                ) {
                    res = Err(e);
                    break;
                }
                s.prefix_after_forward(&tokens[i..end]);
                last_bt = end - i;
                pos += end - i;
                i = end;
            }
            if res.is_ok() {
                match prefill::head_logits(
                    &self.weights.gpu,
                    &self.kernels,
                    &self.weights,
                    &mut scratch,
                    pb.as_ref().expect("pbatch"),
                    last_bt,
                ) {
                    Ok(l) => last = l,
                    Err(e) => res = Err(e),
                }
            }
        } else {
            for &tok in tokens {
                let mut fwd = forward::Forward::new(
                    &self.weights.gpu,
                    &self.kernels,
                    &self.weights,
                    &mut scratch,
                );
                match fwd.forward_token(s, tok) {
                    Ok(l) => {
                        last = l;
                        s.prefix_after_forward(&[tok]);
                    }
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
            }
        }
        s.scratch = Some(scratch);
        if let Some(p) = pb {
            s.pbatch = Some(p);
        }
        res?;
        Ok(last)
    }

    fn reuse_prefix(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<usize> {
        let any: &mut dyn std::any::Any = sess;
        let Some(s) = any.downcast_mut::<session::NvSession>() else {
            sess.reset();
            return Ok(0);
        };
        if s.prefix.is_none() {
            s.reset();
            return Ok(0);
        }
        let action = {
            let cache = s.prefix.as_mut().expect("prefix cache");
            prefix::plan(cache, tokens, s.pos)
        };
        match action {
            prefix::Action::AlreadyAt { target } => Ok(target),
            prefix::Action::Reset => {
                s.reset();
                Ok(0)
            }
            prefix::Action::Restore {
                target,
                slot,
                ckpt_pos,
                replay,
            } => {
                let n_prev = self.weights.arch.ple_ngram.saturating_sub(1);
                s.restore_checkpoint(slot, ckpt_pos, n_prev)?;
                if !replay.is_empty() {
                    let _ = self.forward(sess, &replay)?;
                }
                Ok(target)
            }
        }
    }

    fn persist(&self) -> crate::backend::R<()> {
        match self.profile_path.as_deref() {
            Some(p) => self.weights.save_expert_profile(std::path::Path::new(p)),
            None => Ok(()),
        }
    }
    fn stats_lines(&self) -> Option<Vec<String>> {
        let c = self.weights.cache_stats();
        let (resident_n, inflight_n) = self.weights.cache_entries();
        let (up_ms, up_n, up_b, toks) = self.weights.host_timing();
        let toks = toks.max(1);
        let mib = 1024 * 1024;
        let lookups = c.hits + c.misses;
        let hit_rate = if lookups > 0 {
            c.hits as f64 / lookups as f64
        } else {
            0.0
        };
        let (ph_tok, ph_issue, ph_service, ph_wait, ph_qsa) = self.weights.phase_timing();
        let (pub_ms, fill_ms) = self.weights.prefill_split(toks);
        Some(vec![
            format!(
                "expert io: upload threads {:.0} ms total for {} jobs / {} MiB staged / {} fails ({:.2} ms/token of worker time) | decode thread: log service {:.2} ms/token (publish {:.2} + queue-fill {:.2}), queue {} in {} ranks | {} tokens",
                up_ms,
                up_n,
                up_b,
                self.weights.up_fails_report(),
                up_ms / toks as f64,
                ph_service / toks as f64,
                pub_ms,
                fill_ms,
                self.weights.upload_queued(),
                self.weights.rank_rebuilds(),
                toks
            ),
            {
                let (pf_c, pf_t, pf_up_ms, pf_blobs, pf_waves) = self.weights.prefill_stats();
                if pf_c > 0 {
                    format!(
                        "prefill: {} chunks / {} tokens | expert upload waits {:.1} ms total ({:.2} ms/chunk), {} resident blob loads, {} waves",
                        pf_c,
                        pf_t,
                        pf_up_ms,
                        pf_up_ms / pf_c as f64,
                        pf_blobs,
                        pf_waves
                    )
                } else {
                    "prefill: none".to_string()
                }
            },
            format!(
                "decode host: {:.2} ms/token total | issue {:.2} | wait {:.2} (service {:.2}) | qsa sync {:.2} | graph tokens {}",
                ph_tok / toks as f64,
                ph_issue / toks as f64,
                ph_wait / toks as f64,
                ph_service / toks as f64,
                ph_qsa / toks as f64,
                self.weights.graph_launches(),
            ),
            format!(
                "vram: device {} MiB | free now {} MiB | resident {} MiB | held back for reserve+overhead {} MiB",
                self.weights.gpu.total_vram / mib,
                self.weights.gpu.free_bytes().unwrap_or(0) / mib,
                self.weights.resident_bytes / mib,
                (self.weights.gpu.reserve_bytes + device::CACHE_OVERHEAD_BYTES) / mib
            ),
            format!(
                "expert cache: hits {} misses {} ({:.1}% hit) evictions {} used {} MiB of cap {} MiB",
                c.hits,
                c.misses,
                100.0 * hit_rate,
                c.evictions,
                self.weights.cache_used() / mib,
                self.weights.cache_cap() / mib
            ),
            format!(
                "expert slabs: {} slots/layer ({} entries resident, {} uploading) | prefill upload failures {}",
                self.weights.cache_slots(),
                resident_n,
                inflight_n,
                self.weights.prefetch_failures()
            ),
            {
                let (miss, blocks, bytes, fallback) = kv::staging_stats();
                format!(
                    "host kv: {miss} selected cells outside ring | {} blocks / {:.1} MiB staged | {fallback} host-fallback cells",
                    blocks,
                    bytes as f64 / mib as f64
                )
            },
            {
                let (sels, margin) = forward::qsa_stats();
                let margin = if margin.is_nan() {
                    "n/a".to_string()
                } else {
                    format!("{margin:.3e}")
                };
                format!(
                    "qsa: {sels} layer-steps served by cell selection | smallest boundary margin {margin}"
                )
            },
            self.weights.profile_report(),
        ])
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
