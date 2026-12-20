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

#[cfg(feature = "nvidia")]
use crate::backend::nvidia::graph::TokenGraph;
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
pub mod arena;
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
pub mod mtp;
#[cfg(feature = "nvidia")]
pub mod prefill;
#[cfg(feature = "nvidia")]
pub mod session;
#[cfg(feature = "nvidia")]
pub mod uploader;
#[cfg(feature = "nvidia")]
pub mod weights;

/// Install SIGINT/SIGTERM cleanup for processes using the NVIDIA backend:
/// cancel any active device wait (sets the mapped stop word polled by
/// `moe_wait`/`moe_wait_batch`) and exit immediately. Without this, a signal
/// arriving while the GPU spins in a wait kernel leaves context teardown
/// waiting for that kernel's timeout, showing 100% GPU utilization after the
/// server is gone.
#[cfg(all(feature = "nvidia", unix))]
pub fn install_signal_cleanup() {
    use std::os::raw::c_int;
    unsafe extern "C" {
        fn signal(sig: c_int, handler: extern "C" fn(c_int)) -> usize;
        fn _exit(code: c_int) -> !;
    }
    extern "C" fn on_signal(sig: c_int) {
        weights::cancel_active_token();
        // _exit is async-signal-safe; the driver's fd cleanup waits only for
        // the kernel to observe the stop word (a few polling iterations).
        unsafe { _exit(128 + sig) }
    }
    unsafe {
        signal(2, on_signal); // SIGINT
        signal(15, on_signal); // SIGTERM
    }
}

/// Default prefill chunk size (tokens per batched forward chunk). Phase 2.1
/// raises it to 2048: one chunk amortises each layer's expert weight pass over
/// ~2k tokens, while the protected/scratch policy (Phase 1) keeps the profile
/// cache intact. `scripts/run.sh` selects 4096 for the server configuration;
/// larger values trade session VRAM for fewer expert uploads per token.
pub const DEFAULT_PREFILL_BATCH: usize = 2048;
/// Sanity cap for `--prefill-batch` (bounds the per-session prefill scratch,
/// ~409 KiB/token). 4096 is the largest useful prompt chunk on a 16 GiB card.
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
    spec: usize,
}

#[cfg(feature = "nvidia")]
pub fn open(trunk: &Path, engram: Option<&Path>, opts: &LoadOpts) -> R<Box<dyn Backend>> {
    Ok(Box::new(open_backend(trunk, engram, opts)?))
}

/// The concrete backend type, for callers that need its handles (tests shrink
/// the expert cache to force evictions inside a token).
#[cfg(feature = "nvidia")]
pub fn open_backend(trunk: &Path, engram: Option<&Path>, opts: &LoadOpts) -> R<NvidiaBackend> {
    let spec = opts.spec.min(mtp::MAX_SPEC_DRAFTS);
    if opts.spec > spec {
        eprintln!(
            "nvidia: --spec {} clamped to {}",
            opts.spec,
            mtp::MAX_SPEC_DRAFTS
        );
    }
    let weights = weights::NvWeights::load(
        trunk,
        engram,
        opts.vram_reserve_mib,
        spec > 0,
        opts.expert_host_arena,
    )?;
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
        spec,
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
            self.weights.mtp.is_some(),
        )?;
        // The session just took its VRAM, so the expert cache ceiling has to be
        // re-measured against what the driver reports free now. The old rule
        // derived the cap from `total - reserve` and overcommitted the card, and
        // the first upload that could not be served ended the request (and every
        // one after it) with CUDA_ERROR_OUT_OF_MEMORY.
        self.weights.resize_cache(0)?;
        // Fill the expert cache synchronously before serving (P11 phase 1.2):
        // the protected profile prefix first, then the scratch tail. Without
        // it the first tokens of a run each pay for ~85 cold demand misses
        // (the P9 measurement was 60.7 of 65.9 ms/token on a 32-token run).
        // With the host arena this is a few hundred ms of pinned copies; a
        // later session finds the slabs already full and returns quickly.
        self.weights
            .warm_up_blocking(std::time::Duration::from_secs(30));
        let mib = 1024.0 * 1024.0;
        let host_backed = kv::is_host_backed(cap, self.kv_resident);
        let kv_format = self.kv_cache.resolve(host_backed);
        let host_mib =
            kv::kv_host_bytes(&self.weights.arch, cap, host_backed, kv_format) as f64 / mib;
        let slots = self.weights.logical_cap();
        let sess_mib = session::session_vram_bytes_mtp(
            &self.weights.arch,
            cap,
            self.batch,
            self.kv_cache,
            self.kv_resident,
            self.weights.mtp.is_some(),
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
        let mut last_bt = 0usize;
        if use_batch {
            let ps = pb.as_mut().expect("pbatch");
            let chunk = self.batch.min(ps.bt);
            let mut pos = s.pos;
            let mut i = 0usize;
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
                    None,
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
        // Remember the last target residual (and the tail of the chunk) for
        // the MTP drafter (draft-only).
        if res.is_ok() && s.mtp.is_some() && s.pos > 0 {
            let a = &self.weights.arch;
            let (ptr, mut nrows, mut chunk_start) = if use_batch {
                let ps = pb.as_ref().expect("pbatch");
                let base = ps.res.cu_deviceptr();
                (base, last_bt, s.pos - last_bt)
            } else {
                (scratch.res.cu_deviceptr(), 1usize, s.pos - 1)
            };
            let ptr_last = ptr + (((nrows.saturating_sub(1)) * a.hc_dim * 4) as u64);
            let tok_tail = &tokens[tokens.len().saturating_sub(nrows)..];
            if let Some(m) = s.mtp.as_mut() {
                let cap =
                    mtp::capture_pending(&self.weights.gpu, m, ptr_last, a.hc_dim).and_then(|_| {
                        mtp::capture_prompt(
                            &self.weights.gpu,
                            m,
                            ptr,
                            nrows,
                            chunk_start,
                            tok_tail,
                            a.hc_dim,
                        )
                    });
                if let Err(e) = cap {
                    s.scratch = Some(scratch);
                    if let Some(p) = pb {
                        s.pbatch = Some(p);
                    }
                    return Err(e);
                }
                m.pending_pos = Some(s.pos - 1);
                m.primed_pos = None;
                m.first_draft = None;
                let _ = (&mut nrows, &mut chunk_start);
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

    fn spec_drafts_max(&self) -> usize {
        self.spec
    }

    fn spec_drafts(&self, sess: &mut dyn BackendSession, pending: u32, k: usize) -> R<Vec<u32>> {
        let any: &mut dyn std::any::Any = sess;
        let s = any.downcast_mut::<session::NvSession>().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: wrong session".into())
        })?;
        if self.spec == 0 || self.weights.mtp.is_none() {
            return Err(crate::backend::cpu::model::ModelError(
                "nvidia: speculative decoding is not enabled".into(),
            ));
        }
        let mut scratch = s.scratch.take().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: session has no scratch".into())
        })?;
        let mut ms = s.mtp.take().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: session has no MTP state".into())
        })?;
        let r = mtp::spec_drafts(
            &self.weights.gpu,
            &self.kernels,
            &self.weights,
            &mut scratch,
            s,
            &mut ms,
            pending,
            k.min(self.spec),
        );
        s.scratch = Some(scratch);
        s.mtp = Some(ms);
        r
    }

    fn spec_verify(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<Vec<Vec<f32>>> {
        use crate::backend::nvidia::mtp::VerifySaved;
        let any: &mut dyn std::any::Any = sess;
        let s = any.downcast_mut::<session::NvSession>().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: wrong session".into())
        })?;
        if self.spec == 0 || self.weights.mtp.is_none() {
            return Err(crate::backend::cpu::model::ModelError(
                "nvidia: speculative decoding is not enabled".into(),
            ));
        }
        let tlen = tokens.len();
        if tlen == 0 || tlen > self.batch || s.pbatch.is_none() {
            return Err(crate::backend::cpu::model::ModelError(format!(
                "nvidia spec verify: window {tlen} exceeds prefill batch {}",
                self.batch
            )));
        }
        if s.pos + tlen > s.cap {
            return Err(crate::backend::cpu::model::ModelError(format!(
                "context limit exceeded: pos {} + {} tokens > cap {}",
                s.pos, tlen, s.cap
            )));
        }
        for &tok in tokens {
            if tok >= self.weights.arch.vocab as u32 {
                return Err(crate::backend::cpu::model::ModelError(format!(
                    "token {tok} out of vocabulary range"
                )));
            }
        }
        let a = &self.weights.arch;
        let mut scratch = s.scratch.take().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: session has no scratch".into())
        })?;
        let mut pb = s.pbatch.take();
        let mut ms = s.mtp.take().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: session has no MTP state".into())
        })?;
        let result = (|| -> R<Vec<Vec<f32>>> {
            if ms.saved.is_some() {
                return Err(crate::backend::cpu::model::ModelError(
                    "nvidia spec verify: a verify is already active".into(),
                ));
            }
            let ps = pb.as_mut().ok_or_else(|| {
                crate::backend::cpu::model::ModelError(
                    "nvidia spec verify: no prefill scratch".into(),
                )
            })?;
            let start = s.pos;
            let old_ring = (s.kv_ring_start, s.kv_ring_end);
            let old_toks: Vec<u32> = s.ple_toks.iter().copied().collect();
            mtp::snapshot_verify(&self.weights.gpu, s, &mut ms)?;
            ms.saved = Some(VerifySaved {
                start_pos: start,
                window_len: tlen,
                kv_ring_start: old_ring.0,
                kv_ring_end: old_ring.1,
                ple_toks: old_toks,
                device_ple: true,
            });
            let cap = prefill::VerifyCapture {
                gdn_qkv: ms.gdn_qkv_ckpt.cu_deviceptr(),
                gdn_ba: ms.gdn_ba_ckpt.cu_deviceptr(),
                idx_keys: ms.idx_keys_ckpt.cu_deviceptr(),
                ple_hist: ms.ple_hist_ckpt.cu_deviceptr(),
                max_t: crate::backend::nvidia::mtp::MAX_SPEC_T,
                conv_channels: a.ssm_conv_channels,
                ba_width: 2 * a.ssm_v_heads,
                idx_dim: a.indexer_dim,
            };
            let max_dense = forward::dense_limit(a);
            let graph_ok = forward::graph_enabled()
                && !s.graph_disabled
                && tlen <= crate::backend::nvidia::mtp::MAX_SPEC_T;
            let use_dense_graph = graph_ok && start + tlen <= max_dense;
            let qsa = forward::qsa_layers(a);
            let use_select_graph = graph_ok
                && start + tlen > max_dense
                && forward::select_graph_supported(a)
                && !qsa.is_empty();
            if use_dense_graph {
                if !s.verify_graphs.contains_key(&tlen) {
                    self.weights.gpu.stream.synchronize().map_err(|e| {
                        crate::backend::cpu::model::ModelError(format!(
                            "verify capture pre-sync: {e:?}"
                        ))
                    })?;
                    match TokenGraph::capture(&self.weights.gpu, || {
                        prefill::enqueue_verify_body(
                            &self.weights.gpu,
                            &self.kernels,
                            &self.weights,
                            s,
                            ps,
                            tlen,
                            start,
                            Some(cap),
                            false,
                        )
                    }) {
                        Ok(g) => {
                            s.verify_graphs.insert(tlen, g);
                        }
                        Err(e) => {
                            eprintln!(
                                "nvidia: verify graph capture failed ({e}); falling back to eager verify"
                            );
                            s.graph_disabled = true;
                        }
                    }
                }
                if !s.graph_disabled && s.verify_graphs.contains_key(&tlen) {
                    let seq = prefill::prepare_verify_chunk(
                        &self.weights.gpu,
                        &self.weights,
                        s,
                        ps,
                        tokens,
                        start,
                    )?;
                    s.verify_graphs
                        .get(&tlen)
                        .expect("verify graph captured")
                        .launch(&self.weights.gpu)?;
                    prefill::finish_verify_chunk(
                        &self.weights.gpu,
                        &self.kernels,
                        &self.weights,
                        s,
                        ps,
                        seq,
                        tlen,
                    )?;
                } else {
                    prefill::forward_chunk(
                        &self.weights.gpu,
                        &self.kernels,
                        &self.weights,
                        s,
                        ps,
                        tokens,
                        start,
                        Some(cap),
                    )?;
                }
            } else if use_select_graph {
                if !s.verify_segment_graphs.contains_key(&tlen) {
                    self.weights.gpu.stream.synchronize().map_err(|e| {
                        crate::backend::cpu::model::ModelError(format!(
                            "verify select capture pre-sync: {e:?}"
                        ))
                    })?;
                    let mut gs: Vec<TokenGraph> = Vec::with_capacity(qsa.len() + 1);
                    let mut cap_err = None;
                    for seg in 0..=qsa.len() {
                        match TokenGraph::capture(&self.weights.gpu, || {
                            prefill::enqueue_verify_segment_body(
                                &self.weights.gpu,
                                &self.kernels,
                                &self.weights,
                                s,
                                ps,
                                tlen,
                                start,
                                Some(cap),
                                seg,
                                &qsa,
                            )
                        }) {
                            Ok(g) => gs.push(g),
                            Err(e) => {
                                cap_err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = cap_err {
                        eprintln!(
                            "nvidia: verify select graph capture failed ({e}); falling back to eager verify"
                        );
                        s.graph_disabled = true;
                        s.verify_segment_graphs.remove(&tlen);
                    } else {
                        s.verify_segment_graphs.insert(tlen, gs);
                    }
                }
                if !s.graph_disabled && s.verify_segment_graphs.contains_key(&tlen) {
                    let seq = prefill::prepare_verify_chunk(
                        &self.weights.gpu,
                        &self.weights,
                        s,
                        ps,
                        tokens,
                        start,
                    )?;
                    {
                        let graphs = s
                            .verify_segment_graphs
                            .get(&tlen)
                            .expect("verify segment graphs captured");
                        if graphs.len() != qsa.len() + 1 {
                            return Err(crate::backend::cpu::model::ModelError(format!(
                                "verify segment graph count {} != {}",
                                graphs.len(),
                                qsa.len() + 1
                            )));
                        }
                        for (seg, g) in graphs.iter().enumerate() {
                            g.launch(&self.weights.gpu)?;
                            if seg < qsa.len() {
                                let il = qsa[seg];
                                let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
                                if ratio == 0 {
                                    return Err(crate::backend::cpu::model::ModelError(format!(
                                        "verify select layer {il} has no indexer"
                                    )));
                                }
                                let width = a.indexer_top_k + ratio - 1;
                                let stride = (start + tlen).div_ceil(ratio);
                                prefill::fetch_verify_scores(&self.weights.gpu, ps, tlen, stride)?;
                                prefill::wait_verify_scores(&self.weights, ps)?;
                                prefill::qsa_select_verify_host(
                                    &self.weights.gpu,
                                    ps,
                                    start,
                                    tlen,
                                    ratio,
                                    width,
                                    stride,
                                )?;
                            }
                        }
                    }
                    prefill::finish_verify_chunk(
                        &self.weights.gpu,
                        &self.kernels,
                        &self.weights,
                        s,
                        ps,
                        seq,
                        tlen,
                    )?;
                } else {
                    prefill::forward_chunk(
                        &self.weights.gpu,
                        &self.kernels,
                        &self.weights,
                        s,
                        ps,
                        tokens,
                        start,
                        Some(cap),
                    )?;
                }
            } else {
                prefill::forward_chunk(
                    &self.weights.gpu,
                    &self.kernels,
                    &self.weights,
                    s,
                    ps,
                    tokens,
                    start,
                    Some(cap),
                )?;
            }
            // capture the verify window's final target residuals
            unsafe {
                cuda_core::memory::memcpy_dtod_async(
                    ms.window_res.cu_deviceptr(),
                    ps.res.cu_deviceptr(),
                    tlen * a.hc_dim * 4,
                    self.weights.gpu.stream.cu_stream(),
                )
            }
            .map_err(|e| {
                crate::backend::cpu::model::ModelError(format!("window res copy: {e:?}"))
            })?;
            let mut rows = Vec::with_capacity(tlen);
            if tlen <= 8 {
                // Batch the final HC mix rows and read the shared output
                // weight once for the whole window.
                let n_embd = a.n_embd;
                let nb = (n_embd / 32) as u32;
                for t in 0..tlen {
                    let ptr = ps.res.cu_deviceptr() + ((t * a.hc_dim * 4) as u64);
                    unsafe {
                        cuda_core::memory::memcpy_dtod_async(
                            scratch.res.cu_deviceptr(),
                            ptr,
                            a.hc_dim * 4,
                            self.weights.gpu.stream.cu_stream(),
                        )
                    }
                    .map_err(|e| {
                        crate::backend::cpu::model::ModelError(format!(
                            "verify head res copy: {e:?}"
                        ))
                    })?;
                    forward::hc_mix_final(
                        &self.weights.gpu,
                        &self.kernels,
                        &self.weights,
                        &mut scratch,
                    )?;
                    unsafe {
                        cuda_core::memory::memcpy_dtod_async(
                            ps.x.cu_deviceptr() + ((t * n_embd * 4) as u64),
                            scratch.mixed.cu_deviceptr(),
                            n_embd * 4,
                            self.weights.gpu.stream.cu_stream(),
                        )
                    }
                    .map_err(|e| {
                        crate::backend::cpu::model::ModelError(format!(
                            "verify head mixed copy: {e:?}"
                        ))
                    })?;
                }
                let out_w = self.weights.resident("output.weight")?;
                if tlen <= 4 {
                    self.kernels.q8_gemv_multi2_ptr(
                        &self.weights.gpu,
                        out_w.cu_deviceptr() as usize,
                        out_w.len(),
                        &ps.x,
                        &mut ms.verify_logits,
                        nb,
                        a.vocab as u32,
                        tlen as u32,
                    )?;
                } else {
                    self.kernels.q8_gemv_multi_ptr(
                        &self.weights.gpu,
                        out_w.cu_deviceptr() as usize,
                        out_w.len(),
                        &ps.x,
                        &mut ms.verify_logits,
                        nb,
                        a.vocab as u32,
                        tlen as u32,
                    )?;
                }
                unsafe {
                    cuda_core::memory::memcpy_dtoh_async(
                        ms.verify_logits_host.as_mut_ptr(),
                        ms.verify_logits.cu_deviceptr(),
                        tlen * a.vocab * 4,
                        self.weights.gpu.stream.cu_stream(),
                    )
                }
                .map_err(|e| {
                    crate::backend::cpu::model::ModelError(format!("verify logits d2h: {e:?}"))
                })?;
                self.weights.gpu.stream.synchronize().map_err(|e| {
                    crate::backend::cpu::model::ModelError(format!("verify sync: {e:?}"))
                })?;
                let host = ms.verify_logits_host.as_slice();
                for t in 0..tlen {
                    rows.push(host[t * a.vocab..(t + 1) * a.vocab].to_vec());
                }
            } else {
                for t in 0..tlen {
                    let ptr = ps.res.cu_deviceptr() + ((t * a.hc_dim * 4) as u64);
                    rows.push(forward::head_logits_from_row(
                        &self.weights.gpu,
                        &self.kernels,
                        &self.weights,
                        &mut scratch,
                        ptr,
                    )?);
                }
            }
            Ok(rows)
        })();
        s.scratch = Some(scratch);
        s.pbatch = pb;
        s.mtp = Some(ms);
        result
    }

    fn spec_commit(
        &self,
        sess: &mut dyn BackendSession,
        tokens: &[u32],
        accepted: usize,
        next: u32,
    ) -> R<()> {
        let any: &mut dyn std::any::Any = sess;
        let s = any.downcast_mut::<session::NvSession>().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: wrong session".into())
        })?;
        if self.spec == 0 || self.weights.mtp.is_none() {
            return Err(crate::backend::cpu::model::ModelError(
                "nvidia: speculative decoding is not enabled".into(),
            ));
        }
        let mut scratch = s.scratch.take().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: session has no scratch".into())
        })?;
        let mut pb = s.pbatch.take();
        let mut ms = s.mtp.take().ok_or_else(|| {
            crate::backend::cpu::model::ModelError("nvidia: session has no MTP state".into())
        })?;
        let r = match pb.as_mut() {
            Some(ps) => mtp::spec_commit(
                &self.weights.gpu,
                &self.kernels,
                &self.weights,
                &mut scratch,
                ps,
                s,
                &mut ms,
                tokens,
                accepted,
                next,
            ),
            None => Err(crate::backend::cpu::model::ModelError(
                "nvidia spec commit: no prefill scratch".into(),
            )),
        };
        s.scratch = Some(scratch);
        s.pbatch = pb;
        s.mtp = Some(ms);
        r
    }

    fn spec_stats(&self, sess: &dyn BackendSession) -> Option<String> {
        let any: &dyn std::any::Any = sess;
        let s = any.downcast_ref::<session::NvSession>()?;
        let m = s.mtp.as_ref()?;
        Some(format!(
            "spec: {} rounds, {} drafts proposed, {} drafts accepted ({:.1}%), {} drafted per round",
            m.rounds,
            m.drafted,
            m.accepted,
            if m.drafted > 0 {
                100.0 * m.accepted as f64 / m.drafted as f64
            } else {
                0.0
            },
            if m.rounds > 0 {
                m.drafted as f64 / m.rounds as f64
            } else {
                0.0
            }
        ))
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
        let (up_ms, up_n, up_file_mib, up_arena_mib, up_ajobs, up_fjobs, toks) =
            self.weights.host_timing();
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
            match self.weights.arena_info() {
                Some((bytes, reg, ms)) => format!(
                    "expert arena: {:.1} GiB {} loaded in {:.0} ms | jobs arena {} / file {} | copied {:.1} GiB from arena, {} MiB via file staging",
                    bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    if reg { "pinned" } else { "pageable" },
                    ms,
                    up_ajobs,
                    up_fjobs,
                    up_arena_mib as f64 / 1024.0,
                    up_file_mib
                ),
                None => format!(
                    "expert arena: off (file-backed uploads: {} jobs / {} MiB staged)",
                    up_fjobs, up_file_mib
                ),
            },
            format!(
                "expert io: upload threads {:.0} ms total for {} jobs / {} fails ({:.2} ms/token of worker time) | decode thread: log service {:.2} ms/token (publish {:.2} + queue-fill {:.2}), queue {} in {} ranks | {} tokens",
                up_ms,
                up_n,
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
                let (pr, pt, _sr, st) = self.weights.policy_stats();
                let (hp, mp, hs, msc) = self.weights.pool_hit_stats();
                format!(
                    "expert policy: {} protected + {} scratch slots/layer | protected resident {}/{} | protected hits {} (miss {}) | scratch hits {} (miss {})",
                    pt,
                    st,
                    pr,
                    pt,
                    hp,
                    mp,
                    hs,
                    msc
                )
            },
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
