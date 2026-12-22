//! Decode forward orchestration for the nvidia backend: the per-token layer
//! sequence the CPU `forward_token` runs, expressed with the verified device
//! kernels. One backend = one process; prefill batching is a P5 concern, so
//! this walks the token list one token at a time.
//!
//! Per token: embedding -> broadcast to HC streams -> per layer [PLE at the
//! PLE layer] -> HC mix (attn side) -> token mixer (GDN or dense attention)
//! -> HC combine -> HC mix (ffn side) -> MoE -> HC combine -> final HC mix
//! (= output norm) -> output head.
//!
//! Past 2051 cached cells the QSA lightning indexer picks which cells the attention
//! reads: the indexer projections, block pooling and block scoring run on device, the
//! top-`width` cell selection runs on the host through the same ordering code the CPU
//! backend uses (`backend::qsa_select`), and the attention kernel reads the selected
//! rows through a cell list. While the selection covers every causal cell
//! (n_cached <= width) the dense path runs unchanged.
//!
//! P10d made the MoE layer asynchronous: the decode thread launches a whole token
//! and then services the expert cache while the device runs it. The router kernel
//! publishes each layer's selection (and which of its ids are not resident) into a
//! host-visible log, `moe_wait` spins on device doorbells until the misses have
//! landed, and the host's service loop answers the log as it arrives. There is no
//! per-layer host sync anywhere in a decode token.
//!
//! The step helpers are free functions over (gpu, kernels, weights, scratch)
//! so the orchestrator can destructure `Forward` and borrow scratch mutably
//! while the helpers borrow the rest immutably.

use std::sync::atomic::{AtomicU64, Ordering};

use cuda_core::{CudaEvent, DeviceBuffer, PinnedHostBuffer};

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::Gpu;
use crate::backend::nvidia::graph::TokenGraph;
use crate::backend::nvidia::kernels::NvKernels;
use crate::backend::nvidia::kv::{self, KvFormat};
use crate::backend::nvidia::session::{n_blocks, KvStorage, NvSession};
use crate::backend::nvidia::weights::NvWeights;
use crate::backend::qsa_select;
use crate::backend::R;

/// The QSA selection width this build can serve (`indexer_top_k + ratio - 1` for
/// this artifact family). It is a kernel bound, not a context limit: the
/// attention kernel's shared-memory score array and the cell buffer are sized for
/// it, and the selected set never exceeds it. `NvWeights::load` rejects artifacts
/// that would need a wider selection.
pub const MAX_DENSE_CELLS: usize = 2051;

/// How many layers the decode thread may launch ahead of the layer the device
/// has routed. Eight layers is ~330 launches, well inside the driver's command
/// buffer, and it bounds how long the host can be parked inside a launch call
/// while the device waits for an upload (see the layer loop in `forward_token`).
const LOOKAHEAD_LAYERS: usize = 8;

/// Indices into the host-written decode state device buffer. Must match the
/// DS_* constants in nv-kernels/src/lib.rs.
pub const DS_TOK: usize = 0;
pub const DS_POS: usize = 1;
pub const DS_SEQ: usize = 2;
pub const DS_HEAD_BASE: usize = 3;
pub const DS_KV_RING_START: usize = 4;
pub const DS_KV_RING_END: usize = 5;
pub const DS_BT: usize = 6;
pub const DS_WORDS: usize = 8;

/// Dense-regime limit for a model: the smallest causal length at which any
/// attention layer needs host QSA cell selection.
pub fn dense_limit(a: &Arch) -> usize {
    let mut lim = MAX_DENSE_CELLS;
    for il in 0..a.n_layer {
        if a.recurrent[il] {
            continue;
        }
        let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
        if ratio > 0 {
            lim = lim.min(a.indexer_top_k + ratio - 1);
        }
    }
    lim
}

/// `INFERRAM_NVIDIA_GRAPH=0` disables capture/replay (eager control path).
pub fn graph_enabled() -> bool {
    match std::env::var("INFERRAM_NVIDIA_GRAPH") {
        Ok(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
        Err(_) => true,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StepMode {
    Eager,
    CaptureDense,
    CaptureSelect,
}

/// QSA attention layers in model order (layers with compress ratio > 0).
pub(crate) fn qsa_layers(a: &Arch) -> Vec<usize> {
    (0..a.n_layer)
        .filter(|&il| !a.recurrent[il] && a.compress_ratios.get(il).copied().unwrap_or(0) > 0)
        .collect()
}

/// Select-regime segment graphs require every full-attention layer to be a QSA
/// layer with the same selection width (true for the current artifact, where
/// all 10 attention layers have ratio 4 and width 2051). Anything else stays on
/// the eager path.
pub(crate) fn select_graph_supported(a: &Arch) -> bool {
    let mut width: Option<usize> = None;
    let mut any = false;
    for il in 0..a.n_layer {
        if a.recurrent[il] {
            continue;
        }
        any = true;
        let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
        if ratio == 0 {
            return false;
        }
        let w = a.indexer_top_k + ratio - 1;
        if w > MAX_DENSE_CELLS {
            return false;
        }
        match width {
            None => width = Some(w),
            Some(prev) if prev != w => return false,
            _ => {}
        }
    }
    any && width.is_some()
}

fn attn_select_needed(a: &Arch, il: usize, pos: usize) -> bool {
    if a.recurrent[il] {
        return false;
    }
    let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
    if ratio == 0 {
        return false;
    }
    let width = a.indexer_top_k + ratio - 1;
    pos + 1 > width
}

fn ssm_slot_before(a: &Arch, il: usize) -> usize {
    (0..il).filter(|&j| a.recurrent[j]).count()
}

fn attn_slots_before(a: &Arch, il: usize) -> (usize, usize) {
    let mut kv = 0usize;
    let mut idx = 0usize;
    for j in 0..il {
        if !a.recurrent[j] {
            kv += 1;
            if a.compress_ratios.get(j).copied().unwrap_or(0) > 0 {
                idx += 1;
            }
        }
    }
    (kv, idx)
}

/// Layer-steps served through the selection path (cumulative diagnostics).
static QSA_SELECTIONS: AtomicU64 = AtomicU64::new(0);
/// Smallest observed boundary margin, as f32 bits (u64::MAX = none recorded).
/// A margin near zero marks a cut that rounding could move - the evidence that a
/// GPU/CPU token difference came from a tie instead of from a bug.
static QSA_MIN_MARGIN: AtomicU64 = AtomicU64::new(u64::MAX);

/// (selections, smallest boundary margin seen) since process start.
pub fn qsa_stats() -> (u64, f32) {
    let bits = QSA_MIN_MARGIN.load(Ordering::Relaxed);
    let margin = if bits == u64::MAX {
        f32::NAN
    } else {
        f32::from_bits(bits as u32)
    };
    (QSA_SELECTIONS.load(Ordering::Relaxed), margin)
}

/// Diagnostics only: the counters always cost one atomic add; the margin scan
/// (which allocates) runs when INFERRAM_STATS=1 or INFERRAM_QSA_DUMP is set.
pub(crate) fn note_selection(scores: &[f32], sel: &[u32], r: usize) {
    QSA_SELECTIONS.fetch_add(1, Ordering::Relaxed);
    if !qsa_verbose() {
        return;
    }
    if let Some(m) = boundary_margin(scores, sel, r) {
        // the margin is non-negative here (selected scores dominate unselected
        // ones) and f32 bit patterns are monotonic above zero, so comparing the
        // bits is a valid min
        QSA_MIN_MARGIN.fetch_min(m.to_bits() as u64, Ordering::Relaxed);
    }
}

/// min(score of a selected block) - max(score of an unselected one). `sel` holds
/// cell ids; `r` maps a cell back to the block that scored it.
pub fn boundary_margin(scores: &[f32], sel: &[u32], r: usize) -> Option<f32> {
    if sel.is_empty() || scores.is_empty() || r == 0 {
        return None;
    }
    let mut picked = vec![false; scores.len()];
    for &c in sel {
        let b = (c as usize) / r;
        if b < picked.len() {
            picked[b] = true;
        }
    }
    let mut lo_sel = f32::MAX;
    let mut hi_unsel = f32::MIN;
    let mut any_sel = false;
    let mut any_unsel = false;
    for (b, &sc) in scores.iter().enumerate() {
        if picked[b] {
            any_sel = true;
            lo_sel = lo_sel.min(sc);
        } else {
            any_unsel = true;
            hi_unsel = hi_unsel.max(sc);
        }
    }
    (any_sel && any_unsel).then_some(lo_sel - hi_unsel)
}

fn qsa_verbose() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("INFERRAM_STATS").ok().as_deref() == Some("1")
            || std::env::var("INFERRAM_QSA_DUMP").is_ok()
    })
}

/// All per-token scratch buffers. Allocated once per session (`NvSession`), not
/// per `forward()` call: a per-call allocation was ~50 `DeviceBuffer::zeroed`s,
/// each a synchronous `cuMemAlloc` + memset + `cuStreamSynchronize`, and their
/// deferred `cuMemFree`s could overlap the next token's `moe_wait` and stall the
/// decode thread inside `cuLaunchKernel` (the P13b hang).
pub struct Scratch {
    pub(crate) x: DeviceBuffer<f32>,
    pub(crate) res: DeviceBuffer<f32>,
    pub(crate) xn: DeviceBuffer<f32>,
    pub(crate) mixed: DeviceBuffer<f32>,
    /// HC up projection gate buffer (packed dense decode path)
    pub(crate) gate: DeviceBuffer<f32>,
    /// Packed int8 single/small-batch dense GEMM scratch.
    pub(crate) s8_xq: DeviceBuffer<u32>,
    pub(crate) s8_xs: DeviceBuffer<f32>,
    pub(crate) s8_part: DeviceBuffer<f32>,
    pub(crate) lo: DeviceBuffer<f32>,
    pub(crate) inject: DeviceBuffer<f32>,
    pub(crate) block_out: DeviceBuffer<f32>,
    // PLE
    pub(crate) emb: DeviceBuffer<f32>,
    pub(crate) ple_key: DeviceBuffer<f32>,
    pub(crate) ple_val: DeviceBuffer<f32>,
    pub(crate) query: DeviceBuffer<f32>,
    pub(crate) key_n: DeviceBuffer<f32>,
    pub(crate) gated: DeviceBuffer<f32>,
    pub(crate) ple_gn: DeviceBuffer<f32>,
    pub(crate) ple_co: DeviceBuffer<f32>,
    pub(crate) emb_host: PinnedHostBuffer<f32>,
    /// host-written decode scalar state (tok/pos/seq/head_base)
    pub(crate) state: DeviceBuffer<u32>,
    pub(crate) state_pinned: PinnedHostBuffer<u32>,
    // GDN
    pub(crate) qkv: DeviceBuffer<f32>,
    pub(crate) z: DeviceBuffer<f32>,
    pub(crate) beta_raw: DeviceBuffer<f32>,
    pub(crate) alpha_raw: DeviceBuffer<f32>,
    pub(crate) beta: DeviceBuffer<f32>,
    pub(crate) g: DeviceBuffer<f32>,
    pub(crate) g_conv: DeviceBuffer<f32>,
    pub(crate) qn: DeviceBuffer<f32>,
    pub(crate) kn: DeviceBuffer<f32>,
    pub(crate) vv: DeviceBuffer<f32>,
    pub(crate) o: DeviceBuffer<f32>,
    pub(crate) g_gn: DeviceBuffer<f32>,
    // attention
    pub(crate) qg: DeviceBuffer<f32>,
    pub(crate) kk: DeviceBuffer<f32>,
    pub(crate) vv_a: DeviceBuffer<f32>,
    pub(crate) kn_a: DeviceBuffer<f32>,
    pub(crate) attn_gated: DeviceBuffer<f32>,
    // QSA indexer: raw key + query for this position, block scores, chosen cells
    pub(crate) idx_k: DeviceBuffer<f32>,
    pub(crate) idx_q: DeviceBuffer<f32>,
    /// idx_q after rms_norm (the norm kernel cannot read and write the same buffer)
    pub(crate) idx_qn: DeviceBuffer<f32>,
    pub(crate) scores: DeviceBuffer<f32>,
    pub(crate) cells: DeviceBuffer<u32>,
    /// zero-length buffer: the dense path's "no cell list" marker
    pub(crate) cells_empty: DeviceBuffer<u32>,
    /// decode selection attention: per-head scores/probs and V chunk partials
    pub(crate) attn_scores: DeviceBuffer<f32>,
    pub(crate) attn_partial: DeviceBuffer<f32>,
    pub(crate) scores_pinned: PinnedHostBuffer<f32>,
    pub(crate) cells_pinned: PinnedHostBuffer<u32>,
    /// biased block scores, reused per step (no allocation in the hot path)
    pub(crate) scores_host: Vec<f32>,
    /// marks the block-score D2H complete on the compute stream
    pub(crate) scores_event: CudaEvent,
    // MoE
    pub(crate) logits_r: DeviceBuffer<f32>,
    /// per-layer selection, `n_layer * n_expert_used` ids: the router writes its
    /// layer's slice, the fused gemvs and `moe_wait` index it, and nothing per
    /// token is copied from the host
    pub(crate) sel_all: DeviceBuffer<u32>,
    /// per-layer miss mask the router computed (`n_layer` words): 0 means every
    /// selected id was resident, which is `moe_wait`'s fast path
    pub(crate) masks: DeviceBuffer<u32>,
    /// per-layer `moe_wait` outcome (`n_layer` words: 1 ok, 0 budget, 2 stopped)
    pub(crate) wait_status: DeviceBuffer<u32>,
    pub(crate) weights_m: DeviceBuffer<f32>,
    /// [n_expert_used * n_ff_exp] fused gateup output / down input
    pub(crate) act: DeviceBuffer<f32>,
    pub(crate) contribs: DeviceBuffer<f32>,
    pub(crate) g_sh: DeviceBuffer<f32>,
    pub(crate) sh: DeviceBuffer<f32>,
    pub(crate) shgate: DeviceBuffer<f32>,
    // output
    pub(crate) logits: DeviceBuffer<f32>,
}

pub struct Forward<'a> {
    gpu: &'a Gpu,
    kernels: &'a NvKernels,
    weights: &'a NvWeights,
    scratch: &'a mut Scratch,
}

fn alloc_f(gpu: &Gpu, n: usize) -> R<DeviceBuffer<f32>> {
    DeviceBuffer::zeroed(&gpu.stream, n).map_err(|e| ModelError(format!("scratch alloc: {e:?}")))
}

fn alloc_u32(gpu: &Gpu, n: usize) -> R<DeviceBuffer<u32>> {
    DeviceBuffer::zeroed(&gpu.stream, n).map_err(|e| ModelError(format!("scratch alloc: {e:?}")))
}

impl Scratch {
    /// `cap` is the session's position capacity: it bounds the indexer block-score
    /// scratch (one score per pooled block).
    pub fn new(gpu: &Gpu, a: &Arch, cap: usize) -> R<Self> {
        let idx_dim = a.indexer_dim.max(1);
        let ratio_max = a.compress_ratios.iter().copied().max().unwrap_or(1).max(1);
        let score_slots = n_blocks(cap, ratio_max).max(1);
        Ok(Scratch {
            x: alloc_f(gpu, a.n_embd)?,
            res: alloc_f(gpu, a.hc_dim)?,
            xn: alloc_f(gpu, a.hc_dim)?,
            mixed: alloc_f(gpu, a.n_embd)?,
            gate: alloc_f(gpu, a.hc_dim)?,
            s8_xq: alloc_u32(gpu, (a.hc_dim / 32) * 8)?,
            s8_xs: alloc_f(gpu, a.hc_dim / 32)?,
            s8_part: alloc_f(gpu, 65536)?,
            lo: alloc_f(gpu, a.hc_low_rank)?,
            inject: alloc_f(gpu, a.hc_count)?,
            block_out: alloc_f(gpu, a.n_embd)?,
            emb: alloc_f(gpu, a.ple_embd)?,
            ple_key: alloc_f(gpu, a.hc_dim)?,
            ple_val: alloc_f(gpu, a.n_embd)?,
            query: alloc_f(gpu, a.hc_dim)?,
            key_n: alloc_f(gpu, a.hc_dim)?,
            gated: alloc_f(gpu, a.hc_dim)?,
            ple_gn: alloc_f(gpu, a.hc_dim)?,
            ple_co: alloc_f(gpu, a.hc_dim)?,
            emb_host: PinnedHostBuffer::zeroed(&gpu.ctx, a.ple_embd.max(1))
                .map_err(|e| ModelError(format!("scratch alloc: {e:?}")))?,
            state: alloc_u32(gpu, DS_WORDS)?,
            state_pinned: PinnedHostBuffer::zeroed(&gpu.ctx, DS_WORDS)
                .map_err(|e| ModelError(format!("scratch alloc: {e:?}")))?,
            qkv: alloc_f(gpu, a.ssm_conv_channels)?,
            z: alloc_f(gpu, a.ssm_inner)?,
            beta_raw: alloc_f(gpu, a.ssm_v_heads)?,
            alpha_raw: alloc_f(gpu, a.ssm_v_heads)?,
            beta: alloc_f(gpu, a.ssm_v_heads)?,
            g: alloc_f(gpu, a.ssm_v_heads)?,
            g_conv: alloc_f(gpu, a.ssm_conv_channels)?,
            qn: alloc_f(gpu, a.ssm_state * a.ssm_k_heads)?,
            kn: alloc_f(gpu, a.ssm_state * a.ssm_k_heads)?,
            vv: alloc_f(gpu, a.ssm_state * a.ssm_v_heads)?,
            o: alloc_f(gpu, a.ssm_inner)?,
            g_gn: alloc_f(gpu, a.ssm_inner)?,
            qg: alloc_f(gpu, 2 * a.head_dim * a.n_head)?,
            kk: alloc_f(gpu, a.head_dim * a.n_head_kv)?,
            vv_a: alloc_f(gpu, a.head_dim * a.n_head_kv)?,
            kn_a: alloc_f(gpu, a.head_dim * a.n_head_kv)?,
            attn_gated: alloc_f(gpu, a.head_dim * a.n_head)?,
            idx_k: alloc_f(gpu, idx_dim)?,
            idx_q: alloc_f(gpu, a.indexer_n_heads.max(1) * idx_dim)?,
            idx_qn: alloc_f(gpu, a.indexer_n_heads.max(1) * idx_dim)?,
            scores: alloc_f(gpu, score_slots)?,
            cells: alloc_u32(gpu, MAX_DENSE_CELLS)?,
            cells_empty: alloc_u32(gpu, 0)?,
            attn_scores: alloc_f(gpu, a.n_head.max(1) * MAX_DENSE_CELLS)?,
            attn_partial: alloc_f(
                gpu,
                a.n_head.max(1) * MAX_DENSE_CELLS.div_ceil(256) * a.head_dim,
            )?,
            scores_pinned: PinnedHostBuffer::zeroed(&gpu.ctx, score_slots)
                .map_err(|e| ModelError(format!("scratch alloc: {e:?}")))?,
            cells_pinned: PinnedHostBuffer::zeroed(&gpu.ctx, MAX_DENSE_CELLS)
                .map_err(|e| ModelError(format!("scratch alloc: {e:?}")))?,
            scores_host: Vec::with_capacity(score_slots),
            scores_event: gpu
                .ctx
                .new_event()
                .map_err(|e| ModelError(format!("qsa event: {e:?}")))?,
            logits_r: alloc_f(gpu, a.n_expert)?,
            sel_all: alloc_u32(gpu, a.n_layer * a.n_expert_used)?,
            masks: alloc_u32(gpu, a.n_layer)?,
            wait_status: alloc_u32(gpu, a.n_layer)?,
            weights_m: alloc_f(gpu, a.n_expert_used)?,
            act: alloc_f(gpu, a.n_expert_used * a.n_ff_exp)?,
            contribs: alloc_f(gpu, a.n_expert_used * a.n_embd)?,
            g_sh: alloc_f(gpu, a.n_ff_shexp)?,
            sh: alloc_f(gpu, a.n_embd)?,
            shgate: alloc_f(gpu, 1)?,
            logits: alloc_f(gpu, a.vocab)?,
        })
    }
}

impl<'a> Forward<'a> {
    pub fn new(
        gpu: &'a Gpu,
        kernels: &'a NvKernels,
        weights: &'a NvWeights,
        scratch: &'a mut Scratch,
    ) -> Self {
        Forward {
            gpu,
            kernels,
            weights,
            scratch,
        }
    }

    /// One token through the whole model; returns the last-token logits.
    /// Advances `sess.pos` by one.
    pub fn forward_token(&mut self, sess: &mut NvSession, tok: u32) -> R<Vec<f32>> {
        // P10a host-phase attribution, measured without a profiler: summing CUPTI
        // kernel durations overstates busyness at ~1700 launches/token, so the decode
        // thread's own waits are timed here and printed by INFERRAM_STATS.
        let _tt0 = std::time::Instant::now();
        let a = &self.weights.arch;
        if tok >= a.vocab as u32 {
            return Err(ModelError(format!("token {tok} out of vocabulary range")));
        }
        if sess.pos >= sess.cap {
            return Err(ModelError("context limit exceeded".into()));
        }
        let limit = dense_limit(a);
        if graph_enabled() && !sess.graph_disabled {
            if sess.pos < limit {
                if sess.dense_graph.is_none() {
                    let pos = sess.pos;
                    let Forward {
                        gpu,
                        kernels,
                        weights,
                        scratch,
                    } = self;
                    match capture_dense_graph(gpu, kernels, weights, scratch, sess, pos) {
                        Ok(g) => sess.dense_graph = Some(g),
                        Err(e) => {
                            eprintln!(
                                "nvidia: decode graph capture failed ({e}); falling back to eager decode"
                            );
                            sess.graph_disabled = true;
                        }
                    }
                }
                if sess.dense_graph.is_some() && !sess.graph_disabled {
                    return self.forward_token_graph(sess, tok, _tt0);
                }
            } else if select_graph_supported(a) {
                if sess.segment_graphs.is_empty() {
                    let Forward {
                        gpu,
                        kernels,
                        weights,
                        scratch,
                    } = self;
                    match capture_select_graphs(gpu, kernels, weights, scratch, sess) {
                        Ok(gs) => sess.segment_graphs = gs,
                        Err(e) => {
                            eprintln!(
                                "nvidia: decode segment graph capture failed ({e}); falling back to eager decode"
                            );
                            sess.graph_disabled = true;
                        }
                    }
                }
                if !sess.segment_graphs.is_empty() && !sess.graph_disabled {
                    return self.forward_token_segmented(sess, tok, _tt0);
                }
            }
        }
        self.forward_token_eager(sess, tok, _tt0)
    }

    /// Shared logits/status D2H + mark_done + wait_token tail for graph paths.
    fn graph_tail(
        gpu: &Gpu,
        kernels: &NvKernels,
        weights: &NvWeights,
        scratch: &mut Scratch,
        sess: &mut NvSession,
        seq: u32,
        tt0: std::time::Instant,
    ) -> R<Vec<f32>> {
        let a = &weights.arch;
        unsafe {
            cuda_core::memory::memcpy_dtoh_async(
                weights.logits_pinned().as_ptr() as *mut f32,
                scratch.logits.cu_deviceptr(),
                a.vocab * std::mem::size_of::<f32>(),
                gpu.stream.cu_stream(),
            )
            .map_err(|e| ModelError(format!("logits d2h: {e:?}")))?;
            cuda_core::memory::memcpy_dtoh_async(
                weights.status_pinned().as_ptr() as *mut u32,
                scratch.wait_status.cu_deviceptr(),
                a.n_layer * std::mem::size_of::<u32>(),
                gpu.stream.cu_stream(),
            )
            .map_err(|e| ModelError(format!("status d2h: {e:?}")))?;
        }
        kernels.mark_done(gpu, weights.shared_done(), seq)?;
        weights.wait_token(seq)?;
        sess.pos += 1;
        weights.graph_add();
        finish_decode_token(weights, tt0)
    }

    fn forward_token_graph(
        &mut self,
        sess: &mut NvSession,
        tok: u32,
        tt0: std::time::Instant,
    ) -> R<Vec<f32>> {
        let Forward {
            gpu,
            kernels,
            weights,
            scratch,
        } = self;
        let seq = begin_decode_token(gpu, weights, scratch, sess, tok)?;
        let _ti = std::time::Instant::now();
        sess.dense_graph
            .as_ref()
            .expect("dense graph captured")
            .launch(gpu)?;
        weights.t_issue_add(_ti.elapsed().as_nanos() as u64);
        Self::graph_tail(gpu, kernels, weights, scratch, sess, seq, tt0)
    }

    fn forward_token_segmented(
        &mut self,
        sess: &mut NvSession,
        tok: u32,
        tt0: std::time::Instant,
    ) -> R<Vec<f32>> {
        let Forward {
            gpu,
            kernels,
            weights,
            scratch,
        } = self;
        let a = &weights.arch;
        let pos = sess.pos;
        let seq = begin_decode_token(gpu, weights, scratch, sess, tok)?;
        let qsa = qsa_layers(a);
        let n_seg = qsa.len() + 1;
        if sess.segment_graphs.len() != n_seg {
            return Err(ModelError(format!(
                "segment graph count {} does not match {}",
                sess.segment_graphs.len(),
                n_seg
            )));
        }
        for seg in 0..n_seg {
            let _tl = std::time::Instant::now();
            sess.segment_graphs[seg].launch(gpu)?;
            if seg < qsa.len() {
                let il = qsa[seg];
                let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
                if ratio == 0 {
                    return Err(ModelError(format!(
                        "layer {il} has no indexer in select regime"
                    )));
                }
                let nb_blocks = (pos + 1).div_ceil(ratio);
                unsafe {
                    cuda_core::memory::memcpy_dtoh_async(
                        scratch.scores_pinned.as_mut_ptr(),
                        scratch.scores.cu_deviceptr(),
                        nb_blocks * std::mem::size_of::<f32>(),
                        gpu.stream.cu_stream(),
                    )
                }
                .map_err(|e| ModelError(format!("qsa score d2h: {e:?}")))?;
                scratch
                    .scores_event
                    .record(&gpu.stream)
                    .map_err(|e| ModelError(format!("qsa event record: {e:?}")))?;
            }
            weights.t_issue_add(_tl.elapsed().as_nanos() as u64);
            if seg < qsa.len() {
                let il = qsa[seg];
                let (kv_slot, _) = attn_slots_before(a, il);
                host_select_cells(gpu, weights, scratch, sess, kv_slot, pos, il)?;
            }
        }
        Self::graph_tail(gpu, kernels, weights, scratch, sess, seq, tt0)
    }

    fn forward_token_eager(
        &mut self,
        sess: &mut NvSession,
        tok: u32,
        tt0: std::time::Instant,
    ) -> R<Vec<f32>> {
        let Forward {
            gpu,
            kernels,
            weights,
            scratch,
        } = self;
        let a = &weights.arch;
        let pos = sess.pos;
        let seq = begin_decode_token(gpu, weights, scratch, sess, tok)?;
        let _ti = std::time::Instant::now();
        enqueue_embed_hc(gpu, kernels, weights, scratch)?;

        let mut ssm_slot = 0usize;
        let mut kv_slot = 0usize;
        let mut idx_slot = 0usize;
        for il in 0..a.n_layer {
            // Keep the launch queue bounded. The driver's command buffer holds
            // about a thousand launches and a token is ~1700: launching the whole
            // token up front parks the decode thread inside cuLaunchKernel once the
            // buffer fills, which is fatal when the device is then waiting in
            // `moe_wait` for a miss this very thread has to answer. Never let the
            // host sit inside a launch while the device could be waiting: stay at
            // most LOOKAHEAD_LAYERS ahead of what the device has routed, and service
            // the cache in the meantime.
            while weights.layers_logged() + LOOKAHEAD_LAYERS < il {
                weights.service()?;
                std::hint::spin_loop();
            }
            if a.recurrent[il] {
                gdn_layer(gpu, kernels, weights, scratch, sess, il, ssm_slot, pos)?;
                ssm_slot += 1;
            } else {
                let select = attn_select_needed(a, il, pos);
                attn_pre(
                    gpu,
                    kernels,
                    weights,
                    scratch,
                    sess,
                    il,
                    kv_slot,
                    idx_slot,
                    pos,
                    StepMode::Eager,
                    select,
                )?;
                if select {
                    host_select_cells(gpu, weights, scratch, sess, kv_slot, pos, il)?;
                }
                attn_post(
                    gpu,
                    kernels,
                    weights,
                    scratch,
                    sess,
                    il,
                    kv_slot,
                    StepMode::Eager,
                    select,
                )?;
                kv_slot += 1;
                if a.compress_ratios.get(il).copied().unwrap_or(0) > 0 {
                    idx_slot += 1;
                }
            }
            weights.service()?;
        }

        hc_mix_final(gpu, kernels, weights, scratch)?;
        kernels.q8_gemv(
            gpu,
            weights.resident("output.weight")?,
            &scratch.mixed,
            &mut scratch.logits,
            (a.n_embd / 32) as u32,
        )?;
        weights.t_issue_add(_ti.elapsed().as_nanos() as u64);

        unsafe {
            cuda_core::memory::memcpy_dtoh_async(
                weights.logits_pinned().as_ptr() as *mut f32,
                scratch.logits.cu_deviceptr(),
                a.vocab * std::mem::size_of::<f32>(),
                gpu.stream.cu_stream(),
            )
            .map_err(|e| ModelError(format!("logits d2h: {e:?}")))?;
            cuda_core::memory::memcpy_dtoh_async(
                weights.status_pinned().as_ptr() as *mut u32,
                scratch.wait_status.cu_deviceptr(),
                a.n_layer * std::mem::size_of::<u32>(),
                gpu.stream.cu_stream(),
            )
            .map_err(|e| ModelError(format!("status d2h: {e:?}")))?;
        }
        kernels.mark_done(gpu, weights.shared_done(), seq)?;
        weights.wait_token(seq)?;
        sess.pos += 1;
        finish_decode_token(weights, tt0)
    }
}

/// Capture the dense whole-token decode graph on the session's compute stream.
fn capture_dense_graph(
    gpu: &Gpu,
    kernels: &NvKernels,
    weights: &NvWeights,
    scratch: &mut Scratch,
    sess: &mut NvSession,
    capture_pos: usize,
) -> R<TokenGraph> {
    gpu.stream
        .synchronize()
        .map_err(|e| ModelError(format!("pre-capture sync: {e:?}")))?;
    TokenGraph::capture(gpu, || {
        enqueue_token_body(
            gpu,
            kernels,
            weights,
            scratch,
            sess,
            capture_pos,
            StepMode::CaptureDense,
        )
    })
}

/// Capture one graph per layer range between QSA selection points: the first
/// segment runs from the embedding through the first QSA layer's pre-attention
/// work (including its indexer score); each middle segment starts with the
/// previous QSA layer's selected attention + rest of layer and runs to the next
/// QSA boundary; the last segment ends with the output head.
fn capture_select_graphs(
    gpu: &Gpu,
    kernels: &NvKernels,
    weights: &NvWeights,
    scratch: &mut Scratch,
    sess: &mut NvSession,
) -> R<Vec<TokenGraph>> {
    let qsa = qsa_layers(&weights.arch);
    if qsa.is_empty() || !select_graph_supported(&weights.arch) {
        return Err(ModelError(
            "select-regime graphs need uniform QSA attention layers".into(),
        ));
    }
    gpu.stream
        .synchronize()
        .map_err(|e| ModelError(format!("pre-capture sync: {e:?}")))?;
    let mut out = Vec::with_capacity(qsa.len() + 1);
    for seg in 0..=qsa.len() {
        let capture_pos = sess.pos;
        let g = TokenGraph::capture(gpu, || {
            enqueue_segment_body(gpu, kernels, weights, scratch, sess, seg, &qsa, capture_pos)
        })?;
        out.push(g);
    }
    Ok(out)
}

/// Enqueue embedding dequant + HC broadcast (token start / first segment).
fn enqueue_embed_hc(
    gpu: &Gpu,
    kernels: &NvKernels,
    weights: &NvWeights,
    scratch: &mut Scratch,
) -> R<()> {
    let a = &weights.arch;
    let emb_blocks = (a.n_embd / 256) as u32;
    kernels.q5k_dequant_row(
        gpu,
        weights.resident("token_embd.weight")?,
        &mut scratch.x,
        &scratch.state,
        emb_blocks,
    )?;
    kernels.hc_bcast(
        gpu,
        &scratch.x,
        &mut scratch.res,
        a.n_embd as u32,
        a.hc_count as u32,
    )?;
    Ok(())
}

/// Enqueue the dense token sequence (embedding, layers, head logits) with only
/// device work; used by graph capture. The eager path keeps its own loop with
/// LOOKAHEAD/service and the QSA select branch.
fn enqueue_token_body(
    gpu: &Gpu,
    kernels: &NvKernels,
    weights: &NvWeights,
    scratch: &mut Scratch,
    sess: &mut NvSession,
    pos: usize,
    mode: StepMode,
) -> R<()> {
    let a = &weights.arch;
    enqueue_embed_hc(gpu, kernels, weights, scratch)?;
    for il in 0..a.n_layer {
        if a.recurrent[il] {
            gdn_layer(
                gpu,
                kernels,
                weights,
                scratch,
                sess,
                il,
                ssm_slot_before(a, il),
                pos,
            )?;
        } else {
            let (kv_slot, idx_slot) = attn_slots_before(a, il);
            attn_pre(
                gpu, kernels, weights, scratch, sess, il, kv_slot, idx_slot, pos, mode, false,
            )?;
            attn_post(
                gpu, kernels, weights, scratch, sess, il, kv_slot, mode, false,
            )?;
        }
    }
    hc_mix_final(gpu, kernels, weights, scratch)?;
    kernels.q8_gemv(
        gpu,
        weights.resident("output.weight")?,
        &scratch.mixed,
        &mut scratch.logits,
        (a.n_embd / 32) as u32,
    )?;
    Ok(())
}

/// Enqueue one select-regime segment graph body. `qsa` is the ordered list of
/// QSA layers; segment `seg` starts either at the token start (seg 0) or with
/// the selected attention of `qsa[seg - 1]`, and ends at `qsa[seg]`'s
/// pre-attention work (or the output head after the last QSA layer).
#[allow(clippy::too_many_arguments)]
fn enqueue_segment_body(
    gpu: &Gpu,
    kernels: &NvKernels,
    weights: &NvWeights,
    scratch: &mut Scratch,
    sess: &mut NvSession,
    seg: usize,
    qsa: &[usize],
    pos: usize,
) -> R<()> {
    let a = &weights.arch;
    let n_qsa = qsa.len();
    if seg == 0 {
        enqueue_embed_hc(gpu, kernels, weights, scratch)?;
        let first = qsa[0];
        for il in 0..first {
            if !a.recurrent[il] {
                return Err(ModelError(format!(
                    "segment 0 expected recurrent layers before QSA layer, got layer {il}"
                )));
            }
            gdn_layer(
                gpu,
                kernels,
                weights,
                scratch,
                sess,
                il,
                ssm_slot_before(a, il),
                pos,
            )?;
        }
        let (kv_slot, idx_slot) = attn_slots_before(a, first);
        attn_pre(
            gpu,
            kernels,
            weights,
            scratch,
            sess,
            first,
            kv_slot,
            idx_slot,
            pos,
            StepMode::CaptureSelect,
            true,
        )?;
        return Ok(());
    }
    let prev = qsa[seg - 1];
    let (prev_kv, _) = attn_slots_before(a, prev);
    attn_post(
        gpu,
        kernels,
        weights,
        scratch,
        sess,
        prev,
        prev_kv,
        StepMode::CaptureSelect,
        true,
    )?;
    if seg < n_qsa {
        let cur = qsa[seg];
        for il in prev + 1..cur {
            if !a.recurrent[il] {
                return Err(ModelError(format!(
                    "segment {seg} expected recurrent layers before QSA layer, got layer {il}"
                )));
            }
            gdn_layer(
                gpu,
                kernels,
                weights,
                scratch,
                sess,
                il,
                ssm_slot_before(a, il),
                pos,
            )?;
        }
        let (kv_slot, idx_slot) = attn_slots_before(a, cur);
        attn_pre(
            gpu,
            kernels,
            weights,
            scratch,
            sess,
            cur,
            kv_slot,
            idx_slot,
            pos,
            StepMode::CaptureSelect,
            true,
        )?;
    } else {
        for il in prev + 1..a.n_layer {
            if !a.recurrent[il] {
                return Err(ModelError(format!(
                    "final segment expected recurrent layers after last QSA layer, got layer {il}"
                )));
            }
            gdn_layer(
                gpu,
                kernels,
                weights,
                scratch,
                sess,
                il,
                ssm_slot_before(a, il),
                pos,
            )?;
        }
        hc_mix_final(gpu, kernels, weights, scratch)?;
        kernels.q8_gemv(
            gpu,
            weights.resident("output.weight")?,
            &scratch.mixed,
            &mut scratch.logits,
            (a.n_embd / 32) as u32,
        )?;
    }
    Ok(())
}

/// Publish the token state (tok/pos/seq/head base) and PLE embedding before the
/// kernels or graph launch. Also resets the host-side routing log/pins via
/// `begin_token` and advances the PLE token ring.
fn begin_decode_token(
    gpu: &Gpu,
    weights: &NvWeights,
    s: &mut Scratch,
    sess: &mut NvSession,
    tok: u32,
) -> R<u32> {
    let a = &weights.arch;
    let seq = weights.begin_token();
    let head_base = weights.token_head_base();
    if !a.ple_layers.is_empty() {
        let rows = ple_rows_hash(a, &sess.ple_toks, tok);
        weights.ple_rows(&rows, &mut s.emb_host.as_mut_slice()[..a.ple_embd])?;
        sess.ple_toks.push_back(tok);
        while sess.ple_toks.len() > a.ple_ngram - 1 {
            sess.ple_toks.pop_front();
        }
    }
    {
        let st = s.state_pinned.as_mut_slice();
        st[DS_TOK] = tok;
        st[DS_POS] = sess.pos as u32;
        st[DS_SEQ] = seq;
        st[DS_HEAD_BASE] = head_base;
        st[DS_BT] = 1;
        if sess.kv_host_backed {
            let pos = sess.pos as u32;
            let (rs, re) = kv::ring_range_after(
                sess.kv_ring_start,
                sess.kv_ring_end,
                pos,
                1,
                sess.kv_resident as u32,
            );
            sess.kv_ring_start = rs;
            sess.kv_ring_end = re;
            st[DS_KV_RING_START] = rs;
            st[DS_KV_RING_END] = re;
        } else {
            st[DS_KV_RING_START] = 0;
            st[DS_KV_RING_END] = 0;
        }
    }
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            s.state.cu_deviceptr(),
            s.state_pinned.as_ptr() as *const _,
            DS_WORDS * std::mem::size_of::<u32>(),
            gpu.stream.cu_stream(),
        )
        .map_err(|e| ModelError(format!("state h2d: {e:?}")))?;
        if !a.ple_layers.is_empty() && a.ple_embd > 0 {
            cuda_core::memory::memcpy_htod_async(
                s.emb.cu_deviceptr(),
                s.emb_host.as_ptr() as *const _,
                a.ple_embd * std::mem::size_of::<f32>(),
                gpu.stream.cu_stream(),
            )
            .map_err(|e| ModelError(format!("emb h2d: {e:?}")))?;
        }
    }
    Ok(seq)
}

/// Shared token tail after `wait_token`: check wait status, copy logits, slide
/// the routing profile window.
fn finish_decode_token(weights: &NvWeights, tt0: std::time::Instant) -> R<Vec<f32>> {
    let a = &weights.arch;
    let status = &weights.status_pinned().as_slice()[..a.n_layer];
    if weights.wait_bypass() != 0 {
        let logits = weights.logits_pinned().as_slice()[..a.vocab].to_vec();
        weights.t_total_add(tt0.elapsed().as_nanos() as u64);
        weights.profile_end_token();
        return Ok(logits);
    }
    if let Some((l, &st)) = status.iter().enumerate().find(|(_, &s)| s != 1) {
        return Err(ModelError(format!(
            "expert wait failed in layer {l} (status {st}): {}",
            match st {
                0 => "expert wait timed out without the upload landing",
                2 => "token was cancelled",
                _ => "unknown wait status",
            }
        )));
    }
    let logits = weights.logits_pinned().as_slice()[..a.vocab].to_vec();
    weights.t_total_add(tt0.elapsed().as_nanos() as u64);
    weights.profile_end_token();
    Ok(logits)
}

impl Drop for Forward<'_> {
    fn drop(&mut self) {
        // a Forward dropped mid-token (an error part way through the layer loop)
        // must release any kernel still waiting on a miss; `begin_token` clears
        // the flag again, so this is harmless on the normal path
        self.weights.stop_token();
    }
}

// ---- step helpers ----------------------------------------------------------------

/// Packed int8 GEMM for a small token batch (`bt` rows of `x`, contiguous
/// `[bt][w.k]`) into `out` (`[bt][rows]`), starting at weight row `row_off`.
/// Quantizes the activation into the scratch buffers on every call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn packed_gemm_tokens(
    gpu: &Gpu,
    k: &NvKernels,
    w: &crate::backend::nvidia::weights::PackedDense,
    row_off: usize,
    rows: usize,
    bt: u32,
    x: &DeviceBuffer<f32>,
    out: &mut DeviceBuffer<f32>,
    xq: &mut DeviceBuffer<u32>,
    xs: &mut DeviceBuffer<f32>,
    part: &mut DeviceBuffer<f32>,
) -> R<()> {
    let btu = bt as usize;
    if row_off + rows > w.rows
        || x.len() < btu * w.k
        || out.len() < btu * rows
        || xq.len() < btu * w.nb * 8
        || xs.len() < btu * w.nb
    {
        return Err(ModelError("packed_gemm_tokens: bad shapes".into()));
    }
    k.quant_act_s8(gpu, x, xq, xs, bt, w.nb as u32)?;
    // Small-row projections run better with the split-K TC kernel (the
    // warp-split GEMV has too few blocks to hide HBM latency there).
    // INFERRAM_S8_GEMV=0 is a debug/test switch to force the bit-exact MMA
    // path for both single-token and batched dense projections.
    let gemv_enabled = std::env::var_os("INFERRAM_S8_GEMV").is_none_or(|v| v != "0");
    if gemv_enabled && bt == 1 && rows >= 1024 {
        return k.s8_gemv(
            gpu,
            &w.q,
            &w.ws,
            row_off,
            xq,
            xs,
            out,
            w.nb as u32,
            rows as u32,
        );
    }
    k.s8_gemm_small(
        gpu,
        &w.q,
        &w.ws,
        row_off,
        xq,
        xs,
        out,
        part,
        w.k_pad as u32,
        w.nb as u32,
        rows as u32,
        bt,
    )
}

fn packed_fast_enabled() -> bool {
    std::env::var_os("INFERRAM_S8_GEMV").is_none_or(|v| v != "0")
}

/// Dispatch a two-segment packed GEMM from an already quantized activation.
/// Large-row segments use the warp-split GEMV; other shapes use the
/// split-K MMA kernel with shared partial reduction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn packed_gemm2_core(
    gpu: &Gpu,
    k: &NvKernels,
    w1: &crate::backend::nvidia::weights::PackedDense,
    row_off1: usize,
    rows1: usize,
    w2: &crate::backend::nvidia::weights::PackedDense,
    row_off2: usize,
    rows2: usize,
    xq: &DeviceBuffer<u32>,
    xs: &DeviceBuffer<f32>,
    out1: &mut DeviceBuffer<f32>,
    out2: &mut DeviceBuffer<f32>,
    part: &mut DeviceBuffer<f32>,
    bt: u32,
) -> R<()> {
    if w1.nb != w2.nb || w1.k != w2.k {
        return Err(ModelError("packed_gemm2_core: mismatched K".into()));
    }
    if row_off1 + rows1 > w1.rows || row_off2 + rows2 > w2.rows {
        return Err(ModelError("packed_gemm2_core: bad weight slice".into()));
    }
    if bt == 1 && rows1 >= 1024 && rows2 >= 1024 {
        k.s8_gemv2(
            gpu,
            &w1.q,
            &w1.ws,
            row_off1,
            &w2.q,
            &w2.ws,
            row_off2,
            xq,
            xs,
            out1,
            rows1 as u32,
            out2,
            rows2 as u32,
            w1.nb as u32,
        )
    } else {
        k.s8_gemm_small2(
            gpu,
            &w1.q,
            &w1.ws,
            row_off1,
            &w2.q,
            &w2.ws,
            row_off2,
            xq,
            xs,
            out1,
            rows1 as u32,
            out2,
            rows2 as u32,
            part,
            w1.nb as u32,
            bt,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn packed_gemm2_tokens(
    gpu: &Gpu,
    k: &NvKernels,
    w1: &crate::backend::nvidia::weights::PackedDense,
    row_off1: usize,
    rows1: usize,
    w2: &crate::backend::nvidia::weights::PackedDense,
    row_off2: usize,
    rows2: usize,
    bt: u32,
    x: &DeviceBuffer<f32>,
    xq: &mut DeviceBuffer<u32>,
    xs: &mut DeviceBuffer<f32>,
    out1: &mut DeviceBuffer<f32>,
    out2: &mut DeviceBuffer<f32>,
    part: &mut DeviceBuffer<f32>,
) -> R<()> {
    if w1.nb != w2.nb || w1.k != w2.k || x.len() < bt as usize * w1.k {
        return Err(ModelError("packed_gemm2_tokens: bad shapes".into()));
    }
    k.quant_act_s8(gpu, x, xq, xs, bt, w1.nb as u32)?;
    packed_gemm2_core(
        gpu, k, w1, row_off1, rows1, w2, row_off2, rows2, xq, xs, out1, out2, part, bt,
    )
}

macro_rules! packed_gemv_s {
    ($gpu:expr, $k:expr, $s:ident, $w:expr, $row_off:expr, $rows:expr, $x:expr, $out:expr) => {
        packed_gemm_tokens(
            $gpu,
            $k,
            $w,
            $row_off,
            $rows,
            1,
            $x,
            $out,
            &mut $s.s8_xq,
            &mut $s.s8_xs,
            &mut $s.s8_part,
        )?
    };
}

/// HC mix for one side ("attn"/"ffn"): writes `scratch.xn`, `scratch.mixed`,
/// `scratch.inject`.
pub(crate) fn hc_mix(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    il: usize,
    side: &str,
) -> R<()> {
    let a = &w.arch;
    let eps = a.rms_eps;
    let inv_hc = 1.0 / a.hc_count as f32;
    let b = format!("blk.{il}.hc_{side}_");

    k.hc_grouped_norm(
        gpu,
        &s.res,
        w.resident_f32(&format!("{b}norm.weight"))?,
        &mut s.xn,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
    )?;

    // down + inject (rows 0..hc_low_rank and hc_low_rank..+hc_count of the
    // same packed matrix) fold silu(v*inv_hc) into the low-rank output.
    let dn = w.packed(&format!("{b}down_inject.weight"))?;
    if packed_fast_enabled() {
        packed_gemm2_tokens(
            gpu,
            k,
            dn,
            0,
            a.hc_low_rank,
            dn,
            a.hc_low_rank,
            a.hc_count,
            1,
            &s.xn,
            &mut s.s8_xq,
            &mut s.s8_xs,
            &mut s.lo,
            &mut s.inject,
            &mut s.s8_part,
        )?;
    } else {
        packed_gemv_s!(gpu, k, s, dn, 0, a.hc_low_rank, &s.xn, &mut s.lo);
        packed_gemv_s!(
            gpu,
            k,
            s,
            dn,
            a.hc_low_rank,
            a.hc_count,
            &s.xn,
            &mut s.inject
        );
    }
    k.silu_scaled(gpu, &mut s.lo, inv_hc)?;

    // up projection + mix
    let up = w.packed(&format!("{b}up.weight"))?;
    packed_gemv_s!(gpu, k, s, up, 0, a.hc_dim, &s.lo, &mut s.gate);
    k.hc_mix_mean(
        gpu,
        &s.xn,
        &s.gate,
        &mut s.mixed,
        a.n_embd as u32,
        a.hc_count as u32,
        inv_hc,
    )?;
    Ok(())
}

/// Final HC mix (= output norm): output_hc_* tensors, no inject. Writes
/// `scratch.xn` / `scratch.mixed`.
pub(crate) fn hc_mix_final(gpu: &Gpu, k: &NvKernels, w: &NvWeights, s: &mut Scratch) -> R<()> {
    let a = &w.arch;
    let eps = a.rms_eps;
    let inv_hc = 1.0 / a.hc_count as f32;

    k.hc_grouped_norm(
        gpu,
        &s.res,
        w.resident_f32("output_hc_norm.weight")?,
        &mut s.xn,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
    )?;
    let dn = w.packed("output_hc_down.weight")?;
    packed_gemv_s!(gpu, k, s, dn, 0, a.hc_low_rank, &s.xn, &mut s.lo);
    k.silu_scaled(gpu, &mut s.lo, inv_hc)?;
    let up = w.packed("output_hc_up.weight")?;
    packed_gemv_s!(gpu, k, s, up, 0, a.hc_dim, &s.lo, &mut s.gate);
    k.hc_mix_mean(
        gpu,
        &s.xn,
        &s.gate,
        &mut s.mixed,
        a.n_embd as u32,
        a.hc_count as u32,
        inv_hc,
    )?;
    Ok(())
}

/// Final HC mix + output head for a residual row at raw device address
/// `res_ptr` (the batched prefill path's last token row): copies the row into
/// the decode scratch, runs `hc_mix_final` + the output gemv, and returns the
/// logits after a blocking D2H. Same arithmetic as `forward_token`'s tail.
pub(crate) fn head_logits_from_row(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    res_ptr: u64,
) -> R<Vec<f32>> {
    let a = &w.arch;
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            s.res.cu_deviceptr(),
            res_ptr,
            a.hc_dim * std::mem::size_of::<f32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("head res copy: {e:?}")))?;
    hc_mix_final(gpu, k, w, s)?;
    k.q8_gemv(
        gpu,
        w.resident("output.weight")?,
        &s.mixed,
        &mut s.logits,
        (a.n_embd / 32) as u32,
    )?;
    unsafe {
        cuda_core::memory::memcpy_dtoh_async(
            w.logits_pinned().as_ptr() as *mut f32,
            s.logits.cu_deviceptr(),
            a.vocab * std::mem::size_of::<f32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("head logits d2h: {e:?}")))?;
    gpu.stream
        .synchronize()
        .map_err(|e| ModelError(format!("head logits sync: {e:?}")))?;
    Ok(w.logits_pinned().as_slice()[..a.vocab].to_vec())
}

/// HC combine: res += block_out * 2*sigmoid(inject*inv_hc), in place.
pub(crate) fn hc_combine(gpu: &Gpu, k: &NvKernels, w: &NvWeights, s: &mut Scratch) -> R<()> {
    let a = &w.arch;
    k.hc_combine(
        gpu,
        &mut s.res,
        &s.block_out,
        &s.inject,
        a.n_embd as u32,
        a.hc_count as u32,
        1.0 / a.hc_count as f32,
    )
}

/// GDN (delta-rule SSM) token mixer; writes `scratch.block_out`.
#[allow(clippy::too_many_arguments)]
fn gdn_step(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    sess: &mut NvSession,
    il: usize,
    ssm_slot: usize,
    pos: usize,
) -> R<()> {
    let a = &w.arch;
    let eps = a.rms_eps;
    let b = format!("blk.{il}.");
    let nb = (a.n_embd / 32) as u32;

    // qkv + z from the merged attn_qkv_gate, beta/alpha from ssm_beta_alpha
    let qkvg = w.packed(&format!("{b}attn_qkv_gate.weight"))?;
    let ba = w.packed(&format!("{b}ssm_beta_alpha.weight"))?;
    if packed_fast_enabled() {
        k.quant_act_s8(gpu, &s.mixed, &mut s.s8_xq, &mut s.s8_xs, 1, nb)?;
        packed_gemm2_core(
            gpu,
            k,
            qkvg,
            0,
            a.ssm_conv_channels,
            qkvg,
            a.ssm_conv_channels,
            a.ssm_inner,
            &s.s8_xq,
            &s.s8_xs,
            &mut s.qkv,
            &mut s.z,
            &mut s.s8_part,
            1,
        )?;
        packed_gemm2_core(
            gpu,
            k,
            ba,
            0,
            a.ssm_v_heads,
            ba,
            a.ssm_v_heads,
            a.ssm_v_heads,
            &s.s8_xq,
            &s.s8_xs,
            &mut s.beta_raw,
            &mut s.alpha_raw,
            &mut s.s8_part,
            1,
        )?;
    } else {
        packed_gemv_s!(
            gpu,
            k,
            s,
            qkvg,
            0,
            a.ssm_conv_channels,
            &s.mixed,
            &mut s.qkv
        );
        packed_gemv_s!(
            gpu,
            k,
            s,
            qkvg,
            a.ssm_conv_channels,
            a.ssm_inner,
            &s.mixed,
            &mut s.z
        );
        packed_gemv_s!(gpu, k, s, ba, 0, a.ssm_v_heads, &s.mixed, &mut s.beta_raw);
        packed_gemv_s!(
            gpu,
            k,
            s,
            ba,
            a.ssm_v_heads,
            a.ssm_v_heads,
            &s.mixed,
            &mut s.alpha_raw
        );
    }
    k.gdn_beta_g(
        gpu,
        &s.beta_raw,
        &s.alpha_raw,
        w.resident_f32(&format!("{b}ssm_dt.bias"))?,
        w.resident_f32(&format!("{b}ssm_a"))?,
        &mut s.beta,
        &mut s.g,
        a.ssm_v_heads as u32,
    )?;

    // causal conv + silu with fused history shift (reads the qkv row)
    let (_, conv) = &mut sess.ssm[ssm_slot];
    k.gdn_conv(
        gpu,
        &mut s.g_conv,
        conv,
        &s.qkv,
        w.resident_f32(&format!("{b}ssm_conv1d.weight"))?,
        a.ssm_conv_channels as u32,
        a.ssm_conv_kernel as u32,
    )?;
    let _ = pos;

    // q / k l2 norms (q region and k region of the conv output)
    let q_elems = a.ssm_state * a.ssm_k_heads;
    k.gdn_l2_norm_ptr(
        gpu,
        s.g_conv.cu_deviceptr(),
        q_elems,
        &mut s.qn,
        a.ssm_state as u32,
        eps,
    )?;
    k.gdn_l2_norm_ptr(
        gpu,
        s.g_conv.cu_deviceptr() + (q_elems as u64) * 4,
        q_elems,
        &mut s.kn,
        a.ssm_state as u32,
        eps,
    )?;

    // v region -> scratch (device copy)
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            s.vv.cu_deviceptr(),
            s.g_conv.cu_deviceptr() + (2 * q_elems as u64) * 4,
            a.ssm_state * a.ssm_v_heads * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("vv copy: {e:?}")))?;

    // recurrence (updates the layer state in place)
    let (state, _) = &mut sess.ssm[ssm_slot];
    k.gdn_recurrence(
        gpu,
        state,
        &s.qn,
        &s.kn,
        &s.vv,
        &s.beta,
        &s.g,
        &mut s.o,
        a.ssm_state as u32,
        a.ssm_k_heads as u32,
        a.ssm_v_heads as u32,
    )?;

    // gated rms norm: rms over the state dim per head * ssm_norm * sigmoid(z)
    k.rms_norm(
        gpu,
        &s.o,
        w.resident_f32(&format!("{b}ssm_norm.weight"))?,
        &mut s.g_gn,
        a.ssm_state as u32,
        eps,
    )?;
    k.sigmoid_mul(gpu, &mut s.g_gn, &s.z)?;

    // output projection
    let wo = w.packed(&format!("{b}ssm_out.weight"))?;
    packed_gemv_s!(gpu, k, s, wo, 0, a.n_embd, &s.g_gn, &mut s.block_out);
    Ok(())
}

/// GDN layer: PLE (if any), HC mix, delta-rule recurrence, HC combine, FFN
/// HC mix, MoE, HC combine. Writes the layer's residual update in place.
#[allow(clippy::too_many_arguments)]
fn gdn_layer(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    sess: &mut NvSession,
    il: usize,
    ssm_slot: usize,
    pos: usize,
) -> R<()> {
    if w.arch.ple_layers.contains(&il) {
        ple_kernels(gpu, k, w, s, sess)?;
    }
    hc_mix(gpu, k, w, s, il, "attn")?;
    gdn_step(gpu, k, w, s, sess, il, ssm_slot, pos)?;
    hc_combine(gpu, k, w, s)?;
    hc_mix(gpu, k, w, s, il, "ffn")?;
    moe_step(gpu, k, w, s, il)?;
    hc_combine(gpu, k, w, s)?;
    Ok(())
}

/// Attention layer pre-selection half: PLE (if any), HC mix, indexer key
/// store/pool/score, q/k/v projections, qk_prep and KV append. Writes the
/// attention/q/k/v/QSA buffers; the selected attention + residual update is
/// `attn_post`, with host QSA cell selection between them when select is true.
#[allow(clippy::too_many_arguments)]
fn attn_pre(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    sess: &mut NvSession,
    il: usize,
    kv_slot: usize,
    idx_slot: usize,
    pos: usize,
    mode: StepMode,
    select: bool,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let nb = (a.n_embd / 32) as u32;
    let n_cached = pos + 1;
    let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
    let width = a.indexer_top_k + ratio.saturating_sub(1);
    // the attention kernel's score buffer is MAX_DENSE_CELLS wide (NvWeights::load
    // rejects artifacts that would need a wider selection than this)
    if width > MAX_DENSE_CELLS {
        return Err(ModelError(format!(
            "selection width {width} exceeds the kernel bound {MAX_DENSE_CELLS}"
        )));
    }
    if ratio == 0 && n_cached > MAX_DENSE_CELLS {
        return Err(ModelError(format!(
            "layer {il} has no indexer (compress ratio 0) and {n_cached} cells > {MAX_DENSE_CELLS}"
        )));
    }
    if mode == StepMode::CaptureSelect && ratio == 0 {
        return Err(ModelError(format!(
            "layer {il} has no indexer for select-regime graph"
        )));
    }
    if a.ple_layers.contains(&il) {
        ple_kernels(gpu, k, w, s, sess)?;
    }
    hc_mix(gpu, k, w, s, il, "attn")?;

    // ---- indexer: key store + block pooling (needed from the first token) ----
    if ratio > 0 {
        let dim = a.indexer_dim;
        let k_norm = w.resident_f32(&format!("{b}indexer.k_norm.weight"))?;
        k.bf16_gemv(
            gpu,
            w.resident(&format!("{b}indexer.k_proj.weight"))?,
            &s.mixed,
            &mut s.idx_k,
            a.n_embd as u32,
        )?;
        match mode {
            StepMode::CaptureDense => {
                // graph-captured dense sequence: fixed-argument, state-driven kernels
                let (keys_buf, blocks_buf) = &mut sess.indexer[idx_slot];
                k.indexer_key_store_state(
                    gpu,
                    keys_buf,
                    &s.idx_k,
                    &s.state,
                    ratio as u32,
                    dim as u32,
                )?;
                k.indexer_pool_state(
                    gpu,
                    keys_buf,
                    k_norm,
                    blocks_buf,
                    &s.state,
                    ratio as u32,
                    width as u32,
                    0,
                    dim as u32,
                    a.rms_eps,
                    w.theta_scale,
                    a.rope_dim_count as u32,
                )?;
            }
            StepMode::CaptureSelect => {
                let (keys_buf, blocks_buf) = &mut sess.indexer[idx_slot];
                k.indexer_key_store_state(
                    gpu,
                    keys_buf,
                    &s.idx_k,
                    &s.state,
                    ratio as u32,
                    dim as u32,
                )?;
                k.indexer_pool_state(
                    gpu,
                    keys_buf,
                    k_norm,
                    blocks_buf,
                    &s.state,
                    ratio as u32,
                    width as u32,
                    0,
                    dim as u32,
                    a.rms_eps,
                    w.theta_scale,
                    a.rope_dim_count as u32,
                )?;
                let q_norm = w.resident_f32(&format!("{b}indexer.q_norm.weight"))?;
                k.bf16_gemv(
                    gpu,
                    w.resident(&format!("{b}indexer.q_proj.weight"))?,
                    &s.mixed,
                    &mut s.idx_q,
                    a.n_embd as u32,
                )?;
                k.rms_norm(gpu, &s.idx_q, q_norm, &mut s.idx_qn, dim as u32, a.rms_eps)?;
                k.rope(
                    gpu,
                    &mut s.idx_qn,
                    dim as u32,
                    a.rope_dim_count as u32,
                    &s.state,
                    w.theta_scale,
                )?;
                k.indexer_pool_state(
                    gpu,
                    keys_buf,
                    k_norm,
                    blocks_buf,
                    &s.state,
                    ratio as u32,
                    width as u32,
                    1,
                    dim as u32,
                    a.rms_eps,
                    w.theta_scale,
                    a.rope_dim_count as u32,
                )?;
                k.indexer_score_state(
                    gpu,
                    blocks_buf,
                    &s.idx_qn,
                    &mut s.scores,
                    &s.state,
                    ratio as u32,
                    a.indexer_n_heads as u32,
                    dim as u32,
                )?;
            }
            StepMode::Eager => {
                let (keys, blocks) = &sess.indexer[idx_slot];
                // store the raw key at its ring slot (no norm, no rope - the reference caches it raw)
                let slot = pos % ratio;
                unsafe {
                    cuda_core::memory::memcpy_dtod_async(
                        keys.cu_deviceptr() + (slot * dim * 4) as u64,
                        s.idx_k.cu_deviceptr(),
                        dim * 4,
                        gpu.stream.cu_stream(),
                    )
                }
                .map_err(|e| ModelError(format!("indexer key store: {e:?}")))?;
                // a block that just completed is pooled once, into blocks[n_full - 1];
                // the ring holds the block's rows 0..ratio in order
                if n_cached.is_multiple_of(ratio) {
                    let blk = n_cached / ratio - 1;
                    k.indexer_pool(
                        gpu,
                        keys,
                        k_norm,
                        blocks.cu_deviceptr() + (blk * dim * 4) as u64,
                        dim,
                        0,
                        ratio as u32,
                        dim as u32,
                        a.rms_eps,
                        w.theta_scale,
                        a.rope_dim_count as u32,
                        (blk * ratio) as u32,
                    )?;
                }

                // ---- query + block scoring, only once selection is actually needed ----
                if select {
                    let q_norm = w.resident_f32(&format!("{b}indexer.q_norm.weight"))?;
                    k.bf16_gemv(
                        gpu,
                        w.resident(&format!("{b}indexer.q_proj.weight"))?,
                        &s.mixed,
                        &mut s.idx_q,
                        a.n_embd as u32,
                    )?;
                    // 4 rows of indexer_dim: rms_norm derives rows from len/n, rope from
                    // len/head_dim, so both existing kernels serve the query unchanged
                    k.rms_norm(gpu, &s.idx_q, q_norm, &mut s.idx_qn, dim as u32, a.rms_eps)?;
                    k.rope(
                        gpu,
                        &mut s.idx_qn,
                        dim as u32,
                        a.rope_dim_count as u32,
                        &s.state,
                        w.theta_scale,
                    )?;
                    // the partial tail block gets a row too (slot n_full, reused by the
                    // block that matures on the next multiple of the ratio)
                    let n_full = n_cached / ratio;
                    if !n_cached.is_multiple_of(ratio) {
                        let rows = n_cached / ratio * ratio;
                        let rows = (n_cached - rows) as u32;
                        k.indexer_pool(
                            gpu,
                            keys,
                            k_norm,
                            blocks.cu_deviceptr() + (n_full * dim * 4) as u64,
                            dim,
                            0,
                            rows,
                            dim as u32,
                            a.rms_eps,
                            w.theta_scale,
                            a.rope_dim_count as u32,
                            (n_full * ratio) as u32,
                        )?;
                    }
                    let nb_blocks = n_cached.div_ceil(ratio);
                    k.indexer_score(
                        gpu,
                        blocks.cu_deviceptr(),
                        blocks.len(),
                        &s.idx_qn,
                        &mut s.scores,
                        nb_blocks as u32,
                        a.indexer_n_heads as u32,
                        dim as u32,
                    )?;
                    // async D2H: the q/k/v projections below keep the GPU busy while the
                    // scores travel, and the host does not touch them until the event
                    unsafe {
                        cuda_core::memory::memcpy_dtoh_async(
                            s.scores_pinned.as_mut_ptr(),
                            s.scores.cu_deviceptr(),
                            nb_blocks * 4,
                            gpu.stream.cu_stream(),
                        )
                    }
                    .map_err(|e| ModelError(format!("qsa score d2h: {e:?}")))?;
                    s.scores_event
                        .record(&gpu.stream)
                        .map_err(|e| ModelError(format!("qsa event record: {e:?}")))?;
                }
            }
        }
    }

    // projections
    let wq = w.packed(&format!("{b}attn_q.weight"))?;
    packed_gemv_s!(
        gpu,
        k,
        s,
        wq,
        0,
        2 * a.head_dim * a.n_head,
        &s.mixed,
        &mut s.qg
    );
    let wk = w.packed(&format!("{b}attn_k.weight"))?;
    packed_gemv_s!(
        gpu,
        k,
        s,
        wk,
        0,
        a.head_dim * a.n_head_kv,
        &s.mixed,
        &mut s.kk
    );
    let wv = w.packed(&format!("{b}attn_v.weight"))?;
    packed_gemv_s!(
        gpu,
        k,
        s,
        wv,
        0,
        a.head_dim * a.n_head_kv,
        &s.mixed,
        &mut s.vv_a
    );
    let _ = nb;

    // q/k norm + rope
    k.qk_prep(
        gpu,
        &mut s.qg,
        &s.kk,
        &mut s.kn_a,
        w.resident_f32(&format!("{b}attn_q_norm.weight"))?,
        w.resident_f32(&format!("{b}attn_k_norm.weight"))?,
        &s.state,
        w.theta_scale,
        a.rms_eps,
        a.rope_dim_count as u32,
        a.n_head as u32,
        a.n_head_kv as u32,
    )?;

    // KV append: device f16 or host-backed row storage
    let format = sess.kv_format;
    let mask = sess.kv_ring_mask;
    let layer = &mut sess.kv[kv_slot];
    match &mut layer.storage {
        KvStorage::Device { k: kbuf, v: vbuf } => {
            k.kv_append(
                gpu,
                &s.kn_a,
                &s.vv_a,
                kbuf,
                vbuf,
                &s.state,
                a.n_head_kv as u32,
                a.head_dim as u32,
            )?;
        }
        KvStorage::Host { host, ring, .. } => {
            if format == KvFormat::Int8 {
                k.kv_append_host_q8_state(
                    gpu,
                    &s.kn_a,
                    &s.vv_a,
                    host,
                    ring,
                    &s.state,
                    a.n_head_kv as u32,
                    a.head_dim as u32,
                    mask,
                )?;
            } else {
                k.kv_append_host_f16_state(
                    gpu,
                    &s.kn_a,
                    &s.vv_a,
                    host,
                    ring,
                    &s.state,
                    a.n_head_kv as u32,
                    a.head_dim as u32,
                    mask,
                )?;
            }
        }
    }
    Ok(())
}

/// Host QSA cell selection between `attn_pre` and `attn_post`: waits for the
/// block scores, selects the cells, and uploads the fixed-width cell list.
fn host_select_cells(
    gpu: &Gpu,
    w: &NvWeights,
    s: &mut Scratch,
    sess: &mut NvSession,
    kv_slot: usize,
    pos: usize,
    il: usize,
) -> R<()> {
    let a = &w.arch;
    let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
    if ratio == 0 {
        return Err(ModelError(format!(
            "host_select_cells: layer {il} has no indexer"
        )));
    }
    let width = a.indexer_top_k + ratio - 1;
    let n_cached = pos + 1;
    // the host needs the block scores to select cells, so this layer is a
    // real host/device round trip; the wait services the expert cache
    // meanwhile, so a MoE miss earlier in the token cannot deadlock it
    w.wait_event(&s.scores_event)?;
    let nb_blocks = n_cached.div_ceil(ratio);
    let host = &mut s.scores_host;
    host.clear();
    host.extend_from_slice(&s.scores_pinned.as_slice()[..nb_blocks]);
    if !n_cached.is_multiple_of(ratio) {
        // the reference's +1e9 tail-block bias, as an f32 add on the last block
        let last = host.len() - 1;
        host[last] += 1e9f32;
    }
    let sel = qsa_select::cells_from_blocks(host, ratio, n_cached, width);
    if sel.len() != width {
        return Err(ModelError(format!(
            "qsa selection returned {} cells, expected {width}",
            sel.len()
        )));
    }
    note_selection(host, &sel, ratio);
    qsa_select::dump_selection(pos, n_cached, host, &sel);
    // pinned upload of the cell list; the compute stream orders it before the
    // attention kernel that reads it
    s.cells_pinned.as_mut_slice()[..width].copy_from_slice(&sel);
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            s.cells.cu_deviceptr(),
            s.cells_pinned.as_ptr(),
            width * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("qsa cells h2d: {e:?}")))?;
    sess.ensure_blocks(gpu, kv_slot, &sel, pos)?;
    Ok(())
}

/// Attention layer post-selection half: attention over the selected cells (or
/// dense cells when `select` is false), output projection, HC combine and FFN.
#[allow(clippy::too_many_arguments)]
fn attn_post(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    sess: &mut NvSession,
    il: usize,
    kv_slot: usize,
    _mode: StepMode,
    select: bool,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
    let width = a.indexer_top_k + ratio.saturating_sub(1);
    let n_attend = if select { width as u32 } else { 0u32 };
    let cell_buf = if select { &s.cells } else { &s.cells_empty };
    if select {
        let score_chunks = width.div_ceil(128) as u32;
        let v_chunks = width.div_ceil(256) as u32;
        match &sess.kv[kv_slot].storage {
            KvStorage::Device { k: kbuf, v: vbuf } => {
                k.attend_select_score_dev(
                    gpu,
                    &s.qg,
                    kbuf,
                    cell_buf,
                    &mut s.attn_scores,
                    n_attend,
                    a.n_head as u32,
                    a.n_head_kv as u32,
                    a.gqa_group as u32,
                    score_chunks,
                )?;
                k.attend_select_softmax(gpu, &mut s.attn_scores, n_attend, a.n_head as u32)?;
                k.attend_select_v_dev(
                    gpu,
                    vbuf,
                    cell_buf,
                    &s.attn_scores,
                    &mut s.attn_partial,
                    n_attend,
                    a.n_head as u32,
                    a.n_head_kv as u32,
                    a.gqa_group as u32,
                    v_chunks,
                )?;
                k.attend_select_finalize(
                    gpu,
                    &s.attn_partial,
                    &s.qg,
                    &mut s.attn_gated,
                    v_chunks,
                    a.n_head as u32,
                )?;
            }
            KvStorage::Host { host, ring, stage } => {
                k.attend_select_score_host(
                    gpu,
                    &s.qg,
                    host,
                    ring,
                    &stage.blocks,
                    &stage.table,
                    cell_buf,
                    &mut s.attn_scores,
                    &s.state,
                    n_attend,
                    a.n_head as u32,
                    a.n_head_kv as u32,
                    a.gqa_group as u32,
                    sess.kv_ring_mask,
                    sess.kv_format.as_u32(),
                    score_chunks,
                )?;
                k.attend_select_softmax(gpu, &mut s.attn_scores, n_attend, a.n_head as u32)?;
                k.attend_select_v_host(
                    gpu,
                    host,
                    ring,
                    &stage.blocks,
                    &stage.table,
                    cell_buf,
                    &s.attn_scores,
                    &mut s.attn_partial,
                    &s.state,
                    n_attend,
                    a.n_head as u32,
                    a.n_head_kv as u32,
                    a.gqa_group as u32,
                    sess.kv_ring_mask,
                    sess.kv_format.as_u32(),
                    v_chunks,
                )?;
                k.attend_select_finalize(
                    gpu,
                    &s.attn_partial,
                    &s.qg,
                    &mut s.attn_gated,
                    v_chunks,
                    a.n_head as u32,
                )?;
            }
        }
    } else {
        match &sess.kv[kv_slot].storage {
            KvStorage::Device { k: kbuf, v: vbuf } => {
                k.attend_dense(
                    gpu,
                    &s.qg,
                    kbuf,
                    vbuf,
                    cell_buf,
                    &mut s.attn_gated,
                    &s.state,
                    n_attend,
                    a.n_head as u32,
                    a.n_head_kv as u32,
                    a.gqa_group as u32,
                )?;
            }
            KvStorage::Host { host, ring, stage } => {
                k.attend_dense_host(
                    gpu,
                    &s.qg,
                    host,
                    ring,
                    &stage.blocks,
                    &stage.table,
                    cell_buf,
                    &mut s.attn_gated,
                    &s.state,
                    n_attend,
                    a.n_head as u32,
                    a.n_head_kv as u32,
                    a.gqa_group as u32,
                    sess.kv_ring_mask,
                    sess.kv_format.as_u32(),
                )?;
            }
        }
    }

    // output projection
    let wo = w.packed(&format!("{b}attn_output.weight"))?;
    packed_gemv_s!(gpu, k, s, wo, 0, a.n_embd, &s.attn_gated, &mut s.block_out);
    hc_combine(gpu, k, w, s)?;
    hc_mix(gpu, k, w, s, il, "ffn")?;
    moe_step(gpu, k, w, s, il)?;
    hc_combine(gpu, k, w, s)?;
    Ok(())
}

/// Bytes of expert weights handed to the copy stream per layer as background
/// prefetch (~2 blobs). Sized so a layer's hot set can be streamed inside a
/// token without monopolising a narrow PCIe link.
/// Bytes to hand the upload threads per token. Since P9 this only bounds the work
/// `service_prefetch` does on the decode thread (queueing is a mutex push, the copy
/// happens elsewhere), so it is set high enough to keep the queue saturated; the
/// MoE token mixer; writes `scratch.block_out`.
///
/// Asynchronous since P10d: the router publishes its selection and miss mask into
/// the host-visible log, `moe_wait` spins on the device doorbells, and the decode
/// thread answers the log from its service loop. Nothing here waits for the host.
fn moe_step(gpu: &Gpu, k: &NvKernels, w: &NvWeights, s: &mut Scratch, il: usize) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let n_expert = a.n_expert as u32;
    let n_used = a.n_expert_used as u32;

    // router (F32 [n_embd, n_expert] = row-major [n_expert][n_embd])
    k.f32_gemv(
        gpu,
        w.resident_f32(&format!("{b}ffn_gate_inp.weight"))?,
        &s.mixed,
        &mut s.logits_r,
        a.n_embd as u32,
    )?;
    k.softmax_1d(gpu, &mut s.logits_r, n_expert)?;
    // top-k + publication: the router writes this layer's ids into `sel_all`, the
    // per-layer miss mask (which ids the doorbell said were not resident), and the
    // host-visible log entry, then releases the log head. The host reads that
    // asynchronously and posts the misses; nothing waits for it here.
    k.moe_router_topk(
        gpu,
        &s.logits_r,
        &mut s.sel_all,
        &mut s.weights_m,
        w.doorbell(),
        &mut s.masks,
        w.shared_log(il),
        w.shared_head(),
        &s.state,
        il as u32,
        n_expert,
        n_used,
        n_expert,
    )?;

    // shared expert gemvs: silu(gate)*up -> down, times sigmoid(dot(mixed,
    // shgate)). They do not depend on the routed selection, so they sit between
    // the router and the wait: the device does useful work while the host is
    // still fetching the misses the router just logged.
    let wg = w.packed(&format!("{b}ffn_gate_shexp.weight"))?;
    let wu = w.packed(&format!("{b}ffn_up_shexp.weight"))?;
    if packed_fast_enabled() {
        packed_gemm2_tokens(
            gpu,
            k,
            wg,
            0,
            a.n_ff_shexp,
            wu,
            0,
            a.n_ff_shexp,
            1,
            &s.mixed,
            &mut s.s8_xq,
            &mut s.s8_xs,
            &mut s.g_sh,
            &mut s.sh,
            &mut s.s8_part,
        )?;
    } else {
        packed_gemv_s!(gpu, k, s, wg, 0, a.n_ff_shexp, &s.mixed, &mut s.g_sh);
        packed_gemv_s!(gpu, k, s, wu, 0, a.n_ff_shexp, &s.mixed, &mut s.sh);
    }
    // g_sh = silu(gate) * up (kernel is in-place on the first argument)
    k.silu_mul(gpu, &mut s.g_sh, &s.sh)?;
    let wd = w.packed(&format!("{b}ffn_down_shexp.weight"))?;
    packed_gemv_s!(gpu, k, s, wd, 0, a.n_embd, &s.g_sh, &mut s.sh);
    k.vec_dot(
        gpu,
        &s.mixed,
        w.resident_f32(&format!("{b}ffn_gate_inp_shexp.weight"))?,
        &mut s.shgate,
        a.n_embd as u32,
    )?;

    // wait for this layer's selected experts to be published. One block, one
    // thread, spinning on the device doorbells; when the router found everything
    // resident (the common case) it returns after a single load.
    // INFERRAM_NVIDIA_NOWAIT skips the wait kernel entirely: the fused gemvs then
    // skip whatever is not published yet, which keeps parity/load runs possible
    // while a wait bug is hunted (Strata's STRATA_DOORBELL_NOCHECK lesson)
    if w.wait_bypass() == 0 {
        k.moe_wait(
            gpu,
            w.doorbell(),
            &s.masks,
            &s.sel_all,
            w.shared_stop(),
            &mut s.wait_status,
            il as u32,
            n_expert,
            n_used,
            w.wait_timeout_us(),
        )?;
    }

    // dtype ids in this artifact family: 12 = Q4_K, 13 = Q5_K, 14 = Q6_K,
    // 23 = IQ4_XS. gate/up share a dtype per layer (Unsloth Dynamic); the
    // fused gateup writes act[expert * n_ff_exp + row] and down writes the
    // contribs slot directly (weighted_add applies the top-k weights in
    // selection order, matching the CPU's sequential accumulation). Both kernels
    // resolve expert id -> slot through the device table; a zero entry means the
    // wait gave up, and they skip that expert instead of dereferencing null.
    let (gd, _, dd) = w.expert_dtypes(il as u32)?;
    let table = w.slot_table();
    match gd {
        23 => k.moe_gateup_silu_iq4xs(
            gpu, table, &s.sel_all, il as u32, n_expert, &s.mixed, &mut s.act,
        )?,
        12 => k.moe_gateup_silu_q4k(
            gpu, table, &s.sel_all, il as u32, n_expert, &s.mixed, &mut s.act,
        )?,
        13 => k.moe_gateup_silu_q5k(
            gpu, table, &s.sel_all, il as u32, n_expert, &s.mixed, &mut s.act,
        )?,
        d => return Err(ModelError(format!("unsupported expert gate dtype {d}"))),
    }
    match dd {
        13 => k.moe_down_q5k(
            gpu,
            table,
            &s.sel_all,
            il as u32,
            n_expert,
            &s.act,
            &mut s.contribs,
        )?,
        14 => k.moe_down_q6k(
            gpu,
            table,
            &s.sel_all,
            il as u32,
            n_expert,
            &s.act,
            &mut s.contribs,
        )?,
        d => return Err(ModelError(format!("unsupported expert down dtype {d}"))),
    }
    k.weighted_add(
        gpu,
        &mut s.block_out,
        &s.contribs,
        &s.weights_m,
        n_used,
        a.n_embd as u32,
    )?;

    // shared_add stays after weighted_add: the block_out accumulation order
    // is unchanged, so outputs stay bit-identical to the pre-reorder backend.
    k.shared_add(gpu, &mut s.block_out, &s.sh, &s.shgate)?;
    Ok(())
}

/// PLE token ring hash (port of the CPU `ple_step` hash section).
pub(crate) fn ple_rows_hash(
    a: &Arch,
    ring: &std::collections::VecDeque<u32>,
    tok: u32,
) -> [u32; 16] {
    let n_prev = a.ple_ngram - 1;
    let mut ctx = [0u32; 3];
    ctx[0] = tok;
    let mut cut = false;
    for (x, slot) in ctx.iter_mut().enumerate().skip(1).take(n_prev) {
        // ring holds predecessors oldest-first; missing reads as EOS
        let idx = ring.len().checked_sub(x);
        let t = idx.map(|i| ring[i]).unwrap_or(u32::MAX);
        cut = cut || t == u32::MAX || t == a.ple_eos;
        *slot = if cut { a.ple_eos } else { t };
    }
    let mut rows = [0u32; 16];
    for n in 2..=a.ple_ngram {
        let mut mixed: u64 = (ctx[0] as u64).wrapping_mul(a.ple_multipliers[0]);
        for (&c, &m) in ctx[1..n].iter().zip(&a.ple_multipliers[1..n]) {
            mixed ^= (c as u64).wrapping_mul(m);
        }
        let base = (n - 2) * a.ple_heads_per_ngram;
        for g in 0..a.ple_heads_per_ngram {
            let h = base + g;
            rows[h] = (mixed % a.ple_vocab_sizes[h] as u64) as u32 + a.ple_offsets[h];
        }
    }
    rows
}

/// PLE device kernels for the PLE layer; injects into `scratch.res` in place.
/// Host row hashing/gather and the emb H2D happen in `begin_decode_token`.
fn ple_kernels(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    sess: &mut NvSession,
) -> R<()> {
    let a = &w.arch;
    if a.ple_layers.is_empty() {
        return Ok(());
    }
    let il = a.ple_layers[0];
    let b = format!("blk.{il}.");
    let eps = a.rms_eps;

    // key/value projections (BF16)
    k.bf16_gemv(
        gpu,
        w.resident(&format!("{b}ple_key.weight"))?,
        &s.emb,
        &mut s.ple_key,
        a.n_embd as u32,
    )?;
    k.bf16_gemv(
        gpu,
        w.resident(&format!("{b}ple_value.weight"))?,
        &s.emb,
        &mut s.ple_val,
        a.n_embd as u32,
    )?;

    // grouped norms: query from the residual streams, key from the projection
    k.hc_grouped_norm(
        gpu,
        &s.res,
        w.resident_f32(&format!("{b}ple_norm_query.weight"))?,
        &mut s.query,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
    )?;
    k.hc_grouped_norm(
        gpu,
        &s.ple_key,
        w.resident_f32(&format!("{b}ple_norm_key.weight"))?,
        &mut s.key_n,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
    )?;

    // signed-sqrt sigmoid gate
    k.ple_gate(
        gpu,
        &s.key_n,
        &s.query,
        &s.ple_val,
        &mut s.gated,
        a.n_embd as u32,
        a.hc_count as u32,
        1.0 / (a.n_embd as f32).sqrt(),
    )?;

    // grouped norm of the gated value, then dilated conv + shift + inject
    k.hc_grouped_norm(
        gpu,
        &s.gated,
        w.resident_f32(&format!("{b}ple_norm_conv.weight"))?,
        &mut s.ple_gn,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
    )?;
    let hist_rows = ((a.ple_conv_kernel - 1) * a.ple_ngram) as u32;
    k.ple_conv(
        gpu,
        &s.ple_gn,
        &mut sess.ple_hist,
        w.resident_f32(&format!("{b}ple_conv1d.weight"))?,
        &mut s.ple_co,
        &mut s.res,
        &s.gated,
        a.hc_dim as u32,
        hist_rows,
        a.ple_ngram as u32,
        a.ple_conv_kernel as u32,
    )?;
    Ok(())
}
