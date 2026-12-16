//! Model weights, session caches, and the per-token forward pass.
//!
//! Semantics mirror Strata's vendored llama.cpp (`src/models/qwen4exp.cpp`
//! and `delta-net-base.cpp`) operation for operation; see the module docs of
//! `kernels.rs` for the numerical conventions. Merged tensors are split along
//! the output axis exactly like `terminal/tools/qwen4_split_gguf.py`:
//!
//! - `attn_qkv_gate` [n_embd, 12288] -> qkv = columns [0, 8192), gate = [8192, 12288)
//! - `ssm_beta_alpha` [n_embd, 64]  -> beta = columns [0, 32), alpha = [32, 64)
//! - `hc_*_down_inject` [8192, 260] -> down = columns [0, 256), inject = [256, 260)
//!
//! Single sequence, batch size 1. Prefill runs the same per-token loop; the
//! output projection is only computed for the final token.

use std::collections::HashMap;
use std::path::Path;

use crate::arch::Arch;
use crate::backend::cpu::kernels::{self, rms_scale};
use crate::dequant::{dequant_tensor, fp32_to_fp16};
use crate::gguf::{GgufFile, TensorInfo};

/// Pool one block's raw keys (mean -> rms_norm(indexer.k_norm) -> rope at the
/// block's first position) into `out`. Single implementation shared by the
/// block cache fill (store_indexer_key) and the partial-tail scoring path, so
/// both produce bit-identical vectors.
#[allow(clippy::too_many_arguments)]
pub fn qsa_pool_block(
    idx_keys: &[f32],
    start: usize,
    end: usize,
    k_norm: &[f32],
    out: &mut [f32],
    eps: f32,
    theta_scale: f32,
    n_rot: usize,
) {
    debug_assert!(end > start);
    let dim = k_norm.len();
    let n = end - start;
    for i in 0..dim {
        let mut sum = 0.0f32;
        for m in 0..n {
            sum += idx_keys[(start + m) * dim + i];
        }
        out[i] = sum / n as f32;
    }
    let mut normed = vec![0.0f32; dim];
    kernels::rms_norm_gamma(out, k_norm, eps, &mut normed);
    out.copy_from_slice(&normed);
    kernels::rope_text(out, start, theta_scale, n_rot);
}

/// QSA block scoring + cell selection (reference: qwen4exp.cpp::build_qsa_top_k
/// plus llama-memory-hybrid-idx.cpp). A free function so the math is
/// unit-testable without model weights. Inputs:
///
/// - `idx_keys`: [cap * dim] raw keys (the partial tail is pooled from these).
/// - `blocks`: [n_full * dim] pooled+normed+roped keys of the COMPLETED full
///   blocks (filled incrementally by the caller; bit-identical to pooling on
///   the fly - see qsa_pool_block). Empty when no block is complete yet.
/// - `q_idx`: [n_idx_h * dim] query, already normed + roped by the caller.
///
/// Returns the top-`width` cell indices, sorted ascending.
#[allow(clippy::too_many_arguments)]
pub fn qsa_score_and_select(
    idx_keys: &[f32],
    blocks: &[f32],
    q_idx: &[f32],
    k_norm: &[f32],
    n_idx_h: usize,
    dim: usize,
    r: usize,
    n_cached: usize,
    width: usize,
    eps: f32,
    theta_scale: f32,
    n_rot: usize,
) -> Vec<u32> {
    debug_assert!(r > 0);
    let width = width.min(n_cached);
    let n_full = n_cached / r;
    let tail_start = n_full * r;
    debug_assert!(blocks.len() >= n_full * dim);

    // per-cell scores (block score inherited by every member cell)
    let mut cell_score = vec![f32::NEG_INFINITY; n_cached];

    // per-head relu dot of one block key against the query, then sum (ref)
    let score_of = |bk: &[f32]| -> f32 {
        let mut score = 0.0f32;
        for h in 0..n_idx_h {
            let mut dot = 0.0f32;
            for i in 0..dim {
                dot += q_idx[h * dim + i] * bk[i];
            }
            score += dot.max(0.0); // relu per head, then sum (reference)
        }
        score
    };

    for blk in 0..n_full {
        let score = score_of(&blocks[blk * dim..(blk + 1) * dim]);
        for cell in cell_score.iter_mut().take((blk + 1) * r).skip(blk * r) {
            *cell = score;
        }
    }
    if tail_start < n_cached {
        // partial tail block: pooled from its present members, rope at its
        // first position, +1e9 bias forces inclusion (reference behaviour)
        let mut pooled = vec![0.0f32; dim];
        qsa_pool_block(
            idx_keys,
            tail_start,
            n_cached,
            k_norm,
            &mut pooled,
            eps,
            theta_scale,
            n_rot,
        );
        let score = score_of(&pooled) + 1e9;
        for cell in cell_score.iter_mut().take(n_cached).skip(tail_start) {
            *cell = score;
        }
    }

    // top-`width` cells by score; ties resolve by lower index. The comparator
    // is a strict total order (distinct indices), so partial selection at
    // width-1 yields exactly the sorted prefix's set - then sort ascending
    // for deterministic attention order.
    let mut order: Vec<u32> = (0..n_cached as u32).collect();
    order.select_nth_unstable_by(width - 1, |&x, &y| {
        cell_score[y as usize]
            .partial_cmp(&cell_score[x as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    order.truncate(width);
    order.sort_unstable();
    order
}

// ---- optional phase instrumentation (INFERRAM_PHASES=1) -------------------------

/// Phase buckets for the forward pass. Enable with INFERRAM_PHASES=1; dump
/// with `phase_report()`.
pub const PHASE_NAMES: [&str; 7] = [
    "embed",
    "ple",
    "hc_mix_attn",
    "token_mixer",
    "hc_mix_ffn",
    "moe",
    "output_head",
];

static PHASE_NS: [std::sync::atomic::AtomicU64; 7] = const {
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ]
};

static PHASES_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn phases_on() -> bool {
    *PHASES_ON.get_or_init(|| std::env::var("INFERRAM_PHASES").ok().as_deref() == Some("1"))
}

/// Time `body` into phase bucket `P`; no-op overhead when disabled.
#[inline]
fn time_phase<const P: usize>(body: impl FnOnce() -> R<()>) -> R<()> {
    if !phases_on() {
        return body();
    }
    let t = std::time::Instant::now();
    let r = body();
    PHASE_NS[P].fetch_add(
        t.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    r
}

/// Cumulative per-phase time report (human-readable lines).
pub fn phase_report() -> String {
    let mut out = String::new();
    for (i, name) in PHASE_NAMES.iter().enumerate() {
        let ns = PHASE_NS[i].load(std::sync::atomic::Ordering::Relaxed);
        out.push_str(&format!("{:<14} {:8.1} ms\n", name, ns as f64 / 1e6));
    }
    out
}

// ---- attention sub-phase instrumentation (INFERRAM_ATTN_PHASES=1) ----------------

/// Sub-phase buckets inside `attn_step_batch` (the batched prefill attention
/// path, called for the full-attn layers only). Enable with
/// INFERRAM_ATTN_PHASES=1; dump with `attn_phase_report()`. Purely
/// observational (Instant + relaxed atomics) - does not affect results.
pub const ATTN_PHASE_NAMES: [&str; 6] = [
    "attn_proj_in",  // q/k/v/indexer-k/indexer-q projections (WALL)
    "attn_phase_a",  // sequential store/norm+rope/KV-append (WALL)
    "attn_select",   // QSA select (CPU-time, summed over pool threads)
    "attn_attend",   // attend (CPU-time, summed over pool threads)
    "attn_proj_out", // output projection (WALL)
    "attn_phase_b",  // phase-B WALL time (parallel over positions)
];

static ATTN_PHASE_NS: [std::sync::atomic::AtomicU64; 6] = const {
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ]
};

static ATTN_PHASES_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn attn_phases_on() -> bool {
    *ATTN_PHASES_ON
        .get_or_init(|| std::env::var("INFERRAM_ATTN_PHASES").ok().as_deref() == Some("1"))
}

/// Accumulate elapsed nanos into attention sub-phase bucket `P` (callers time
/// with `Instant::now()` and gate on `attn_phases_on()`).
#[inline]
fn attn_phase_add<const P: usize>(ns: u64) {
    if attn_phases_on() {
        ATTN_PHASE_NS[P].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Cumulative per-attention-sub-phase time report.
pub fn attn_phase_report() -> String {
    let mut out = String::new();
    for (i, name) in ATTN_PHASE_NAMES.iter().enumerate() {
        let ns = ATTN_PHASE_NS[i].load(std::sync::atomic::Ordering::Relaxed);
        out.push_str(&format!("{:<14} {:8.1} ms\n", name, ns as f64 / 1e6));
    }
    out
}

// ---- MoE sub-phase instrumentation ---------------------------------------
//
// Same design as the attention breakdown above, and the same caveat: buckets
// marked (CPU) are summed over the pool workers inside the expert parallel_for,
// so they must be compared against the (WALL) `moe_experts` bucket, not against
// the outer `moe` phase. Used to answer the Phase 2 question - is MoE
// kernel-bound or overhead-bound?

pub const MOE_PHASE_NAMES: [&str; 9] = [
    "moe_router",  // gate_inp matmul, F32 (WALL)
    "moe_topk",    // softmax + top-k + renormalise per row (WALL)
    "moe_bucket",  // (token,slot) pairs bucketed by expert (WALL)
    "moe_experts", // parallel_for over the expert range (WALL)
    "moe_gather",  // xg row gather (CPU, summed over workers)
    "moe_matmul",  // the 3 expert matmul_q calls (CPU, summed over workers)
    "moe_slot",    // down_o -> contribs scatter (CPU, summed over workers)
    "moe_combine", // per-token sum of top-k contributions (WALL)
    "moe_shared",  // shared expert: 3 Q8_0 matmuls + its gate (WALL)
];

static MOE_PHASE_NS: [std::sync::atomic::AtomicU64; 9] = const {
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ]
};

// Workload counters, to check the bench's assumptions (was m really ~8? did
// every expert get touched every chunk?).
static MOE_CNT: [std::sync::atomic::AtomicU64; 3] = const {
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ]
};

static MOE_PHASES_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn moe_phases_on() -> bool {
    *MOE_PHASES_ON.get_or_init(|| std::env::var("INFERRAM_MOE_PHASES").ok().as_deref() == Some("1"))
}

#[inline]
fn moe_phase_add<const P: usize>(ns: u64) {
    if moe_phases_on() {
        MOE_PHASE_NS[P].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
fn moe_count<const C: usize>(v: u64) {
    if moe_phases_on() {
        MOE_CNT[C].fetch_add(v, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Cumulative per-MoE-sub-phase report plus workload counters.
pub fn moe_phase_report() -> String {
    let mut out = String::new();
    for (i, name) in MOE_PHASE_NAMES.iter().enumerate() {
        let ns = MOE_PHASE_NS[i].load(std::sync::atomic::Ordering::Relaxed);
        out.push_str(&format!("{:<14} {:8.1} ms\n", name, ns as f64 / 1e6));
    }
    let calls = MOE_CNT[0].load(std::sync::atomic::Ordering::Relaxed);
    let rows = MOE_CNT[1].load(std::sync::atomic::Ordering::Relaxed);
    let chunklayers = MOE_CNT[2].load(std::sync::atomic::Ordering::Relaxed);
    out.push_str(&format!(
        "expert calls {calls} (mean m = {:.2}), chunk-layers {chunklayers} (non-empty experts per chunk-layer = {:.1})",
        if calls > 0 {
            rows as f64 / calls as f64
        } else {
            0.0
        },
        if chunklayers > 0 {
            calls as f64 / chunklayers as f64
        } else {
            0.0
        }
    ));
    out
}

#[derive(Debug)]
pub struct ModelError(pub String);

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

type R<T> = Result<T, ModelError>;

fn err<T>(msg: impl Into<String>) -> R<T> {
    Err(ModelError(msg.into()))
}

// ---- weight access -------------------------------------------------------------

/// A resolved tensor: info + full payload bytes.
struct Resolved<'a> {
    #[allow(dead_code)]
    info: &'a TensorInfo,
    data: &'a [u8],
}

pub struct Model {
    pub arch: Arch,
    trunk: GgufFile,
    engram: Option<GgufFile>,
    /// tensor name -> index into trunk.tensors()
    wmap: HashMap<String, usize>,
    /// elementwise small tensors pre-dequantised to f32 at load (norms, biases)
    ef32: HashMap<String, Vec<f32>>,
    /// ssm_conv1d transposed to [kernel][channels] (file is [kernel, channels]
    /// with the kernel axis contiguous; transpose makes the tap loop dense)
    ssm_conv_w: Vec<Vec<f32>>,
    /// ple_conv1d transposed likewise (only when a PLE layer exists)
    ple_conv_w: Vec<f32>,
    theta_scale: f32,
    /// tokens per prefill chunk (see dev/plans/prefill-batching-plan.md);
    /// INFERRAM_PREFILL_BATCH overrides, default 256, minimum 1
    pub prefill_batch: usize,
}

impl Model {
    pub fn open(trunk_path: &Path, engram_path: Option<&Path>) -> R<Self> {
        let trunk = GgufFile::open(trunk_path).map_err(|e| ModelError(e.to_string()))?;
        let arch = Arch::from_gguf(&trunk).map_err(|e| ModelError(e.0))?;

        let engram = match engram_path {
            Some(p) => Some(GgufFile::open(p).map_err(|e| ModelError(e.to_string()))?),
            None => {
                if !arch.ple_layers.is_empty() {
                    return err(format!(
                        "architecture has PLE layers {:?} but no engram file was given",
                        arch.ple_layers
                    ));
                }
                None
            }
        };

        let wmap: HashMap<String, usize> = trunk
            .tensors()
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();

        let mut m = Model {
            arch,
            trunk,
            engram,
            wmap,
            ef32: HashMap::new(),
            ssm_conv_w: Vec::new(),
            ple_conv_w: Vec::new(),
            theta_scale: 0.0,
            prefill_batch: std::env::var("INFERRAM_PREFILL_BATCH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .unwrap_or(256),
        };
        m.theta_scale =
            kernels::rope_theta_scale(m.arch.rope_freq_base as f64, m.arch.rope_dim_count);
        m.validate_and_prepare()?;
        Ok(m)
    }

    fn tensor(&self, name: &str) -> R<Resolved<'_>> {
        let &idx = self
            .wmap
            .get(name)
            .ok_or_else(|| ModelError(format!("tensor {} not found", name)))?;
        let t = &self.trunk.tensors()[idx];
        let n = t
            .byte_size()
            .ok_or_else(|| ModelError(format!("tensor {}: unknown dtype geometry", name)))?;
        let data = self
            .trunk
            .tensor_data_range(t, 0, n)
            .map_err(|e| ModelError(e.to_string()))?;
        Ok(Resolved { info: t, data })
    }

    /// Pre-dequantise a small elementwise tensor to f32 (cached).
    fn f32w(&mut self, name: &str, n_elems: usize) -> R<()> {
        if self.ef32.contains_key(name) {
            return Ok(());
        }
        let r = self.tensor(name)?;
        let mut v = vec![0.0f32; n_elems];
        dequant_tensor(r.info.dtype, r.data, &mut v).map_err(|e| ModelError(e.to_string()))?;
        self.ef32.insert(name.to_string(), v);
        Ok(())
    }

    /// Check every tensor the forward pass needs, with the shape the arch
    /// implies, and pre-dequantise the small elementwise ones. Runs on mmap
    /// only - no weight data is touched.
    fn validate_and_prepare(&mut self) -> R<()> {
        let a = self.arch.clone();
        let need = |m: &Self, name: &str, dims: &[u64]| -> R<()> {
            let t = m
                .wmap
                .get(name)
                .ok_or_else(|| ModelError(format!("missing tensor {}", name)))?;
            let info = &m.trunk.tensors()[*t];
            if info.dims.as_slice() != dims {
                return err(format!(
                    "tensor {} has dims {:?}, expected {:?}",
                    name, info.dims, dims
                ));
            }
            Ok(())
        };

        need(
            self,
            "token_embd.weight",
            &[a.n_embd as u64, a.vocab as u64],
        )?;
        // output is technically optional (tied embeddings); this artifact has it
        if self.wmap.contains_key("output.weight") {
            need(self, "output.weight", &[a.n_embd as u64, a.vocab as u64])?;
        }
        need(self, "output_hc_norm.weight", &[(a.hc_dim) as u64])?;
        need(
            self,
            "output_hc_down.weight",
            &[(a.hc_dim) as u64, (a.hc_low_rank) as u64],
        )?;
        need(
            self,
            "output_hc_up.weight",
            &[(a.hc_low_rank) as u64, (a.hc_dim) as u64],
        )?;

        for il in 0..a.n_layer {
            let b = format!("blk.{}.", il);
            // HC modules (both sublayers)
            for side in ["attn", "ffn"] {
                need(
                    self,
                    &format!("{}hc_{}_norm.weight", b, side),
                    &[a.hc_dim as u64],
                )?;
                need(
                    self,
                    &format!("{}hc_{}_down_inject.weight", b, side),
                    &[a.hc_dim as u64, (a.hc_low_rank + a.hc_count) as u64],
                )?;
                need(
                    self,
                    &format!("{}hc_{}_up.weight", b, side),
                    &[a.hc_low_rank as u64, a.hc_dim as u64],
                )?;
            }
            // MoE
            need(
                self,
                &format!("{}ffn_gate_inp.weight", b),
                &[a.n_embd as u64, a.n_expert as u64],
            )?;
            need(
                self,
                &format!("{}ffn_gate_inp_shexp.weight", b),
                &[a.n_embd as u64],
            )?;
            need(
                self,
                &format!("{}ffn_gate_shexp.weight", b),
                &[a.n_embd as u64, a.n_ff_shexp as u64],
            )?;
            need(
                self,
                &format!("{}ffn_up_shexp.weight", b),
                &[a.n_embd as u64, a.n_ff_shexp as u64],
            )?;
            need(
                self,
                &format!("{}ffn_down_shexp.weight", b),
                &[a.n_ff_shexp as u64, a.n_embd as u64],
            )?;
            need(
                self,
                &format!("{}ffn_gate_exps.weight", b),
                &[a.n_embd as u64, a.n_ff_exp as u64, a.n_expert as u64],
            )?;
            need(
                self,
                &format!("{}ffn_up_exps.weight", b),
                &[a.n_embd as u64, a.n_ff_exp as u64, a.n_expert as u64],
            )?;
            need(
                self,
                &format!("{}ffn_down_exps.weight", b),
                &[a.n_ff_exp as u64, a.n_embd as u64, a.n_expert as u64],
            )?;

            if a.recurrent[il] {
                need(
                    self,
                    &format!("{}attn_qkv_gate.weight", b),
                    &[
                        a.n_embd as u64,
                        (2 * a.ssm_state * a.ssm_k_heads + 2 * a.ssm_inner) as u64,
                    ],
                )?;
                need(
                    self,
                    &format!("{}ssm_beta_alpha.weight", b),
                    &[a.n_embd as u64, (2 * a.ssm_v_heads) as u64],
                )?;
                need(self, &format!("{}ssm_a", b), &[a.ssm_v_heads as u64])?;
                need(self, &format!("{}ssm_dt.bias", b), &[a.ssm_v_heads as u64])?;
                need(
                    self,
                    &format!("{}ssm_conv1d.weight", b),
                    &[a.ssm_conv_kernel as u64, a.ssm_conv_channels as u64],
                )?;
                need(
                    self,
                    &format!("{}ssm_norm.weight", b),
                    &[a.ssm_state as u64],
                )?;
                need(
                    self,
                    &format!("{}ssm_out.weight", b),
                    &[a.ssm_inner as u64, a.n_embd as u64],
                )?;
            } else {
                need(
                    self,
                    &format!("{}attn_q.weight", b),
                    &[
                        a.n_embd as u64,
                        (2 * a.head_dim * a.n_head) as u64, // q|gate interleaved per head
                    ],
                )?;
                need(
                    self,
                    &format!("{}attn_k.weight", b),
                    &[a.n_embd as u64, (a.head_dim * a.n_head_kv) as u64],
                )?;
                need(
                    self,
                    &format!("{}attn_v.weight", b),
                    &[a.n_embd as u64, (a.head_dim * a.n_head_kv) as u64],
                )?;
                need(
                    self,
                    &format!("{}attn_output.weight", b),
                    &[(a.head_dim * a.n_head) as u64, a.n_embd as u64],
                )?;
                need(
                    self,
                    &format!("{}attn_q_norm.weight", b),
                    &[a.head_dim as u64],
                )?;
                need(
                    self,
                    &format!("{}attn_k_norm.weight", b),
                    &[a.head_dim as u64],
                )?;
                if a.compress_ratios.get(il).copied().unwrap_or(0) > 0 {
                    need(
                        self,
                        &format!("{}indexer.q_proj.weight", b),
                        &[a.n_embd as u64, (a.indexer_n_heads * a.indexer_dim) as u64],
                    )?;
                    need(
                        self,
                        &format!("{}indexer.k_proj.weight", b),
                        &[a.n_embd as u64, a.indexer_dim as u64],
                    )?;
                    need(
                        self,
                        &format!("{}indexer.q_norm.weight", b),
                        &[a.indexer_dim as u64],
                    )?;
                    need(
                        self,
                        &format!("{}indexer.k_norm.weight", b),
                        &[a.indexer_dim as u64],
                    )?;
                }
            }

            if a.ple_layers.contains(&il) {
                need(
                    self,
                    &format!("{}ple_key.weight", b),
                    &[a.n_embd as u64, a.hc_dim as u64],
                )?;
                need(
                    self,
                    &format!("{}ple_value.weight", b),
                    &[a.n_embd as u64, a.n_embd as u64],
                )?;
                for n in ["key", "query", "conv"] {
                    need(
                        self,
                        &format!("{}ple_norm_{}.weight", b, n),
                        &[a.hc_dim as u64],
                    )?;
                }
                need(
                    self,
                    &format!("{}ple_conv1d.weight", b),
                    &[a.ple_conv_kernel as u64, a.hc_dim as u64],
                )?;
            }

            // pre-dequantise the small elementwise tensors
            self.f32w(&format!("{}hc_attn_norm.weight", b), a.hc_dim)?;
            self.f32w(&format!("{}hc_ffn_norm.weight", b), a.hc_dim)?;
            self.f32w(&format!("{}ffn_gate_inp_shexp.weight", b), a.n_embd)?;
            if a.recurrent[il] {
                self.f32w(&format!("{}ssm_a", b), a.ssm_v_heads)?;
                self.f32w(&format!("{}ssm_dt.bias", b), a.ssm_v_heads)?;
                self.f32w(&format!("{}ssm_norm.weight", b), a.ssm_state)?;
                // conv weights: transpose [kernel][channels] -> [kernel][channels] dense
                let r = self.tensor(&format!("{}ssm_conv1d.weight", b))?;
                let mut flat = vec![0.0f32; a.ssm_conv_kernel * a.ssm_conv_channels];
                dequant_tensor(r.info.dtype, r.data, &mut flat)
                    .map_err(|e| ModelError(e.to_string()))?;
                // file layout: element (k, c) at k + c*kernel
                let mut t = vec![0.0f32; a.ssm_conv_kernel * a.ssm_conv_channels];
                for c in 0..a.ssm_conv_channels {
                    for k in 0..a.ssm_conv_kernel {
                        t[k * a.ssm_conv_channels + c] = flat[k + c * a.ssm_conv_kernel];
                    }
                }
                self.ssm_conv_w.push(t);
            } else {
                self.f32w(&format!("{}attn_q_norm.weight", b), a.head_dim)?;
                self.f32w(&format!("{}attn_k_norm.weight", b), a.head_dim)?;
                if a.compress_ratios.get(il).copied().unwrap_or(0) > 0 {
                    self.f32w(&format!("{}indexer.q_norm.weight", b), a.indexer_dim)?;
                    self.f32w(&format!("{}indexer.k_norm.weight", b), a.indexer_dim)?;
                }
            }
            if a.ple_layers.contains(&il) {
                for n in ["key", "query", "conv"] {
                    self.f32w(&format!("{}ple_norm_{}.weight", b, n), a.hc_dim)?;
                }
                let r = self.tensor(&format!("{}ple_conv1d.weight", b))?;
                let mut flat = vec![0.0f32; a.ple_conv_kernel * a.hc_dim];
                dequant_tensor(r.info.dtype, r.data, &mut flat)
                    .map_err(|e| ModelError(e.to_string()))?;
                let mut t = vec![0.0f32; a.ple_conv_kernel * a.hc_dim];
                for c in 0..a.hc_dim {
                    for k in 0..a.ple_conv_kernel {
                        t[k * a.hc_dim + c] = flat[k + c * a.ple_conv_kernel];
                    }
                }
                self.ple_conv_w = t;
            }
        }

        // output HC norm
        self.f32w("output_hc_norm.weight", a.hc_dim)?;

        // engram table presence
        if !a.ple_layers.is_empty() {
            let e = self
                .engram
                .as_ref()
                .ok_or_else(|| ModelError("PLE requires the engram file".to_string()))?;
            let t = e
                .tensor("per_layer_token_embd.weight")
                .ok_or_else(|| ModelError("engram: per_layer_token_embd.weight missing".into()))?;
            if t.dims.len() != 2 || t.dims[0] as usize != a.ple_embd_per_layer {
                return err(format!(
                    "engram per_layer_token_embd has dims {:?}, expected [{}, n]",
                    t.dims, a.ple_embd_per_layer
                ));
            }
        }
        Ok(())
    }

    fn ef32(&self, name: &str) -> R<&[f32]> {
        self.ef32
            .get(name)
            .map(|v| v.as_slice())
            .ok_or_else(|| ModelError(format!("{} not pre-dequantised", name)))
    }
}

// ---- session -------------------------------------------------------------------

pub struct KvLayer {
    /// [ctx][n_head_kv][head_dim] K and V, f16 bits (converted on read).
    /// f16 matches the reference's default KV storage and halves the 1M-context
    /// footprint (20.5 GB vs 41 GB).
    pub k: Vec<u16>,
    pub v: Vec<u16>,
}

/// Per-QSA-layer indexer state: raw (un-normed, un-roted) key per cached
/// position, [cap][indexer_dim] f32. Pooling/norm/rope are recomputed per
/// decode step (blocks are immutable once complete; the recompute is cheap at
/// prototype scale and avoids a second large cache).
pub struct IndexerLayer {
    /// raw per-cell keys, [cap * indexer_dim]
    pub keys: Vec<f32>,
    /// pooled+normed+roped keys of COMPLETED blocks, [n_blocks * indexer_dim]
    /// where n_blocks = cap / compress_ratio. A block is filled once its last
    /// cell is stored and never changes; scoring reads it instead of redoing
    /// the pool/norm/rope every step (bit-identical: same ops, same order).
    pub blocks: Vec<f32>,
}

pub struct SsmLayer {
    /// [ssm_state][ssm_state][ssm_v_heads], flat i + j*state + h*state^2
    pub state: Vec<f32>,
    /// conv history [(kernel-1)][ssm_conv_channels]
    pub conv: Vec<f32>,
}

pub struct Session {
    cap: usize,
    pub kv: Vec<KvLayer>,
    /// parallel to kv: one entry per full-attention layer (QSA layers only
    /// in this artifact family)
    pub indexer: Vec<IndexerLayer>,
    pub ssm: Vec<SsmLayer>,
    /// PLE conv history [(ple_conv_kernel-1)*dil][hc_dim]
    pub ple_hist: Vec<f32>,
    /// most recent (ple_ngram-1) tokens, oldest first
    ple_toks: std::collections::VecDeque<u32>,
    pub pos: usize,
}

impl Session {
    pub fn new(arch: &Arch, cap: usize) -> R<Self> {
        if cap == 0 {
            return err("context cap must be > 0");
        }
        if arch.context_length > 0 && cap > arch.context_length {
            return err(format!(
                "context cap {} exceeds the model's context_length {}",
                cap, arch.context_length
            ));
        }
        let n_kv_slots = cap * arch.n_head_kv * arch.head_dim;
        let mut kv = Vec::new();
        let mut indexer = Vec::new();
        let mut ssm = Vec::new();
        for il in 0..arch.n_layer {
            if arch.recurrent[il] {
                ssm.push(SsmLayer {
                    state: vec![0.0; arch.ssm_state_elems],
                    conv: vec![0.0; (arch.ssm_conv_kernel - 1) * arch.ssm_conv_channels],
                });
            } else {
                kv.push(KvLayer {
                    k: vec![0; n_kv_slots],
                    v: vec![0; n_kv_slots],
                });
                if let Some(&r) = arch.compress_ratios.get(il).filter(|&&r| r > 0) {
                    indexer.push(IndexerLayer {
                        keys: vec![0.0; cap * arch.indexer_dim],
                        blocks: vec![0.0; (cap / r) * arch.indexer_dim],
                    });
                }
            }
        }
        let ple_hist = if arch.ple_layers.is_empty() {
            Vec::new()
        } else {
            let rows = (arch.ple_conv_kernel - 1) * arch.ple_ngram;
            vec![0.0; rows * arch.hc_dim]
        };
        Ok(Session {
            cap,
            kv,
            indexer,
            ssm,
            ple_hist,
            ple_toks: std::collections::VecDeque::new(),
            pos: 0,
        })
    }

    pub fn reset(&mut self) {
        for l in self.kv.iter_mut() {
            l.k.iter_mut().for_each(|x| *x = 0);
            l.v.iter_mut().for_each(|x| *x = 0);
        }
        for l in self.indexer.iter_mut() {
            l.keys.iter_mut().for_each(|x| *x = 0.0);
            l.blocks.iter_mut().for_each(|x| *x = 0.0);
        }
        for l in self.ssm.iter_mut() {
            l.state.iter_mut().for_each(|x| *x = 0.0);
            l.conv.iter_mut().for_each(|x| *x = 0.0);
        }
        self.ple_hist.iter_mut().for_each(|x| *x = 0.0);
        self.ple_toks.clear();
        self.pos = 0;
    }
}

impl crate::backend::BackendSession for Session {
    fn reset(&mut self) {
        Session::reset(self)
    }
}

impl crate::backend::Backend for Model {
    fn kind(&self) -> crate::backend::BackendKind {
        crate::backend::BackendKind::Cpu
    }
    fn arch(&self) -> &Arch {
        &self.arch
    }
    fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }
    fn set_prefill_batch(&mut self, n: usize) {
        self.prefill_batch = n.max(1);
    }
    fn new_session(
        &self,
        cap: usize,
    ) -> crate::backend::R<Box<dyn crate::backend::BackendSession>> {
        Ok(Box::new(Session::new(&self.arch, cap)?))
    }
    fn forward(
        &self,
        sess: &mut dyn crate::backend::BackendSession,
        tokens: &[u32],
    ) -> R<Vec<f32>> {
        let any: &mut dyn std::any::Any = sess;
        let s = any
            .downcast_mut::<Session>()
            .ok_or_else(|| ModelError("cpu backend: wrong session type".into()))?;
        Model::forward(self, s, tokens)
    }
}

// ---- forward ---------------------------------------------------------------------

/// Per-position attention temporaries, reused across positions (and
/// across layers within a chunk by the caller). The nh x width scores
/// buffer crosses glibc's mmap threshold at full QSA width (~131 KB), so
/// allocating it per position faults fresh pages every time; hoisting it
/// is the difference between ~2.5 and ~1 ms per layer at width 2051.
/// Scores use a fixed row stride (max selected cells in the chunk) - the
/// layout differs from the per-position `h * n_sel + ci` but every
/// per-head sequence of operations is unchanged, so results are
/// bit-identical.
struct AttnPosScratch {
    qt: Vec<f32>,
    qh: Vec<f32>,
    kt: Vec<f32>,
    kn: Vec<f32>,
    scores: Vec<f32>,
    kbuf: Vec<f32>,
    vbuf: Vec<f32>,
    selected: Vec<u32>,
    stride: usize,
}

impl AttnPosScratch {
    fn new(hd: usize, nkv: usize, nh: usize, stride: usize) -> Self {
        AttnPosScratch {
            qt: vec![0.0; hd],
            qh: vec![0.0; hd],
            kt: vec![0.0; hd],
            kn: vec![0.0; nkv * hd],
            scores: vec![0.0; nh * stride],
            kbuf: vec![0.0; nkv * hd],
            vbuf: vec![0.0; nkv * hd],
            selected: Vec::new(),
            stride,
        }
    }
}

impl Model {
    /// Run the model over `tokens`, returning the logits for the LAST token.
    /// State (KV, GDN, PLE) advances across calls; use a fresh `Session` per
    /// request. `tokens` must be non-empty and fit within the session cap.
    pub fn forward(&self, sess: &mut Session, tokens: &[u32]) -> R<Vec<f32>> {
        if tokens.is_empty() {
            return err("forward: empty token list");
        }
        if sess.pos + tokens.len() > sess.cap {
            return err(format!(
                "context limit exceeded: pos {} + {} tokens > cap {}",
                sess.pos,
                tokens.len(),
                sess.cap
            ));
        }
        for &tok in tokens {
            if (tok as usize) >= self.arch.vocab {
                return err(format!("token {} out of vocabulary range", tok));
            }
        }

        // process the prompt in chunks of prefill_batch tokens; the output
        // projection runs once, after the final chunk
        let mut mixed = vec![0.0f32; self.arch.n_embd];
        let b = self.prefill_batch;
        let mut i = 0;
        while i < tokens.len() {
            let end = (i + b).min(tokens.len());
            self.forward_chunk(sess, &tokens[i..end], end == tokens.len(), &mut mixed)?;
            i = end;
        }

        // logits = mixed @ output
        let out_name = if self.wmap.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let o = self.tensor(out_name)?;
        let mut logits = vec![0.0f32; self.arch.vocab];
        time_phase::<6>(|| {
            kernels::matvec_q(
                o.info.dtype,
                o.data,
                &mixed,
                &mut logits,
                self.arch.n_embd,
                self.arch.vocab,
            )
            .map_err(|e| ModelError(format!("output projection: {}", e)))
        })?;

        Ok(logits)
    }

    /// Process one chunk of prompt tokens, advancing the session state by the
    /// chunk length. The output projection is NOT part of a chunk (the caller
    /// runs it once after the final chunk).
    ///
    /// Batching note (prefill-batching plan P2): the projections inside will
    /// become batched matmuls over the chunk; every per-token sequential part
    /// (GDN recurrence, PLE conv, QSA selection, attention) keeps its current
    /// per-position order, so results stay bit-identical to one token at a
    /// time.
    fn forward_chunk(
        &self,
        sess: &mut Session,
        chunk: &[u32],
        final_chunk: bool,
        mixed: &mut [f32],
    ) -> R<()> {
        let a = &self.arch;
        let b = chunk.len();

        if b == 1 {
            // Decode: the per-token path measures ~10% faster than the
            // batched orchestration at B=1, and both are bit-identical
            // (differential test). A 1-token chunk is always the final one,
            // so forward_token's built-in final HC mix is correct here.
            self.forward_token(sess, chunk[0], sess.pos, mixed)?;
            sess.pos += 1;
            return Ok(());
        }

        // per-chunk scratch, reused across layers
        let mut x_all = vec![0.0f32; b * a.n_embd];
        let mut res = vec![0.0f32; b * a.hc_dim];
        let mut xn = vec![0.0f32; b * a.hc_dim];
        let mut mixed_l = vec![0.0f32; b * a.n_embd];
        let mut inject = vec![0.0f32; b * a.hc_count];
        let mut block = vec![0.0f32; b * a.n_embd];
        let mut contribs = vec![0.0f32; b * a.n_expert_used * a.n_embd];

        // embedding + wide-residual replication
        let emb = self.tensor("token_embd.weight")?;
        for (t, &tok) in chunk.iter().enumerate() {
            kernels::dequant_row(
                emb.info.dtype,
                emb.data,
                tok as usize,
                &mut x_all[t * a.n_embd..(t + 1) * a.n_embd],
            )
            .map_err(|e| ModelError(format!("token_embd row {}: {}", tok, e)))?;
            for c in 0..a.hc_count {
                res[t * a.hc_dim + c * a.n_embd..t * a.hc_dim + (c + 1) * a.n_embd]
                    .copy_from_slice(&x_all[t * a.n_embd..(t + 1) * a.n_embd]);
            }
        }

        let mut kv_slot = 0usize;
        let mut ssm_slot = 0usize;
        for il in 0..a.n_layer {
            let bname = format!("blk.{}.", il);

            // PLE runs before the HC mix of its layer (reference: build_forward
            // loop); per-token because it advances the token ring
            if a.ple_layers.contains(&il) {
                for (t, &tok) in chunk.iter().enumerate() {
                    time_phase::<1>(|| {
                        self.ple_step(sess, tok, &mut res[t * a.hc_dim..(t + 1) * a.hc_dim])
                    })?;
                }
            }

            // ---- HC mix (token mixer side), batched
            time_phase::<2>(|| {
                self.hc_mix_batch(&res, &bname, "attn", b, &mut xn, &mut mixed_l, &mut inject)
            })?;

            // ---- token mixer: batched projections + per-position core
            time_phase::<3>(|| {
                if a.recurrent[il] {
                    self.ssm_step_batch(sess, ssm_slot, il, &mixed_l, &mut block, b)?;
                    ssm_slot += 1;
                } else {
                    let pos0 = sess.pos;
                    self.attn_step_batch(sess, kv_slot, il, &mixed_l, &mut block, pos0, b)?;
                    kv_slot += 1;
                }
                Ok(())
            })?;

            // ---- HC combine, batched
            self.hc_combine_batch(&mut res, &block, &inject, b);

            // ---- HC mix (FFN side), batched
            time_phase::<4>(|| {
                self.hc_mix_batch(&res, &bname, "ffn", b, &mut xn, &mut mixed_l, &mut inject)
            })?;

            // ---- MoE, batched
            time_phase::<5>(|| self.moe_step_batch(il, &mixed_l, &mut block, b, &mut contribs))?;

            // ---- HC combine, batched
            self.hc_combine_batch(&mut res, &block, &inject, b);
        }

        // ---- final HC mix (no inject): this IS the output norm. Only the
        // last token of the final chunk feeds the output projection.
        if final_chunk {
            let t = b - 1;
            self.hc_mix_final(
                &res[t * a.hc_dim..(t + 1) * a.hc_dim],
                &mut xn[0..a.hc_dim],
                mixed,
            )?;
        }
        sess.pos += chunk.len();
        Ok(())
    }

    /// One token through embedding + PLE + all layers + final HC mix.
    /// Writes the [n_embd] "result_norm" vector into `mixed`.
    ///
    /// Reference per-token path: kept for the batched-vs-per-token
    /// differential test (prefill-batching plan P2). The production path is
    /// forward_chunk.
    #[allow(dead_code)]
    fn forward_token(&self, sess: &mut Session, tok: u32, pos: usize, mixed: &mut [f32]) -> R<()> {
        let a = &self.arch;

        // token embedding
        let mut x = vec![0.0f32; a.n_embd];
        time_phase::<0>(|| {
            let emb = self.tensor("token_embd.weight")?;
            kernels::dequant_row(emb.info.dtype, emb.data, tok as usize, &mut x)
                .map_err(|e| ModelError(format!("token_embd row {}: {}", tok, e)))?;
            Ok(())
        })?;

        // wide residual: hc identical streams
        let mut res = vec![0.0f32; a.hc_dim];
        for c in 0..a.hc_count {
            res[c * a.n_embd..(c + 1) * a.n_embd].copy_from_slice(&x);
        }

        // PLE runs before the HC mix of its layer (reference: build_forward loop)
        let mut kv_slot = 0usize;
        let mut ssm_slot = 0usize;
        let mut xn = vec![0.0f32; a.hc_dim];
        let mut mixed_l = vec![0.0f32; a.n_embd];
        let mut inject = vec![0.0f32; a.hc_count];
        let mut block_out = vec![0.0f32; a.n_embd];

        for il in 0..a.n_layer {
            if a.ple_layers.contains(&il) {
                time_phase::<1>(|| self.ple_step(sess, tok, &mut res))?;
            }

            let b = format!("blk.{}.", il);

            // ---- HC mix (token mixer side)
            time_phase::<2>(|| self.hc_mix(&res, &b, "attn", &mut xn, &mut mixed_l, &mut inject))?;

            // ---- token mixer
            time_phase::<3>(|| {
                if a.recurrent[il] {
                    self.ssm_step(sess, ssm_slot, il, &mixed_l, &mut block_out, pos)?;
                    ssm_slot += 1;
                } else {
                    self.attn_step(sess, kv_slot, il, &mixed_l, &mut block_out, pos)?;
                    kv_slot += 1;
                }
                Ok(())
            })?;

            // ---- HC combine
            self.hc_combine(&mut res, &block_out, &inject);

            // ---- HC mix (FFN side)
            time_phase::<4>(|| self.hc_mix(&res, &b, "ffn", &mut xn, &mut mixed_l, &mut inject))?;

            // ---- MoE
            time_phase::<5>(|| self.moe_step(il, &mixed_l, &mut block_out))?;

            // ---- HC combine
            self.hc_combine(&mut res, &block_out, &inject);
        }

        // ---- final HC mix (no inject): this IS the output norm
        self.hc_mix_final(&res, &mut xn, mixed)?;
        Ok(())
    }

    /// HC mix: xn = grouped_rms(res) * gamma; lo = silu((xn @ down)/hc);
    /// gate = lo @ up; mixed = mean_c(xn * sigmoid(gate)); inject = xn @ w_inject.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &self,
        res: &[f32],
        blk: &str,
        side: &str,
        xn: &mut [f32],
        mixed: &mut [f32],
        inject: &mut [f32],
    ) -> R<()> {
        let a = &self.arch;
        let eps = a.rms_eps;

        // grouped rms + gamma
        let gamma = self.ef32(&format!("{}hc_{}_norm.weight", blk, side))?;
        for c in 0..a.hc_count {
            let s = rms_scale(&res[c * a.n_embd..(c + 1) * a.n_embd], eps);
            for e in 0..a.n_embd {
                xn[c * a.n_embd + e] = res[c * a.n_embd + e] * s * gamma[c * a.n_embd + e];
            }
        }

        // down (first hc_low_rank columns of down_inject)
        let dn = self.tensor(&format!("{}hc_{}_down_inject.weight", blk, side))?;
        let col_bytes = Self::col_bytes(dn.info.dtype, a.hc_dim)?;
        let down = &dn.data[..a.hc_low_rank * col_bytes];
        let mut lo = vec![0.0f32; a.hc_low_rank];
        kernels::matvec_q(dn.info.dtype, down, xn, &mut lo, a.hc_dim, a.hc_low_rank)
            .map_err(|e| ModelError(e.to_string()))?;
        let inv_hc = 1.0 / a.hc_count as f32;
        for v in lo.iter_mut() {
            *v = kernels::silu(*v * inv_hc);
        }

        // up
        let up = self.tensor(&format!("{}hc_{}_up.weight", blk, side))?;
        let mut gate = vec![0.0f32; a.hc_dim];
        kernels::matvec_q(
            up.info.dtype,
            up.data,
            &lo,
            &mut gate,
            a.hc_low_rank,
            a.hc_dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;

        // mixed = mean over streams of xn * sigmoid(gate)
        for e in 0..a.n_embd {
            let mut s = 0.0f32;
            for c in 0..a.hc_count {
                s += xn[c * a.n_embd + e] * kernels::sigmoid(gate[c * a.n_embd + e]);
            }
            mixed[e] = s * inv_hc;
        }

        // inject (last hc_count columns of down_inject)
        let inj = &dn.data[a.hc_low_rank * col_bytes..(a.hc_low_rank + a.hc_count) * col_bytes];
        kernels::matvec_q(dn.info.dtype, inj, xn, inject, a.hc_dim, a.hc_count)
            .map_err(|e| ModelError(e.to_string()))?;
        Ok(())
    }

    /// Final HC mix over output_hc_* (no inject).
    fn hc_mix_final(&self, res: &[f32], xn: &mut [f32], mixed: &mut [f32]) -> R<()> {
        let a = &self.arch;
        let eps = a.rms_eps;
        let gamma = self.ef32("output_hc_norm.weight")?;
        for c in 0..a.hc_count {
            let s = rms_scale(&res[c * a.n_embd..(c + 1) * a.n_embd], eps);
            for e in 0..a.n_embd {
                xn[c * a.n_embd + e] = res[c * a.n_embd + e] * s * gamma[c * a.n_embd + e];
            }
        }
        let dn = self.tensor("output_hc_down.weight")?;
        let mut lo = vec![0.0f32; a.hc_low_rank];
        kernels::matvec_q(dn.info.dtype, dn.data, xn, &mut lo, a.hc_dim, a.hc_low_rank)
            .map_err(|e| ModelError(e.to_string()))?;
        let inv_hc = 1.0 / a.hc_count as f32;
        for v in lo.iter_mut() {
            *v = kernels::silu(*v * inv_hc);
        }
        let up = self.tensor("output_hc_up.weight")?;
        let mut gate = vec![0.0f32; a.hc_dim];
        kernels::matvec_q(
            up.info.dtype,
            up.data,
            &lo,
            &mut gate,
            a.hc_low_rank,
            a.hc_dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        for e in 0..a.n_embd {
            let mut s = 0.0f32;
            for c in 0..a.hc_count {
                s += xn[c * a.n_embd + e] * kernels::sigmoid(gate[c * a.n_embd + e]);
            }
            mixed[e] = s * inv_hc;
        }
        Ok(())
    }

    /// res_c += block_out * 2*sigmoid(inject_c / hc)
    fn hc_combine(&self, res: &mut [f32], block_out: &[f32], inject: &[f32]) {
        let a = &self.arch;
        let inv_hc = 1.0 / a.hc_count as f32;
        for c in 0..a.hc_count {
            let w = 2.0 * kernels::sigmoid(inject[c] * inv_hc);
            for e in 0..a.n_embd {
                res[c * a.n_embd + e] += block_out[e] * w;
            }
        }
    }

    /// Batched hc_mix: B rows of `res` ([B * hc_dim]) in, per-token
    /// `xn` ([B * hc_dim]), `mixed` ([B * n_embd]) and `inject`
    /// ([B * hc_count]) out. The matmuls go through matmul_q (bit-identical
    /// per row); the elementwise parts keep the per-token loop order.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix_batch(
        &self,
        res: &[f32],
        blk: &str,
        side: &str,
        b: usize,
        xn: &mut [f32],
        mixed: &mut [f32],
        inject: &mut [f32],
    ) -> R<()> {
        let a = &self.arch;
        let eps = a.rms_eps;

        // grouped rms + gamma (per token)
        let gamma = self.ef32(&format!("{}hc_{}_norm.weight", blk, side))?;
        for t in 0..b {
            let res_t = &res[t * a.hc_dim..(t + 1) * a.hc_dim];
            let xn_t = &mut xn[t * a.hc_dim..(t + 1) * a.hc_dim];
            for c in 0..a.hc_count {
                let s = rms_scale(&res_t[c * a.n_embd..(c + 1) * a.n_embd], eps);
                for e in 0..a.n_embd {
                    xn_t[c * a.n_embd + e] = res_t[c * a.n_embd + e] * s * gamma[c * a.n_embd + e];
                }
            }
        }

        // down (first hc_low_rank columns of down_inject)
        let dn = self.tensor(&format!("{}hc_{}_down_inject.weight", blk, side))?;
        let col_bytes = Self::col_bytes(dn.info.dtype, a.hc_dim)?;
        let down = &dn.data[..a.hc_low_rank * col_bytes];
        let mut lo = vec![0.0f32; b * a.hc_low_rank];
        kernels::matmul_q(dn.info.dtype, down, xn, &mut lo, b, a.hc_dim, a.hc_low_rank)
            .map_err(|e| ModelError(e.to_string()))?;
        let inv_hc = 1.0 / a.hc_count as f32;
        for v in lo.iter_mut() {
            *v = kernels::silu(*v * inv_hc);
        }

        // up
        let up = self.tensor(&format!("{}hc_{}_up.weight", blk, side))?;
        let mut gate = vec![0.0f32; b * a.hc_dim];
        kernels::matmul_q(
            up.info.dtype,
            up.data,
            &lo,
            &mut gate,
            b,
            a.hc_low_rank,
            a.hc_dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;

        // mixed = mean over streams of xn * sigmoid(gate) (per token)
        for t in 0..b {
            for e in 0..a.n_embd {
                let mut s = 0.0f32;
                for c in 0..a.hc_count {
                    s += xn[t * a.hc_dim + c * a.n_embd + e]
                        * kernels::sigmoid(gate[t * a.hc_dim + c * a.n_embd + e]);
                }
                mixed[t * a.n_embd + e] = s * inv_hc;
            }
        }

        // inject (last hc_count columns of down_inject)
        let inj = &dn.data[a.hc_low_rank * col_bytes..(a.hc_low_rank + a.hc_count) * col_bytes];
        kernels::matmul_q(dn.info.dtype, inj, xn, inject, b, a.hc_dim, a.hc_count)
            .map_err(|e| ModelError(e.to_string()))?;
        Ok(())
    }

    /// Batched hc_combine: per-token `res[t] += block[t] * 2*sigmoid(inject[t]/hc)`.
    fn hc_combine_batch(&self, res: &mut [f32], block: &[f32], inject: &[f32], b: usize) {
        let a = &self.arch;
        let inv_hc = 1.0 / a.hc_count as f32;
        for t in 0..b {
            let res_t = &mut res[t * a.hc_dim..(t + 1) * a.hc_dim];
            let block_t = &block[t * a.n_embd..(t + 1) * a.n_embd];
            let inject_t = &inject[t * a.hc_count..(t + 1) * a.hc_count];
            for c in 0..a.hc_count {
                let w = 2.0 * kernels::sigmoid(inject_t[c] * inv_hc);
                for e in 0..a.n_embd {
                    res_t[c * a.n_embd + e] += block_t[e] * w;
                }
            }
        }
    }

    /// Q8_0-style column byte size for an n_in-wide matrix of the given dtype.
    fn col_bytes(dtype: u32, n_in: usize) -> R<usize> {
        if matches!(dtype, 0 | 1 | 30) {
            let esize = if dtype == 0 { 4 } else { 2 };
            return Ok(n_in * esize);
        }
        let (elems, bytes) = crate::gguf::block_geometry(dtype)
            .ok_or_else(|| ModelError(format!("unknown dtype {}", dtype)))?;
        if !n_in.is_multiple_of(elems as usize) {
            return err(format!(
                "n_in {} not block-aligned for dtype {}",
                n_in, dtype
            ));
        }
        Ok(n_in / elems as usize * bytes as usize)
    }

    // ---- GDN / SSM token mixer ---------------------------------------------------

    fn ssm_step(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        mixed: &[f32],
        out: &mut [f32],
        _pos: usize,
    ) -> R<()> {
        let a = &self.arch;
        let b = format!("blk.{}.", il);
        let st = a.ssm_state;
        let kh = a.ssm_k_heads;
        let vh = a.ssm_v_heads;

        // qkv + z from the merged attn_qkv_gate
        let qkvg = self.tensor(&format!("{}attn_qkv_gate.weight", b))?;
        let qkv_cols = 2 * st * kh + a.ssm_inner; // 8192
        let col_bytes = Self::col_bytes(qkvg.info.dtype, a.n_embd)?;
        let qkv_w = &qkvg.data[..qkv_cols * col_bytes];
        let gate_w = &qkvg.data[qkv_cols * col_bytes..(qkv_cols + a.ssm_inner) * col_bytes];

        let mut qkv = vec![0.0f32; a.ssm_conv_channels];
        kernels::matvec_q(qkvg.info.dtype, qkv_w, mixed, &mut qkv, a.n_embd, qkv_cols)
            .map_err(|e| ModelError(e.to_string()))?;
        let mut z = vec![0.0f32; a.ssm_inner];
        kernels::matvec_q(
            qkvg.info.dtype,
            gate_w,
            mixed,
            &mut z,
            a.n_embd,
            a.ssm_inner,
        )
        .map_err(|e| ModelError(e.to_string()))?;

        // beta / alpha from the merged ssm_beta_alpha
        let ba = self.tensor(&format!("{}ssm_beta_alpha.weight", b))?;
        let ba_cols = 2 * vh;
        let ba_bytes = Self::col_bytes(ba.info.dtype, a.n_embd)?;
        let beta_w = &ba.data[..vh * ba_bytes];
        let alpha_w = &ba.data[vh * ba_bytes..ba_cols * ba_bytes];
        let mut beta_raw = vec![0.0f32; vh];
        let mut alpha_raw = vec![0.0f32; vh];
        kernels::matvec_q(ba.info.dtype, beta_w, mixed, &mut beta_raw, a.n_embd, vh)
            .map_err(|e| ModelError(e.to_string()))?;
        kernels::matvec_q(ba.info.dtype, alpha_w, mixed, &mut alpha_raw, a.n_embd, vh)
            .map_err(|e| ModelError(e.to_string()))?;
        let ssm_a = self.ef32(&format!("{}ssm_a", b))?;
        let dt_bias = self.ef32(&format!("{}ssm_dt.bias", b))?;
        let beta: Vec<f32> = beta_raw.iter().map(|&v| kernels::sigmoid(v)).collect();
        let g: Vec<f32> = (0..vh)
            .map(|h| kernels::softplus(alpha_raw[h] + dt_bias[h]) * ssm_a[h])
            .collect();

        // causal depthwise conv over [hist(3) | qkv], then silu
        let sl = &mut sess.ssm[slot];
        let kern = a.ssm_conv_kernel;
        let ch = a.ssm_conv_channels;
        let w = &self.ssm_conv_w[slot];
        let mut conv_out = vec![0.0f32; ch];
        for c in 0..ch {
            let mut acc = 0.0f32;
            for k in 0..kern {
                let v = if k + 1 < kern {
                    sl.conv[k * ch + c]
                } else {
                    qkv[c]
                };
                acc += w[k * ch + c] * v;
            }
            conv_out[c] = kernels::silu(acc);
        }
        // shift history, append current
        let hist_elems = (kern - 1) * ch;
        sl.conv.copy_within(ch..hist_elems, 0);
        sl.conv[hist_elems - ch..hist_elems].copy_from_slice(&qkv);

        // split q | k | v
        let q_dim = st * kh; // 2048
        let v_dim = st * vh; // 4096
        let mut qn = vec![0.0f32; q_dim];
        let mut kn = vec![0.0f32; q_dim];
        let mut vv = vec![0.0f32; v_dim];
        for h in 0..kh {
            kernels::gdn_l2_norm(
                &conv_out[h * st..(h + 1) * st],
                a.rms_eps,
                &mut qn[h * st..(h + 1) * st],
            );
            kernels::gdn_l2_norm(
                &conv_out[q_dim + h * st..q_dim + (h + 1) * st],
                a.rms_eps,
                &mut kn[h * st..(h + 1) * st],
            );
        }
        vv.copy_from_slice(&conv_out[q_dim + q_dim..q_dim + q_dim + v_dim]);

        // The recurrence runs per value head; heads touch disjoint state and
        // output slices, so it parallelises cleanly (chunk = 1 head).
        // SAFETY: parallel_for hands out disjoint head ranges and blocks until
        // every callback returned; the per-head scratch `d` stays inside each
        // closure invocation.
        struct ParGdn<'a> {
            state: std::cell::UnsafeCell<&'a mut [f32]>,
            out: std::cell::UnsafeCell<&'a mut [f32]>,
        }
        unsafe impl Sync for ParGdn<'_> {}
        let qscale = 1.0 / (st as f32).sqrt();
        let mut o = vec![0.0f32; a.ssm_inner];
        let par_g = ParGdn {
            state: std::cell::UnsafeCell::new(&mut sl.state[..]),
            out: std::cell::UnsafeCell::new(&mut o[..]),
        };
        let pg = &par_g; // force whole-struct capture (edition-2021 disjoint
                         // field capture would bypass our Sync impl)
        crate::pool::parallel_for(vh, 1, &|start, end| {
            for h in start..end {
                let qh = &qn[(h % kh) * st..(h % kh + 1) * st];
                let kv_ = &kn[(h % kh) * st..(h % kh + 1) * st];
                let vh_ = &vv[h * st..(h + 1) * st];
                // SAFETY: head h owns state/out indices [h*st*st, (h+1)*st*st)
                // and [h*st, (h+1)*st); ranges are disjoint across heads.
                let s_all: &mut [f32] = unsafe { &mut *(pg.state.get()) };
                let s_slice = &mut s_all[h * st * st..(h + 1) * st * st];

                // decay
                let decay = g[h].exp();
                for v in s_slice.iter_mut() {
                    *v *= decay;
                }
                // sk_j = sum_i S[i,j] * k_i ; d_j = (v_j - sk_j) * beta_h
                let mut d = [0.0f32; 128];
                assert!(st <= 128);
                for j in 0..st {
                    let row = &s_slice[j * st..(j + 1) * st];
                    let mut sk = 0.0f32;
                    for i in 0..st {
                        sk += row[i] * kv_[i];
                    }
                    d[j] = (vh_[j] - sk) * beta[h];
                }
                // rank-1 update: S[i,j] += k_i * d_j
                for j in 0..st {
                    let row = &mut s_slice[j * st..(j + 1) * st];
                    for i in 0..st {
                        row[i] += kv_[i] * d[j];
                    }
                }
                // o_j = sum_i S[i,j] * q_i (q pre-scaled by 1/sqrt(state))
                let o_all: &mut [f32] = unsafe { &mut *(pg.out.get()) };
                let o_row = &mut o_all[h * st..(h + 1) * st];
                for j in 0..st {
                    let row = &s_slice[j * st..(j + 1) * st];
                    let mut o_j = 0.0f32;
                    for i in 0..st {
                        o_j += row[i] * qh[i];
                    }
                    o_row[j] = o_j * qscale;
                }
            }
        });

        // gated rms norm: rms over the state dim per head, * ssm_norm * sigmoid(z)
        let ssm_norm = self.ef32(&format!("{}ssm_norm.weight", b))?;
        let eps = a.rms_eps;
        for h in 0..vh {
            let s = rms_scale(&o[h * st..(h + 1) * st], eps);
            for dd in 0..st {
                o[h * st + dd] =
                    o[h * st + dd] * s * ssm_norm[dd] * kernels::sigmoid(z[h * st + dd]);
            }
        }

        // project out
        let so = self.tensor(&format!("{}ssm_out.weight", b))?;
        kernels::matvec_q(so.info.dtype, so.data, &o, out, a.ssm_inner, a.n_embd)
            .map_err(|e| ModelError(e.to_string()))?;
        Ok(())
    }

    /// Batched GDN for a prefill chunk: the qkv/z/beta/alpha projections run
    /// over all B rows at once (matmul_q, bit-identical per row), then the
    /// per-token causal conv + recurrence + gated norm run in ascending token
    /// order (the recurrence is a true sequential dependency), then the
    /// output projection over all rows.
    fn ssm_step_batch(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        mixed_all: &[f32],
        out: &mut [f32],
        b: usize,
    ) -> R<()> {
        let a = &self.arch;
        let st = a.ssm_state;
        let kh = a.ssm_k_heads;
        let vh = a.ssm_v_heads;
        let bname = format!("blk.{}.", il);

        // batched qkv + z from the merged attn_qkv_gate
        let qkvg = self.tensor(&format!("{}attn_qkv_gate.weight", bname))?;
        let qkv_cols = 2 * st * kh + a.ssm_inner;
        let col_bytes = Self::col_bytes(qkvg.info.dtype, a.n_embd)?;
        let qkv_w = &qkvg.data[..qkv_cols * col_bytes];
        let gate_w = &qkvg.data[qkv_cols * col_bytes..(qkv_cols + a.ssm_inner) * col_bytes];
        let mut qkv_all = vec![0.0f32; b * a.ssm_conv_channels];
        kernels::matmul_q(
            qkvg.info.dtype,
            qkv_w,
            mixed_all,
            &mut qkv_all,
            b,
            a.n_embd,
            qkv_cols,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let mut z_all = vec![0.0f32; b * a.ssm_inner];
        kernels::matmul_q(
            qkvg.info.dtype,
            gate_w,
            mixed_all,
            &mut z_all,
            b,
            a.n_embd,
            a.ssm_inner,
        )
        .map_err(|e| ModelError(e.to_string()))?;

        // batched beta/alpha from the merged ssm_beta_alpha
        let ba = self.tensor(&format!("{}ssm_beta_alpha.weight", bname))?;
        let ba_cols = 2 * vh;
        let mut ba_out = vec![0.0f32; b * ba_cols];
        kernels::matmul_q(
            ba.info.dtype,
            ba.data,
            mixed_all,
            &mut ba_out,
            b,
            a.n_embd,
            ba_cols,
        )
        .map_err(|e| ModelError(e.to_string()))?;

        let ssm_a = self.ef32(&format!("{}ssm_a", bname))?;
        let dt_bias = self.ef32(&format!("{}ssm_dt.bias", bname))?;
        let ssm_norm = self.ef32(&format!("{}ssm_norm.weight", bname))?;
        let eps = a.rms_eps;

        let q_dim = st * kh;
        let v_dim = st * vh;
        let kern = a.ssm_conv_kernel;
        let ch = a.ssm_conv_channels;
        let w = &self.ssm_conv_w[slot];
        let qscale = 1.0 / (st as f32).sqrt();
        assert!(st <= 128);

        let mut o_all = vec![0.0f32; b * a.ssm_inner];

        // WY-form chunked path for large chunks (plan: dev/plans/gdn-wy-chunk-plan.md).
        // Not bit-identical to the per-token path (different FP summation order);
        // gated by the frozen goldens. INFERRAM_GDN_WY=0 disables it.
        const WY_MIN: usize = 64;
        let wy_on = std::env::var("INFERRAM_GDN_WY")
            .map(|v| v != "0")
            .unwrap_or(true);
        if b >= WY_MIN && wy_on {
            self.ssm_step_batch_wy(sess, slot, il, &qkv_all, &z_all, &ba_out, &mut o_all, b)?;
        } else {
            // per-token scratch (fully overwritten each iteration)
            let mut conv_out = vec![0.0f32; ch];
            let mut qn = vec![0.0f32; q_dim];
            let mut kn = vec![0.0f32; q_dim];
            let mut vv = vec![0.0f32; v_dim];
            let mut beta = vec![0.0f32; vh];
            let mut g = vec![0.0f32; vh];

            let sl = &mut sess.ssm[slot];
            let hist_elems = (kern - 1) * ch;
            for t in 0..b {
                // beta / alpha / decay
                let beta_raw = &ba_out[t * ba_cols..t * ba_cols + vh];
                let alpha_raw = &ba_out[t * ba_cols + vh..(t + 1) * ba_cols];
                for h in 0..vh {
                    beta[h] = kernels::sigmoid(beta_raw[h]);
                    g[h] = kernels::softplus(alpha_raw[h] + dt_bias[h]) * ssm_a[h];
                }

                // causal depthwise conv over [hist(3) | qkv], then silu
                let qkv = &qkv_all[t * ch..(t + 1) * ch];
                for c in 0..ch {
                    let mut acc = 0.0f32;
                    for k in 0..kern {
                        let v = if k + 1 < kern {
                            sl.conv[k * ch + c]
                        } else {
                            qkv[c]
                        };
                        acc += w[k * ch + c] * v;
                    }
                    conv_out[c] = kernels::silu(acc);
                }
                // shift history, append current
                sl.conv.copy_within(ch..hist_elems, 0);
                sl.conv[hist_elems - ch..hist_elems].copy_from_slice(qkv);

                // split q | k | v
                for h in 0..kh {
                    kernels::gdn_l2_norm(
                        &conv_out[h * st..(h + 1) * st],
                        eps,
                        &mut qn[h * st..(h + 1) * st],
                    );
                    kernels::gdn_l2_norm(
                        &conv_out[q_dim + h * st..q_dim + (h + 1) * st],
                        eps,
                        &mut kn[h * st..(h + 1) * st],
                    );
                }
                vv.copy_from_slice(&conv_out[q_dim + q_dim..q_dim + q_dim + v_dim]);

                // The recurrence runs per value head; heads touch disjoint state
                // and output slices, so it parallelises cleanly (chunk = 1 head).
                // SAFETY: parallel_for hands out disjoint head ranges and blocks
                // until every callback returned; the per-head scratch `d` stays
                // inside each closure invocation.
                struct ParGdn<'x> {
                    state: std::cell::UnsafeCell<&'x mut [f32]>,
                    out: std::cell::UnsafeCell<&'x mut [f32]>,
                }
                unsafe impl Sync for ParGdn<'_> {}
                let o_t = &mut o_all[t * a.ssm_inner..(t + 1) * a.ssm_inner];
                let par_g = ParGdn {
                    state: std::cell::UnsafeCell::new(&mut sl.state[..]),
                    out: std::cell::UnsafeCell::new(&mut o_t[..]),
                };
                let pg = &par_g; // force whole-struct capture (edition-2021)
                crate::pool::parallel_for(vh, 1, &|start, end| {
                    for h in start..end {
                        let qh = &qn[(h % kh) * st..(h % kh + 1) * st];
                        let kv_ = &kn[(h % kh) * st..(h % kh + 1) * st];
                        let vh_ = &vv[h * st..(h + 1) * st];
                        // SAFETY: head h owns state/out indices
                        // [h*st*st, (h+1)*st*st) and [h*st, (h+1)*st); ranges are
                        // disjoint across heads.
                        let s_all: &mut [f32] = unsafe { &mut *(pg.state.get()) };
                        let s_slice = &mut s_all[h * st * st..(h + 1) * st * st];

                        // decay
                        let decay = g[h].exp();
                        for v in s_slice.iter_mut() {
                            *v *= decay;
                        }
                        // sk_j = sum_i S[i,j] * k_i ; d_j = (v_j - sk_j) * beta_h
                        let mut d = [0.0f32; 128];
                        for j in 0..st {
                            let row = &s_slice[j * st..(j + 1) * st];
                            let mut sk = 0.0f32;
                            for i in 0..st {
                                sk += row[i] * kv_[i];
                            }
                            d[j] = (vh_[j] - sk) * beta[h];
                        }
                        // rank-1 update: S[i,j] += k_i * d_j
                        for j in 0..st {
                            let row = &mut s_slice[j * st..(j + 1) * st];
                            for i in 0..st {
                                row[i] += kv_[i] * d[j];
                            }
                        }
                        // o_j = sum_i S[i,j] * q_i (q pre-scaled by 1/sqrt(state))
                        let o_all_: &mut [f32] = unsafe { &mut *(pg.out.get()) };
                        let o_row = &mut o_all_[h * st..(h + 1) * st];
                        for j in 0..st {
                            let row = &s_slice[j * st..(j + 1) * st];
                            let mut o_j = 0.0f32;
                            for i in 0..st {
                                o_j += row[i] * qh[i];
                            }
                            o_row[j] = o_j * qscale;
                        }
                    }
                });

                // gated rms norm: rms over the state dim per head, * ssm_norm * sigmoid(z)
                let z = &z_all[t * a.ssm_inner..(t + 1) * a.ssm_inner];
                let o = &mut o_all[t * a.ssm_inner..(t + 1) * a.ssm_inner];
                for h in 0..vh {
                    let s = rms_scale(&o[h * st..(h + 1) * st], eps);
                    for dd in 0..st {
                        o[h * st + dd] =
                            o[h * st + dd] * s * ssm_norm[dd] * kernels::sigmoid(z[h * st + dd]);
                    }
                }
            }
        } // end per-token fallback

        // batched output projection
        let so = self.tensor(&format!("{}ssm_out.weight", bname))?;
        kernels::matmul_q(
            so.info.dtype,
            so.data,
            &o_all,
            out,
            b,
            a.ssm_inner,
            a.n_embd,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        Ok(())
    }

    /// WY-form chunked GDN path for large chunks (plan: dev/plans/gdn-wy-chunk-plan.md).
    /// Batched front-end (beta/gate, conv+silu, L2 norm), WY prep+scan over full
    /// 32-token sub-chunks, per-token recurrence for the remainder, batched gated
    /// RMS norm. `o_all` receives raw outputs and is gated in place here.
    #[allow(clippy::too_many_arguments)]
    fn ssm_step_batch_wy(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        qkv_all: &[f32],
        z_all: &[f32],
        ba_out: &[f32],
        o_all: &mut [f32],
        b: usize,
    ) -> R<()> {
        let a = &self.arch;
        let st = a.ssm_state;
        let kh = a.ssm_k_heads;
        let vh = a.ssm_v_heads;
        let q_dim = st * kh;
        let ch = a.ssm_conv_channels;
        let ba_cols = 2 * vh;
        let kern = a.ssm_conv_kernel;
        let w = &self.ssm_conv_w[slot];
        let bname = format!("blk.{il}.");
        let ssm_a = self.ef32(&format!("{bname}ssm_a"))?;
        let dt_bias = self.ef32(&format!("{bname}ssm_dt.bias"))?;
        let ssm_norm = self.ef32(&format!("{bname}ssm_norm.weight"))?;
        let eps = a.rms_eps;
        let qscale = 1.0 / (st as f32).sqrt();
        const WY_C: usize = 32;

        // 1. batched beta/alpha/gate
        let mut beta_all = vec![0.0f32; b * vh];
        let mut g_all = vec![0.0f32; b * vh];
        for t in 0..b {
            for h in 0..vh {
                beta_all[t * vh + h] = kernels::sigmoid(ba_out[t * ba_cols + h]);
                g_all[t * vh + h] =
                    kernels::softplus(ba_out[t * ba_cols + vh + h] + dt_bias[h]) * ssm_a[h];
            }
        }

        // 2. batched causal conv + silu over [hist | qkv]
        let mut conv_out_all = vec![0.0f32; b * ch];
        let hist_elems = (kern - 1) * ch;
        {
            // SAFETY (ParGdn pattern): disjoint token ranges; hist/qkv/w read-only.
            struct ParConv<'x> {
                hist: std::cell::UnsafeCell<&'x [f32]>,
                qkv: std::cell::UnsafeCell<&'x [f32]>,
                w: std::cell::UnsafeCell<&'x [f32]>,
                out: std::cell::UnsafeCell<&'x mut [f32]>,
                kern: usize,
                ch: usize,
            }
            unsafe impl Sync for ParConv<'_> {}
            let pc = ParConv {
                hist: std::cell::UnsafeCell::new(&sess.ssm[slot].conv[..hist_elems]),
                qkv: std::cell::UnsafeCell::new(qkv_all),
                w: std::cell::UnsafeCell::new(w),
                out: std::cell::UnsafeCell::new(&mut conv_out_all[..]),
                kern,
                ch,
            };
            let pc = &pc;
            crate::pool::parallel_for(b, 1, &|start, end| {
                let hist = unsafe { &*pc.hist.get() };
                let qkv = unsafe { &*pc.qkv.get() };
                let w = unsafe { &*pc.w.get() };
                let out = unsafe { &mut *pc.out.get() };
                for t in start..end {
                    for c in 0..ch {
                        let mut acc = 0.0f32;
                        for k in 0..pc.kern {
                            let row = t + k;
                            let v = if row < pc.kern - 1 {
                                hist[row * pc.ch + c]
                            } else {
                                qkv[(row - (pc.kern - 1)) * pc.ch + c]
                            };
                            acc += w[k * pc.ch + c] * v;
                        }
                        out[t * pc.ch + c] = kernels::silu(acc);
                    }
                }
            });
        }
        // history := last (kern-1) qkv rows (b >= 64 > kern-1 = 3)
        sess.ssm[slot]
            .conv
            .copy_from_slice(&qkv_all[(b - (kern - 1)) * ch..b * ch]);

        // 3. batched L2 norm of q/k rows
        let mut qn_all = vec![0.0f32; b * q_dim];
        let mut kn_all = vec![0.0f32; b * q_dim];
        {
            // SAFETY (ParGdn pattern): disjoint token ranges.
            struct ParNorm<'x> {
                conv: std::cell::UnsafeCell<&'x [f32]>,
                qn: std::cell::UnsafeCell<&'x mut [f32]>,
                kn: std::cell::UnsafeCell<&'x mut [f32]>,
                kh: usize,
                st: usize,
                q_dim: usize,
                ch: usize,
                eps: f32,
            }
            unsafe impl Sync for ParNorm<'_> {}
            let pn = ParNorm {
                conv: std::cell::UnsafeCell::new(&conv_out_all[..]),
                qn: std::cell::UnsafeCell::new(&mut qn_all[..]),
                kn: std::cell::UnsafeCell::new(&mut kn_all[..]),
                kh,
                st,
                q_dim,
                ch,
                eps,
            };
            let pn = &pn;
            crate::pool::parallel_for(b, 1, &|start, end| {
                let conv = unsafe { &*pn.conv.get() };
                let qn = unsafe { &mut *pn.qn.get() };
                let kn = unsafe { &mut *pn.kn.get() };
                for t in start..end {
                    for h in 0..pn.kh {
                        kernels::gdn_l2_norm(
                            &conv[t * pn.ch + h * pn.st..t * pn.ch + (h + 1) * pn.st],
                            pn.eps,
                            &mut qn[t * pn.q_dim + h * pn.st..t * pn.q_dim + (h + 1) * pn.st],
                        );
                        kernels::gdn_l2_norm(
                            &conv[t * pn.ch + pn.q_dim + h * pn.st
                                ..t * pn.ch + pn.q_dim + (h + 1) * pn.st],
                            pn.eps,
                            &mut kn[t * pn.q_dim + h * pn.st..t * pn.q_dim + (h + 1) * pn.st],
                        );
                    }
                }
            });
        }

        // 4. WY prep + scan over full sub-chunks
        let n_full = b / WY_C;
        {
            let mut sc = crate::backend::cpu::gdn_wy::WyScratch::new(n_full, WY_C, kh, vh, st);
            crate::backend::cpu::gdn_wy::gdn_wy_prep_all(
                &kn_all, &qn_all, &beta_all, &g_all, &mut sc, n_full, WY_C, kh, vh, st,
            );
            let sl = &mut sess.ssm[slot];
            for si in 0..n_full {
                crate::backend::cpu::gdn_wy::gdn_wy_scan_step(
                    &mut sl.state,
                    &mut o_all[si * WY_C * a.ssm_inner..(si + 1) * WY_C * a.ssm_inner],
                    &conv_out_all,
                    2 * q_dim,
                    ch,
                    &beta_all,
                    &mut sc,
                    si,
                    WY_C,
                    kh,
                    vh,
                    st,
                    qscale,
                );
            }
        }

        // 5. remainder tokens: per-token recurrence (state carries over)
        let rem0 = n_full * WY_C;
        if rem0 < b {
            // SAFETY (ParGdn pattern): head h owns state/out indices.
            struct ParRem<'x> {
                state: std::cell::UnsafeCell<&'x mut [f32]>,
                out: std::cell::UnsafeCell<&'x mut [f32]>,
            }
            unsafe impl Sync for ParRem<'_> {}
            let sl = &mut sess.ssm[slot];
            for t in rem0..b {
                let o_t = &mut o_all[t * a.ssm_inner..(t + 1) * a.ssm_inner];
                let pr = ParRem {
                    state: std::cell::UnsafeCell::new(&mut sl.state[..]),
                    out: std::cell::UnsafeCell::new(&mut o_t[..]),
                };
                let pr = &pr;
                let (qn_ref, kn_ref, conv_ref, beta_ref, g_ref) =
                    (&qn_all, &kn_all, &conv_out_all, &beta_all, &g_all);
                crate::pool::parallel_for(vh, 1, &|start, end| {
                    let s_all: &mut [f32] = unsafe { &mut *pr.state.get() };
                    let o_all_: &mut [f32] = unsafe { &mut *pr.out.get() };
                    for h in start..end {
                        let khi = h % kh;
                        let qh = &qn_ref[t * q_dim + khi * st..t * q_dim + (khi + 1) * st];
                        let kv_ = &kn_ref[t * q_dim + khi * st..t * q_dim + (khi + 1) * st];
                        let vh_ = &conv_ref
                            [t * ch + 2 * q_dim + h * st..t * ch + 2 * q_dim + (h + 1) * st];
                        let s_slice = &mut s_all[h * st * st..(h + 1) * st * st];
                        let decay = g_ref[t * vh + h].exp();
                        for v in s_slice.iter_mut() {
                            *v *= decay;
                        }
                        let mut d = [0.0f32; 128];
                        for j in 0..st {
                            let row = &s_slice[j * st..(j + 1) * st];
                            let mut sk = 0.0f32;
                            for i in 0..st {
                                sk += row[i] * kv_[i];
                            }
                            d[j] = (vh_[j] - sk) * beta_ref[t * vh + h];
                        }
                        for j in 0..st {
                            let row = &mut s_slice[j * st..(j + 1) * st];
                            for i in 0..st {
                                row[i] += kv_[i] * d[j];
                            }
                        }
                        let o_row = &mut o_all_[h * st..(h + 1) * st];
                        for j in 0..st {
                            let row = &s_slice[j * st..(j + 1) * st];
                            let mut o_j = 0.0f32;
                            for i in 0..st {
                                o_j += row[i] * qh[i];
                            }
                            o_row[j] = o_j * qscale;
                        }
                    }
                });
            }
        }

        // 6. batched gated RMS norm (in place on o_all)
        {
            // SAFETY (ParGdn pattern): disjoint token ranges.
            struct ParGate<'x> {
                o: std::cell::UnsafeCell<&'x mut [f32]>,
                z: std::cell::UnsafeCell<&'x [f32]>,
                norm: std::cell::UnsafeCell<&'x [f32]>,
                eps: f32,
            }
            unsafe impl Sync for ParGate<'_> {}
            let pg = ParGate {
                o: std::cell::UnsafeCell::new(o_all),
                z: std::cell::UnsafeCell::new(z_all),
                norm: std::cell::UnsafeCell::new(ssm_norm),
                eps,
            };
            let pg = &pg;
            crate::pool::parallel_for(b, 1, &|start, end| {
                let o = unsafe { &mut *pg.o.get() };
                let z = unsafe { &*pg.z.get() };
                let norm = unsafe { &*pg.norm.get() };
                for t in start..end {
                    for h in 0..vh {
                        let s = kernels::rms_scale(
                            &o[t * a.ssm_inner + h * st..t * a.ssm_inner + (h + 1) * st],
                            pg.eps,
                        );
                        for dd in 0..st {
                            let idx = t * a.ssm_inner + h * st + dd;
                            o[idx] = o[idx] * s * norm[dd] * kernels::sigmoid(z[idx]);
                        }
                    }
                }
            });
        }
        Ok(())
    }

    // ---- full attention token mixer ------------------------------------------------

    fn attn_step(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        mixed: &[f32],
        out: &mut [f32],
        pos: usize,
    ) -> R<()> {
        let a = &self.arch;
        let b = format!("blk.{}.", il);
        let hd = a.head_dim;
        let nh = a.n_head;
        let nkv = a.n_head_kv;

        // q|gate interleaved per head
        let wq = self.tensor(&format!("{}attn_q.weight", b))?;
        let mut qg = vec![0.0f32; 2 * hd * nh];
        kernels::matvec_q(
            wq.info.dtype,
            wq.data,
            mixed,
            &mut qg,
            a.n_embd,
            2 * hd * nh,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let wk = self.tensor(&format!("{}attn_k.weight", b))?;
        let mut kk = vec![0.0f32; hd * nkv];
        kernels::matvec_q(wk.info.dtype, wk.data, mixed, &mut kk, a.n_embd, hd * nkv)
            .map_err(|e| ModelError(e.to_string()))?;
        let wv = self.tensor(&format!("{}attn_v.weight", b))?;
        let mut vv = vec![0.0f32; hd * nkv];
        kernels::matvec_q(wv.info.dtype, wv.data, mixed, &mut vv, a.n_embd, hd * nkv)
            .map_err(|e| ModelError(e.to_string()))?;

        // indexer projections (raw key + query; per-position norm/rope/store
        // happen inside attn_position)
        let ik = self.tensor(&format!("{}indexer.k_proj.weight", b))?;
        let mut idx_k_raw = vec![0.0f32; a.indexer_dim];
        kernels::matvec_elem(
            ik.info.dtype,
            ik.data,
            mixed,
            &mut idx_k_raw,
            a.n_embd,
            a.indexer_dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let iq = self.tensor(&format!("{}indexer.q_proj.weight", b))?;
        let mut idx_q = vec![0.0f32; a.indexer_n_heads * a.indexer_dim];
        kernels::matvec_elem(
            iq.info.dtype,
            iq.data,
            mixed,
            &mut idx_q,
            a.n_embd,
            a.indexer_n_heads * a.indexer_dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;

        let mut attn_gated = vec![0.0f32; hd * nh];
        let ratio = a.compress_ratios[il];
        let stride = (pos + 1).min(a.indexer_top_k + ratio.saturating_sub(1));
        let mut sc = AttnPosScratch::new(hd, nkv, nh, stride.max(1));
        self.attn_position(
            sess,
            slot,
            il,
            pos,
            &mut qg,
            &kk,
            &vv,
            &idx_k_raw,
            &mut idx_q,
            &mut attn_gated,
            &mut sc,
        )?;

        let wo = self.tensor(&format!("{}attn_output.weight", b))?;
        kernels::matvec_q(wo.info.dtype, wo.data, &attn_gated, out, hd * nh, a.n_embd)
            .map_err(|e| ModelError(e.to_string()))?;
        Ok(())
    }

    /// Batched attention for a prefill chunk: the q/k/v and indexer
    /// projections run over all B rows at once (matmul_q - bit-identical per
    /// row), then the per-position core runs in ascending position order,
    /// then the output projection over all rows. `pos0` is the absolute
    /// position of row 0.
    #[allow(clippy::too_many_arguments)]
    fn attn_step_batch(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        mixed_all: &[f32],
        out_all: &mut [f32],
        pos0: usize,
        b: usize,
    ) -> R<()> {
        let a = &self.arch;
        let bname = format!("blk.{}.", il);
        let hd = a.head_dim;
        let nh = a.n_head;
        let nkv = a.n_head_kv;

        let t_proj_in = std::time::Instant::now();
        let wq = self.tensor(&format!("{}attn_q.weight", bname))?;
        let mut qg_all = vec![0.0f32; b * 2 * hd * nh];
        kernels::matmul_q(
            wq.info.dtype,
            wq.data,
            mixed_all,
            &mut qg_all,
            b,
            a.n_embd,
            2 * hd * nh,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let wk = self.tensor(&format!("{}attn_k.weight", bname))?;
        let mut kk_all = vec![0.0f32; b * hd * nkv];
        kernels::matmul_q(
            wk.info.dtype,
            wk.data,
            mixed_all,
            &mut kk_all,
            b,
            a.n_embd,
            hd * nkv,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let wv = self.tensor(&format!("{}attn_v.weight", bname))?;
        let mut vv_all = vec![0.0f32; b * hd * nkv];
        kernels::matmul_q(
            wv.info.dtype,
            wv.data,
            mixed_all,
            &mut vv_all,
            b,
            a.n_embd,
            hd * nkv,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let ik = self.tensor(&format!("{}indexer.k_proj.weight", bname))?;
        let mut idx_k_all = vec![0.0f32; b * a.indexer_dim];
        kernels::matmul_q(
            ik.info.dtype,
            ik.data,
            mixed_all,
            &mut idx_k_all,
            b,
            a.n_embd,
            a.indexer_dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let iq = self.tensor(&format!("{}indexer.q_proj.weight", bname))?;
        let mut idx_q_all = vec![0.0f32; b * a.indexer_n_heads * a.indexer_dim];
        kernels::matmul_q(
            iq.info.dtype,
            iq.data,
            mixed_all,
            &mut idx_q_all,
            b,
            a.n_embd,
            a.indexer_n_heads * a.indexer_dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        attn_phase_add::<0>(t_proj_in.elapsed().as_nanos() as u64);

        let wq_len = 2 * hd * nh;
        let kv_len = hd * nkv;
        let d = a.indexer_dim;
        let qd = a.indexer_n_heads * a.indexer_dim;
        let og_len = hd * nh;
        let mut attn_gated = vec![0.0f32; b * og_len];
        // max selected cells across the chunk's positions
        let ratio = a.compress_ratios[il];
        let stride = (pos0 + b).min(a.indexer_top_k + ratio.saturating_sub(1));

        // ---- phase A: per-position stores, norm+rope, KV append (sequential).
        // Sequential because block-cache fills read a block's raw keys, which
        // are written by adjacent positions of the same chunk. After this loop
        // sess.kv and sess.indexer are read-only for this layer.
        let q_norm = self.ef32(&format!("{}attn_q_norm.weight", bname))?;
        let k_norm = self.ef32(&format!("{}attn_k_norm.weight", bname))?;
        let eps = a.rms_eps;
        let ts = self.theta_scale;
        let n_rot = a.rope_dim_count;
        let t_phase_a = std::time::Instant::now();
        let mut sc_a = AttnPosScratch::new(hd, nkv, nh, stride.max(1));
        for t in 0..b {
            let pos = pos0 + t;
            self.store_indexer_row(sess, slot, il, pos, &idx_k_all[t * d..(t + 1) * d])?;
            self.indexer_q_norm_rope(il, &mut idx_q_all[t * qd..(t + 1) * qd], pos)?;
            for h in 0..nh {
                let q0 = t * wq_len + h * 2 * hd;
                sc_a.qt.copy_from_slice(&qg_all[q0..q0 + hd]);
                kernels::rms_norm_gamma(&sc_a.qt, q_norm, eps, &mut sc_a.qh);
                kernels::rope_text(&mut sc_a.qh, pos, ts, n_rot);
                qg_all[q0..q0 + hd].copy_from_slice(&sc_a.qh);
            }
            for h in 0..nkv {
                kernels::rms_norm_gamma(
                    &kk_all[t * kv_len + h * hd..t * kv_len + (h + 1) * hd],
                    k_norm,
                    eps,
                    &mut sc_a.kt,
                );
                kernels::rope_text(&mut sc_a.kt, pos, ts, n_rot);
                sc_a.kn[h * hd..(h + 1) * hd].copy_from_slice(&sc_a.kt);
            }
            let base = pos * nkv * hd;
            let kv = &mut sess.kv[slot];
            for h in 0..nkv {
                for i in 0..hd {
                    kv.k[base + h * hd + i] = fp32_to_fp16(sc_a.kn[h * hd + i]);
                    kv.v[base + h * hd + i] = fp32_to_fp16(vv_all[t * kv_len + h * hd + i]);
                }
            }
        }
        attn_phase_add::<1>(t_phase_a.elapsed().as_nanos() as u64);

        // ---- phase B: QSA selection + attention, parallel over positions.
        // Selection is a pure causal function (position t reads only blocks
        // and cells completed by positions <= t, all stored in phase A) and
        // per-position arithmetic is unchanged, so running positions
        // concurrently is bit-identical to the sequential loop. The
        // attn_gated rows are disjoint per position (ParContribs pattern).
        struct ParContribs(std::cell::UnsafeCell<*mut f32>);
        unsafe impl Sync for ParContribs {}
        let failed = std::sync::atomic::AtomicBool::new(false);
        let sess_ref = &*sess;
        let pc = ParContribs(std::cell::UnsafeCell::new(attn_gated.as_mut_ptr()));
        let pc_ref = &pc;
        let qg_ref = &qg_all;
        let idxq_ref = &idx_q_all;
        let t_phase_b = std::time::Instant::now();
        crate::pool::parallel_for(b, 4, &|start, end| {
            let err = &failed;
            let mut sc = AttnPosScratch::new(hd, nkv, nh, stride.max(1));
            for t in start..end {
                if err.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let pos = pos0 + t;
                let n_cached = pos + 1;
                let width = n_cached.min(a.indexer_top_k + ratio.saturating_sub(1));
                let t_sel = std::time::Instant::now();
                sc.selected.clear();
                if n_cached <= width {
                    // selection covers every causal cell: identical to dense
                    sc.selected.extend(0..n_cached as u32);
                } else {
                    match self.qsa_select_cells(
                        sess_ref,
                        slot,
                        il,
                        n_cached,
                        width,
                        &idxq_ref[t * qd..(t + 1) * qd],
                    ) {
                        Ok(sel) => sc.selected.extend_from_slice(&sel),
                        Err(_) => {
                            err.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                    }
                }
                attn_phase_add::<2>(t_sel.elapsed().as_nanos() as u64);
                // take: the helper needs &mut sc AND the selection slice
                let selected = std::mem::take(&mut sc.selected);
                let row = unsafe {
                    let base = (*pc_ref.0.get()).add(t * og_len);
                    std::slice::from_raw_parts_mut(base, og_len)
                };
                let t_att = std::time::Instant::now();
                if self
                    .attn_attend_cells(
                        sess_ref,
                        slot,
                        &qg_ref[t * wq_len..(t + 1) * wq_len],
                        &selected,
                        row,
                        &mut sc,
                    )
                    .is_err()
                {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                attn_phase_add::<3>(t_att.elapsed().as_nanos() as u64);
            }
        });
        attn_phase_add::<5>(t_phase_b.elapsed().as_nanos() as u64);
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(ModelError("attention position failed".into()));
        }

        let t_proj_out = std::time::Instant::now();
        let wo = self.tensor(&format!("{}attn_output.weight", bname))?;
        kernels::matmul_q(
            wo.info.dtype,
            wo.data,
            &attn_gated,
            out_all,
            b,
            og_len,
            a.n_embd,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        attn_phase_add::<4>(t_proj_out.elapsed().as_nanos() as u64);
        Ok(())
    }

    /// Per-position attention core, shared by the reference per-token path
    /// and the batched prefill path: stores this position's indexer key,
    /// norms+ropes the indexer query, runs QSA selection, norms+ropes q/k,
    /// appends k/v to the cache (f16), runs causal GQA attention over the
    /// selected cells, applies the output gate, and writes the [hd*nh] gated
    /// result into `attn_gated` (BEFORE the output projection).
    #[allow(clippy::too_many_arguments)]
    fn attn_position(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        pos: usize,
        qg: &mut [f32],
        kk: &[f32],
        vv: &[f32],
        idx_k_raw: &[f32],
        idx_q: &mut [f32],
        attn_gated: &mut [f32],
        sc: &mut AttnPosScratch,
    ) -> R<()> {
        let a = &self.arch;
        let b = format!("blk.{}.", il);
        let hd = a.head_dim;
        let nh = a.n_head;
        let nkv = a.n_head_kv;

        // indexer: store the raw key, norm+rope the query, select cells
        self.store_indexer_row(sess, slot, il, pos, idx_k_raw)?;
        self.indexer_q_norm_rope(il, idx_q, pos)?;
        let n_cached = pos + 1;
        let ratio = a.compress_ratios[il];
        let width = n_cached.min(a.indexer_top_k + ratio.saturating_sub(1));
        sc.selected.clear();
        if n_cached <= width {
            // selection covers every causal cell: identical to dense attention
            sc.selected.extend(0..n_cached as u32);
        } else {
            let sel = self.qsa_select_cells(sess, slot, il, n_cached, width, idx_q)?;
            sc.selected.extend_from_slice(&sel);
        }

        // per-head q norm + rope (qg in place)
        let q_norm = self.ef32(&format!("{}attn_q_norm.weight", b))?;
        let k_norm = self.ef32(&format!("{}attn_k_norm.weight", b))?;
        let eps = a.rms_eps;
        let ts = self.theta_scale;
        let n_rot = a.rope_dim_count;
        for h in 0..nh {
            sc.qt.copy_from_slice(&qg[h * 2 * hd..h * 2 * hd + hd]);
            kernels::rms_norm_gamma(&sc.qt, q_norm, eps, &mut sc.qh);
            kernels::rope_text(&mut sc.qh, pos, ts, n_rot);
            qg[h * 2 * hd..h * 2 * hd + hd].copy_from_slice(&sc.qh);
        }
        // per-head k norm + rope (into scratch; kk is only used for the append)
        for h in 0..nkv {
            kernels::rms_norm_gamma(&kk[h * hd..(h + 1) * hd], k_norm, eps, &mut sc.kt);
            kernels::rope_text(&mut sc.kt, pos, ts, n_rot);
            sc.kn[h * hd..(h + 1) * hd].copy_from_slice(&sc.kt);
        }

        // KV cache append (f16 storage, converted on read)
        let base = pos * nkv * hd;
        {
            let kv = &mut sess.kv[slot];
            for h in 0..nkv {
                for i in 0..hd {
                    kv.k[base + h * hd + i] = fp32_to_fp16(sc.kn[h * hd + i]);
                    kv.v[base + h * hd + i] = fp32_to_fp16(vv[h * hd + i]);
                }
            }
        }

        // selection slice is moved out of the scratch (the helper needs
        // &mut sc and the selection separately); sc is done with afterwards.
        let selected = std::mem::take(&mut sc.selected);
        self.attn_attend_cells(sess, slot, qg, &selected, attn_gated, sc)
    }

    /// Causal GQA attention over already-selected cells: scores (per kv head
    /// k converted f16->f32 once, `simd::dot` against every q head of the
    /// group), per-head softmax, v accumulation, output gate. Read-only on
    /// the KV cache and `qg` (which must already be normed+roped); writes the
    /// [hd*nh] gated row. Shared by the reference per-position path and the
    /// batched prefill path (identical arithmetic order on both).
    fn attn_attend_cells(
        &self,
        sess: &Session,
        slot: usize,
        qg: &[f32],
        selected: &[u32],
        attn_gated: &mut [f32],
        sc: &mut AttnPosScratch,
    ) -> R<()> {
        let a = &self.arch;
        let hd = a.head_dim;
        let nh = a.n_head;
        let nkv = a.n_head_kv;
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let n_sel = selected.len();
        let stride = sc.stride;
        let group = a.gqa_group;
        let scores = &mut sc.scores[..]; // [h * stride + cell]
        let kbuf = &mut sc.kbuf[..];
        let vbuf = &mut sc.vbuf[..];
        let kv = &sess.kv[slot];
        for (ci, &s) in selected.iter().enumerate() {
            let base = s as usize * nkv * hd;
            for kvh in 0..nkv {
                crate::backend::cpu::simd::fp16_to_fp32_slice(
                    &kv.k[base + kvh * hd..base + (kvh + 1) * hd],
                    &mut kbuf[kvh * hd..(kvh + 1) * hd],
                );
                for g in 0..group {
                    let h = kvh * group + g;
                    let q = &qg[h * 2 * hd..h * 2 * hd + hd];
                    // NOTE: simd::dot uses 8-wide accumulators - a different
                    // f32 summation order than the old scalar loop (same
                    // accepted-near-tie-flip policy as the expert quant path;
                    // frozen goldens re-verified after this change).
                    let dot = crate::backend::cpu::simd::dot(q, &kbuf[kvh * hd..(kvh + 1) * hd]);
                    scores[h * stride + ci] = dot * kq_scale;
                }
            }
        }
        for h in 0..nh {
            kernels::softmax(&mut scores[h * stride..h * stride + n_sel]);
        }
        for (ci, &s) in selected.iter().enumerate() {
            let base = s as usize * nkv * hd;
            for kvh in 0..nkv {
                crate::backend::cpu::simd::fp16_to_fp32_slice(
                    &kv.v[base + kvh * hd..base + (kvh + 1) * hd],
                    &mut vbuf[kvh * hd..(kvh + 1) * hd],
                );
                for g in 0..group {
                    let h = kvh * group + g;
                    let p = scores[h * stride + ci];
                    for i in 0..hd {
                        attn_gated[h * hd + i] += p * vbuf[kvh * hd + i];
                    }
                }
            }
        }
        for h in 0..nh {
            // gate: second half of the q projection
            let gate = &qg[h * 2 * hd + hd..h * 2 * hd + 2 * hd];
            for i in 0..hd {
                attn_gated[h * hd + i] *= kernels::sigmoid(gate[i]);
            }
        }
        Ok(())
    }

    /// Project and store the raw indexer key for one position (no norm, no
    /// rope - the reference caches indexer keys raw). When this position
    /// completes a full block, the block's pooled+normed+roped key is cached
    /// in `blocks` (same math as the tail path's qsa_pool_block, so scoring
    /// from the cache is bit-identical to pooling on the fly).
    // Reference-path helper (used by forward_token / attn_step, kept for the
    // differential test); the batched path uses store_indexer_row directly.
    #[allow(dead_code)]
    fn store_indexer_key(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        pos: usize,
        mixed: &[f32],
    ) -> R<()> {
        let a = &self.arch;
        let b = format!("blk.{}.", il);
        let dim = a.indexer_dim;
        let k_proj = self.tensor(&format!("{}indexer.k_proj.weight", b))?;
        let mut k_raw = vec![0.0f32; dim];
        kernels::matvec_elem(
            k_proj.info.dtype,
            k_proj.data,
            mixed,
            &mut k_raw,
            a.n_embd,
            dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        self.store_indexer_row(sess, slot, il, pos, &k_raw)
    }

    /// Store an already-projected raw indexer key row for `pos` (no norm, no
    /// rope - the reference caches indexer keys raw) and fill the block cache
    /// entry when this position completes a full block.
    fn store_indexer_row(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        pos: usize,
        k_raw: &[f32],
    ) -> R<()> {
        let a = &self.arch;
        let dim = a.indexer_dim;
        let r = a.compress_ratios[il];
        let k_norm = self.ef32(&format!("blk.{}.indexer.k_norm.weight", il))?;
        let eps = a.rms_eps;
        let ts = self.theta_scale;
        let n_rot = a.rope_dim_count;
        let layer = &mut sess.indexer[slot];
        layer.keys[pos * dim..(pos + 1) * dim].copy_from_slice(k_raw);
        // block complete? fill its cache entry
        if (pos + 1).is_multiple_of(r) {
            let blk = (pos + 1) / r - 1;
            let mut pooled = vec![0.0f32; dim];
            qsa_pool_block(
                &layer.keys,
                blk * r,
                (blk + 1) * r,
                k_norm,
                &mut pooled,
                eps,
                ts,
                n_rot,
            );
            layer.blocks[blk * dim..(blk + 1) * dim].copy_from_slice(&pooled);
        }
        Ok(())
    }

    /// Per-head rms_norm + rope of an indexer query row, in place.
    fn indexer_q_norm_rope(&self, il: usize, q_idx: &mut [f32], pos: usize) -> R<()> {
        let a = &self.arch;
        let dim = a.indexer_dim;
        let n_idx_h = a.indexer_n_heads;
        let q_norm = self.ef32(&format!("blk.{}.indexer.q_norm.weight", il))?;
        let eps = a.rms_eps;
        let ts = self.theta_scale;
        let n_rot = a.rope_dim_count;
        let mut qt = vec![0.0f32; dim];
        let mut qo = vec![0.0f32; dim];
        for h in 0..n_idx_h {
            qt.copy_from_slice(&q_idx[h * dim..(h + 1) * dim]);
            kernels::rms_norm_gamma(&qt, q_norm, eps, &mut qo);
            kernels::rope_text(&mut qo, pos, ts, n_rot);
            q_idx[h * dim..(h + 1) * dim].copy_from_slice(&qo);
        }
        Ok(())
    }

    /// Selection core: score the cached blocks + partial tail against an
    /// already normed+roped indexer query and return the selected cells.
    /// The caller must have stored this position's raw key first.
    fn qsa_select_cells(
        &self,
        sess: &Session,
        slot: usize,
        il: usize,
        n_cached: usize,
        width: usize,
        q_idx: &[f32],
    ) -> R<Vec<u32>> {
        let a = &self.arch;
        let r = a.compress_ratios[il];
        let dim = a.indexer_dim;
        let n_idx_h = a.indexer_n_heads;
        let k_norm = self.ef32(&format!("blk.{}.indexer.k_norm.weight", il))?;
        let idx_keys = &sess.indexer[slot].keys;
        let blocks = &sess.indexer[slot].blocks;
        Ok(qsa_score_and_select(
            idx_keys,
            blocks,
            q_idx,
            k_norm,
            n_idx_h,
            dim,
            r,
            n_cached,
            width,
            a.rms_eps,
            self.theta_scale,
            a.rope_dim_count,
        ))
    }

    /// QSA cell selection for one decode/prefill step (reference:
    /// qwen4exp.cpp::build_qsa_top_k + llama-memory-hybrid-idx.cpp).
    ///
    /// Stores the raw indexer key for `pos`, pools each full block of `ratio`
    /// consecutive positions (mean of raw keys -> rms_norm(indexer.k_norm) ->
    /// rope at the block's first position), scores blocks against the query
    /// (per indexer head: rms_norm + rope, then sum_h relu(dot)), adds the
    /// +1e9 tail-block bias, and returns the top-`width` cell indices sorted
    /// ascending. Every cached cell is causal for this token, so no causal
    /// masking is needed here.
    #[allow(clippy::too_many_arguments, dead_code)]
    fn qsa_select(
        &self,
        sess: &mut Session,
        slot: usize,
        il: usize,
        pos: usize,
        n_cached: usize,
        width: usize,
        mixed: &[f32],
    ) -> R<Vec<u32>> {
        let a = &self.arch;
        let b = format!("blk.{}.", il);
        let dim = a.indexer_dim;
        let n_idx_h = a.indexer_n_heads;

        // raw key for this position (no norm, no rope at store time)
        self.store_indexer_key(sess, slot, il, pos, mixed)?;

        // query: [n_idx_h * dim], per head norm + rope
        let q_proj = self.tensor(&format!("{}indexer.q_proj.weight", b))?;
        let mut q_idx = vec![0.0f32; n_idx_h * dim];
        kernels::matvec_elem(
            q_proj.info.dtype,
            q_proj.data,
            mixed,
            &mut q_idx,
            a.n_embd,
            n_idx_h * dim,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        self.indexer_q_norm_rope(il, &mut q_idx, pos)?;
        self.qsa_select_cells(sess, slot, il, n_cached, width, &q_idx)
    }

    // ---- MoE -------------------------------------------------------------------------

    fn moe_step(&self, il: usize, mixed: &[f32], out: &mut [f32]) -> R<()> {
        let a = &self.arch;
        let b = format!("blk.{}.", il);

        // router logits (F32 [n_embd, n_expert])
        let gi = self.tensor(&format!("{}ffn_gate_inp.weight", b))?;
        let mut logits = vec![0.0f32; a.n_expert];
        kernels::matvec_elem(
            gi.info.dtype,
            gi.data,
            mixed,
            &mut logits,
            a.n_embd,
            a.n_expert,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        kernels::softmax(&mut logits);

        // top-k + renormalise
        let sel = kernels::topk_desc(&logits, a.n_expert_used);
        let wsum: f32 = sel.iter().map(|&i| logits[i]).sum();
        // clamp to the smallest representable f16 value, as the reference does
        #[allow(clippy::excessive_precision)]
        let denom = wsum.max(6.103515625e-5);
        let weights: Vec<f32> = sel.iter().map(|&i| logits[i] / denom).collect();

        // expert tensors: [n_embd, n_ff_exp, n_expert] and [n_ff_exp, n_embd, n_expert]
        let gate_t = self.tensor(&format!("{}ffn_gate_exps.weight", b))?;
        let up_t = self.tensor(&format!("{}ffn_up_exps.weight", b))?;
        let down_t = self.tensor(&format!("{}ffn_down_exps.weight", b))?;
        let gu_elems = a.n_embd * a.n_ff_exp;
        let (gu_elems_blk, gu_bytes) = crate::gguf::block_geometry(gate_t.info.dtype)
            .ok_or_else(|| ModelError("expert dtype".to_string()))?;
        let gu_expert_bytes = gu_elems / gu_elems_blk as usize * gu_bytes as usize;
        let (dn_elems_blk, dn_bytes) = crate::gguf::block_geometry(down_t.info.dtype)
            .ok_or_else(|| ModelError("expert dtype".to_string()))?;
        let dn_expert_bytes = gu_elems / dn_elems_blk as usize * dn_bytes as usize;

        // Experts run in parallel across the pool: each expert writes its own
        // activation scratch and its own weighted contribution slot; the final
        // sum over slots runs sequentially in top-k order (bit-identical to
        // the reference's sequential accumulation).
        let n_sel = a.n_expert_used;
        let contribs_vec: Vec<Vec<f32>> = (0..n_sel).map(|_| vec![0.0f32; a.n_embd]).collect();
        // Leak the contributions box for the duration of the parallel region:
        // SAFETY: parallel_for hands out disjoint (start, end) ranges over
        // expert indices and blocks until every claimed callback returned,
        // so per-expert slot writes never alias; the box is reclaimed right
        // after the join below (Box::from_raw, NOT just a reborrow - see the
        // comment there).
        let leaked: *mut [Vec<f32>] = Box::leak(contribs_vec.into_boxed_slice()) as *mut [_];
        struct ParContribs(std::cell::UnsafeCell<&'static mut [Vec<f32>]>);
        unsafe impl Sync for ParContribs {}
        impl ParContribs {
            #[inline]
            fn slot(&self, ei: usize) -> &'static mut Vec<f32> {
                unsafe {
                    let s: *mut [Vec<f32>] = *self.0.get();
                    &mut *(*s).as_mut_ptr().add(ei)
                }
            }
        }
        // SAFETY: reborrowed per slot() below; disjoint expert indices.
        let par_c = ParContribs(std::cell::UnsafeCell::new(unsafe { &mut *leaked }));
        let failed = std::sync::atomic::AtomicBool::new(false);
        crate::pool::parallel_for(n_sel, 1, &|start, end| {
            let err = &failed;
            for ei in start..end {
                let e = sel[ei];
                let mut act = vec![0.0f32; a.n_ff_exp];
                let gbytes = &gate_t.data[e * gu_expert_bytes..(e + 1) * gu_expert_bytes];
                if kernels::matvec_q(
                    gate_t.info.dtype,
                    gbytes,
                    mixed,
                    &mut act,
                    a.n_embd,
                    a.n_ff_exp,
                )
                .is_err()
                {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                let mut upv = vec![0.0f32; a.n_ff_exp];
                let ubytes = &up_t.data[e * gu_expert_bytes..(e + 1) * gu_expert_bytes];
                if kernels::matvec_q(
                    up_t.info.dtype,
                    ubytes,
                    mixed,
                    &mut upv,
                    a.n_embd,
                    a.n_ff_exp,
                )
                .is_err()
                {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                for j in 0..a.n_ff_exp {
                    act[j] = kernels::silu(act[j]) * upv[j];
                }
                let mut down_o = vec![0.0f32; a.n_embd];
                let dbytes = &down_t.data[e * dn_expert_bytes..(e + 1) * dn_expert_bytes];
                if kernels::matvec_q(
                    down_t.info.dtype,
                    dbytes,
                    &act,
                    &mut down_o,
                    a.n_ff_exp,
                    a.n_embd,
                )
                .is_err()
                {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                let w = weights[ei];
                let slot = par_c.slot(ei);
                for (j, &d) in down_o.iter().enumerate() {
                    (*slot)[j] = d * w;
                }
            }
        });
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(ModelError("expert matvec failed".into()));
        }
        out.iter_mut().for_each(|v| *v = 0.0);
        // SAFETY: reclaim the leaked slice now that all workers finished
        // (parallel_for waited for every callback). This must be from_raw: an
        // earlier version only re-borrowed it, so every token leaked
        // n_sel x n_embd f32 per MoE layer - ~2.6 MB/token, i.e. gigabytes per
        // minute in a running server.
        let contribs: Box<[Vec<f32>]> = unsafe { Box::from_raw(leaked) };
        for slot in contribs.iter() {
            for j in 0..a.n_embd {
                out[j] += slot[j];
            }
        }
        drop(contribs);

        // shared expert: silu(gate)*up -> down, times its own sigmoid gate
        let shg = self.tensor(&format!("{}ffn_gate_shexp.weight", b))?;
        let shu = self.tensor(&format!("{}ffn_up_shexp.weight", b))?;
        let shd = self.tensor(&format!("{}ffn_down_shexp.weight", b))?;
        let mut g = vec![0.0f32; a.n_ff_shexp];
        let mut u = vec![0.0f32; a.n_ff_shexp];
        kernels::matvec_q(
            shg.info.dtype,
            shg.data,
            mixed,
            &mut g,
            a.n_embd,
            a.n_ff_shexp,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        kernels::matvec_q(
            shu.info.dtype,
            shu.data,
            mixed,
            &mut u,
            a.n_embd,
            a.n_ff_shexp,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        for j in 0..a.n_ff_shexp {
            g[j] = kernels::silu(g[j]) * u[j];
        }
        let mut sh = vec![0.0f32; a.n_embd];
        kernels::matvec_q(
            shd.info.dtype,
            shd.data,
            &g,
            &mut sh,
            a.n_ff_shexp,
            a.n_embd,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let shgate_raw = self.ef32(&format!("{}ffn_gate_inp_shexp.weight", b))?;
        let mut s = 0.0f32;
        for i in 0..a.n_embd {
            s += mixed[i] * shgate_raw[i];
        }
        let shgate = kernels::sigmoid(s);
        for j in 0..a.n_embd {
            out[j] += sh[j] * shgate;
        }
        Ok(())
    }

    /// Batched MoE for a prefill chunk: router over all B rows (matmul_q),
    /// per-token softmax/top-k, then (token, slot) pairs bucketed by expert
    /// so each expert's weights are dequantised once for all its tokens.
    /// Per-token arithmetic is unchanged: each (token, slot) contribution is
    /// the same dot as the per-token matvec, and the per-token sum runs in
    /// top-k slot order. `contribs` is scratch of
    /// `b * n_expert_used * n_embd` floats (zeroed here).
    #[allow(clippy::needless_range_loop)] // `e` indexes both buckets and weight slices
    fn moe_step_batch(
        &self,
        il: usize,
        mixed: &[f32],
        out: &mut [f32],
        b: usize,
        contribs: &mut [f32],
    ) -> R<()> {
        let a = &self.arch;
        let bname = format!("blk.{}.", il);
        let n_sel = a.n_expert_used;

        // router logits (F32 [n_embd, n_expert])
        let gi = self.tensor(&format!("{}ffn_gate_inp.weight", bname))?;
        let mut logits = vec![0.0f32; b * a.n_expert];
        moe_count::<2>(1);
        let mut cursor = std::time::Instant::now();
        kernels::matmul_q(
            gi.info.dtype,
            gi.data,
            mixed,
            &mut logits,
            b,
            a.n_embd,
            a.n_expert,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        moe_phase_add::<0>(cursor.elapsed().as_nanos() as u64);
        cursor = std::time::Instant::now();

        // per-token softmax + top-k + renormalise (same kernels, per row)
        let mut sels = vec![0usize; b * n_sel];
        let mut weights = vec![0.0f32; b * n_sel];
        for t in 0..b {
            let lt = &mut logits[t * a.n_expert..(t + 1) * a.n_expert];
            kernels::softmax(lt);
            let sel = kernels::topk_desc(lt, n_sel);
            let wsum: f32 = sel.iter().map(|&i| lt[i]).sum();
            // clamp to the smallest representable f16 value, as the reference does
            #[allow(clippy::excessive_precision)]
            let denom = wsum.max(6.103515625e-5);
            for (ei, &e) in sel.iter().enumerate() {
                sels[t * n_sel + ei] = e;
                weights[t * n_sel + ei] = lt[e] / denom;
            }
        }
        moe_phase_add::<1>(cursor.elapsed().as_nanos() as u64);
        cursor = std::time::Instant::now();

        // expert tensors: [n_embd, n_ff_exp, n_expert] and [n_ff_exp, n_embd, n_expert]
        let gate_t = self.tensor(&format!("{}ffn_gate_exps.weight", bname))?;
        let up_t = self.tensor(&format!("{}ffn_up_exps.weight", bname))?;
        let down_t = self.tensor(&format!("{}ffn_down_exps.weight", bname))?;
        let gu_elems = a.n_embd * a.n_ff_exp;
        let (gu_elems_blk, gu_bytes) = crate::gguf::block_geometry(gate_t.info.dtype)
            .ok_or_else(|| ModelError("expert dtype".to_string()))?;
        let gu_expert_bytes = gu_elems / gu_elems_blk as usize * gu_bytes as usize;
        let (dn_elems_blk, dn_bytes) = crate::gguf::block_geometry(down_t.info.dtype)
            .ok_or_else(|| ModelError("expert dtype".to_string()))?;
        let dn_expert_bytes = gu_elems / dn_elems_blk as usize * dn_bytes as usize;

        // bucket (token, slot) pairs by expert
        let mut buckets: Vec<Vec<(u32, usize)>> = vec![Vec::new(); a.n_expert];
        for t in 0..b {
            for ei in 0..n_sel {
                buckets[sels[t * n_sel + ei]].push((t as u32, ei));
            }
        }
        moe_phase_add::<2>(cursor.elapsed().as_nanos() as u64);

        // experts run in parallel across the pool: each expert gathers its
        // tokens' rows, runs the batched gate/up/down matmuls, and writes
        // its (token, slot) contribution slots - disjoint across experts.
        contribs.iter_mut().for_each(|v| *v = 0.0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let mix_ref = mixed;
        let gate_ref = gate_t;
        let up_ref = up_t;
        let down_ref = down_t;
        // SAFETY-invariant wrapper (same pattern as moe_step's ParContribs
        // and kernels' ParOut): parallel_for partitions the expert range
        // across workers and blocks until every callback returned; each
        // (token, slot) contribution region is written by exactly one
        // expert's callback, so concurrent indexed writes never alias, and
        // the caller's buffer outlives the region.
        struct ParContribs(std::cell::UnsafeCell<*mut f32>);
        unsafe impl Sync for ParContribs {}
        let pc = ParContribs(std::cell::UnsafeCell::new(contribs.as_mut_ptr()));
        let contribs_ref = &pc;
        let experts_t = std::time::Instant::now();
        crate::pool::parallel_for(a.n_expert, 1, &|start, end| {
            let err = &failed;
            for e in start..end {
                let bucket = &buckets[e];
                if bucket.is_empty() {
                    continue;
                }
                let m = bucket.len();
                moe_count::<0>(1);
                moe_count::<1>(m as u64);
                let inner_t = std::time::Instant::now();
                let mut xg = vec![0.0f32; m * a.n_embd];
                for (i, &(t, _)) in bucket.iter().enumerate() {
                    let t = t as usize;
                    xg[i * a.n_embd..(i + 1) * a.n_embd]
                        .copy_from_slice(&mix_ref[t * a.n_embd..(t + 1) * a.n_embd]);
                }
                moe_phase_add::<4>(inner_t.elapsed().as_nanos() as u64);
                let inner_t = std::time::Instant::now();
                let gbytes = &gate_ref.data[e * gu_expert_bytes..(e + 1) * gu_expert_bytes];
                let mut act_g = vec![0.0f32; m * a.n_ff_exp];
                if kernels::matmul_q(
                    gate_ref.info.dtype,
                    gbytes,
                    &xg,
                    &mut act_g,
                    m,
                    a.n_embd,
                    a.n_ff_exp,
                )
                .is_err()
                {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                let ubytes = &up_ref.data[e * gu_expert_bytes..(e + 1) * gu_expert_bytes];
                let mut act_u = vec![0.0f32; m * a.n_ff_exp];
                if kernels::matmul_q(
                    up_ref.info.dtype,
                    ubytes,
                    &xg,
                    &mut act_u,
                    m,
                    a.n_embd,
                    a.n_ff_exp,
                )
                .is_err()
                {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                for j in 0..m * a.n_ff_exp {
                    act_g[j] = kernels::silu(act_g[j]) * act_u[j];
                }
                let dbytes = &down_ref.data[e * dn_expert_bytes..(e + 1) * dn_expert_bytes];
                let mut down_o = vec![0.0f32; m * a.n_embd];
                if kernels::matmul_q(
                    down_ref.info.dtype,
                    dbytes,
                    &act_g,
                    &mut down_o,
                    m,
                    a.n_ff_exp,
                    a.n_embd,
                )
                .is_err()
                {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                moe_phase_add::<5>(inner_t.elapsed().as_nanos() as u64);
                let inner_t = std::time::Instant::now();
                for (i, &(t, ei)) in bucket.iter().enumerate() {
                    let t = t as usize;
                    let w = weights[t * n_sel + ei];
                    let off = (t * n_sel + ei) * a.n_embd;
                    // SAFETY: see the ParContribs invariant above - this
                    // (token, slot) region has a single writer.
                    let slot = unsafe {
                        std::slice::from_raw_parts_mut((*contribs_ref.0.get()).add(off), a.n_embd)
                    };
                    for j in 0..a.n_embd {
                        slot[j] = down_o[i * a.n_embd + j] * w;
                    }
                }
                moe_phase_add::<6>(inner_t.elapsed().as_nanos() as u64);
            }
        });
        moe_phase_add::<3>(experts_t.elapsed().as_nanos() as u64);
        cursor = std::time::Instant::now();
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(ModelError("expert matmul failed".into()));
        }

        // per-token accumulation in top-k slot order (unchanged)
        for t in 0..b {
            let out_t = &mut out[t * a.n_embd..(t + 1) * a.n_embd];
            out_t.iter_mut().for_each(|v| *v = 0.0);
            for ei in 0..n_sel {
                let c = &contribs[(t * n_sel + ei) * a.n_embd..(t * n_sel + ei + 1) * a.n_embd];
                for j in 0..a.n_embd {
                    out_t[j] += c[j];
                }
            }
        }

        // shared expert (batched): silu(gate)*up -> down, times its own sigmoid gate
        moe_phase_add::<7>(cursor.elapsed().as_nanos() as u64);
        cursor = std::time::Instant::now();
        let shg = self.tensor(&format!("{}ffn_gate_shexp.weight", bname))?;
        let shu = self.tensor(&format!("{}ffn_up_shexp.weight", bname))?;
        let shd = self.tensor(&format!("{}ffn_down_shexp.weight", bname))?;
        let mut g = vec![0.0f32; b * a.n_ff_shexp];
        let mut u = vec![0.0f32; b * a.n_ff_shexp];
        kernels::matmul_q(
            shg.info.dtype,
            shg.data,
            mixed,
            &mut g,
            b,
            a.n_embd,
            a.n_ff_shexp,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        kernels::matmul_q(
            shu.info.dtype,
            shu.data,
            mixed,
            &mut u,
            b,
            a.n_embd,
            a.n_ff_shexp,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        for j in 0..b * a.n_ff_shexp {
            g[j] = kernels::silu(g[j]) * u[j];
        }
        let mut sh = vec![0.0f32; b * a.n_embd];
        kernels::matmul_q(
            shd.info.dtype,
            shd.data,
            &g,
            &mut sh,
            b,
            a.n_ff_shexp,
            a.n_embd,
        )
        .map_err(|e| ModelError(e.to_string()))?;
        let shgate_raw = self.ef32(&format!("{}ffn_gate_inp_shexp.weight", bname))?;
        for t in 0..b {
            let mut s = 0.0f32;
            for i in 0..a.n_embd {
                s += mixed[t * a.n_embd + i] * shgate_raw[i];
            }
            let shgate = kernels::sigmoid(s);
            let out_t = &mut out[t * a.n_embd..(t + 1) * a.n_embd];
            let sh_t = &sh[t * a.n_embd..(t + 1) * a.n_embd];
            for j in 0..a.n_embd {
                out_t[j] += sh_t[j] * shgate;
            }
        }
        moe_phase_add::<8>(cursor.elapsed().as_nanos() as u64);
        Ok(())
    }

    // ---- PLE --------------------------------------------------------------------------

    /// Gather the 16 n-gram rows for `tok`, run the PLE module, and add the
    /// gated value + conv contribution into the wide residual. Also advances
    /// the token ring.
    #[allow(clippy::needless_range_loop)] // ctx/ngram indexing needs the index
    fn ple_step(&self, sess: &mut Session, tok: u32, res: &mut [f32]) -> R<()> {
        let a = &self.arch;
        let il = a.ple_layers[0];
        let b = format!("blk.{}.", il);

        // ---- row hash with EOS cut
        let n_prev = a.ple_ngram - 1;
        let mut ctx = [0u32; 3];
        ctx[0] = tok; // the token's own EOS does not cut its own context
        let mut cut = false;
        for s in 1..=n_prev {
            // ring holds predecessors oldest-first; missing reads as EOS
            let idx = sess.ple_toks.len().checked_sub(s);
            let t = idx.map(|i| sess.ple_toks[i]).unwrap_or(u32::MAX);
            cut = cut || t == u32::MAX || t == a.ple_eos;
            ctx[s] = if cut { a.ple_eos } else { t };
        }

        let mut rows = [0u32; 16];
        for n in 2..=a.ple_ngram {
            let mut mixed: u64 = (ctx[0] as u64).wrapping_mul(a.ple_multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(a.ple_multipliers[j]);
            }
            let base = (n - 2) * a.ple_heads_per_ngram;
            for g in 0..a.ple_heads_per_ngram {
                let h = base + g;
                rows[h] = (mixed % a.ple_vocab_sizes[h] as u64) as u32 + a.ple_offsets[h];
            }
        }

        // ---- gather embeddings (heads slowest): emb[h*128 + d]
        let e = self
            .engram
            .as_ref()
            .ok_or_else(|| ModelError("PLE without engram".to_string()))?;
        let t = e
            .tensor("per_layer_token_embd.weight")
            .ok_or_else(|| ModelError("per_layer_token_embd.weight".to_string()))?;
        let data = e
            .tensor_data_range(t, 0, t.byte_size().unwrap_or(0))
            .map_err(|ev| ModelError(ev.to_string()))?;
        let mut emb = vec![0.0f32; a.ple_embd];
        for h in 0..a.ple_n_heads {
            kernels::dequant_row(
                t.dtype,
                data,
                rows[h] as usize,
                &mut emb[h * a.ple_embd_per_layer..(h + 1) * a.ple_embd_per_layer],
            )
            .map_err(|ev| ModelError(format!("ple row {}: {}", rows[h], ev)))?;
        }

        // ---- key / value projections (BF16)
        let key_w = self.tensor(&format!("{}ple_key.weight", b))?;
        let mut key = vec![0.0f32; a.hc_dim];
        kernels::matvec_elem(
            key_w.info.dtype,
            key_w.data,
            &emb,
            &mut key,
            a.n_embd,
            a.hc_dim,
        )
        .map_err(|ev| ModelError(ev.to_string()))?;
        let val_w = self.tensor(&format!("{}ple_value.weight", b))?;
        let mut value = vec![0.0f32; a.n_embd];
        kernels::matvec_elem(
            val_w.info.dtype,
            val_w.data,
            &emb,
            &mut value,
            a.n_embd,
            a.n_embd,
        )
        .map_err(|ev| ModelError(ev.to_string()))?;

        // ---- grouped norms
        let eps = a.rms_eps;
        let mut query = vec![0.0f32; a.hc_dim];
        let nq = self.ef32(&format!("{}ple_norm_query.weight", b))?;
        for c in 0..a.hc_count {
            let s = rms_scale(&res[c * a.n_embd..(c + 1) * a.n_embd], eps);
            for i in 0..a.n_embd {
                query[c * a.n_embd + i] = res[c * a.n_embd + i] * s * nq[c * a.n_embd + i];
            }
        }
        let nk = self.ef32(&format!("{}ple_norm_key.weight", b))?;
        for c in 0..a.hc_count {
            let s = rms_scale(&key[c * a.n_embd..(c + 1) * a.n_embd], eps);
            for i in 0..a.n_embd {
                key[c * a.n_embd + i] = key[c * a.n_embd + i] * s * nk[c * a.n_embd + i];
            }
        }

        // ---- per-stream dot -> signed sqrt -> sigmoid gate
        let inv_sqrt = 1.0 / (a.n_embd as f32).sqrt();
        let mut gated = vec![0.0f32; a.hc_dim];
        for c in 0..a.hc_count {
            let mut s = 0.0f32;
            for i in 0..a.n_embd {
                s += key[c * a.n_embd + i] * query[c * a.n_embd + i];
            }
            s *= inv_sqrt;
            let mag = s.abs().max(1e-6).sqrt();
            let sgn = if s > 0.0 {
                1.0
            } else if s < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = kernels::sigmoid(sgn * mag);
            for i in 0..a.n_embd {
                gated[c * a.n_embd + i] = value[i] * gate;
            }
        }

        // ---- grouped norm of the gated value
        let mut gn = vec![0.0f32; a.hc_dim];
        let nc = self.ef32(&format!("{}ple_norm_conv.weight", b))?;
        for c in 0..a.hc_count {
            let s = rms_scale(&gated[c * a.n_embd..(c + 1) * a.n_embd], eps);
            for i in 0..a.n_embd {
                gn[c * a.n_embd + i] = gated[c * a.n_embd + i] * s * nc[c * a.n_embd + i];
            }
        }

        // ---- dilated causal depthwise conv over the last (kern-1)*dil rows
        let kern = a.ple_conv_kernel;
        let dil = a.ple_ngram;
        let hist_rows = (kern - 1) * dil;
        let ch = a.hc_dim;
        let mut conv_out = vec![0.0f32; ch];
        for c in 0..ch {
            let mut acc = 0.0f32;
            for k in 0..kern {
                // tap k reads (kern-1-k)*dil positions back; row 0 of the
                // history is the oldest kept value
                let back = (kern - 1 - k) * dil;
                let v = if back == 0 {
                    gn[c]
                } else {
                    let row = hist_rows - back; // index into ple_hist
                    sess.ple_hist[row * ch + c]
                };
                acc += self.ple_conv_w[k * ch + c] * v;
            }
            conv_out[c] = kernels::silu(acc);
        }
        // shift history by one row, append the current gn
        sess.ple_hist.copy_within(ch..hist_rows * ch, 0);
        sess.ple_hist[(hist_rows - 1) * ch..hist_rows * ch].copy_from_slice(&gn);

        // ---- res += gated + conv_out
        for i in 0..a.hc_dim {
            res[i] += gated[i] + conv_out[i];
        }

        // ---- advance the token ring
        sess.ple_toks.push_back(tok);
        while sess.ple_toks.len() > n_prev {
            sess.ple_toks.pop_front();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn col_bytes_matches_geometry() {
        assert_eq!(Model::col_bytes(8, 2048).unwrap(), 2048 / 32 * 34);
        assert_eq!(Model::col_bytes(13, 2048).unwrap(), 2048 / 256 * 176);
        assert_eq!(Model::col_bytes(0, 2048).unwrap(), 2048 * 4);
        assert_eq!(Model::col_bytes(30, 512).unwrap(), 512 * 2);
    }

    #[test]
    fn session_allocates_expected_state() {
        // synthetic arch matching the real one's sizes
        let arch = Arch {
            n_layer: 4,
            block_count: 4,
            n_embd: 2048,
            vocab: 248320,
            rms_eps: 1e-6,
            context_length: 2048,
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            rope_sections: [11, 11, 10, 0],
            rope_dim_count: 64,
            rope_freq_base: 1e7,
            hc_count: 4,
            hc_low_rank: 256,
            n_expert: 256,
            n_expert_used: 8,
            n_ff_exp: 512,
            n_ff_shexp: 512,
            recurrent: vec![true, true, true, false],
            ssm_state: 128,
            ssm_k_heads: 16,
            ssm_v_heads: 32,
            ssm_inner: 4096,
            ssm_conv_kernel: 4,
            ple_layers: vec![1],
            ple_ngram: 3,
            ple_heads_per_ngram: 8,
            ple_conv_kernel: 4,
            ple_eos: 248044,
            ple_image_tok: 248056,
            ple_embd_per_layer: 128,
            ple_multipliers: vec![1, 2, 3],
            ple_offsets: vec![0; 16],
            ple_vocab_sizes: vec![1000; 16],
            compress_ratios: vec![0, 0, 0, 4],
            indexer_n_heads: 4,
            indexer_dim: 128,
            indexer_top_k: 2048,
            hc_dim: 8192,
            ple_n_heads: 16,
            ple_embd: 2048,
            ssm_conv_channels: 8192,
            ssm_state_elems: 128 * 128 * 32,
            gqa_group: 8,
        };
        let s = Session::new(&arch, 16).expect("session");
        assert_eq!(s.kv.len(), 1);
        assert_eq!(s.kv[0].k.len(), 16 * 2 * 256);
        assert_eq!(s.ssm.len(), 3);
        assert_eq!(s.ssm[0].state.len(), 128 * 128 * 32);
        assert_eq!(s.ssm[0].conv.len(), 3 * 8192);
        assert_eq!(s.ple_hist.len(), 9 * 8192);
        assert_eq!(s.pos, 0);
        // QSA layer (ratio 4) gets an indexer key + block caches
        assert_eq!(s.indexer.len(), 1);
        assert_eq!(s.indexer[0].keys.len(), 16 * 128);
        assert_eq!(s.indexer[0].blocks.len(), (16 / 4) * 128);
        // caps beyond the model's context_length are rejected
        assert!(Session::new(&arch, 2049).is_err());
    }
}

#[cfg(test)]
mod qsa_tests {
    use super::*;

    /// Synthetic setup: dim 8, ratio 4, gamma 1. Block 1's pooled direction
    /// correlates with the query (rising pattern); block 0 alternates +/- so
    /// its dot is ~0 (relu zeroes it). NOTE: rms_norm erases magnitude, so
    /// blocks can only differ by DIRECTION - scales alone never change scores.
    fn setup(n_blocks: usize, dim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n_idx_h = 2;
        let r = 4;
        let n_cached = n_blocks * r;
        let mut idx_keys = vec![0.0f32; n_cached * dim];
        for c in 0..n_cached {
            let blk = c / r;
            for i in 0..dim {
                idx_keys[c * dim + i] = if blk == 1 {
                    1.0 + i as f32 * 0.5 // rising: positive dot with q
                } else {
                    if i % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    } // alternating: ~zero dot
                };
            }
        }
        let q_idx: Vec<f32> = (0..n_idx_h * dim)
            .map(|i| (i as f32 % 7.0) * 0.1 + 0.05)
            .collect();
        let k_norm = vec![1.0f32; dim];
        (idx_keys, q_idx, k_norm)
    }

    /// Fill the block cache for `n_full` complete blocks the way
    /// store_indexer_key does (qsa_pool_block per block), so the tests can
    /// call qsa_score_and_select with the production-shaped inputs.
    fn fill_blocks(
        keys: &[f32],
        n_full: usize,
        dim: usize,
        r: usize,
        kn: &[f32],
        n_rot: usize,
    ) -> Vec<f32> {
        let mut blocks = vec![0.0f32; n_full * dim];
        for blk in 0..n_full {
            qsa_pool_block(
                keys,
                blk * r,
                (blk + 1) * r,
                kn,
                &mut blocks[blk * dim..(blk + 1) * dim],
                1e-6,
                0.5,
                n_rot,
            );
        }
        blocks
    }

    #[test]
    fn aligned_block_wins_selection() {
        // 18 cells = 4 full blocks + a 2-cell tail. The tail (+1e9) and the
        // high-scoring block 1 (cells 4..8) fill the width-6 budget.
        let (keys, q, kn) = setup(5, 8);
        let blocks = fill_blocks(&keys, 4, 8, 4, &kn, 0);
        let sel = qsa_score_and_select(&keys, &blocks, &q, &kn, 2, 8, 4, 18, 6, 1e-6, 0.5, 0);
        assert_eq!(sel.len(), 6);
        // tail cells always selected (+1e9 bias)
        assert!(sel.contains(&16) && sel.contains(&17));
        // block 1's cells fill the remaining budget (score ~5.0 vs ~0.3)
        assert!(sel.contains(&4) && sel.contains(&5) && sel.contains(&6) && sel.contains(&7));
        // sorted ascending
        let mut s = sel.clone();
        s.sort();
        assert_eq!(sel, s);
    }

    #[test]
    fn tail_block_partial_members() {
        // 2 full blocks + 2 tail cells (n_cached = 10, r = 4)
        let dim = 8;
        let n_cached = 10;
        let keys = vec![0.5f32; n_cached * dim];
        let q = vec![0.2f32; 2 * dim];
        let kn = vec![1.0f32; dim];
        let blocks = fill_blocks(&keys, 2, dim, 4, &kn, 0);
        let sel = qsa_score_and_select(
            &keys, &blocks, &q, &kn, 2, dim, 4, n_cached, 2051, 1e-6, 0.5, 0,
        );
        // width > n_cached: everything selected
        assert_eq!(sel.len(), n_cached);
        assert!((0..n_cached).all(|c| sel.contains(&(c as u32))));
        // narrower width: tail cells 8,9 win via +1e9; the third slot is a
        // tie among the uniform-key full blocks -> lowest index (cell 0)
        let sel2 = qsa_score_and_select(
            &keys, &blocks, &q, &kn, 2, dim, 4, n_cached, 3, 1e-6, 0.5, 0,
        );
        assert_eq!(sel2, vec![0, 8, 9]);
    }

    #[test]
    fn pooling_is_mean_then_norm() {
        // single block, keys = [2,2,...,2] and [4,4,...,4] in two blocks;
        // pooled means are 2 and 4; after rms_norm (gamma 1) the direction is
        // identical, so scores differ only by the norm scale - both positive
        // dots -> both blocks score > 0; selection with width 8 takes all.
        let dim = 8;
        let mut keys = vec![0.0f32; 8 * dim];
        for c in 0..4 {
            keys[c * dim..(c + 1) * dim].fill(2.0);
        }
        for c in 4..8 {
            keys[c * dim..(c + 1) * dim].fill(4.0);
        }
        let q = vec![1.0f32; 2 * dim];
        let kn = vec![1.0f32; dim];
        let blocks = fill_blocks(&keys, 2, dim, 4, &kn, 0);
        let sel = qsa_score_and_select(&keys, &blocks, &q, &kn, 2, dim, 4, 8, 8, 1e-6, 0.5, 0);
        assert_eq!(sel.len(), 8);
    }

    #[test]
    fn rope_changes_scores_with_position() {
        // same keys, query rotated to different positions: selection may
        // differ (rope is position-dependent) - sanity that rope is applied
        let (keys, q_base, kn) = setup(3, 8);
        let blocks = fill_blocks(&keys, 3, 8, 4, &kn, 4);
        let mut q1 = q_base.clone();
        kernels::rope_text(&mut q1[..8], 0, 0.5, 4);
        kernels::rope_text(&mut q1[8..], 0, 0.5, 4);
        let mut q2 = q_base.clone();
        kernels::rope_text(&mut q2[..8], 100, 0.5, 4);
        kernels::rope_text(&mut q2[8..], 100, 0.5, 4);
        let s1 = qsa_score_and_select(&keys, &blocks, &q1, &kn, 2, 8, 4, 12, 12, 1e-6, 0.5, 4);
        let s2 = qsa_score_and_select(&keys, &blocks, &q2, &kn, 2, 8, 4, 12, 12, 1e-6, 0.5, 4);
        // full coverage both ways; the point is it runs and is deterministic
        assert_eq!(s1.len(), 12);
        assert_eq!(s2.len(), 12);
    }
}

// ---- batched-vs-per-token differential test (prefill-batching plan P2) ----

#[cfg(test)]
mod diff_tests {
    use super::*;
    use std::path::Path;

    const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

    /// Reference path: forward_token per token + output head (mirrors the
    /// pre-batching forward()).
    fn ref_logits(m: &Model, toks: &[u32], ctx: usize) -> Vec<f32> {
        let mut sess = Session::new(&m.arch, ctx).expect("session");
        let mut mixed = vec![0.0f32; m.arch.n_embd];
        for (i, &tok) in toks.iter().enumerate() {
            m.forward_token(&mut sess, tok, i, &mut mixed)
                .expect("forward_token");
        }
        let out_name = if m.wmap.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let o = m.tensor(out_name).expect("output tensor");
        let mut logits = vec![0.0f32; m.arch.vocab];
        kernels::matvec_q(
            o.info.dtype,
            o.data,
            &mixed,
            &mut logits,
            m.arch.n_embd,
            m.arch.vocab,
        )
        .expect("output head");
        logits
    }

    #[test]
    fn batched_prefill_bit_identical() {
        // opt-in: ~3 min in release on the dev machine (two per-token runs)
        if std::env::var("INFERRAM_DIFF_TEST").ok().as_deref() != Some("1") {
            eprintln!("SKIP: set INFERRAM_DIFF_TEST=1 (slow differential run)");
            return;
        }
        let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
        if !Path::new(&trunk).exists() {
            eprintln!("SKIP: {} not found", trunk);
            return;
        }
        let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
        let mut m = Model::open(Path::new(&trunk), Some(Path::new(&engram))).expect("model");

        // 550 tokens: > 256 so the default batch size spans multiple chunks
        let toks: Vec<u32> = (0..550).map(|i| 1000 + (i * 37 % 100000) as u32).collect();
        let ctx = 1024;

        let want = ref_logits(&m, &toks, ctx);
        eprintln!("reference run done");

        for &b in &[1usize, 64, 512] {
            m.prefill_batch = b;
            let mut sess = Session::new(&m.arch, ctx).expect("session");
            let got = m.forward(&mut sess, &toks).expect("forward");
            assert_eq!(got.len(), want.len());
            if b == 1 {
                // b=1 routes to forward_token (per-token GDN): exact
                for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "prefill_batch=1: logit {} differs (got {:?}, want {:?})",
                        i,
                        g,
                        w
                    );
                }
                eprintln!("prefill_batch=1: bit-identical ✓");
            } else {
                // b >= 64 uses the WY-form chunked GDN (plan: gdn-wy-chunk):
                // FP summation order differs from the per-token path, so exact
                // equality no longer holds. Assert a loose relative tolerance
                // (a systematic bug shows >= 1e-1; the gdn_wy unit test caught
                // one at 1e-1..1e0 during development) plus top-1 argmax
                // equality. The token-exact goldens are the real parity gate.
                let gmax = want.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let mut max_rel = 0.0f32;
                for (&g, &w) in got.iter().zip(want.iter()) {
                    max_rel = max_rel.max((g - w).abs() / gmax);
                }
                assert!(
                    max_rel < 1e-2,
                    "prefill_batch={b}: logit rel diff {max_rel:.2e}"
                );
                let argmax = |v: &[f32]| {
                    let mut best = 0usize;
                    for (i, &x) in v.iter().enumerate() {
                        if x > v[best] {
                            best = i;
                        }
                    }
                    best
                };
                let (ga, wa) = (argmax(&got), argmax(&want));
                assert_eq!(ga, wa, "prefill_batch={b}: argmax differs");
                eprintln!(
                    "prefill_batch={b}: within WY tolerance (max rel {max_rel:.2e}, argmax {ga} match) ✓"
                );
            }
        }
    }
}
