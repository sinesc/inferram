//! Batched prefill (P11): `n_layer` layers over a chunk of `bt` tokens per
//! forward call, with the dense projections, GDN/attention prep and MoE
//! kernels batched (`q8_gemm`, `*_batch`), and the per-position step
//! (QSA selection, PLE) kept sequential.
//!
//! Every batched kernel reproduces the per-token kernel's arithmetic per
//! (token, row/element); see `dev/plans/gpu-prefill-batching-plan.md`.
//!
//! Expert management is synchronous per layer on the host: the batched router
//! publishes its selections through a D2H copy + event (overlapped with the
//! shared-expert gemms), the host groups the layer's selections by expert,
//! makes each wave resident (`expert_resident`), uploads the entry list and
//! launches the grouped gateup/down kernels. The router's D2H event is ordered
//! after every earlier kernel on the compute stream, so the previous layer's
//! MoE kernels have completed when the host posts/evicts for this layer. No
//! doorbell/`moe_wait`/`begin_token`/`service()` is used in prefill.

use cuda_core::{CudaEvent, DeviceBuffer, PinnedHostBuffer};

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::Gpu;
use crate::backend::nvidia::forward::{
    self, Scratch, DS_BT, DS_HEAD_BASE, DS_POS, DS_SEQ, DS_TOK, DS_WORDS, MAX_DENSE_CELLS,
};
use crate::backend::nvidia::kernels::NvKernels;
use crate::backend::nvidia::kv::{self, KvFormat};
use crate::backend::nvidia::session::{n_blocks, KvStorage, NvSession};
use crate::backend::nvidia::uploader;
use crate::backend::nvidia::weights::NvWeights;
use crate::backend::qsa_select;
use crate::backend::R;

/// Tokens per weight pass in the grouped MoE prefill kernels. Must match
/// `const TT` in `nv-kernels/src/lib.rs`.
pub(crate) const MOE_PREFILL_TILE: usize = 4;

/// Tokens per weight pass in the int8 tensor-core grouped kernels. Must match
/// `const TC_TT` in `nv-kernels/src/lib.rs`.
pub(crate) const MOE_PREFILL_TILE_TC: usize = 32;

/// Tokens per PLE batch tile (keeps the six hc_dim batch buffers ~13 MiB).
const PLE_TILE: usize = 64;

/// Smallest prefill chunk that uses the tensor-core grouped MoE kernels. Below
/// this the scalar T4 path stays bit-identical and avoids padded TC tiles.
const MOE_PREFILL_TC_MIN_BT: usize = 32;

/// Minimum batch for the host CPU share path. Below this the scalar path
/// stays bit-exact against per-token decode.
const MOE_CPU_SHARE_MIN_BT: usize = 32;

/// CPU share only pays off when a chunk has few routed tokens per expert; past
/// this size the device planner path is used (the CPU path's `sel` D2H and host
/// tile packing are only kept for short chunks).
const MOE_CPU_SHARE_MAX_BT: usize = 512;

/// Tile width rule from the strata-parity plan: average routed entries per
/// expert = bt * n_used / n_expert; 128 when >= 112, 64 when >= 24, else 32.
pub(crate) fn moe_device_tile_width(bt: usize, n_expert: usize, n_used: usize) -> usize {
    static FORCE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(w) = *FORCE.get_or_init(|| {
        std::env::var("INFERRAM_MOE_TILE_WIDTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|w| matches!(w, 32 | 64 | 128))
    }) {
        return w;
    }
    let avg = bt * n_used / n_expert.max(1);
    if avg >= 112 {
        128
    } else if avg >= 24 {
        64
    } else {
        32
    }
}

/// Fixed-grid bound for the device tile planner, in tiles.
fn moe_max_tiles_bound(n_entries: usize, n_expert: usize, tile_width: usize) -> usize {
    n_entries.min(n_expert + n_entries.div_ceil(tile_width.max(1)))
}

/// Runtime knobs for the prefill CPU expert share. Environment overrides are
/// read once:
/// - `INFERRAM_MOE_CPU_SHARE=0|off` disables it; `1|on` forces it on; default
///   auto enables only on narrow links (measured H2D < 15 GB/s).
/// - `INFERRAM_MOE_CPU_SHARE_TOKENS` max routed tokens per CPU expert (6).
/// - `INFERRAM_MOE_CPU_SHARE_EXPERTS` max CPU experts per layer (128).
#[derive(Clone, Copy)]
enum CpuShareMode {
    Off,
    On,
    Auto,
}

#[derive(Clone, Copy)]
struct CpuShareCfg {
    mode: CpuShareMode,
    max_tokens: usize,
    max_experts: usize,
}

fn cpu_share_cfg() -> CpuShareCfg {
    static CFG: std::sync::OnceLock<CpuShareCfg> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let mode = match std::env::var("INFERRAM_MOE_CPU_SHARE")
            .ok()
            .map(|v| v.to_ascii_lowercase())
            .as_deref()
        {
            Some("0") | Some("off") | Some("false") => CpuShareMode::Off,
            Some("1") | Some("on") | Some("true") => CpuShareMode::On,
            _ => CpuShareMode::Auto,
        };
        let max_tokens = std::env::var("INFERRAM_MOE_CPU_SHARE_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6usize);
        let max_experts = std::env::var("INFERRAM_MOE_CPU_SHARE_EXPERTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128usize);
        CpuShareCfg {
            mode,
            max_tokens,
            max_experts,
        }
    })
}

fn cpu_share_enabled(cfg: &CpuShareCfg, gpu: &Gpu) -> bool {
    match cfg.mode {
        CpuShareMode::Off => false,
        CpuShareMode::On => true,
        CpuShareMode::Auto => gpu.h2d_gbs > 0.0 && gpu.h2d_gbs < 15.0,
    }
}

struct CpuExpertSpec<'a> {
    entries: Vec<u32>,
    weights: (&'a [u8], &'a [u8], &'a [u8]),
}

struct CpuShareScratch {
    /// pinned f32 copy of `ps.mixed` for the chunk (bt * n_embd)
    mixed: PinnedHostBuffer<f32>,
    /// pinned unweighted down outputs indexed by selection entry
    /// (bt * n_expert_used * n_embd)
    contrib: PinnedHostBuffer<f32>,
    event: CudaEvent,
    pending: bool,
}

#[allow(clippy::too_many_arguments)]
fn compute_cpu_expert(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    gd: u32,
    ud: u32,
    dd: u32,
    mixed: &[f32],
    entries: &[u32],
    out: &mut [f32],
) -> R<()> {
    use crate::backend::cpu::kernels::{matmul_q, silu};
    const NEMBD: usize = 2048;
    const NFF: usize = 512;
    let m = entries.len();
    if m == 0 {
        return Ok(());
    }
    let mut xg = vec![0.0f32; m * NEMBD];
    for (i, &e) in entries.iter().enumerate() {
        let t = e as usize / 8;
        xg[i * NEMBD..(i + 1) * NEMBD].copy_from_slice(&mixed[t * NEMBD..(t + 1) * NEMBD]);
    }
    let mut g = vec![0.0f32; m * NFF];
    matmul_q(gd, gate, &xg, &mut g, m, NEMBD, NFF).map_err(ModelError)?;
    let mut u = vec![0.0f32; m * NFF];
    matmul_q(ud, up, &xg, &mut u, m, NEMBD, NFF).map_err(ModelError)?;
    for j in 0..m * NFF {
        g[j] = silu(g[j]) * u[j];
    }
    let mut d = vec![0.0f32; m * NEMBD];
    matmul_q(dd, down, &g, &mut d, m, NFF, NEMBD).map_err(ModelError)?;
    for (i, &e) in entries.iter().enumerate() {
        let o = e as usize * NEMBD;
        out[o..o + NEMBD].copy_from_slice(&d[i * NEMBD..(i + 1) * NEMBD]);
    }
    Ok(())
}

/// Expert groups per launch batch while a wave's missing experts upload.
/// Smaller batches start compute sooner and overlap more of the link transfer;
/// larger batches reduce launch count. 8 measured best (see plan Results).
const MOE_PREFILL_SUBWAVE: usize = 4;

fn alloc_f(gpu: &Gpu, n: usize) -> R<DeviceBuffer<f32>> {
    if n == 0 {
        return DeviceBuffer::<f32>::zeroed(&gpu.stream, 0)
            .map_err(|e| ModelError(format!("prefill scratch alloc: {e:?}")));
    }
    DeviceBuffer::zeroed(&gpu.stream, n)
        .map_err(|e| ModelError(format!("prefill scratch alloc: {e:?}")))
}

fn alloc_u32(gpu: &Gpu, n: usize) -> R<DeviceBuffer<u32>> {
    DeviceBuffer::zeroed(&gpu.stream, n)
        .map_err(|e| ModelError(format!("prefill scratch alloc: {e:?}")))
}

fn alloc_pinned_f(
    ctx: &std::sync::Arc<cuda_core::CudaContext>,
    n: usize,
) -> R<PinnedHostBuffer<f32>> {
    PinnedHostBuffer::zeroed(ctx, n.max(1))
        .map_err(|e| ModelError(format!("prefill pinned alloc: {e:?}")))
}

fn alloc_pinned_u32(
    ctx: &std::sync::Arc<cuda_core::CudaContext>,
    n: usize,
) -> R<PinnedHostBuffer<u32>> {
    PinnedHostBuffer::zeroed(ctx, n.max(1))
        .map_err(|e| ModelError(format!("prefill pinned alloc: {e:?}")))
}

#[allow(clippy::too_many_arguments)]
fn q8_gemm_deq(
    gpu: &Gpu,
    k: &NvKernels,
    w_ptr: cuda_core::sys::CUdeviceptr,
    w_len: usize,
    scratch: &mut DeviceBuffer<f32>,
    x: &DeviceBuffer<f32>,
    out: &mut DeviceBuffer<f32>,
    nb: u32,
    rows: u32,
    bt: u32,
) -> R<()> {
    let ru = rows as usize;
    let nbu = nb as usize;
    let btu = bt as usize;
    let need_u32 = ru * nbu * 16;
    // Dense prompt GEMMs: dequantize the Q8_0 weights and activations to BF16
    // in the existing f32 scratch, then run cuBLAS (~85-90 TFLOPS vs ~25-30
    // for the custom BF16 tile kernel). Keep bt < 32 on the exact scalar path.
    let act_u32 = btu * nbu * 16;
    if let Some(cb) = gpu.cublas() {
        if btu >= 32
            && x.len() >= btu * nbu * 32
            && out.len() >= btu * ru
            && need_u32 + act_u32 <= scratch.len()
        {
            k.q8_dequant_bf16_raw(
                gpu,
                w_ptr,
                w_len,
                nb,
                rows,
                scratch.cu_deviceptr(),
                need_u32,
            )?;
            let act_ptr = scratch.cu_deviceptr() + (need_u32 * 4) as u64;
            k.f32_to_bf16_raw(gpu, x, act_ptr, act_u32, act_u32 as u32)?;
            return cb.gemm_bf16(
                btu,
                ru,
                nbu * 32,
                scratch.cu_deviceptr(),
                act_ptr,
                out.cu_deviceptr(),
            );
        }
    }
    if btu <= 4 {
        return k.q8_gemv_multi2_ptr(gpu, w_ptr as usize, w_len, x, out, nb, rows, bt);
    }
    if btu <= 8 {
        return k.q8_gemv_multi_ptr(gpu, w_ptr as usize, w_len, x, out, nb, rows, bt);
    }
    let tc_blocks = btu.div_ceil(64) * ru.div_ceil(64);
    let direct_tc = ru >= 1024 && btu >= 32 && tc_blocks >= 64;
    if !direct_tc && btu >= 32 && ru >= 64 && tc_blocks >= 16 && need_u32 <= scratch.len() {
        k.q8_dequant_bf16_raw(
            gpu,
            w_ptr,
            w_len,
            nb,
            rows,
            scratch.cu_deviceptr(),
            scratch.len(),
        )?;
        k.bf16_gemm_tc_ptr(
            gpu,
            scratch.cu_deviceptr(),
            need_u32 * 4,
            x,
            out,
            nb * 32,
            rows,
            bt,
        )
    } else {
        k.q8_gemm_ptr(gpu, w_ptr, w_len, x, out, nb, rows, bt)
    }
}

/// Dense Q8 GEMM with the activation already converted to BF16 in a separate
/// buffer (`x_bf16_ptr`). When the cuBLAS fast path is available, only the
/// weights need dequantizing: the duplicate f32->bf16 pass for the same input
/// (e.g. HC down + inject) is skipped. Falls back to the regular path.
#[allow(clippy::too_many_arguments)]
fn q8_gemm_deq_cached(
    gpu: &Gpu,
    k: &NvKernels,
    w_ptr: cuda_core::sys::CUdeviceptr,
    w_len: usize,
    scratch: &mut DeviceBuffer<f32>,
    x_bf16_ptr: cuda_core::sys::CUdeviceptr,
    x: &DeviceBuffer<f32>,
    out: &mut DeviceBuffer<f32>,
    nb: u32,
    rows: u32,
    bt: u32,
) -> R<()> {
    let ru = rows as usize;
    let nbu = nb as usize;
    let btu = bt as usize;
    let need_u32 = ru * nbu * 16;
    if let Some(cb) = gpu.cublas() {
        if btu >= 32
            && x.len() >= btu * nbu * 32
            && out.len() >= btu * ru
            && need_u32 <= scratch.len()
        {
            k.q8_dequant_bf16_raw(
                gpu,
                w_ptr,
                w_len,
                nb,
                rows,
                scratch.cu_deviceptr(),
                need_u32,
            )?;
            return cb.gemm_bf16(
                btu,
                ru,
                nbu * 32,
                scratch.cu_deviceptr(),
                x_bf16_ptr,
                out.cu_deviceptr(),
            );
        }
    }
    q8_gemm_deq(gpu, k, w_ptr, w_len, scratch, x, out, nb, rows, bt)
}

/// Convert `x` to BF16 into the reusable activation cache when enabled and the
/// buffer bounds allow it. Returns true when `x_bf16` holds the converted input.
fn prepare_bf16_act(
    gpu: &Gpu,
    k: &NvKernels,
    ps: &PrefillScratch,
    x: &DeviceBuffer<f32>,
    elems: usize,
    enabled: bool,
) -> R<bool> {
    if !enabled
        || !elems.is_multiple_of(2)
        || x.len() < elems
        || ps.act_bf16.len() < elems / 2
        || gpu.cublas().is_none()
    {
        return Ok(false);
    }
    let pairs = elems / 2;
    k.f32_to_bf16_raw(gpu, x, ps.act_bf16.cu_deviceptr(), pairs, pairs as u32)?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn q8_gemm_deq_maybe_cached(
    gpu: &Gpu,
    k: &NvKernels,
    w_ptr: cuda_core::sys::CUdeviceptr,
    w_len: usize,
    scratch: &mut DeviceBuffer<f32>,
    x: &DeviceBuffer<f32>,
    cached_bf16: Option<cuda_core::sys::CUdeviceptr>,
    out: &mut DeviceBuffer<f32>,
    nb: u32,
    rows: u32,
    bt: u32,
) -> R<()> {
    match cached_bf16 {
        Some(ptr) => q8_gemm_deq_cached(gpu, k, w_ptr, w_len, scratch, ptr, x, out, nb, rows, bt),
        None => q8_gemm_deq(gpu, k, w_ptr, w_len, scratch, x, out, nb, rows, bt),
    }
}

#[allow(clippy::too_many_arguments)]
fn q8_gemm_deq_w(
    gpu: &Gpu,
    k: &NvKernels,
    w: &DeviceBuffer<u8>,
    scratch: &mut DeviceBuffer<f32>,
    x: &DeviceBuffer<f32>,
    out: &mut DeviceBuffer<f32>,
    nb: u32,
    rows: u32,
    bt: u32,
) -> R<()> {
    q8_gemm_deq(
        gpu,
        k,
        w.cu_deviceptr(),
        w.len(),
        scratch,
        x,
        out,
        nb,
        rows,
        bt,
    )
}

fn wait_event(ev: &CudaEvent) -> R<()> {
    loop {
        if ev
            .query()
            .map_err(|e| ModelError(format!("prefill event query: {e:?}")))?
        {
            return Ok(());
        }
        std::hint::spin_loop();
    }
}

/// Cap on the batched QSA score buffer in f32 elements (16M = 64 MiB). Chunks
/// whose score matrix would exceed it fall back to the per-token selection path.
const QSA_SCORE_MAX_FLOATS: usize = 16 * 1024 * 1024;

fn qsa_score_cap(bt: usize, score_slots: usize) -> usize {
    bt.saturating_mul(score_slots.max(1))
        .clamp(1, QSA_SCORE_MAX_FLOATS)
}

/// Longest selection width any attention layer can request.
fn width_max(a: &Arch) -> usize {
    let ratio = a.compress_ratios.iter().copied().max().unwrap_or(1).max(1);
    (a.indexer_top_k + ratio - 1).clamp(1, MAX_DENSE_CELLS)
}

/// VRAM bytes the batched scratch for `bt` tokens will take (for the session
/// preflight check).
pub fn batch_scratch_bytes(a: &Arch, bt: usize, cap: usize) -> usize {
    let f = |n: usize| n * 4;
    let per_tok = a.n_embd                          // x
        + a.hc_dim                                  // res
        + a.hc_dim                                  // xn
        + a.n_embd                                  // mixed
        + (a.hc_dim + a.hc_low_rank) / 2            // act_bf16 (u32 pairs)
        + a.hc_low_rank                             // lo
        + a.hc_dim                                  // gate
        + a.hc_count                                // inject
        + a.n_embd                                  // block_out
        + a.ssm_conv_channels                       // qkv
        + a.ssm_inner                               // z
        + 4 * a.ssm_v_heads                         // beta_raw, alpha_raw, beta, g
        + a.ssm_conv_channels                       // g_conv
        + 2 * (a.ssm_state * a.ssm_k_heads)         // qn, kn
        + 2 * a.ssm_inner                           // o, g_gn
        + 2 * a.head_dim * a.n_head                 // qg
        + 3 * a.head_dim * a.n_head_kv              // kk, vv_a, kn_a
        + a.head_dim * a.n_head                     // attn_gated
        + a.indexer_dim                             // idx_k
        + 2 * a.indexer_n_heads * a.indexer_dim     // idx_q, idx_qn
        + a.n_expert                                // logits_r
        + 2 * a.n_expert_used                       // sel, weights_m (u32 + f32)
        + a.n_expert_used * a.n_ff_exp              // act
        + a.n_expert_used * a.n_embd                // contribs
        + 2 * a.n_ff_shexp                          // g_sh, u_sh
        + a.n_embd                                  // sh
        + 1                                         // shgate
        + 1920                                      // TC quantized activation scratch
        + 1                                         // tok_ids (u32)
        + width_max(a)                              // cells_rows (u32)
        + 1; // cell_counts (u32)
    let idx_dim = a.indexer_dim.max(1);
    let ratio_max = a.compress_ratios.iter().copied().max().unwrap_or(1).max(1);
    let score_slots = n_blocks(cap, ratio_max).max(1);
    let qsa_cap = qsa_score_cap(bt, score_slots).max(qsa_score_cap(
        crate::backend::nvidia::mtp::MAX_SPEC_T,
        score_slots,
    ));
    let gdn_wy_floats = bt.div_ceil(32) * a.ssm_v_heads * (32 + 2 * 1024);
    let fixed = PLE_TILE * (2 * a.ple_embd + 2 * a.n_embd + 6 * a.hc_dim)
        + a.ple_embd
        + gdn_wy_floats
        + 7 * a.hc_dim
        + a.n_embd
        + qsa_cap + bt * idx_dim                    // batched QSA scores + partial tails
        + MAX_DENSE_CELLS * 2                       // cells + cells_pinned
        + ratio_max * idx_dim                       // idx_keys_ext prefix rows
        + (qsa_cap + a.ple_embd) / 2; // rough pinned staging
    let tw_alloc = moe_device_tile_width(bt, a.n_expert, a.n_expert_used);
    let planner_elems = moe_max_tiles_bound(bt * a.n_expert_used, a.n_expert, tw_alloc) * tw_alloc;
    let host_tile_elems = bt.min(MOE_CPU_SHARE_MAX_BT) * a.n_expert_used * MOE_PREFILL_TILE_TC;
    let tiles_elems = host_tile_elems.max(planner_elems);
    let moe_extra = tiles_elems
        + bt * a.n_expert_used // moe_order
        + a.n_expert * 4       // counts, cursor, perm, pinned
        + (a.n_expert + 1)     // offsets
        + 4 + 2 * bt; // meta + tok_ids
    (bt + 1) * f(per_tok) + f(fixed) + moe_extra * 4
}

/// Batched per-chunk scratch buffers. Allocated once per session, sized for
/// the configured `--prefill-batch` (`bt` tokens).
pub struct PrefillScratch {
    pub bt: usize,
    // core
    pub(crate) x: DeviceBuffer<f32>,
    pub(crate) res: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    mixed: DeviceBuffer<f32>,
    /// BF16 activation cache for dense prompt GEMMs (reused on the stream).
    act_bf16: DeviceBuffer<u32>,
    lo: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    inject: DeviceBuffer<f32>,
    block_out: DeviceBuffer<f32>,
    // gdn
    qkv: DeviceBuffer<f32>,
    z: DeviceBuffer<f32>,
    ba_raw: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
    g_conv: DeviceBuffer<f32>,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    g_gn: DeviceBuffer<f32>,
    gdn_wy_gamma: DeviceBuffer<f32>,
    gdn_wy_t: DeviceBuffer<f32>,
    gdn_wy_p: DeviceBuffer<f32>,
    // attention
    qg: DeviceBuffer<f32>,
    kk: DeviceBuffer<f32>,
    vv_a: DeviceBuffer<f32>,
    kn_a: DeviceBuffer<f32>,
    attn_gated: DeviceBuffer<f32>,
    idx_k: DeviceBuffer<f32>,
    idx_keys_ext: DeviceBuffer<f32>,
    idx_q: DeviceBuffer<f32>,
    idx_qn: DeviceBuffer<f32>,
    cells_rows: DeviceBuffer<u32>,
    cell_counts: DeviceBuffer<u32>,
    cells_rows_pinned: PinnedHostBuffer<u32>,
    cell_counts_pinned: PinnedHostBuffer<u32>,
    cells_empty: DeviceBuffer<u32>,
    counts_empty: DeviceBuffer<u32>,
    scores_event: CudaEvent,
    /// batched QSA score matrix (`bt * stride` f32) and partial-tail rows
    qsa_scores: DeviceBuffer<f32>,
    qsa_scores_pinned: PinnedHostBuffer<f32>,
    qsa_tails: DeviceBuffer<f32>,
    // moe
    logits_r: DeviceBuffer<f32>,
    sel: DeviceBuffer<u32>,
    weights_m: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    contribs: DeviceBuffer<f32>,
    g_sh: DeviceBuffer<f32>,
    u_sh: DeviceBuffer<f32>,
    sh: DeviceBuffer<f32>,
    shgate: DeviceBuffer<f32>,
    tiles: DeviceBuffer<u32>,
    tiles_pinned: PinnedHostBuffer<u32>,
    /// device MoE planner buffers (counts/offsets/cursor/order/meta)
    moe_counts: DeviceBuffer<u32>,
    moe_offsets: DeviceBuffer<u32>,
    moe_cursor: DeviceBuffer<u32>,
    moe_order: DeviceBuffer<u32>,
    moe_meta: DeviceBuffer<u32>,
    moe_perm: DeviceBuffer<u32>,
    moe_perm_pinned: PinnedHostBuffer<u32>,
    moe_counts_pinned: PinnedHostBuffer<u32>,
    qx: DeviceBuffer<u32>,
    qx_scale: DeviceBuffer<f32>,
    qx_sum: DeviceBuffer<f32>,
    qa: DeviceBuffer<u32>,
    qa_scale: DeviceBuffer<f32>,
    qa_sum: DeviceBuffer<f32>,
    sel_pinned: PinnedHostBuffer<u32>,
    sel_event: CudaEvent,
    wave_event: CudaEvent,
    // PLE batched tile staging
    ple_emb_b: DeviceBuffer<f32>,
    ple_key_b: DeviceBuffer<f32>,
    ple_val_b: DeviceBuffer<f32>,
    ple_query_b: DeviceBuffer<f32>,
    ple_key_n_b: DeviceBuffer<f32>,
    ple_gated_b: DeviceBuffer<f32>,
    ple_gn_b: DeviceBuffer<f32>,
    ple_res_b: DeviceBuffer<f32>,
    ple_emb_host: [PinnedHostBuffer<f32>; 2],
    ple_emb_events: [CudaEvent; 2],
    ple_emb_pending: [bool; 2],
    ple_emb_slot: usize,
    // single-token PLE staging for short chunks (bit-exact path)
    ple_emb: DeviceBuffer<f32>,
    ple_key: DeviceBuffer<f32>,
    ple_val: DeviceBuffer<f32>,
    ple_query: DeviceBuffer<f32>,
    ple_key_n: DeviceBuffer<f32>,
    ple_gated: DeviceBuffer<f32>,
    ple_gn: DeviceBuffer<f32>,
    ple_co: DeviceBuffer<f32>,
    ple_res: DeviceBuffer<f32>,
    ple_emb_host_single: Vec<f32>,
    // token ids
    tok_ids: DeviceBuffer<u32>,
    tok_ids_pinned: PinnedHostBuffer<u32>,
    // async batched MoE routing (verify windows)
    route_state: DeviceBuffer<u32>,
    route_state_pinned: PinnedHostBuffer<u32>,
    masks_async: DeviceBuffer<u32>,
    wait_status_async: DeviceBuffer<u32>,
    status_async_pinned: PinnedHostBuffer<u32>,
    // prefill CPU expert share (pinned host scratch)
    cpu: Option<CpuShareScratch>,
}

impl PrefillScratch {
    pub fn new(gpu: &Gpu, a: &Arch, cap: usize, bt: usize) -> R<Self> {
        let bt = bt.max(1);
        let ctx = &gpu.ctx;
        let wmax = width_max(a);
        let idx_dim = a.indexer_dim.max(1);
        let ratio_max = a.compress_ratios.iter().copied().max().unwrap_or(1).max(1);
        let score_slots = n_blocks(cap, ratio_max).max(1);
        let qsa_cap = qsa_score_cap(bt, score_slots).max(qsa_score_cap(
            crate::backend::nvidia::mtp::MAX_SPEC_T,
            score_slots,
        ));
        let tw_alloc = moe_device_tile_width(bt, a.n_expert, a.n_expert_used);
        let planner_elems =
            moe_max_tiles_bound(bt * a.n_expert_used, a.n_expert, tw_alloc) * tw_alloc;
        let host_bt = bt.min(MOE_CPU_SHARE_MAX_BT);
        let host_tile_elems = host_bt * a.n_expert_used * MOE_PREFILL_TILE_TC;
        let tiles_elems = host_tile_elems.max(planner_elems).max(1);
        let ps = PrefillScratch {
            bt,
            x: alloc_f(gpu, bt * a.n_embd)?,
            res: alloc_f(gpu, bt * a.hc_dim)?,
            xn: alloc_f(gpu, bt * a.hc_dim)?,
            mixed: alloc_f(gpu, bt * a.n_embd)?,
            act_bf16: alloc_u32(gpu, bt * (a.hc_dim / 2 + a.hc_low_rank / 2))?,
            lo: alloc_f(gpu, bt * a.hc_low_rank)?,
            gate: alloc_f(gpu, bt * a.hc_dim)?,
            inject: alloc_f(gpu, bt * a.hc_count)?,
            block_out: alloc_f(gpu, bt * a.n_embd)?,
            qkv: alloc_f(gpu, bt * a.ssm_conv_channels)?,
            z: alloc_f(gpu, bt * a.ssm_inner)?,
            ba_raw: alloc_f(gpu, bt * 2 * a.ssm_v_heads)?,
            beta: alloc_f(gpu, bt * a.ssm_v_heads)?,
            g: alloc_f(gpu, bt * a.ssm_v_heads)?,
            g_conv: alloc_f(gpu, bt * a.ssm_conv_channels)?,
            qn: alloc_f(gpu, bt * a.ssm_state * a.ssm_k_heads)?,
            kn: alloc_f(gpu, bt * a.ssm_state * a.ssm_k_heads)?,
            o: alloc_f(gpu, bt * a.ssm_inner)?,
            g_gn: alloc_f(gpu, bt * a.ssm_inner)?,
            gdn_wy_gamma: alloc_f(gpu, bt.div_ceil(32) * a.ssm_v_heads * 32)?,
            gdn_wy_t: alloc_f(gpu, bt.div_ceil(32) * a.ssm_v_heads * 32 * 32)?,
            gdn_wy_p: alloc_f(gpu, bt.div_ceil(32) * a.ssm_v_heads * 32 * 32)?,
            qg: alloc_f(gpu, bt * 2 * a.head_dim * a.n_head)?,
            kk: alloc_f(gpu, bt * a.head_dim * a.n_head_kv)?,
            vv_a: alloc_f(gpu, bt * a.head_dim * a.n_head_kv)?,
            kn_a: alloc_f(gpu, bt * a.head_dim * a.n_head_kv)?,
            attn_gated: alloc_f(gpu, bt * a.head_dim * a.n_head)?,
            idx_k: alloc_f(gpu, bt * idx_dim)?,
            idx_keys_ext: alloc_f(gpu, (ratio_max + bt) * idx_dim)?,
            idx_q: alloc_f(gpu, bt * a.indexer_n_heads.max(1) * idx_dim)?,
            idx_qn: alloc_f(gpu, bt * a.indexer_n_heads.max(1) * idx_dim)?,
            cells_rows: alloc_u32(gpu, bt * wmax)?,
            cell_counts: alloc_u32(gpu, bt)?,
            cells_rows_pinned: alloc_pinned_u32(ctx, bt * wmax)?,
            cell_counts_pinned: alloc_pinned_u32(ctx, bt)?,
            cells_empty: alloc_u32(gpu, 0)?,
            counts_empty: alloc_u32(gpu, 0)?,
            scores_event: ctx
                .new_event()
                .map_err(|e| ModelError(format!("prefill event: {e:?}")))?,
            qsa_scores: alloc_f(gpu, qsa_cap)?,
            qsa_scores_pinned: alloc_pinned_f(ctx, qsa_cap)?,
            qsa_tails: alloc_f(gpu, bt * idx_dim)?,
            logits_r: alloc_f(gpu, bt * a.n_expert)?,
            sel: alloc_u32(gpu, bt * a.n_expert_used)?,
            weights_m: alloc_f(gpu, bt * a.n_expert_used)?,
            act: alloc_f(gpu, bt * a.n_expert_used * a.n_ff_exp)?,
            contribs: alloc_f(gpu, bt * a.n_expert_used * a.n_embd)?,
            g_sh: alloc_f(gpu, bt * a.n_ff_shexp)?,
            u_sh: alloc_f(gpu, bt * a.n_ff_shexp)?,
            sh: alloc_f(gpu, bt * a.n_embd)?,
            shgate: alloc_f(gpu, bt)?,
            tiles: alloc_u32(gpu, tiles_elems)?,
            tiles_pinned: alloc_pinned_u32(ctx, host_tile_elems.max(1))?,
            moe_counts: alloc_u32(gpu, a.n_expert)?,
            moe_offsets: alloc_u32(gpu, a.n_expert + 1)?,
            moe_cursor: alloc_u32(gpu, a.n_expert)?,
            moe_order: alloc_u32(gpu, bt * a.n_expert_used)?,
            moe_meta: alloc_u32(gpu, 4)?,
            moe_perm: alloc_u32(gpu, a.n_expert)?,
            moe_perm_pinned: alloc_pinned_u32(ctx, a.n_expert)?,
            moe_counts_pinned: alloc_pinned_u32(ctx, a.n_expert)?,
            qx: alloc_u32(gpu, bt * 512)?,
            qx_scale: alloc_f(gpu, bt * 64)?,
            qx_sum: alloc_f(gpu, bt * 64)?,
            qa: alloc_u32(gpu, bt * a.n_expert_used * 128)?,
            qa_scale: alloc_f(gpu, bt * a.n_expert_used * 16)?,
            qa_sum: alloc_f(gpu, bt * a.n_expert_used * 16)?,
            sel_pinned: alloc_pinned_u32(ctx, bt * a.n_expert_used)?,
            sel_event: ctx
                .new_event()
                .map_err(|e| ModelError(format!("prefill event: {e:?}")))?,
            wave_event: ctx
                .new_event()
                .map_err(|e| ModelError(format!("prefill event: {e:?}")))?,
            ple_emb_b: alloc_f(gpu, PLE_TILE * a.ple_embd)?,
            ple_key_b: alloc_f(gpu, PLE_TILE * a.hc_dim)?,
            ple_val_b: alloc_f(gpu, PLE_TILE * a.n_embd)?,
            ple_query_b: alloc_f(gpu, PLE_TILE * a.hc_dim)?,
            ple_key_n_b: alloc_f(gpu, PLE_TILE * a.hc_dim)?,
            ple_gated_b: alloc_f(gpu, PLE_TILE * a.hc_dim)?,
            ple_gn_b: alloc_f(gpu, PLE_TILE * a.hc_dim)?,
            ple_res_b: alloc_f(gpu, PLE_TILE * a.hc_dim)?,
            ple_emb_host: [
                alloc_pinned_f(ctx, PLE_TILE * a.ple_embd)?,
                alloc_pinned_f(ctx, PLE_TILE * a.ple_embd)?,
            ],
            ple_emb_events: [
                ctx.new_event()
                    .map_err(|e| ModelError(format!("prefill event: {e:?}")))?,
                ctx.new_event()
                    .map_err(|e| ModelError(format!("prefill event: {e:?}")))?,
            ],
            ple_emb_pending: [false, false],
            ple_emb_slot: 0,
            ple_emb: alloc_f(gpu, a.ple_embd)?,
            ple_key: alloc_f(gpu, a.hc_dim)?,
            ple_val: alloc_f(gpu, a.n_embd)?,
            ple_query: alloc_f(gpu, a.hc_dim)?,
            ple_key_n: alloc_f(gpu, a.hc_dim)?,
            ple_gated: alloc_f(gpu, a.hc_dim)?,
            ple_gn: alloc_f(gpu, a.hc_dim)?,
            ple_co: alloc_f(gpu, a.hc_dim)?,
            ple_res: alloc_f(gpu, a.hc_dim)?,
            ple_emb_host_single: vec![0.0f32; a.ple_embd],
            tok_ids: alloc_u32(gpu, bt)?,
            tok_ids_pinned: alloc_pinned_u32(ctx, bt)?,
            route_state: alloc_u32(gpu, DS_WORDS)?,
            route_state_pinned: alloc_pinned_u32(ctx, DS_WORDS)?,
            masks_async: alloc_u32(gpu, bt)?,
            wait_status_async: alloc_u32(gpu, a.n_layer)?,
            status_async_pinned: alloc_pinned_u32(ctx, a.n_layer)?,
            cpu: Some(CpuShareScratch {
                mixed: alloc_pinned_f(ctx, bt * a.n_embd)?,
                contrib: alloc_pinned_f(ctx, bt * a.n_expert_used * a.n_embd)?,
                event: ctx
                    .new_event()
                    .map_err(|e| ModelError(format!("prefill event: {e:?}")))?,
                pending: false,
            }),
        };
        ps.warm_cublas(a, gpu)?;
        Ok(ps)
    }

    /// Pay cuBLAS's first-call kernel/workspace setup before the first timed
    /// prompt (phase 2.5). The dense prompt GEMMs all go through gemm_bf16;
    /// running each distinct (rows, k) shape once at this session's batch
    /// size removes the ~70 ms first-chunk cliff. Uses the already-zeroed
    /// bf16/f32 scratch buffers as dummy operands; skipped for small batches
    /// whose scratch is smaller than the weight bf16 tile.
    fn warm_cublas(&self, a: &Arch, gpu: &Gpu) -> R<()> {
        let bt = self.bt;
        if bt < 512 {
            return Ok(());
        }
        let Some(cb) = gpu.cublas() else {
            return Ok(());
        };
        let wptr = self.contribs.cu_deviceptr();
        let xptr = self.xn.cu_deviceptr();
        let optr = self.res.cu_deviceptr();
        let qkv_cols = 2 * a.ssm_state * a.ssm_k_heads + a.ssm_inner;
        let shapes = [
            (a.hc_low_rank, a.hc_dim),
            (a.hc_dim, a.hc_low_rank),
            (a.hc_count, a.hc_dim),
            (qkv_cols, a.n_embd),
            (a.ssm_inner, a.n_embd),
            (2 * a.ssm_v_heads, a.n_embd),
            (a.n_embd, a.ssm_inner),
            (2 * a.head_dim * a.n_head, a.n_embd),
            (a.head_dim * a.n_head_kv, a.n_embd),
            (a.n_embd, a.head_dim * a.n_head),
            (a.n_ff_shexp, a.n_embd),
            (a.n_embd, a.n_ff_shexp),
        ];
        for (rows, k) in shapes {
            if rows == 0 || k == 0 || k % 32 != 0 {
                continue;
            }
            cb.gemm_bf16(bt, rows, k, wptr, xptr, optr)?;
        }
        gpu.stream
            .synchronize()
            .map_err(|e| ModelError(format!("warm cublas sync: {e:?}")))
    }
}

/// Optional per-row state capture used by the MTP verify path so a rejected
/// window can restore the accepted prefix without replaying it.
#[derive(Clone, Copy)]
pub struct VerifyCapture {
    pub gdn_qkv: u64,
    pub gdn_ba: u64,
    pub idx_keys: u64,
    pub ple_hist: u64,
    pub max_t: usize,
    pub conv_channels: usize,
    pub ba_width: usize,
    pub idx_dim: usize,
}

/// Per-chunk prefill counters (for the `INFERRAM_STATS` prefill line).
#[derive(Default)]
struct ChunkStats {
    upload_ns: u64,
    blobs: u64,
    waves: u64,
}

/// Gather the PLE embedding rows for a verify window on the host (using the
/// current PLE token ring), advance the host token ring, and stage the rows in
/// `ps.ple_emb_b` for the device-only PLE layer.
fn prepare_ple_embeddings(
    gpu: &Gpu,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    sess: &mut NvSession,
    chunk: &[u32],
) -> R<()> {
    let a = &w.arch;
    if a.ple_layers.is_empty() || chunk.is_empty() {
        return Ok(());
    }
    let n = chunk.len();
    if n > PLE_TILE {
        return Err(ModelError("ple verify window exceeds tile".into()));
    }
    if ps.ple_emb_pending[0] {
        wait_event(&ps.ple_emb_events[0])?;
        ps.ple_emb_pending[0] = false;
    }
    let mut row_list: Vec<[u32; 16]> = Vec::with_capacity(n);
    for &tok in chunk {
        row_list.push(forward::ple_rows_hash(a, &sess.ple_toks, tok));
        sess.ple_toks.push_back(tok);
        while sess.ple_toks.len() > a.ple_ngram - 1 {
            sess.ple_toks.pop_front();
        }
    }
    let emb_stride = a.ple_embd;
    {
        let host = &mut ps.ple_emb_host[0].as_mut_slice()[..n * emb_stride];
        let threads = std::thread::available_parallelism()
            .map(|v| v.get().clamp(1, 16))
            .unwrap_or(4)
            .min(n.max(1));
        if threads <= 1 || n < 4 {
            for i in 0..n {
                w.ple_rows(
                    &row_list[i],
                    &mut host[i * emb_stride..(i + 1) * emb_stride],
                )?;
            }
        } else {
            let per = n.div_ceil(threads);
            let result: R<()> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut rest = host;
                let mut rows_rest = &row_list[..];
                let mut i0 = 0usize;
                while i0 < n {
                    let i1 = (i0 + per).min(n);
                    let take = i1 - i0;
                    let (buf, tail) = rest.split_at_mut(take * emb_stride);
                    rest = tail;
                    let (rows_chunk, rows_tail) = rows_rest.split_at(take);
                    rows_rest = rows_tail;
                    handles.push(scope.spawn(move || -> R<()> {
                        for k in 0..take {
                            w.ple_rows(
                                &rows_chunk[k],
                                &mut buf[k * emb_stride..(k + 1) * emb_stride],
                            )?;
                        }
                        Ok(())
                    }));
                    i0 = i1;
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => r?,
                        Err(_) => return Err(ModelError("PLE gather worker panicked".into())),
                    }
                }
                Ok(())
            });
            result?;
        }
    }
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            ps.ple_emb_b.cu_deviceptr(),
            ps.ple_emb_host[0].as_ptr(),
            n * emb_stride * std::mem::size_of::<f32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("ple emb verify h2d: {e:?}")))?;
    Ok(())
}

/// Device-only PLE layer for a prepared verify window of `n` tokens staged in
/// `ps.ple_emb_b`. No host calls, so it can be captured in a CUDA graph.
fn enqueue_ple_device(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    sess: &mut NvSession,
    n: usize,
) -> R<()> {
    let a = &w.arch;
    if a.ple_layers.is_empty() || n == 0 {
        return Ok(());
    }
    let il = a.ple_layers[0];
    let b = format!("blk.{il}.");
    let eps = a.rms_eps;
    let hc_dim_bytes = a.hc_dim * std::mem::size_of::<f32>();
    let hist_rows = ((a.ple_conv_kernel - 1) * a.ple_ngram) as u32;
    let inv_sqrt = 1.0 / (a.n_embd as f32).sqrt();
    let n_u = n as u32;
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ps.ple_res_b.cu_deviceptr(),
            ps.res.cu_deviceptr(),
            n * hc_dim_bytes,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("ple verify res copy in: {e:?}")))?;
    k.bf16_gemm(
        gpu,
        w.resident(&format!("{b}ple_key.weight"))?,
        &ps.ple_emb_b,
        &mut ps.ple_key_b,
        a.ple_embd as u32,
        a.hc_dim as u32,
        n_u,
    )?;
    k.bf16_gemm(
        gpu,
        w.resident(&format!("{b}ple_value.weight"))?,
        &ps.ple_emb_b,
        &mut ps.ple_val_b,
        a.ple_embd as u32,
        a.n_embd as u32,
        n_u,
    )?;
    k.hc_grouped_norm_batch(
        gpu,
        &ps.ple_res_b,
        w.resident_f32(&format!("{b}ple_norm_query.weight"))?,
        &mut ps.ple_query_b,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
        n_u,
    )?;
    k.hc_grouped_norm_batch(
        gpu,
        &ps.ple_key_b,
        w.resident_f32(&format!("{b}ple_norm_key.weight"))?,
        &mut ps.ple_key_n_b,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
        n_u,
    )?;
    k.ple_gate_batch(
        gpu,
        &ps.ple_key_n_b,
        &ps.ple_query_b,
        &ps.ple_val_b,
        &mut ps.ple_gated_b,
        a.n_embd as u32,
        a.hc_count as u32,
        inv_sqrt,
        n_u,
    )?;
    k.hc_grouped_norm_batch(
        gpu,
        &ps.ple_gated_b,
        w.resident_f32(&format!("{b}ple_norm_conv.weight"))?,
        &mut ps.ple_gn_b,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
        n_u,
    )?;
    k.ple_conv_batch(
        gpu,
        &ps.ple_gn_b,
        &mut sess.ple_hist,
        w.resident_f32(&format!("{b}ple_conv1d.weight"))?,
        &mut ps.ple_co,
        &mut ps.ple_res_b,
        &ps.ple_gated_b,
        a.hc_dim as u32,
        hist_rows,
        a.ple_ngram as u32,
        a.ple_conv_kernel as u32,
        n_u,
    )?;
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ps.res.cu_deviceptr(),
            ps.ple_res_b.cu_deviceptr(),
            n * hc_dim_bytes,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("ple verify res copy out: {e:?}")))?;
    Ok(())
}

/// Rebuild the PLE conv history for an accepted prefix from the `ple_gn_b`
/// rows still resident in the verify scratch (pre-window history must already
/// have been restored). Used by checkpoint rollback on the device-PLE path.
pub fn restore_ple_history(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    sess: &mut NvSession,
    accepted: usize,
) -> R<()> {
    let a = &w.arch;
    if a.ple_layers.is_empty() || accepted == 0 {
        return Ok(());
    }
    let il = a.ple_layers[0];
    let b = format!("blk.{il}.");
    let hist_rows = ((a.ple_conv_kernel - 1) * a.ple_ngram) as u32;
    k.ple_conv_batch(
        gpu,
        &ps.ple_gn_b,
        &mut sess.ple_hist,
        w.resident_f32(&format!("{b}ple_conv1d.weight"))?,
        &mut ps.ple_co,
        &mut ps.ple_res_b,
        &ps.ple_gated_b,
        a.hc_dim as u32,
        hist_rows,
        a.ple_ngram as u32,
        a.ple_conv_kernel as u32,
        accepted as u32,
    )?;
    Ok(())
}

/// Host-side preparation for a verify window: profile pins, routing state H2D,
/// token ids H2D, PLE embedding gather + H2D. Returns the async routing seq.
pub fn prepare_verify_chunk(
    gpu: &Gpu,
    w: &NvWeights,
    sess: &mut NvSession,
    ps: &mut PrefillScratch,
    chunk: &[u32],
    pos0: usize,
) -> R<u32> {
    let a = &w.arch;
    let bt = chunk.len();
    if bt == 0 || bt > ps.bt {
        return Err(ModelError(format!(
            "verify chunk of {bt} tokens exceeds scratch of {}",
            ps.bt
        )));
    }
    if sess.kv_host_backed {
        let (rs, re) = kv::ring_range_after(
            sess.kv_ring_start,
            sess.kv_ring_end,
            pos0 as u32,
            bt as u32,
            sess.kv_resident as u32,
        );
        sess.kv_ring_start = rs;
        sess.kv_ring_end = re;
    }
    w.profile_begin_chunk(bt as u32);
    let seq = w.begin_token_batch(bt as u32);
    {
        let st = ps.route_state_pinned.as_mut_slice();
        st[DS_TOK] = chunk[0];
        st[DS_POS] = pos0 as u32;
        st[DS_SEQ] = seq;
        st[DS_HEAD_BASE] = w.token_head_base();
        st[DS_BT] = bt as u32;
        st[forward::DS_KV_RING_START] = if sess.kv_host_backed {
            sess.kv_ring_start
        } else {
            0
        };
        st[forward::DS_KV_RING_END] = if sess.kv_host_backed {
            sess.kv_ring_end
        } else {
            0
        };
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                ps.route_state.cu_deviceptr(),
                ps.route_state_pinned.as_ptr() as *const _,
                DS_WORDS * std::mem::size_of::<u32>(),
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("route state h2d: {e:?}")))?;
    }
    ps.tok_ids_pinned.as_mut_slice()[..bt].copy_from_slice(chunk);
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            ps.tok_ids.cu_deviceptr(),
            ps.tok_ids_pinned.as_ptr(),
            std::mem::size_of_val(chunk),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("tok ids h2d: {e:?}")))?;
    prepare_ple_embeddings(gpu, w, ps, sess, chunk)?;
    let _ = a;
    Ok(seq)
}

/// Device-only verify body: embedding, all layers with device PLE, async
/// grouped MoE and dynamic-position attention/QSA plumbing. `pace` enables
/// host log servicing during eager (non-graph) enqueue; capture passes false.
#[allow(clippy::too_many_arguments)]
pub fn enqueue_verify_body(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    sess: &mut NvSession,
    ps: &mut PrefillScratch,
    bt: usize,
    pos0: usize,
    capture: Option<VerifyCapture>,
    pace: bool,
) -> R<()> {
    let a = &w.arch;
    let bt_u = bt as u32;
    let emb_blocks = (a.n_embd / 256) as u32;
    k.q5k_embed_batch(
        gpu,
        w.resident("token_embd.weight")?,
        &mut ps.x,
        &ps.tok_ids,
        emb_blocks,
        bt_u,
    )?;
    k.hc_bcast_batch(
        gpu,
        &ps.x,
        &mut ps.res,
        a.n_embd as u32,
        a.hc_count as u32,
        bt_u,
    )?;
    let mut ssm_slot = 0usize;
    let mut kv_slot = 0usize;
    let mut idx_slot = 0usize;
    for il in 0..a.n_layer {
        if a.ple_layers.contains(&il) {
            enqueue_ple_device(gpu, k, w, ps, sess, bt)?;
        }
        hc_mix_batch(gpu, k, w, ps, il, "attn", bt)?;
        if a.recurrent[il] {
            gdn_step_batch(gpu, k, w, ps, sess, il, ssm_slot, bt, capture)?;
            ssm_slot += 1;
        } else {
            attn_step_batch(
                gpu, k, w, ps, sess, il, kv_slot, idx_slot, pos0, bt, capture, true,
            )?;
            kv_slot += 1;
            if a.compress_ratios.get(il).copied().unwrap_or(0) > 0 {
                idx_slot += 1;
            }
        }
        hc_combine_batch(gpu, k, w, ps, bt)?;
        hc_mix_batch(gpu, k, w, ps, il, "ffn", bt)?;
        if pace {
            while w.layers_logged() + 4 < il + 1 {
                w.service_demand()?;
                std::hint::spin_loop();
            }
        }
        moe_step_batch_async(gpu, k, w, ps, il, bt)?;
        hc_combine_batch(gpu, k, w, ps, bt)?;
    }
    Ok(())
}

/// Slot indices (ssm, kv, indexer) for layers before `il`.
fn slots_before(a: &crate::arch::Arch, il: usize) -> (usize, usize, usize) {
    let mut ssm = 0usize;
    let mut kv = 0usize;
    let mut idx = 0usize;
    for j in 0..il {
        if a.recurrent[j] {
            ssm += 1;
        } else {
            kv += 1;
            if a.compress_ratios.get(j).copied().unwrap_or(0) > 0 {
                idx += 1;
            }
        }
    }
    (ssm, kv, idx)
}

/// One recurrent layer of a verify segment (device only, async MoE).
#[allow(clippy::too_many_arguments)]
fn verify_recurrent_layer(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    sess: &mut NvSession,
    ps: &mut PrefillScratch,
    il: usize,
    bt: usize,
    capture: Option<VerifyCapture>,
) -> R<()> {
    let a = &w.arch;
    if a.ple_layers.contains(&il) {
        enqueue_ple_device(gpu, k, w, ps, sess, bt)?;
    }
    hc_mix_batch(gpu, k, w, ps, il, "attn", bt)?;
    let (ssm_slot, _, _) = slots_before(a, il);
    gdn_step_batch(gpu, k, w, ps, sess, il, ssm_slot, bt, capture)?;
    hc_combine_batch(gpu, k, w, ps, bt)?;
    hc_mix_batch(gpu, k, w, ps, il, "ffn", bt)?;
    moe_step_batch_async(gpu, k, w, ps, il, bt)?;
    hc_combine_batch(gpu, k, w, ps, bt)?;
    Ok(())
}

/// Attention pre-selection half for a captured verify segment: indexer key
/// projection/pool/score, q/k/v projections, qk prep, KV append, and raw ring
/// save. Host QSA selection and attention run after the segment graph returns.
#[allow(clippy::too_many_arguments)]
fn verify_attn_pre(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    sess: &mut NvSession,
    ps: &mut PrefillScratch,
    il: usize,
    kv_slot: usize,
    idx_slot: usize,
    pos0: usize,
    bt: usize,
    capture: Option<VerifyCapture>,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let nb = (a.n_embd / 32) as u32;
    let bt_u = bt as u32;
    let n_cached_last = pos0 + bt;
    let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
    if ratio == 0 {
        return Err(ModelError(format!(
            "verify segment attention layer {il} has no indexer"
        )));
    }
    let width = a.indexer_top_k + ratio - 1;
    if width > MAX_DENSE_CELLS {
        return Err(ModelError(format!(
            "selection width {width} exceeds the kernel bound {MAX_DENSE_CELLS}"
        )));
    }
    let dim = a.indexer_dim;
    let n_rot = a.rope_dim_count as u32;

    // indexer raw keys + extended buffer
    k.bf16_gemm(
        gpu,
        w.resident(&format!("{b}indexer.k_proj.weight"))?,
        &ps.mixed,
        &mut ps.idx_k,
        a.n_embd as u32,
        dim as u32,
        bt_u,
    )?;
    if let Some(cap) = capture {
        let off = ((idx_slot * cap.max_t) * cap.idx_dim * 4) as u64;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                cap.idx_keys + off,
                ps.idx_k.cu_deviceptr(),
                bt * cap.idx_dim * 4,
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("indexer key capture: {e:?}")))?;
    }
    let ring = &sess.indexer[idx_slot].0;
    k.indexer_keys_ext_batch_state(
        gpu,
        &ps.idx_k,
        ring,
        &mut ps.idx_keys_ext,
        &ps.route_state,
        bt_u,
        ratio as u32,
        dim as u32,
    )?;

    // projections + q/k prep + KV append
    let cache_mixed = prepare_bf16_act(gpu, k, ps, &ps.mixed, bt * a.n_embd, bt >= 32)?;
    let mixed_cached = if cache_mixed {
        Some(ps.act_bf16.cu_deviceptr())
    } else {
        None
    };
    let wq = w.resident(&format!("{b}attn_q.weight"))?;
    q8_gemm_deq_maybe_cached(
        gpu,
        k,
        wq.cu_deviceptr(),
        wq.len(),
        &mut ps.contribs,
        &ps.mixed,
        mixed_cached,
        &mut ps.qg,
        nb,
        (2 * a.head_dim * a.n_head) as u32,
        bt_u,
    )?;
    let wk = w.resident(&format!("{b}attn_k.weight"))?;
    q8_gemm_deq_maybe_cached(
        gpu,
        k,
        wk.cu_deviceptr(),
        wk.len(),
        &mut ps.contribs,
        &ps.mixed,
        mixed_cached,
        &mut ps.kk,
        nb,
        (a.head_dim * a.n_head_kv) as u32,
        bt_u,
    )?;
    let wv = w.resident(&format!("{b}attn_v.weight"))?;
    q8_gemm_deq_maybe_cached(
        gpu,
        k,
        wv.cu_deviceptr(),
        wv.len(),
        &mut ps.contribs,
        &ps.mixed,
        mixed_cached,
        &mut ps.vv_a,
        nb,
        (a.head_dim * a.n_head_kv) as u32,
        bt_u,
    )?;
    k.qk_prep_batch(
        gpu,
        &mut ps.qg,
        &ps.kk,
        &mut ps.kn_a,
        w.resident_f32(&format!("{b}attn_q_norm.weight"))?,
        w.resident_f32(&format!("{b}attn_k_norm.weight"))?,
        pos0 as u32,
        &ps.route_state,
        w.theta_scale,
        a.rms_eps,
        n_rot,
        a.n_head as u32,
        a.n_head_kv as u32,
        bt_u,
    )?;
    let format = sess.kv_format;
    let mask = sess.kv_ring_mask;
    let layer = &mut sess.kv[kv_slot];
    match &mut layer.storage {
        KvStorage::Device { k: kbuf, v: vbuf } => {
            k.kv_append_batch(
                gpu,
                &ps.kn_a,
                &ps.vv_a,
                kbuf,
                vbuf,
                pos0 as u32,
                &ps.route_state,
                0,
                a.n_head_kv as u32,
                a.head_dim as u32,
                bt_u,
            )?;
        }
        KvStorage::Host { host, ring, .. } => {
            if format == KvFormat::Int8 {
                k.kv_append_host_q8_batch(
                    gpu,
                    &ps.kn_a,
                    &ps.vv_a,
                    host,
                    ring,
                    pos0 as u32,
                    &ps.route_state,
                    a.n_head_kv as u32,
                    a.head_dim as u32,
                    mask,
                    bt_u,
                )?;
            } else {
                k.kv_append_host_f16_batch(
                    gpu,
                    &ps.kn_a,
                    &ps.vv_a,
                    host,
                    ring,
                    pos0 as u32,
                    &ps.route_state,
                    a.n_head_kv as u32,
                    a.head_dim as u32,
                    mask,
                    bt_u,
                )?;
            }
        }
    }

    // indexer query + pooling + scoring
    let k_norm = w.resident_f32(&format!("{b}indexer.k_norm.weight"))?;
    let q_norm = w.resident_f32(&format!("{b}indexer.q_norm.weight"))?;
    let blocks = &mut sess.indexer[idx_slot].1;
    let keys = &ps.idx_keys_ext;
    let rows_q = a.indexer_n_heads.max(1) * dim;
    k.bf16_gemm(
        gpu,
        w.resident(&format!("{b}indexer.q_proj.weight"))?,
        &ps.mixed,
        &mut ps.idx_q,
        a.n_embd as u32,
        rows_q as u32,
        bt_u,
    )?;
    k.rms_norm_rows(
        gpu,
        &ps.idx_q,
        q_norm,
        &mut ps.idx_qn,
        dim as u32,
        a.rms_eps,
        bt_u * a.indexer_n_heads.max(1) as u32,
    )?;
    k.rope_batch(
        gpu,
        &mut ps.idx_qn,
        dim as u32,
        n_rot,
        pos0 as u32,
        &ps.route_state,
        a.indexer_n_heads.max(1) as u32,
        w.theta_scale,
        bt_u,
    )?;
    k.indexer_pool_complete_batch_dyn(
        gpu,
        keys,
        k_norm,
        blocks,
        &ps.route_state,
        bt_u,
        ratio as u32,
        dim as u32,
        a.rms_eps,
        w.theta_scale,
        n_rot,
    )?;
    k.indexer_pool_tail_batch(
        gpu,
        keys,
        k_norm,
        &mut ps.qsa_tails,
        pos0 as u32,
        &ps.route_state,
        (pos0 % ratio) as u32,
        bt_u,
        ratio as u32,
        width as u32,
        dim as u32,
        a.rms_eps,
        w.theta_scale,
        n_rot,
    )?;
    let stride = n_cached_last.div_ceil(ratio);
    // Fixed grid for graph replay: grid_x depends only on the window length
    // (and the capture-time stride, which is already in the select regime).
    let grid_x = {
        let want = 2048usize.div_ceil(bt.max(1));
        want.clamp(1, 512).min(stride.max(1)) as u32
    };
    k.indexer_score_batch(
        gpu,
        blocks,
        &ps.qsa_tails,
        &ps.idx_qn,
        &mut ps.qsa_scores,
        pos0 as u32,
        &ps.route_state,
        bt_u,
        grid_x,
        ratio as u32,
        a.indexer_n_heads as u32,
        dim as u32,
        stride as u32,
        0,
    )?;
    let ring = &mut sess.indexer[idx_slot].0;
    k.indexer_ring_save_batch_state(
        gpu,
        &ps.idx_keys_ext,
        ring,
        &ps.route_state,
        bt_u,
        ratio as u32,
        dim as u32,
    )?;
    Ok(())
}

/// Attention post-selection half for a captured verify segment: uses the cells
/// uploaded by the host between segment graphs and writes `ps.block_out`.
#[allow(clippy::too_many_arguments)]
fn verify_attn_post(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    sess: &mut NvSession,
    ps: &mut PrefillScratch,
    il: usize,
    kv_slot: usize,
    pos0: usize,
    bt: usize,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
    if ratio == 0 {
        return Err(ModelError(format!(
            "verify segment attention layer {il} has no indexer"
        )));
    }
    let width = a.indexer_top_k + ratio - 1;
    attend_batch_dispatch(
        gpu,
        k,
        sess,
        kv_slot,
        &ps.qg,
        &ps.cells_rows,
        &ps.cell_counts,
        &mut ps.attn_gated,
        pos0 as u32,
        &ps.route_state,
        width as u32,
        a.n_head as u32,
        a.n_head_kv as u32,
        a.gqa_group as u32,
        bt as u32,
    )?;
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}attn_output.weight"))?,
        &mut ps.contribs,
        &ps.attn_gated,
        &mut ps.block_out,
        (a.head_dim * a.n_head / 32) as u32,
        a.n_embd as u32,
        bt as u32,
    )?;
    Ok(())
}

/// Device-only body of one select-regime verify segment graph: the same work as
/// `enqueue_verify_body`, split at each QSA layer's score kernel so the host can
/// perform cell selection and upload the fixed-width cell lists between graphs.
#[allow(clippy::too_many_arguments)]
pub fn enqueue_verify_segment_body(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    sess: &mut NvSession,
    ps: &mut PrefillScratch,
    bt: usize,
    pos0: usize,
    capture: Option<VerifyCapture>,
    seg: usize,
    qsa: &[usize],
) -> R<()> {
    let a = &w.arch;
    if qsa.is_empty() || seg > qsa.len() {
        return Err(ModelError("verify segment: bad qsa segmentation".into()));
    }
    let bt_u = bt as u32;
    if seg == 0 {
        let emb_blocks = (a.n_embd / 256) as u32;
        k.q5k_embed_batch(
            gpu,
            w.resident("token_embd.weight")?,
            &mut ps.x,
            &ps.tok_ids,
            emb_blocks,
            bt_u,
        )?;
        k.hc_bcast_batch(
            gpu,
            &ps.x,
            &mut ps.res,
            a.n_embd as u32,
            a.hc_count as u32,
            bt_u,
        )?;
        let first = qsa[0];
        for il in 0..first {
            if !a.recurrent[il] {
                return Err(ModelError(format!(
                    "verify segment 0 expected recurrent layer before QSA, got {il}"
                )));
            }
            verify_recurrent_layer(gpu, k, w, sess, ps, il, bt, capture)?;
        }
        if a.ple_layers.contains(&first) {
            enqueue_ple_device(gpu, k, w, ps, sess, bt)?;
        }
        hc_mix_batch(gpu, k, w, ps, first, "attn", bt)?;
        let (_, kv_slot, idx_slot) = slots_before(a, first);
        verify_attn_pre(
            gpu, k, w, sess, ps, first, kv_slot, idx_slot, pos0, bt, capture,
        )?;
        return Ok(());
    }
    let prev = qsa[seg - 1];
    let (_, prev_kv, _) = slots_before(a, prev);
    verify_attn_post(gpu, k, w, sess, ps, prev, prev_kv, pos0, bt)?;
    hc_combine_batch(gpu, k, w, ps, bt)?;
    hc_mix_batch(gpu, k, w, ps, prev, "ffn", bt)?;
    moe_step_batch_async(gpu, k, w, ps, prev, bt)?;
    hc_combine_batch(gpu, k, w, ps, bt)?;
    if seg < qsa.len() {
        let cur = qsa[seg];
        for il in prev + 1..cur {
            if !a.recurrent[il] {
                return Err(ModelError(format!(
                    "verify segment {seg} expected recurrent layer before QSA, got {il}"
                )));
            }
            verify_recurrent_layer(gpu, k, w, sess, ps, il, bt, capture)?;
        }
        if a.ple_layers.contains(&cur) {
            enqueue_ple_device(gpu, k, w, ps, sess, bt)?;
        }
        hc_mix_batch(gpu, k, w, ps, cur, "attn", bt)?;
        let (_, kv_slot, idx_slot) = slots_before(a, cur);
        verify_attn_pre(
            gpu, k, w, sess, ps, cur, kv_slot, idx_slot, pos0, bt, capture,
        )?;
    } else {
        for il in prev + 1..a.n_layer {
            if !a.recurrent[il] {
                return Err(ModelError(format!(
                    "verify final segment expected recurrent layer, got {il}"
                )));
            }
            verify_recurrent_layer(gpu, k, w, sess, ps, il, bt, capture)?;
        }
    }
    Ok(())
}

/// Record the async D2H of the current QSA score matrix for a select-regime
/// verify segment.
pub fn fetch_verify_scores(gpu: &Gpu, ps: &mut PrefillScratch, bt: usize, stride: usize) -> R<()> {
    let n = bt * stride;
    if ps.qsa_scores_pinned.len() < n || ps.qsa_scores.len() < n {
        return Err(ModelError(format!(
            "verify qsa scores buffer too small: need {n} floats, have {}",
            ps.qsa_scores.len()
        )));
    }
    unsafe {
        cuda_core::memory::memcpy_dtoh_async(
            ps.qsa_scores_pinned.as_mut_ptr(),
            ps.qsa_scores.cu_deviceptr(),
            n * std::mem::size_of::<f32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("verify qsa score d2h: {e:?}")))?;
    ps.scores_event
        .record(&gpu.stream)
        .map_err(|e| ModelError(format!("verify qsa event record: {e:?}")))?;
    Ok(())
}

/// Wait for the score D2H while servicing expert demand uploads.
pub fn wait_verify_scores(w: &NvWeights, ps: &PrefillScratch) -> R<()> {
    loop {
        if ps
            .scores_event
            .query()
            .map_err(|e| ModelError(format!("verify qsa event query: {e:?}")))?
        {
            return Ok(());
        }
        w.service_demand()?;
        std::hint::spin_loop();
    }
}

/// Host QSA cell selection for a select-regime verify window: applies the
/// partial-tail bias, runs the shared ordering against the pinned scores, and
/// uploads fixed-width cell rows/counts for the next segment graph.
pub fn qsa_select_verify_host(
    gpu: &Gpu,
    ps: &mut PrefillScratch,
    pos0: usize,
    bt: usize,
    ratio: usize,
    width: usize,
    stride: usize,
) -> R<()> {
    let need = bt * stride;
    if ps.qsa_scores_pinned.len() < need || width > ps.cells_rows_pinned.len() / bt.max(1) {
        return Err(ModelError(
            "qsa_select_verify_host: scratch too small".into(),
        ));
    }
    {
        let sp = ps.qsa_scores_pinned.as_mut_slice();
        for i in 0..bt {
            let n_cached = pos0 + i + 1;
            if n_cached > width && !n_cached.is_multiple_of(ratio) {
                let nb = n_cached.div_ceil(ratio);
                sp[i * stride + nb - 1] += 1e9f32;
            }
        }
    }
    let scores_all = ps.qsa_scores_pinned.as_slice();
    let cells_all = &mut ps.cells_rows_pinned.as_mut_slice()[..bt * width];
    let counts_all = &mut ps.cell_counts_pinned.as_mut_slice()[..bt];
    let work = bt.saturating_mul(stride);
    let nthreads = if work >= 32 * 1024 {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 16))
            .unwrap_or(4)
            .min(bt.max(1))
    } else {
        1
    };
    let per = bt.div_ceil(nthreads).max(1);
    let result: R<()> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut rest_cells = cells_all;
        let mut rest_counts = counts_all;
        let mut i0 = 0usize;
        while i0 < bt {
            let i1 = (i0 + per).min(bt);
            let n = i1 - i0;
            let (cell_chunk, cells_tail) = rest_cells.split_at_mut(n * width);
            rest_cells = cells_tail;
            let (count_chunk, counts_tail) = rest_counts.split_at_mut(n);
            rest_counts = counts_tail;
            handles.push(scope.spawn(move || -> R<()> {
                let mut sel: Vec<u32> = Vec::with_capacity(width);
                let mut order: Vec<u64> = Vec::new();
                for k in 0..n {
                    let i = i0 + k;
                    let n_cached = pos0 + i + 1;
                    let cell_row = &mut cell_chunk[k * width..(k + 1) * width];
                    if n_cached <= width {
                        for (c, v) in cell_row.iter_mut().take(n_cached).enumerate() {
                            *v = c as u32;
                        }
                        count_chunk[k] = n_cached as u32;
                        continue;
                    }
                    let nb = n_cached.div_ceil(ratio);
                    let sc = &scores_all[i * stride..i * stride + nb];
                    qsa_select::cells_from_blocks_into(
                        sc, ratio, n_cached, width, &mut sel, &mut order,
                    );
                    if sel.len() != width {
                        return Err(ModelError(format!(
                            "qsa selection returned {} cells, expected {width}",
                            sel.len()
                        )));
                    }
                    forward::note_selection(sc, &sel, ratio);
                    qsa_select::dump_selection(pos0 + i, n_cached, sc, &sel);
                    cell_row.copy_from_slice(&sel);
                    count_chunk[k] = width as u32;
                }
                Ok(())
            }));
            i0 = i1;
        }
        for h in handles {
            match h.join() {
                Ok(r) => r?,
                Err(_) => return Err(ModelError("qsa host selection thread panicked".into())),
            }
        }
        Ok(())
    });
    result?;
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            ps.cells_rows.cu_deviceptr(),
            ps.cells_rows_pinned.as_ptr(),
            bt * width * std::mem::size_of::<u32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("qsa verify cells h2d: {e:?}")))?;
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            ps.cell_counts.cu_deviceptr(),
            ps.cell_counts_pinned.as_ptr(),
            bt * std::mem::size_of::<u32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("qsa verify counts h2d: {e:?}")))?;
    Ok(())
}

/// Eager verify tail: status D2H, done marker, service uploads until done, and
/// validate every layer's `moe_wait_batch` status.
pub fn finish_verify_chunk(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    sess: &mut NvSession,
    ps: &mut PrefillScratch,
    seq: u32,
    bt: usize,
) -> R<()> {
    let a = &w.arch;
    unsafe {
        cuda_core::memory::memcpy_dtoh_async(
            ps.status_async_pinned.as_mut_ptr(),
            ps.wait_status_async.cu_deviceptr(),
            a.n_layer * std::mem::size_of::<u32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("wait status d2h: {e:?}")))?;
    k.mark_done(gpu, w.shared_done(), seq)?;
    w.wait_token_demand(seq)?;
    w.end_batch_pins();
    let status = ps.status_async_pinned.as_slice();
    if let Some((l, &stv)) = status
        .iter()
        .enumerate()
        .take(a.n_layer)
        .find(|(_, &s)| s != 1)
    {
        return Err(ModelError(format!(
            "batch MoE wait failed in layer {l} (status {stv})"
        )));
    }
    w.prefill_add(1, bt as u64, 0, 0, 0);
    sess.pos += bt;
    Ok(())
}

/// One chunk of tokens at positions `pos0 .. pos0 + chunk.len()` through all
/// layers. Returns nothing; the logits of the last token are produced by
/// `head_logits` after the final chunk.
#[allow(clippy::too_many_arguments)]
pub fn forward_chunk(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    sess: &mut NvSession,
    ps: &mut PrefillScratch,
    chunk: &[u32],
    pos0: usize,
    capture: Option<VerifyCapture>,
) -> R<()> {
    let a = &w.arch;
    let bt = chunk.len();
    if bt == 0 || bt > ps.bt {
        return Err(ModelError(format!(
            "prefill chunk of {bt} tokens exceeds scratch of {}",
            ps.bt
        )));
    }
    for &tok in chunk {
        if tok >= a.vocab as u32 {
            return Err(ModelError(format!("token {tok} out of vocabulary range")));
        }
    }
    if let Some(cap) = capture {
        if bt <= crate::backend::nvidia::mtp::MAX_SPEC_T {
            let seq = prepare_verify_chunk(gpu, w, sess, ps, chunk, pos0)?;
            enqueue_verify_body(gpu, k, w, sess, ps, bt, pos0, Some(cap), true)?;
            finish_verify_chunk(gpu, k, w, sess, ps, seq, bt)?;
            return Ok(());
        }
    }
    let capture: Option<VerifyCapture> = None;
    let async_moe = false;
    let bt_u = bt as u32;
    if sess.kv_host_backed {
        let (rs, re) = kv::ring_range_after(
            sess.kv_ring_start,
            sess.kv_ring_end,
            pos0 as u32,
            bt as u32,
            sess.kv_resident as u32,
        );
        sess.kv_ring_start = rs;
        sess.kv_ring_end = re;
    }
    {
        let st = ps.route_state_pinned.as_mut_slice();
        st[DS_TOK] = chunk[0];
        st[DS_POS] = pos0 as u32;
        st[DS_SEQ] = 0;
        st[DS_HEAD_BASE] = 0;
        st[DS_BT] = bt as u32;
        st[forward::DS_KV_RING_START] = if sess.kv_host_backed {
            sess.kv_ring_start
        } else {
            0
        };
        st[forward::DS_KV_RING_END] = if sess.kv_host_backed {
            sess.kv_ring_end
        } else {
            0
        };
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                ps.route_state.cu_deviceptr(),
                ps.route_state_pinned.as_ptr() as *const _,
                DS_WORDS * std::mem::size_of::<u32>(),
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("route state h2d: {e:?}")))?;
    }

    // embedding gather + broadcast into the HC streams
    ps.tok_ids_pinned.as_mut_slice()[..bt].copy_from_slice(chunk);
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            ps.tok_ids.cu_deviceptr(),
            ps.tok_ids_pinned.as_ptr(),
            std::mem::size_of_val(chunk),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("tok ids h2d: {e:?}")))?;
    let emb_blocks = (a.n_embd / 256) as u32;
    k.q5k_embed_batch(
        gpu,
        w.resident("token_embd.weight")?,
        &mut ps.x,
        &ps.tok_ids,
        emb_blocks,
        bt_u,
    )?;
    k.hc_bcast_batch(
        gpu,
        &ps.x,
        &mut ps.res,
        a.n_embd as u32,
        a.hc_count as u32,
        bt_u,
    )?;

    w.profile_begin_chunk(bt as u32);
    let prof = std::env::var_os("INFERRAM_PREFILL_PROFILE").is_some();
    let mut pt = [0.0f64; 8];
    let mut pc = std::time::Instant::now();
    if prof {
        gpu.stream
            .synchronize()
            .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
        pc = std::time::Instant::now();
    }
    let mut st = ChunkStats::default();
    let mut ssm_slot = 0usize;
    let mut kv_slot = 0usize;
    let mut idx_slot = 0usize;
    let mut pending_combine = false;
    for il in 0..a.n_layer {
        if prof {
            gpu.stream
                .synchronize()
                .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
            let n = std::time::Instant::now();
            if il == 1 {
                pt[0] += n.duration_since(pc).as_secs_f64() * 1e3;
                pc = n;
            }
        }
        if a.ple_layers.contains(&il) {
            if pending_combine {
                // PLE reads and overwrites res, so the previous layer's combine
                // cannot be deferred past it.
                hc_combine_batch(gpu, k, w, ps, bt)?;
                pending_combine = false;
            }
            if bt < 32 {
                for (p, &tok) in chunk.iter().enumerate() {
                    ple_step_row(gpu, k, w, ps, sess, tok, p)?;
                }
            } else {
                ple_layer_batch(gpu, k, w, ps, sess, chunk)?;
            }
        }
        if prof && il == 1 {
            gpu.stream
                .synchronize()
                .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
            let n = std::time::Instant::now();
            pt[0] += n.duration_since(pc).as_secs_f64() * 1e3;
            pc = n;
        }
        hc_mix_batch_inner(gpu, k, w, ps, il, "attn", bt, pending_combine)?;
        pending_combine = false;
        if prof {
            gpu.stream
                .synchronize()
                .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
            let n = std::time::Instant::now();
            pt[1] += n.duration_since(pc).as_secs_f64() * 1e3;
            pc = n;
        }
        if a.recurrent[il] {
            gdn_step_batch(gpu, k, w, ps, sess, il, ssm_slot, bt, capture)?;
            if prof {
                gpu.stream
                    .synchronize()
                    .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
                let n = std::time::Instant::now();
                pt[2] += n.duration_since(pc).as_secs_f64() * 1e3;
                pc = n;
            }
            ssm_slot += 1;
        } else {
            attn_step_batch(
                gpu, k, w, ps, sess, il, kv_slot, idx_slot, pos0, bt, capture, async_moe,
            )?;
            if prof {
                gpu.stream
                    .synchronize()
                    .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
                let n = std::time::Instant::now();
                pt[3] += n.duration_since(pc).as_secs_f64() * 1e3;
                pc = n;
            }
            kv_slot += 1;
            if a.compress_ratios.get(il).copied().unwrap_or(0) > 0 {
                idx_slot += 1;
            }
        }
        if prof {
            let n = std::time::Instant::now();
            pt[4] += n.duration_since(pc).as_secs_f64() * 1e3;
            pc = n;
        }
        hc_mix_batch_inner(gpu, k, w, ps, il, "ffn", bt, true)?;
        if prof {
            gpu.stream
                .synchronize()
                .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
            let n = std::time::Instant::now();
            pt[5] += n.duration_since(pc).as_secs_f64() * 1e3;
            pc = n;
        }
        moe_step_batch(gpu, k, w, ps, il, bt, &mut st)?;
        if prof {
            gpu.stream
                .synchronize()
                .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
            let n = std::time::Instant::now();
            pt[6] += n.duration_since(pc).as_secs_f64() * 1e3;
            pc = n;
        }
        if il + 1 < a.n_layer {
            pending_combine = true;
        } else {
            hc_combine_batch(gpu, k, w, ps, bt)?;
        }
        if prof {
            gpu.stream
                .synchronize()
                .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
            let n = std::time::Instant::now();
            pt[7] += n.duration_since(pc).as_secs_f64() * 1e3;
            pc = n;
        }
    }
    if prof {
        eprintln!("prefill profile chunk bt={bt} pos0={pos0} ms: ple={:.1} hcmix_a={:.1} gdn={:.1} attn={:.1} hccomb={:.1} hcmix_f={:.1} moe={:.1} hccomb2={:.1} sum={:.1} | upload {:.1}ms {} blobs {} waves",
            pt[0],pt[1],pt[2],pt[3],pt[4],pt[5],pt[6],pt[7],pt.iter().sum::<f64>(), st.upload_ns as f64/1e6, st.blobs, st.waves);
    }
    w.prefill_add(1, bt as u64, st.upload_ns, st.blobs, st.waves);
    sess.pos += bt;
    Ok(())
}

/// Final HC mix + output head for the last token of the last chunk, using the
/// decode scratch for the single-row tail (same arithmetic as the decode tail).
pub fn head_logits(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    scratch: &mut Scratch,
    ps: &PrefillScratch,
    bt: usize,
) -> R<Vec<f32>> {
    let a = &w.arch;
    if bt == 0 {
        return Err(ModelError("prefill head: empty chunk".into()));
    }
    let last = bt - 1;
    let res_ptr = ps.res.cu_deviceptr() + (last * a.hc_dim * 4) as u64;
    forward::head_logits_from_row(gpu, k, w, scratch, res_ptr)
}

fn hc_mix_batch(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    il: usize,
    side: &str,
    bt: usize,
) -> R<()> {
    hc_mix_batch_inner(gpu, k, w, ps, il, side, bt, false)
}

/// `combine` fuses the pending `hc_combine_batch` (res += block_out * inject)
/// into the leading grouped norm, so the updated residual is normalized in the
/// same pass instead of being read back by a separate kernel.
#[allow(clippy::too_many_arguments)]
fn hc_mix_batch_inner(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    il: usize,
    side: &str,
    bt: usize,
    combine: bool,
) -> R<()> {
    let a = &w.arch;
    let eps = a.rms_eps;
    let inv_hc = 1.0 / a.hc_count as f32;
    let b = format!("blk.{il}.hc_{side}_");
    let bt_u = bt as u32;
    let gamma = w.resident_f32(&format!("{b}norm.weight"))?;
    if combine {
        k.hc_combine_norm_batch(
            gpu,
            &mut ps.res,
            &ps.block_out,
            &ps.inject,
            gamma,
            &mut ps.xn,
            a.n_embd as u32,
            a.hc_count as u32,
            eps,
            inv_hc,
            bt_u,
        )?;
    } else {
        k.hc_grouped_norm_batch(
            gpu,
            &ps.res,
            gamma,
            &mut ps.xn,
            a.n_embd as u32,
            a.hc_count as u32,
            eps,
            bt_u,
        )?;
    }
    let col_bytes = a.hc_dim / 32 * 34;
    let dn = w.resident(&format!("{b}down_inject.weight"))?;
    // Convert xn once and reuse it for both HC down and inject projections;
    // the low-rank activation gets its own slice after silu_scaled.
    let xn_bf16_len = bt * (a.hc_dim / 2);
    let lo_bf16_len = bt * (a.hc_low_rank / 2);
    let cache_bf16 = bt >= 32
        && a.hc_dim.is_multiple_of(2)
        && a.hc_low_rank.is_multiple_of(2)
        && ps.act_bf16.len() >= xn_bf16_len + lo_bf16_len
        && gpu.cublas().is_some();
    if cache_bf16 {
        k.f32_to_bf16_raw(
            gpu,
            &ps.xn,
            ps.act_bf16.cu_deviceptr(),
            xn_bf16_len,
            xn_bf16_len as u32,
        )?;
    }
    if cache_bf16 {
        q8_gemm_deq_cached(
            gpu,
            k,
            dn.cu_deviceptr(),
            a.hc_low_rank * col_bytes,
            &mut ps.contribs,
            ps.act_bf16.cu_deviceptr(),
            &ps.xn,
            &mut ps.lo,
            (a.hc_dim / 32) as u32,
            a.hc_low_rank as u32,
            bt_u,
        )?;
    } else {
        q8_gemm_deq(
            gpu,
            k,
            dn.cu_deviceptr(),
            a.hc_low_rank * col_bytes,
            &mut ps.contribs,
            &ps.xn,
            &mut ps.lo,
            (a.hc_dim / 32) as u32,
            a.hc_low_rank as u32,
            bt_u,
        )?;
    }
    k.silu_scaled_rows(gpu, &mut ps.lo, inv_hc, a.hc_low_rank as u32, bt_u)?;
    let up = w.resident(&format!("{b}up.weight"))?;
    if cache_bf16 {
        let lo_bf16_ptr = ps.act_bf16.cu_deviceptr() + (xn_bf16_len * 4) as u64;
        k.f32_to_bf16_raw(gpu, &ps.lo, lo_bf16_ptr, lo_bf16_len, lo_bf16_len as u32)?;
        q8_gemm_deq_cached(
            gpu,
            k,
            up.cu_deviceptr(),
            up.len(),
            &mut ps.contribs,
            lo_bf16_ptr,
            &ps.lo,
            &mut ps.gate,
            (a.hc_low_rank / 32) as u32,
            a.hc_dim as u32,
            bt_u,
        )?;
    } else {
        q8_gemm_deq_w(
            gpu,
            k,
            up,
            &mut ps.contribs,
            &ps.lo,
            &mut ps.gate,
            (a.hc_low_rank / 32) as u32,
            a.hc_dim as u32,
            bt_u,
        )?;
    }
    k.hc_mix_mean_batch(
        gpu,
        &ps.xn,
        &ps.gate,
        &mut ps.mixed,
        a.n_embd as u32,
        a.hc_count as u32,
        inv_hc,
        bt_u,
    )?;
    if cache_bf16 {
        q8_gemm_deq_cached(
            gpu,
            k,
            dn.cu_deviceptr() + (a.hc_low_rank as u64) * col_bytes as u64,
            a.hc_count * col_bytes,
            &mut ps.contribs,
            ps.act_bf16.cu_deviceptr(),
            &ps.xn,
            &mut ps.inject,
            (a.hc_dim / 32) as u32,
            a.hc_count as u32,
            bt_u,
        )?;
    } else {
        q8_gemm_deq(
            gpu,
            k,
            dn.cu_deviceptr() + (a.hc_low_rank as u64) * col_bytes as u64,
            a.hc_count * col_bytes,
            &mut ps.contribs,
            &ps.xn,
            &mut ps.inject,
            (a.hc_dim / 32) as u32,
            a.hc_count as u32,
            bt_u,
        )?;
    }
    Ok(())
}

fn hc_combine_batch(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    bt: usize,
) -> R<()> {
    let a = &w.arch;
    k.hc_combine_batch(
        gpu,
        &mut ps.res,
        &ps.block_out,
        &ps.inject,
        a.n_embd as u32,
        a.hc_count as u32,
        1.0 / a.hc_count as f32,
        bt as u32,
    )
}

fn gdn_wy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INFERRAM_GDN_WY").ok().as_deref() != Some("0"))
}

#[allow(clippy::too_many_arguments)]
fn gdn_step_batch(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    sess: &mut NvSession,
    il: usize,
    ssm_slot: usize,
    bt: usize,
    capture: Option<VerifyCapture>,
) -> R<()> {
    let a = &w.arch;
    let eps = a.rms_eps;
    let b = format!("blk.{il}.");
    let col_bytes = a.n_embd / 32 * 34;
    let nb = (a.n_embd / 32) as u32;
    let bt_u = bt as u32;
    let qkv_cols = 2 * a.ssm_state * a.ssm_k_heads + a.ssm_inner;
    let qkvg = w.resident(&format!("{b}attn_qkv_gate.weight"))?;
    let cache_mixed = prepare_bf16_act(gpu, k, ps, &ps.mixed, bt * a.n_embd, bt >= 32)?;
    let mixed_cached = if cache_mixed {
        Some(ps.act_bf16.cu_deviceptr())
    } else {
        None
    };
    q8_gemm_deq_maybe_cached(
        gpu,
        k,
        qkvg.cu_deviceptr(),
        qkv_cols * col_bytes,
        &mut ps.contribs,
        &ps.mixed,
        mixed_cached,
        &mut ps.qkv,
        nb,
        qkv_cols as u32,
        bt_u,
    )?;
    q8_gemm_deq_maybe_cached(
        gpu,
        k,
        qkvg.cu_deviceptr() + (qkv_cols as u64) * col_bytes as u64,
        a.ssm_inner * col_bytes,
        &mut ps.contribs,
        &ps.mixed,
        mixed_cached,
        &mut ps.z,
        nb,
        a.ssm_inner as u32,
        bt_u,
    )?;
    let ba = w.resident(&format!("{b}ssm_beta_alpha.weight"))?;
    q8_gemm_deq_maybe_cached(
        gpu,
        k,
        ba.cu_deviceptr(),
        2 * a.ssm_v_heads * col_bytes,
        &mut ps.contribs,
        &ps.mixed,
        mixed_cached,
        &mut ps.ba_raw,
        nb,
        (2 * a.ssm_v_heads) as u32,
        bt_u,
    )?;
    if let Some(cap) = capture {
        let qoff = ((ssm_slot * cap.max_t) * cap.conv_channels * 4) as u64;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                cap.gdn_qkv + qoff,
                ps.qkv.cu_deviceptr(),
                bt * cap.conv_channels * 4,
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("gdn qkv capture: {e:?}")))?;
        let boff = ((ssm_slot * cap.max_t) * cap.ba_width * 4) as u64;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                cap.gdn_ba + boff,
                ps.ba_raw.cu_deviceptr(),
                bt * cap.ba_width * 4,
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("gdn ba capture: {e:?}")))?;
    }
    k.gdn_beta_g_batch_comb(
        gpu,
        &ps.ba_raw,
        w.resident_f32(&format!("{b}ssm_dt.bias"))?,
        w.resident_f32(&format!("{b}ssm_a"))?,
        &mut ps.beta,
        &mut ps.g,
        a.ssm_v_heads as u32,
        bt_u,
    )?;
    {
        let (_, conv) = &mut sess.ssm[ssm_slot];
        k.gdn_conv_batch(
            gpu,
            &mut ps.g_conv,
            conv,
            &ps.qkv,
            w.resident_f32(&format!("{b}ssm_conv1d.weight"))?,
            a.ssm_conv_channels as u32,
            a.ssm_conv_kernel as u32,
            bt_u,
        )?;
    }
    let kh = a.ssm_k_heads;
    let st = a.ssm_state;
    let vh = a.ssm_v_heads;
    let q_elems = st * kh;
    k.gdn_l2_norm_qk_batch(
        gpu,
        &ps.g_conv,
        &mut ps.qn,
        &mut ps.kn,
        a.ssm_conv_channels as u32,
        q_elems as u32,
        kh as u32,
        st as u32,
        eps,
        bt_u,
    )?;
    if bt >= 32 && gdn_wy_enabled() {
        k.gdn_wy_prep_batch(
            gpu,
            &ps.qn,
            &ps.kn,
            &ps.beta,
            &ps.g,
            &mut ps.gdn_wy_gamma,
            &mut ps.gdn_wy_t,
            &mut ps.gdn_wy_p,
            bt_u,
            kh as u32,
            vh as u32,
        )?;
        let (state, _) = &mut sess.ssm[ssm_slot];
        k.gdn_wy_scan_batch(
            gpu,
            state,
            &ps.qn,
            &ps.kn,
            &ps.g_conv,
            &ps.beta,
            &ps.gdn_wy_gamma,
            &ps.gdn_wy_t,
            &ps.gdn_wy_p,
            &mut ps.o,
            (2 * q_elems) as u32,
            a.ssm_conv_channels as u32,
            bt_u,
            kh as u32,
            vh as u32,
        )?;
    } else {
        let (state, _) = &mut sess.ssm[ssm_slot];
        k.gdn_recurrence_batch(
            gpu,
            state,
            &ps.qn,
            &ps.kn,
            &ps.g_conv,
            (2 * q_elems) as u32,
            a.ssm_conv_channels as u32,
            &ps.beta,
            &ps.g,
            &mut ps.o,
            st as u32,
            kh as u32,
            vh as u32,
            bt_u,
        )?;
    }
    k.rms_norm_rows(
        gpu,
        &ps.o,
        w.resident_f32(&format!("{b}ssm_norm.weight"))?,
        &mut ps.g_gn,
        st as u32,
        eps,
        bt_u * vh as u32,
    )?;
    k.sigmoid_mul_rows(gpu, &mut ps.g_gn, &ps.z, a.ssm_inner as u32, bt_u)?;
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}ssm_out.weight"))?,
        &mut ps.contribs,
        &ps.g_gn,
        &mut ps.block_out,
        (a.ssm_inner / 32) as u32,
        a.n_embd as u32,
        bt_u,
    )?;
    Ok(())
}

/// Rebuild one recurrent layer's state and conv history after a rejected verify
/// window from the captured per-row `qkv`/`ba_raw` inputs, without replaying
/// the whole model. The pre-window state/conv must already be restored.
#[allow(clippy::too_many_arguments)]
pub fn restore_gdn_checkpoint(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    sess: &mut NvSession,
    il: usize,
    ssm_slot: usize,
    bt: usize,
    cap: VerifyCapture,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let eps = a.rms_eps;
    let bt_u = bt as u32;
    let qoff = ((ssm_slot * cap.max_t) * cap.conv_channels * 4) as u64;
    let boff = ((ssm_slot * cap.max_t) * cap.ba_width * 4) as u64;
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ps.qkv.cu_deviceptr(),
            cap.gdn_qkv + qoff,
            bt * cap.conv_channels * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("gdn qkv restore: {e:?}")))?;
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ps.ba_raw.cu_deviceptr(),
            cap.gdn_ba + boff,
            bt * cap.ba_width * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("gdn ba restore: {e:?}")))?;
    k.gdn_beta_g_batch_comb(
        gpu,
        &ps.ba_raw,
        w.resident_f32(&format!("{b}ssm_dt.bias"))?,
        w.resident_f32(&format!("{b}ssm_a"))?,
        &mut ps.beta,
        &mut ps.g,
        a.ssm_v_heads as u32,
        bt_u,
    )?;
    {
        let (_, conv) = &mut sess.ssm[ssm_slot];
        k.gdn_conv_batch(
            gpu,
            &mut ps.g_conv,
            conv,
            &ps.qkv,
            w.resident_f32(&format!("{b}ssm_conv1d.weight"))?,
            a.ssm_conv_channels as u32,
            a.ssm_conv_kernel as u32,
            bt_u,
        )?;
    }
    let kh = a.ssm_k_heads;
    let st = a.ssm_state;
    let vh = a.ssm_v_heads;
    let q_elems = st * kh;
    k.gdn_l2_norm_qk_batch(
        gpu,
        &ps.g_conv,
        &mut ps.qn,
        &mut ps.kn,
        a.ssm_conv_channels as u32,
        q_elems as u32,
        kh as u32,
        st as u32,
        eps,
        bt_u,
    )?;
    {
        let (state, _) = &mut sess.ssm[ssm_slot];
        k.gdn_recurrence_batch(
            gpu,
            state,
            &ps.qn,
            &ps.kn,
            &ps.g_conv,
            (2 * q_elems) as u32,
            a.ssm_conv_channels as u32,
            &ps.beta,
            &ps.g,
            &mut ps.o,
            st as u32,
            kh as u32,
            vh as u32,
            bt_u,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attend_batch_dispatch(
    gpu: &Gpu,
    k: &NvKernels,
    sess: &NvSession,
    kv_slot: usize,
    qg: &DeviceBuffer<f32>,
    cells: &DeviceBuffer<u32>,
    counts: &DeviceBuffer<u32>,
    out: &mut DeviceBuffer<f32>,
    pos0: u32,
    state: &DeviceBuffer<u32>,
    width: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    bt: u32,
) -> R<()> {
    let use_tc = bt >= 32 && width <= MAX_DENSE_CELLS as u32;
    match &sess.kv[kv_slot].storage {
        KvStorage::Device { k: kbuf, v: vbuf } => {
            if use_tc {
                k.attend_batch_tc(
                    gpu, qg, kbuf, vbuf, cells, counts, out, pos0, state, width, n_head, n_kv,
                    gqa_group, bt,
                )
            } else {
                k.attend_batch(
                    gpu, qg, kbuf, vbuf, cells, counts, out, pos0, state, width, n_head, n_kv,
                    gqa_group, bt,
                )
            }
        }
        KvStorage::Host { host, ring, stage } => {
            if use_tc {
                k.attend_batch_host_tc(
                    gpu,
                    qg,
                    host,
                    ring,
                    &stage.blocks,
                    &stage.table,
                    cells,
                    counts,
                    out,
                    pos0,
                    state,
                    width,
                    n_head,
                    n_kv,
                    gqa_group,
                    bt,
                    sess.kv_ring_mask,
                    sess.kv_ring_start,
                    sess.kv_ring_end,
                    sess.kv_format.as_u32(),
                )
            } else {
                k.attend_batch_host(
                    gpu,
                    qg,
                    host,
                    ring,
                    &stage.blocks,
                    &stage.table,
                    cells,
                    counts,
                    out,
                    pos0,
                    state,
                    width,
                    n_head,
                    n_kv,
                    gqa_group,
                    bt,
                    sess.kv_ring_mask,
                    sess.kv_ring_start,
                    sess.kv_ring_end,
                    sess.kv_format.as_u32(),
                )
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attn_step_batch(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    sess: &mut NvSession,
    il: usize,
    kv_slot: usize,
    idx_slot: usize,
    pos0: usize,
    bt: usize,
    capture: Option<VerifyCapture>,
    async_moe: bool,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let nb = (a.n_embd / 32) as u32;
    let bt_u = bt as u32;
    let n_cached_last = pos0 + bt;
    let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
    let width = a.indexer_top_k + ratio.saturating_sub(1);
    if width > MAX_DENSE_CELLS {
        return Err(ModelError(format!(
            "selection width {width} exceeds the kernel bound {MAX_DENSE_CELLS}"
        )));
    }
    if ratio == 0 && n_cached_last > MAX_DENSE_CELLS {
        return Err(ModelError(format!(
            "layer {il} has no indexer (compress ratio 0) and {n_cached_last} cells > {MAX_DENSE_CELLS}"
        )));
    }
    let select_any = ratio > 0 && n_cached_last > width;
    let dim = a.indexer_dim;
    let n_rot = a.rope_dim_count as u32;
    let prof = std::env::var_os("INFERRAM_PREFILL_PROFILE").is_some();
    let mut tqsa = 0.0;
    let mut tattn = 0.0;
    let mut ts_score = 0.0f64;
    let mut ts_d2h = 0.0f64;
    let mut ts_host = 0.0f64;

    // indexer raw keys for all positions of the chunk
    if ratio > 0 {
        k.bf16_gemm(
            gpu,
            w.resident(&format!("{b}indexer.k_proj.weight"))?,
            &ps.mixed,
            &mut ps.idx_k,
            a.n_embd as u32,
            dim as u32,
            bt_u,
        )?;
        if let Some(cap) = capture {
            let off = ((idx_slot * cap.max_t) * cap.idx_dim * 4) as u64;
            unsafe {
                cuda_core::memory::memcpy_dtod_async(
                    cap.idx_keys + off,
                    ps.idx_k.cu_deviceptr(),
                    bt * cap.idx_dim * 4,
                    gpu.stream.cu_stream(),
                )
            }
            .map_err(|e| ModelError(format!("indexer key capture: {e:?}")))?;
        }
        let prefix = pos0 % ratio;
        if async_moe {
            let ring = &sess.indexer[idx_slot].0;
            k.indexer_keys_ext_batch_state(
                gpu,
                &ps.idx_k,
                ring,
                &mut ps.idx_keys_ext,
                &ps.route_state,
                bt_u,
                ratio as u32,
                dim as u32,
            )?;
        } else {
            let ring_ptr = sess.indexer[idx_slot].0.cu_deviceptr();
            let ext_ptr = ps.idx_keys_ext.cu_deviceptr();
            if prefix > 0 {
                unsafe {
                    cuda_core::memory::memcpy_dtod_async(
                        ext_ptr,
                        ring_ptr,
                        prefix * dim * std::mem::size_of::<f32>(),
                        gpu.stream.cu_stream(),
                    )
                }
                .map_err(|e| ModelError(format!("indexer ring prefix copy: {e:?}")))?;
            }
            unsafe {
                cuda_core::memory::memcpy_dtod_async(
                    ext_ptr + (prefix * dim * 4) as u64,
                    ps.idx_k.cu_deviceptr(),
                    bt * dim * std::mem::size_of::<f32>(),
                    gpu.stream.cu_stream(),
                )
            }
            .map_err(|e| ModelError(format!("indexer key ext copy: {e:?}")))?;
        }
    }

    // projections + q/k prep + KV append
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}attn_q.weight"))?,
        &mut ps.contribs,
        &ps.mixed,
        &mut ps.qg,
        nb,
        (2 * a.head_dim * a.n_head) as u32,
        bt_u,
    )?;
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}attn_k.weight"))?,
        &mut ps.contribs,
        &ps.mixed,
        &mut ps.kk,
        nb,
        (a.head_dim * a.n_head_kv) as u32,
        bt_u,
    )?;
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}attn_v.weight"))?,
        &mut ps.contribs,
        &ps.mixed,
        &mut ps.vv_a,
        nb,
        (a.head_dim * a.n_head_kv) as u32,
        bt_u,
    )?;
    k.qk_prep_batch(
        gpu,
        &mut ps.qg,
        &ps.kk,
        &mut ps.kn_a,
        w.resident_f32(&format!("{b}attn_q_norm.weight"))?,
        w.resident_f32(&format!("{b}attn_k_norm.weight"))?,
        pos0 as u32,
        &ps.route_state,
        w.theta_scale,
        a.rms_eps,
        n_rot,
        a.n_head as u32,
        a.n_head_kv as u32,
        bt_u,
    )?;
    let format = sess.kv_format;
    let mask = sess.kv_ring_mask;
    let layer = &mut sess.kv[kv_slot];
    match &mut layer.storage {
        KvStorage::Device { k: kbuf, v: vbuf } => {
            k.kv_append_batch(
                gpu,
                &ps.kn_a,
                &ps.vv_a,
                kbuf,
                vbuf,
                pos0 as u32,
                &ps.route_state,
                0,
                a.n_head_kv as u32,
                a.head_dim as u32,
                bt_u,
            )?;
        }
        KvStorage::Host { host, ring, .. } => {
            if format == KvFormat::Int8 {
                k.kv_append_host_q8_batch(
                    gpu,
                    &ps.kn_a,
                    &ps.vv_a,
                    host,
                    ring,
                    pos0 as u32,
                    &ps.route_state,
                    a.n_head_kv as u32,
                    a.head_dim as u32,
                    mask,
                    bt_u,
                )?;
            } else {
                k.kv_append_host_f16_batch(
                    gpu,
                    &ps.kn_a,
                    &ps.vv_a,
                    host,
                    ring,
                    pos0 as u32,
                    &ps.route_state,
                    a.n_head_kv as u32,
                    a.head_dim as u32,
                    mask,
                    bt_u,
                )?;
            }
        }
    }

    // indexer blocks / selection
    if ratio > 0 {
        let k_norm = w.resident_f32(&format!("{b}indexer.k_norm.weight"))?;
        let blocks = &mut sess.indexer[idx_slot].1;
        let keys = &ps.idx_keys_ext;
        if !select_any {
            if async_moe {
                k.indexer_pool_complete_batch_dyn(
                    gpu,
                    keys,
                    k_norm,
                    blocks,
                    &ps.route_state,
                    bt_u,
                    ratio as u32,
                    dim as u32,
                    a.rms_eps,
                    w.theta_scale,
                    n_rot,
                )?;
            } else {
                // dense-only chunk: pool every block completed inside it
                let completed = (n_cached_last.checked_div(ratio).unwrap_or(0)
                    - pos0.checked_div(ratio).unwrap_or(0)) as u32;
                if completed > 0 {
                    k.indexer_pool_complete_batch(
                        gpu,
                        keys,
                        k_norm,
                        blocks,
                        pos0 as u32,
                        &ps.route_state,
                        completed,
                        ratio as u32,
                        dim as u32,
                        a.rms_eps,
                        w.theta_scale,
                        n_rot,
                    )?;
                }
            }
        }
        if select_any {
            let q_norm = w.resident_f32(&format!("{b}indexer.q_norm.weight"))?;
            let rows_q = a.indexer_n_heads.max(1) * dim;
            k.bf16_gemm(
                gpu,
                w.resident(&format!("{b}indexer.q_proj.weight"))?,
                &ps.mixed,
                &mut ps.idx_q,
                a.n_embd as u32,
                rows_q as u32,
                bt_u,
            )?;
            k.rms_norm_rows(
                gpu,
                &ps.idx_q,
                q_norm,
                &mut ps.idx_qn,
                dim as u32,
                a.rms_eps,
                bt_u * a.indexer_n_heads.max(1) as u32,
            )?;
            k.rope_batch(
                gpu,
                &mut ps.idx_qn,
                dim as u32,
                n_rot,
                pos0 as u32,
                &ps.route_state,
                a.indexer_n_heads.max(1) as u32,
                w.theta_scale,
                bt_u,
            )?;
            let stride = n_cached_last.div_ceil(ratio);
            let _tq = std::time::Instant::now();
            let completed = (n_cached_last / ratio - pos0 / ratio) as u32;
            if completed > 0 {
                k.indexer_pool_complete_batch(
                    gpu,
                    keys,
                    k_norm,
                    blocks,
                    pos0 as u32,
                    &ps.route_state,
                    completed,
                    ratio as u32,
                    dim as u32,
                    a.rms_eps,
                    w.theta_scale,
                    n_rot,
                )?;
            }
            k.indexer_pool_tail_batch(
                gpu,
                keys,
                k_norm,
                &mut ps.qsa_tails,
                pos0 as u32,
                &ps.route_state,
                (pos0 % ratio) as u32,
                bt_u,
                ratio as u32,
                width as u32,
                dim as u32,
                a.rms_eps,
                w.theta_scale,
                n_rot,
            )?;
            // Spread scoring over enough warps to fill the GPU as the block
            // count grows; for small chunks this keeps all tokens concurrent.
            let grid_x = {
                let want = 2048usize.div_ceil(bt.max(1));
                want.clamp(1, 512).min(stride.max(1)) as u32
            };
            // Process token groups whose score rows fit the bounded scratch;
            // at long contexts this replaces the per-token fallback that used
            // to score and wait once per token and layer.
            let group_max = (ps.qsa_scores.len() / stride).max(1).min(bt);
            let device_select = stride <= 4096
                && std::env::var("INFERRAM_STATS").ok().as_deref() != Some("1")
                && std::env::var_os("INFERRAM_QSA_DUMP").is_none();
            let mut g0 = 0usize;
            while g0 < bt {
                let gn = (bt - g0).min(group_max);
                if device_select {
                    let _t0 = std::time::Instant::now();
                    k.indexer_score_batch(
                        gpu,
                        blocks,
                        &ps.qsa_tails,
                        &ps.idx_qn,
                        &mut ps.qsa_scores,
                        pos0 as u32,
                        &ps.route_state,
                        gn as u32,
                        grid_x,
                        ratio as u32,
                        a.indexer_n_heads as u32,
                        dim as u32,
                        stride as u32,
                        g0 as u32,
                    )?;
                    ts_score += _t0.elapsed().as_secs_f64() * 1e3;
                    let _tsel = std::time::Instant::now();
                    k.qsa_select_batch(
                        gpu,
                        &ps.qsa_scores,
                        &mut ps.cells_rows,
                        &mut ps.cell_counts,
                        pos0 as u32,
                        g0 as u32,
                        gn as u32,
                        ratio as u32,
                        width as u32,
                        stride as u32,
                    )?;
                    ts_host += _tsel.elapsed().as_secs_f64() * 1e3;
                } else {
                    let _t0 = std::time::Instant::now();
                    k.indexer_score_batch(
                        gpu,
                        blocks,
                        &ps.qsa_tails,
                        &ps.idx_qn,
                        &mut ps.qsa_scores,
                        pos0 as u32,
                        &ps.route_state,
                        gn as u32,
                        grid_x,
                        ratio as u32,
                        a.indexer_n_heads as u32,
                        dim as u32,
                        stride as u32,
                        g0 as u32,
                    )?;
                    ts_score += _t0.elapsed().as_secs_f64() * 1e3;
                    let _t1 = std::time::Instant::now();
                    unsafe {
                        cuda_core::memory::memcpy_dtoh_async(
                            ps.qsa_scores_pinned.as_mut_ptr(),
                            ps.qsa_scores.cu_deviceptr(),
                            gn * stride * std::mem::size_of::<f32>(),
                            gpu.stream.cu_stream(),
                        )
                    }
                    .map_err(|e| ModelError(format!("qsa batch score d2h: {e:?}")))?;
                    ps.scores_event
                        .record(&gpu.stream)
                        .map_err(|e| ModelError(format!("qsa event record: {e:?}")))?;
                    if async_moe {
                        loop {
                            if ps
                                .scores_event
                                .query()
                                .map_err(|e| ModelError(format!("qsa event query: {e:?}")))?
                            {
                                break;
                            }
                            w.service_demand()?;
                            std::hint::spin_loop();
                        }
                    } else {
                        wait_event(&ps.scores_event)?;
                    }
                    ts_d2h += _t1.elapsed().as_secs_f64() * 1e3;
                    let _t2 = std::time::Instant::now();
                    // apply the reference's +1e9 partial-tail bias on the host
                    {
                        let sp = ps.qsa_scores_pinned.as_mut_slice();
                        for i in 0..gn {
                            let p = g0 + i;
                            let n_cached = pos0 + p + 1;
                            if n_cached > width && !n_cached.is_multiple_of(ratio) {
                                let nb = n_cached.div_ceil(ratio);
                                sp[i * stride + nb - 1] += 1e9f32;
                            }
                        }
                    }
                    {
                        let scores_all = ps.qsa_scores_pinned.as_slice();
                        let cells_all =
                            &mut ps.cells_rows_pinned.as_mut_slice()[g0 * width..(g0 + gn) * width];
                        let counts_all = &mut ps.cell_counts_pinned.as_mut_slice()[g0..g0 + gn];
                        // Thread spawn costs more than the scan for small score
                        // rows; only parallelise when there is enough work.
                        let work = gn.saturating_mul(stride);
                        let nthreads = if work >= 32 * 1024 {
                            std::thread::available_parallelism()
                                .map(|n| n.get().clamp(1, 16))
                                .unwrap_or(4)
                                .min(gn.max(1))
                        } else {
                            1
                        };
                        let per = gn.div_ceil(nthreads).max(1);
                        let sel_result: R<()> = std::thread::scope(|scope| {
                            let mut handles = Vec::new();
                            let mut rest_cells = cells_all;
                            let mut rest_counts = counts_all;
                            let mut i0 = 0usize;
                            while i0 < gn {
                                let i1 = (i0 + per).min(gn);
                                let n = i1 - i0;
                                let (cell_chunk, cells_tail) = rest_cells.split_at_mut(n * width);
                                rest_cells = cells_tail;
                                let (count_chunk, counts_tail) = rest_counts.split_at_mut(n);
                                rest_counts = counts_tail;
                                handles.push(scope.spawn(move || -> R<()> {
                                    let mut sel: Vec<u32> = Vec::with_capacity(width);
                                    let mut order: Vec<u64> = Vec::new();
                                    for k in 0..n {
                                        let i = i0 + k;
                                        let p = g0 + i;
                                        let n_cached = pos0 + p + 1;
                                        let cell_row = &mut cell_chunk[k * width..(k + 1) * width];
                                        if n_cached <= width {
                                            for (c, v) in
                                                cell_row.iter_mut().take(n_cached).enumerate()
                                            {
                                                *v = c as u32;
                                            }
                                            count_chunk[k] = n_cached as u32;
                                            continue;
                                        }
                                        let nb = n_cached.div_ceil(ratio);
                                        let sc = &scores_all[i * stride..i * stride + nb];
                                        qsa_select::cells_from_blocks_into(
                                            sc, ratio, n_cached, width, &mut sel, &mut order,
                                        );
                                        if sel.len() != width {
                                            return Err(ModelError(format!(
                                                "qsa selection returned {} cells, expected {width}",
                                                sel.len()
                                            )));
                                        }
                                        forward::note_selection(sc, &sel, ratio);
                                        qsa_select::dump_selection(pos0 + p, n_cached, sc, &sel);
                                        cell_row.copy_from_slice(&sel);
                                        count_chunk[k] = width as u32;
                                    }
                                    Ok(())
                                }));
                                i0 = i1;
                            }
                            for h in handles {
                                match h.join() {
                                    Ok(r) => r?,
                                    Err(_) => {
                                        return Err(ModelError(
                                            "qsa host selection thread panicked".into(),
                                        ));
                                    }
                                }
                            }
                            Ok(())
                        });
                        sel_result?;
                    }
                    ts_host += _t2.elapsed().as_secs_f64() * 1e3;
                }
                g0 += gn;
            }
            if prof {
                gpu.stream
                    .synchronize()
                    .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
                tqsa += _tq.elapsed().as_secs_f64() * 1e3;
            }
            if !device_select {
                unsafe {
                    cuda_core::memory::memcpy_htod_async(
                        ps.cells_rows.cu_deviceptr(),
                        ps.cells_rows_pinned.as_ptr(),
                        bt * width * std::mem::size_of::<u32>(),
                        gpu.stream.cu_stream(),
                    )
                }
                .map_err(|e| ModelError(format!("qsa cells h2d: {e:?}")))?;
                unsafe {
                    cuda_core::memory::memcpy_htod_async(
                        ps.cell_counts.cu_deviceptr(),
                        ps.cell_counts_pinned.as_ptr(),
                        bt * std::mem::size_of::<u32>(),
                        gpu.stream.cu_stream(),
                    )
                }
                .map_err(|e| ModelError(format!("qsa counts h2d: {e:?}")))?;
            }
            if prof {
                gpu.stream
                    .synchronize()
                    .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
            }
            let _ta = std::time::Instant::now();
            attend_batch_dispatch(
                gpu,
                k,
                sess,
                kv_slot,
                &ps.qg,
                &ps.cells_rows,
                &ps.cell_counts,
                &mut ps.attn_gated,
                pos0 as u32,
                &ps.route_state,
                width as u32,
                a.n_head as u32,
                a.n_head_kv as u32,
                a.gqa_group as u32,
                bt_u,
            )?;
            if prof {
                gpu.stream
                    .synchronize()
                    .map_err(|e| ModelError(format!("prof sync: {e:?}")))?;
                tattn += _ta.elapsed().as_secs_f64() * 1e3;
            }
        } else {
            attend_batch_dispatch(
                gpu,
                k,
                sess,
                kv_slot,
                &ps.qg,
                &ps.cells_empty,
                &ps.counts_empty,
                &mut ps.attn_gated,
                pos0 as u32,
                &ps.route_state,
                0,
                a.n_head as u32,
                a.n_head_kv as u32,
                a.gqa_group as u32,
                bt_u,
            )?;
        }
    } else {
        attend_batch_dispatch(
            gpu,
            k,
            sess,
            kv_slot,
            &ps.qg,
            &ps.cells_empty,
            &ps.counts_empty,
            &mut ps.attn_gated,
            pos0 as u32,
            &ps.route_state,
            0,
            a.n_head as u32,
            a.n_head_kv as u32,
            a.gqa_group as u32,
            bt_u,
        )?;
    }
    if ratio > 0 {
        if async_moe {
            let ring = &mut sess.indexer[idx_slot].0;
            k.indexer_ring_save_batch_state(
                gpu,
                &ps.idx_keys_ext,
                ring,
                &ps.route_state,
                bt_u,
                ratio as u32,
                dim as u32,
            )?;
        } else {
            let prefix = pos0 % ratio;
            let total_rows = prefix + bt;
            let keep = ratio.min(total_rows);
            let ring_ptr = sess.indexer[idx_slot].0.cu_deviceptr();
            let ext_ptr = ps.idx_keys_ext.cu_deviceptr();
            for i in 0..keep {
                let row = total_rows - keep + i;
                let slot = row % ratio;
                unsafe {
                    cuda_core::memory::memcpy_dtod_async(
                        ring_ptr + (slot * dim * 4) as u64,
                        ext_ptr + (row * dim * 4) as u64,
                        dim * std::mem::size_of::<f32>(),
                        gpu.stream.cu_stream(),
                    )
                }
                .map_err(|e| ModelError(format!("indexer ring save: {e:?}")))?;
            }
        }
    }
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}attn_output.weight"))?,
        &mut ps.contribs,
        &ps.attn_gated,
        &mut ps.block_out,
        (a.head_dim * a.n_head / 32) as u32,
        a.n_embd as u32,
        bt_u,
    )?;
    if prof && il == 3 && select_any {
        eprintln!("attn L{il} bt={bt} pos0={pos0}: qsa={tqsa:.1} (score={ts_score:.1} d2h={ts_d2h:.1} host={ts_host:.1}) attn={tattn:.1}");
    }
    Ok(())
}

struct MoeBatch {
    tile_offset: usize,
    n_tiles: u32,
    wait: Vec<u32>,
}

/// Append `tile_width`-entry tiles for `group_indices` (indices into
/// `groups`) to the pinned tile array; returns the number of tiles added.
fn pack_moe_tiles(
    ps: &mut PrefillScratch,
    order: &[u32],
    groups: &[(u32, usize, usize)],
    group_indices: &[usize],
    tile_slots: &mut usize,
    tile_width: usize,
) -> u32 {
    let mut n_tiles = 0u32;
    for &gi in group_indices {
        let (_, start, end) = groups[gi];
        let mut i = start;
        while i < end {
            let take = (end - i).min(tile_width);
            for k in 0..tile_width {
                ps.tiles_pinned.as_mut_slice()[*tile_slots + k] =
                    if k < take { order[i + k] } else { u32::MAX };
            }
            *tile_slots += tile_width;
            n_tiles += 1;
            i += take;
        }
    }
    n_tiles
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_batch(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    il: usize,
    gd: u32,
    dd: u32,
    tile_offset: u32,
    n_tiles: u32,
    bt_u: u32,
    tile_width: usize,
) -> R<()> {
    let table = w.slot_table();
    let n_expert = w.arch.n_expert as u32;
    if tile_width > 0 {
        match tile_width {
            32 => k.moe_gateup_silu_tc32(
                gpu,
                table,
                &ps.sel,
                il as u32,
                n_expert,
                &ps.qx,
                &ps.qx_scale,
                &ps.qx_sum,
                &mut ps.act,
                &ps.tiles,
                n_tiles,
                bt_u,
                tile_offset,
                gd,
            )?,
            64 => k.moe_gateup_silu_tc64(
                gpu,
                table,
                &ps.sel,
                il as u32,
                n_expert,
                &ps.qx,
                &ps.qx_scale,
                &ps.qx_sum,
                &mut ps.act,
                &ps.tiles,
                n_tiles,
                bt_u,
                tile_offset,
                gd,
            )?,
            _ => k.moe_gateup_silu_tc128(
                gpu,
                table,
                &ps.sel,
                il as u32,
                n_expert,
                &ps.qx,
                &ps.qx_scale,
                &ps.qx_sum,
                &mut ps.act,
                &ps.tiles,
                n_tiles,
                bt_u,
                tile_offset,
                gd,
            )?,
        }
        k.quant_act_tiles_w(
            gpu,
            &ps.act,
            &mut ps.qa,
            &mut ps.qa_scale,
            &mut ps.qa_sum,
            &ps.tiles,
            n_tiles,
            tile_offset,
            tile_width as u32,
        )?;
        match tile_width {
            32 => k.moe_down_tc32(
                gpu,
                table,
                &ps.sel,
                il as u32,
                n_expert,
                &ps.qa,
                &ps.qa_scale,
                &ps.qa_sum,
                &mut ps.contribs,
                &ps.tiles,
                n_tiles,
                bt_u,
                tile_offset,
                dd,
            )?,
            64 => k.moe_down_tc64(
                gpu,
                table,
                &ps.sel,
                il as u32,
                n_expert,
                &ps.qa,
                &ps.qa_scale,
                &ps.qa_sum,
                &mut ps.contribs,
                &ps.tiles,
                n_tiles,
                bt_u,
                tile_offset,
                dd,
            )?,
            _ => k.moe_down_tc128(
                gpu,
                table,
                &ps.sel,
                il as u32,
                n_expert,
                &ps.qa,
                &ps.qa_scale,
                &ps.qa_sum,
                &mut ps.contribs,
                &ps.tiles,
                n_tiles,
                bt_u,
                tile_offset,
                dd,
            )?,
        }
        return Ok(());
    }
    match gd {
        23 => k.moe_gateup_silu_iq4xs_batch(
            gpu,
            table,
            &ps.sel,
            il as u32,
            n_expert,
            &ps.mixed,
            &mut ps.act,
            &ps.tiles,
            n_tiles,
            bt_u,
            tile_offset,
        )?,
        12 => k.moe_gateup_silu_q4k_batch(
            gpu,
            table,
            &ps.sel,
            il as u32,
            n_expert,
            &ps.mixed,
            &mut ps.act,
            &ps.tiles,
            n_tiles,
            bt_u,
            tile_offset,
        )?,
        13 => k.moe_gateup_silu_q5k_batch(
            gpu,
            table,
            &ps.sel,
            il as u32,
            n_expert,
            &ps.mixed,
            &mut ps.act,
            &ps.tiles,
            n_tiles,
            bt_u,
            tile_offset,
        )?,
        d => return Err(ModelError(format!("unsupported expert gate dtype {d}"))),
    }
    match dd {
        13 => k.moe_down_q5k_batch(
            gpu,
            table,
            &ps.sel,
            il as u32,
            n_expert,
            &ps.act,
            &mut ps.contribs,
            &ps.tiles,
            n_tiles,
            bt_u,
            tile_offset,
        )?,
        14 => k.moe_down_q6k_batch(
            gpu,
            table,
            &ps.sel,
            il as u32,
            n_expert,
            &ps.act,
            &mut ps.contribs,
            &ps.tiles,
            n_tiles,
            bt_u,
            tile_offset,
        )?,
        d => return Err(ModelError(format!("unsupported expert down dtype {d}"))),
    }
    Ok(())
}

/// Asynchronous batched MoE for verify windows: the router publishes one log
/// entry per token, a stream-ordered publish kernel advances the log head, and
/// `moe_wait_batch` spins on doorbells while the decode thread services the
/// uploads. Same per-token arithmetic as the grouped path (per-token fused
/// gateup/down kernels), but no per-layer host sync or tile packing.
#[allow(clippy::too_many_arguments)]
fn moe_step_batch_async(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    il: usize,
    bt: usize,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let n_expert = a.n_expert as u32;
    let n_used = a.n_expert_used as u32;
    let bt_u = bt as u32;
    let router_w = w.resident_f32(&format!("{b}ffn_gate_inp.weight"))?;
    k.f32_gemm(
        gpu,
        router_w,
        &ps.mixed,
        &mut ps.logits_r,
        a.n_embd as u32,
        n_expert,
        bt_u,
    )?;
    k.softmax_rows(gpu, &mut ps.logits_r, n_expert, bt_u)?;
    k.moe_router_topk_batch_pub(
        gpu,
        &ps.logits_r,
        &mut ps.sel,
        &mut ps.weights_m,
        w.doorbell(),
        &mut ps.masks_async,
        w.shared_log_all(),
        n_expert,
        n_used,
        bt_u,
        (il * bt) as u32,
        il as u32,
    )?;
    k.moe_publish_batch(
        gpu,
        w.shared_head(),
        &ps.route_state,
        ((il + 1) * bt) as u32,
    )?;

    // shared expert (same batched kernels as the grouped path)
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}ffn_gate_shexp.weight"))?,
        &mut ps.contribs,
        &ps.mixed,
        &mut ps.g_sh,
        (a.n_embd / 32) as u32,
        a.n_ff_shexp as u32,
        bt_u,
    )?;
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}ffn_up_shexp.weight"))?,
        &mut ps.contribs,
        &ps.mixed,
        &mut ps.u_sh,
        (a.n_embd / 32) as u32,
        a.n_ff_shexp as u32,
        bt_u,
    )?;
    k.silu_mul_rows(gpu, &mut ps.g_sh, &ps.u_sh, a.n_ff_shexp as u32, bt_u)?;
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}ffn_down_shexp.weight"))?,
        &mut ps.contribs,
        &ps.g_sh,
        &mut ps.sh,
        (a.n_ff_shexp / 32) as u32,
        a.n_embd as u32,
        bt_u,
    )?;
    k.vec_dot_batch(
        gpu,
        &ps.mixed,
        w.resident_f32(&format!("{b}ffn_gate_inp_shexp.weight"))?,
        &mut ps.shgate,
        a.n_embd as u32,
        bt_u,
    )?;

    let max_tiles = (bt * a.n_expert_used) as u32;
    k.moe_make_tiles(gpu, &ps.sel, &mut ps.tiles, max_tiles, max_tiles)?;

    if w.wait_bypass() != 0 {
        // debug bypass: continue without waiting for doorbells
        uploader::write_u32(
            &gpu.stream,
            ps.wait_status_async.cu_deviceptr() + (il * 4) as u64,
            1,
        )?;
    } else {
        k.moe_wait_batch(
            gpu,
            w.doorbell(),
            &ps.masks_async,
            &ps.sel,
            w.shared_stop(),
            &mut ps.wait_status_async,
            il as u32,
            n_expert,
            bt_u,
            n_used,
            w.wait_timeout_us(),
        )?;
    }

    let (gd, _, dd) = w.expert_dtypes(il as u32)?;
    let table = w.slot_table();
    let gu_stride = max_tiles.clamp(1, 16);
    let dn_stride = max_tiles.clamp(1, 8);
    k.moe_gateup_grouped(
        gpu,
        table,
        &ps.sel,
        il as u32,
        n_expert,
        &ps.mixed,
        &mut ps.act,
        &ps.tiles,
        max_tiles,
        gu_stride,
        gd,
    )?;
    k.moe_down_grouped(
        gpu,
        table,
        &ps.sel,
        il as u32,
        n_expert,
        &ps.act,
        &mut ps.contribs,
        &ps.tiles,
        max_tiles,
        dn_stride,
        dd,
    )?;
    k.weighted_add_batch(
        gpu,
        &mut ps.block_out,
        &ps.contribs,
        &ps.weights_m,
        n_used,
        a.n_embd as u32,
        bt_u,
    )?;
    k.shared_add_batch(
        gpu,
        &mut ps.block_out,
        &ps.sh,
        &ps.shgate,
        a.n_embd as u32,
        bt_u,
    )?;
    Ok(())
}

/// Batched MoE with device-side expert planning (P11 phase 2.2): the router's
/// selections never do a full `sel` D2H. Count/prefix/scatter/tile kernels
/// build the per-layer tiles on device; only the 256-entry histogram
/// (1 KiB) is copied back, overlapped with the shared-expert GEMMs. The host
/// builds the wave/group schedule from the counts and launches contiguous
/// tile ranges matching the expert-sorted tile layout.
fn moe_step_batch_dev(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    il: usize,
    bt: usize,
    st: &mut ChunkStats,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let n_expert = a.n_expert as u32;
    let n_used = a.n_expert_used as u32;
    let bt_u = bt as u32;
    let n_entries = bt * a.n_expert_used;
    let tile_width = moe_device_tile_width(bt, a.n_expert, a.n_expert_used);

    // router
    let router_w = w.resident_f32(&format!("{b}ffn_gate_inp.weight"))?;
    let router_gemm = if let Some(cb) = gpu.cublas() {
        cb.gemm_f32(
            bt,
            n_expert as usize,
            a.n_embd,
            router_w.cu_deviceptr(),
            ps.mixed.cu_deviceptr(),
            ps.logits_r.cu_deviceptr(),
        )?;
        true
    } else {
        false
    };
    if !router_gemm {
        k.f32_gemm(
            gpu,
            router_w,
            &ps.mixed,
            &mut ps.logits_r,
            a.n_embd as u32,
            n_expert,
            bt_u,
        )?;
    }
    k.softmax_rows(gpu, &mut ps.logits_r, n_expert, bt_u)?;
    k.moe_router_topk_batch(
        gpu,
        &ps.logits_r,
        &mut ps.sel,
        &mut ps.weights_m,
        n_expert,
        n_used,
        bt_u,
    )?;

    // device planner: count -> prefix -> scatter -> tiles
    k.moe_count_experts_256(gpu, &ps.sel, &mut ps.moe_counts, n_entries as u32, n_expert)?;
    unsafe {
        cuda_core::memory::memcpy_dtoh_async(
            ps.moe_counts_pinned.as_mut_ptr(),
            ps.moe_counts.cu_deviceptr(),
            n_expert as usize * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("router counts d2h: {e:?}")))?;
    ps.sel_event
        .record(&gpu.stream)
        .map_err(|e| ModelError(format!("router event record: {e:?}")))?;
    k.moe_prefix_experts_256(
        gpu,
        &ps.moe_counts,
        &mut ps.moe_offsets,
        &mut ps.moe_cursor,
        n_expert,
    )?;
    k.moe_scatter_order(
        gpu,
        &ps.sel,
        &ps.moe_cursor,
        &mut ps.moe_order,
        n_entries as u32,
    )?;
    // Tile order: resident experts first (one contiguous launch per wave),
    // then missing experts so their uploads overlap the remaining chunks.
    let ne = a.n_expert;
    let mut perm_v: Vec<u32> = Vec::with_capacity(ne);
    for e in 0..ne {
        if w.expert_is_resident(il as u32, e as u32) {
            perm_v.push(e as u32);
        }
    }
    for e in 0..ne {
        if !w.expert_is_resident(il as u32, e as u32) {
            perm_v.push(e as u32);
        }
    }
    ps.moe_perm_pinned.as_mut_slice()[..ne].copy_from_slice(&perm_v);
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            ps.moe_perm.cu_deviceptr(),
            ps.moe_perm_pinned.as_ptr(),
            ne * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("moe perm h2d: {e:?}")))?;
    k.moe_make_tiles_width(
        gpu,
        &ps.moe_order,
        &ps.moe_offsets,
        &ps.moe_perm,
        &mut ps.tiles,
        &mut ps.moe_meta,
        n_expert,
        tile_width as u32,
    )?;

    // shared expert (overlaps the counts D2H)
    let cache_mixed = prepare_bf16_act(gpu, k, ps, &ps.mixed, bt * a.n_embd, bt >= 32)?;
    let mixed_cached = if cache_mixed {
        Some(ps.act_bf16.cu_deviceptr())
    } else {
        None
    };
    let wg = w.resident(&format!("{b}ffn_gate_shexp.weight"))?;
    q8_gemm_deq_maybe_cached(
        gpu,
        k,
        wg.cu_deviceptr(),
        wg.len(),
        &mut ps.contribs,
        &ps.mixed,
        mixed_cached,
        &mut ps.g_sh,
        (a.n_embd / 32) as u32,
        a.n_ff_shexp as u32,
        bt_u,
    )?;
    let wu = w.resident(&format!("{b}ffn_up_shexp.weight"))?;
    q8_gemm_deq_maybe_cached(
        gpu,
        k,
        wu.cu_deviceptr(),
        wu.len(),
        &mut ps.contribs,
        &ps.mixed,
        mixed_cached,
        &mut ps.u_sh,
        (a.n_embd / 32) as u32,
        a.n_ff_shexp as u32,
        bt_u,
    )?;
    k.silu_mul_rows(gpu, &mut ps.g_sh, &ps.u_sh, a.n_ff_shexp as u32, bt_u)?;
    q8_gemm_deq_w(
        gpu,
        k,
        w.resident(&format!("{b}ffn_down_shexp.weight"))?,
        &mut ps.contribs,
        &ps.g_sh,
        &mut ps.sh,
        (a.n_ff_shexp / 32) as u32,
        a.n_embd as u32,
        bt_u,
    )?;
    k.vec_dot_batch(
        gpu,
        &ps.mixed,
        w.resident_f32(&format!("{b}ffn_gate_inp_shexp.weight"))?,
        &mut ps.shgate,
        a.n_embd as u32,
        bt_u,
    )?;
    k.quant_act_rows(
        gpu,
        &ps.mixed,
        &mut ps.qx,
        &mut ps.qx_scale,
        &mut ps.qx_sum,
        bt_u,
        64,
    )?;
    wait_event(&ps.sel_event)?;

    let counts: Vec<u32> = ps.moe_counts_pinned.as_slice()[..n_expert as usize].to_vec();
    w.profile_record_counts(il, &counts);
    let mut groups: Vec<(u32, usize, usize)> = Vec::new();
    let mut tpre: Vec<usize> = vec![0];
    let mut off = 0usize;
    for &eu in &perm_v {
        let e = eu as usize;
        let c = counts[e];
        if c == 0 {
            continue;
        }
        let sz = c as usize;
        groups.push((e as u32, off, off + sz));
        off += sz;
        tpre.push(tpre.last().copied().unwrap_or(0) + sz.div_ceil(tile_width));
    }
    let (gd, _ud, dd) = w.expert_dtypes(il as u32)?;
    let slots = w.layer_batch_slots(il as u32);
    let cap = if groups.len() <= slots.saturating_sub(w.arch.n_expert_used) {
        groups.len().max(1)
    } else {
        slots.clamp(1, 32)
    };
    let mut g0 = 0usize;
    while g0 < groups.len() {
        let g1 = (g0 + cap).min(groups.len());
        if g0 > 0 {
            wait_event(&ps.wave_event)?;
        }
        let wave_experts: Vec<u32> = groups[g0..g1].iter().map(|g| g.0).collect();
        st.blobs += wave_experts.len() as u64;
        st.waves += 1;
        let any_missing = wave_experts
            .iter()
            .any(|&e| !w.expert_is_resident(il as u32, e));
        let tpost = std::time::Instant::now();
        let mut upload_ns = tpost.elapsed().as_nanos() as u64;
        let res = (|| -> R<()> {
            if any_missing {
                w.expert_resident_begin(il as u32, &wave_experts)?;
                upload_ns += tpost.elapsed().as_nanos() as u64;
            }
            // Contiguous tile ranges: a fully resident wave is one launch;
            // otherwise fixed sub-waves of groups let uploads overlap compute
            // while the device's expert-sorted tiles stay contiguous.
            let mut g = g0;
            while g < g1 {
                let ge = if any_missing {
                    (g + MOE_PREFILL_SUBWAVE).min(g1)
                } else {
                    g1
                };
                if any_missing {
                    let wait: Vec<u32> = groups[g..ge]
                        .iter()
                        .map(|x| x.0)
                        .filter(|&e| !w.expert_is_resident(il as u32, e))
                        .collect();
                    if !wait.is_empty() {
                        let tw = std::time::Instant::now();
                        w.expert_resident_wait(il as u32, &wait)?;
                        upload_ns += tw.elapsed().as_nanos() as u64;
                    }
                }
                let tile_off = tpre[g];
                let n_tiles = tpre[ge] - tpre[g];
                if n_tiles > 0 {
                    launch_moe_batch(
                        gpu,
                        k,
                        w,
                        ps,
                        il,
                        gd,
                        dd,
                        tile_off as u32,
                        n_tiles as u32,
                        bt_u,
                        tile_width,
                    )?;
                }
                g = ge;
            }
            Ok(())
        })();
        if any_missing {
            w.expert_resident_end(il as u32);
            st.upload_ns += upload_ns;
        }
        res?;
        ps.wave_event
            .record(&gpu.stream)
            .map_err(|e| ModelError(format!("wave event record: {e:?}")))?;
        g0 = g1;
    }
    k.weighted_add_batch(
        gpu,
        &mut ps.block_out,
        &ps.contribs,
        &ps.weights_m,
        n_used,
        a.n_embd as u32,
        bt_u,
    )?;
    k.shared_add_batch(
        gpu,
        &mut ps.block_out,
        &ps.sh,
        &ps.shgate,
        a.n_embd as u32,
        bt_u,
    )?;
    Ok(())
}

fn moe_step_batch(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    il: usize,
    bt: usize,
    st: &mut ChunkStats,
) -> R<()> {
    let a = &w.arch;
    let b = format!("blk.{il}.");
    let n_expert = a.n_expert as u32;
    let n_used = a.n_expert_used as u32;
    let bt_u = bt as u32;
    let n_sel_total = bt * a.n_expert_used;
    let use_tc = bt >= MOE_PREFILL_TC_MIN_BT;
    let cfg = cpu_share_cfg();
    let use_cpu = cpu_share_enabled(&cfg, gpu)
        && (MOE_CPU_SHARE_MIN_BT..=MOE_CPU_SHARE_MAX_BT).contains(&bt)
        && cfg.max_experts > 0;
    if use_tc && !use_cpu {
        return moe_step_batch_dev(gpu, k, w, ps, il, bt, st);
    }
    let tile_width = if use_tc {
        MOE_PREFILL_TILE_TC
    } else {
        MOE_PREFILL_TILE
    };
    let mut cpu = ps.cpu.take().expect("prefill cpu scratch");
    let res = (|| -> R<()> {
        // router
        let router_w = w.resident_f32(&format!("{b}ffn_gate_inp.weight"))?;
        let router_gemm = if use_tc {
            if let Some(cb) = gpu.cublas() {
                cb.gemm_f32(
                    bt,
                    n_expert as usize,
                    a.n_embd,
                    router_w.cu_deviceptr(),
                    ps.mixed.cu_deviceptr(),
                    ps.logits_r.cu_deviceptr(),
                )?;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !router_gemm {
            k.f32_gemm(
                gpu,
                router_w,
                &ps.mixed,
                &mut ps.logits_r,
                a.n_embd as u32,
                n_expert,
                bt_u,
            )?;
        }
        k.softmax_rows(gpu, &mut ps.logits_r, n_expert, bt_u)?;
        k.moe_router_topk_batch(
            gpu,
            &ps.logits_r,
            &mut ps.sel,
            &mut ps.weights_m,
            n_expert,
            n_used,
            bt_u,
        )?;
        // async D2H of the selections and, when CPU share is active, the
        // mixed activations needed by host-side experts (overlapped with the
        // shared-expert gemms)
        unsafe {
            cuda_core::memory::memcpy_dtoh_async(
                ps.sel_pinned.as_mut_ptr(),
                ps.sel.cu_deviceptr(),
                n_sel_total * 4,
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("router sel d2h: {e:?}")))?;
        if use_cpu {
            unsafe {
                cuda_core::memory::memcpy_dtoh_async(
                    cpu.mixed.as_mut_ptr(),
                    ps.mixed.cu_deviceptr(),
                    bt * a.n_embd * 4,
                    gpu.stream.cu_stream(),
                )
            }
            .map_err(|e| ModelError(format!("router mixed d2h: {e:?}")))?;
        }
        ps.sel_event
            .record(&gpu.stream)
            .map_err(|e| ModelError(format!("router event record: {e:?}")))?;

        // shared expert (overlaps the D2H)
        q8_gemm_deq_w(
            gpu,
            k,
            w.resident(&format!("{b}ffn_gate_shexp.weight"))?,
            &mut ps.contribs,
            &ps.mixed,
            &mut ps.g_sh,
            (a.n_embd / 32) as u32,
            a.n_ff_shexp as u32,
            bt_u,
        )?;
        q8_gemm_deq_w(
            gpu,
            k,
            w.resident(&format!("{b}ffn_up_shexp.weight"))?,
            &mut ps.contribs,
            &ps.mixed,
            &mut ps.u_sh,
            (a.n_embd / 32) as u32,
            a.n_ff_shexp as u32,
            bt_u,
        )?;
        k.silu_mul_rows(gpu, &mut ps.g_sh, &ps.u_sh, a.n_ff_shexp as u32, bt_u)?;
        q8_gemm_deq_w(
            gpu,
            k,
            w.resident(&format!("{b}ffn_down_shexp.weight"))?,
            &mut ps.contribs,
            &ps.g_sh,
            &mut ps.sh,
            (a.n_ff_shexp / 32) as u32,
            a.n_embd as u32,
            bt_u,
        )?;
        k.vec_dot_batch(
            gpu,
            &ps.mixed,
            w.resident_f32(&format!("{b}ffn_gate_inp_shexp.weight"))?,
            &mut ps.shgate,
            a.n_embd as u32,
            bt_u,
        )?;
        wait_event(&ps.sel_event)?;

        // group the layer's selections by expert (entries sorted by expert id)
        let sel: Vec<u32> = ps.sel_pinned.as_slice()[..n_sel_total].to_vec();
        w.profile_record(il, &sel);
        let mut order: Vec<u32> = (0..n_sel_total as u32).collect();
        order.sort_by_key(|&e| sel[e as usize]);
        let mut groups: Vec<(u32, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < order.len() {
            let e = sel[order[i] as usize];
            let start = i;
            while i < order.len() && sel[order[i] as usize] == e {
                i += 1;
            }
            groups.push((e, start, i));
        }
        let (gd, ud, dd) = w.expert_dtypes(il as u32)?;
        if use_tc {
            k.quant_act_rows(
                gpu,
                &ps.mixed,
                &mut ps.qx,
                &mut ps.qx_scale,
                &mut ps.qx_sum,
                bt_u,
                64,
            )?;
        }

        // Pick non-resident experts with few routed tokens for the host CPU.
        // Upload bytes saved per expert are constant, so the smallest groups
        // give the best savings per CPU decode.
        let mut cpu_mask = vec![false; groups.len()];
        let mut cpu_specs: Vec<CpuExpertSpec<'_>> = Vec::new();
        if use_cpu {
            let mut cand: Vec<(usize, usize, u32)> = Vec::new();
            for (gi, g) in groups.iter().enumerate() {
                let sz = g.2 - g.1;
                if sz <= cfg.max_tokens && !w.expert_is_resident(il as u32, g.0) {
                    cand.push((sz, gi, g.0));
                }
            }
            cand.sort_by_key(|&(sz, _, e)| (sz, e));
            for &(_, gi, e) in cand.iter().take(cfg.max_experts) {
                cpu_mask[gi] = true;
                let (start, end) = (groups[gi].1, groups[gi].2);
                let entries = order[start..end].to_vec();
                let (gate, up, down) = w.host_expert_slices(il, e as usize)?;
                cpu_specs.push(CpuExpertSpec {
                    entries,
                    weights: (gate, up, down),
                });
            }
        }
        let gpu_groups: Vec<(u32, usize, usize)> = groups
            .iter()
            .enumerate()
            .filter(|(gi, _)| !cpu_mask[*gi])
            .map(|(_, &g)| g)
            .collect();

        // The previous layer's sparse H2D of CPU contributions must finish
        // before this layer's CPU workers overwrite the pinned source buffer.
        if !cpu_specs.is_empty() && cpu.pending {
            wait_event(&cpu.event)?;
            cpu.pending = false;
        }

        let mixed_len = bt * a.n_embd;
        let contrib_len = bt * a.n_expert_used * a.n_embd;
        let cpu_entries: usize = cpu_specs.iter().map(|s| s.entries.len()).sum();
        let cpu_debug = std::env::var_os("INFERRAM_MOE_CPU_DEBUG").is_some();
        let scoped = std::thread::scope(|scope| -> R<()> {
            let handle = if !cpu_specs.is_empty() {
                let mixed_slice = &cpu.mixed.as_slice()[..mixed_len];
                let out_slice = &mut cpu.contrib.as_mut_slice()[..contrib_len];
                let specs = &cpu_specs;
                Some(scope.spawn(move || -> R<()> {
                    let t0 = std::time::Instant::now();
                    for spec in specs.iter() {
                        let (gate, up, down) = spec.weights;
                        compute_cpu_expert(
                            gate,
                            up,
                            down,
                            gd,
                            ud,
                            dd,
                            mixed_slice,
                            &spec.entries,
                            out_slice,
                        )?;
                    }
                    if cpu_debug {
                        eprintln!(
                            "cpu-share layer {il}: {} experts, {} entries in {:.2} ms",
                            specs.len(),
                            specs.iter().map(|s| s.entries.len()).sum::<usize>(),
                            t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    Ok(())
                }))
            } else {
                None
            };

            let slots = w.layer_batch_slots(il as u32);
            // A chunk that touches only a small slice of the slab fits in one
            // wave: pinning all its experts (there is room) posts every missing
            // upload at once and removes the inter-wave compute waits.
            let cap = if gpu_groups.len() <= slots.saturating_sub(w.arch.n_expert_used) {
                gpu_groups.len().max(1)
            } else {
                slots.clamp(1, 32)
            };
            let mut g0 = 0usize;
            while g0 < gpu_groups.len() {
                let g1 = (g0 + cap).min(gpu_groups.len());
                if g0 > 0 {
                    // the previous wave's kernels must finish before this wave's
                    // evictions; the recorded event is ordered after its last down
                    wait_event(&ps.wave_event)?;
                }
                let wave_experts: Vec<u32> = gpu_groups[g0..g1].iter().map(|g| g.0).collect();
                st.blobs += wave_experts.len() as u64;
                st.waves += 1;

                // Partition in ascending group order. Resident experts can run at once;
                // missing experts are uploaded and launched in sub-waves while later
                // uploads continue on the copy stream.
                let mut resident_idx: Vec<usize> = Vec::new();
                let mut missing_idx: Vec<usize> = Vec::new();
                for (gi, g) in gpu_groups.iter().enumerate().take(g1).skip(g0) {
                    if w.expert_is_resident(il as u32, g.0) {
                        resident_idx.push(gi);
                    } else {
                        missing_idx.push(gi);
                    }
                }

                let mut batches: Vec<MoeBatch> = Vec::new();
                let mut tile_slots = 0usize;
                if missing_idx.is_empty() {
                    let n = pack_moe_tiles(
                        ps,
                        &order,
                        &gpu_groups,
                        &(g0..g1).collect::<Vec<_>>(),
                        &mut tile_slots,
                        tile_width,
                    );
                    batches.push(MoeBatch {
                        tile_offset: 0,
                        n_tiles: n,
                        wait: Vec::new(),
                    });
                } else {
                    let tpost = std::time::Instant::now();
                    w.expert_resident_begin(il as u32, &wave_experts)?;
                    let mut upload_ns = tpost.elapsed().as_nanos() as u64;
                    let res = (|| -> R<()> {
                        if !resident_idx.is_empty() {
                            let off = tile_slots / tile_width;
                            let n = pack_moe_tiles(
                                ps,
                                &order,
                                &gpu_groups,
                                &resident_idx,
                                &mut tile_slots,
                                tile_width,
                            );
                            batches.push(MoeBatch {
                                tile_offset: off,
                                n_tiles: n,
                                wait: Vec::new(),
                            });
                        }
                        for chunk in missing_idx.chunks(MOE_PREFILL_SUBWAVE) {
                            let off = tile_slots / tile_width;
                            let n = pack_moe_tiles(
                                ps,
                                &order,
                                &gpu_groups,
                                chunk,
                                &mut tile_slots,
                                tile_width,
                            );
                            let wait: Vec<u32> = chunk.iter().map(|&gi| gpu_groups[gi].0).collect();
                            batches.push(MoeBatch {
                                tile_offset: off,
                                n_tiles: n,
                                wait,
                            });
                        }
                        if tile_slots > 0 {
                            unsafe {
                                cuda_core::memory::memcpy_htod_async(
                                    ps.tiles.cu_deviceptr(),
                                    ps.tiles_pinned.as_ptr(),
                                    tile_slots * std::mem::size_of::<u32>(),
                                    gpu.stream.cu_stream(),
                                )
                            }
                            .map_err(|e| ModelError(format!("expert tiles h2d: {e:?}")))?;
                        }
                        for b in &batches {
                            if !b.wait.is_empty() {
                                let tw = std::time::Instant::now();
                                w.expert_resident_wait(il as u32, &b.wait)?;
                                upload_ns += tw.elapsed().as_nanos() as u64;
                            }
                            launch_moe_batch(
                                gpu,
                                k,
                                w,
                                ps,
                                il,
                                gd,
                                dd,
                                b.tile_offset as u32,
                                b.n_tiles,
                                bt_u,
                                if use_tc { MOE_PREFILL_TILE_TC } else { 0 },
                            )?;
                        }
                        Ok(())
                    })();
                    w.expert_resident_end(il as u32);
                    st.upload_ns += upload_ns;
                    res?;
                }
                if missing_idx.is_empty() {
                    if tile_slots > 0 {
                        unsafe {
                            cuda_core::memory::memcpy_htod_async(
                                ps.tiles.cu_deviceptr(),
                                ps.tiles_pinned.as_ptr(),
                                tile_slots * std::mem::size_of::<u32>(),
                                gpu.stream.cu_stream(),
                            )
                        }
                        .map_err(|e| ModelError(format!("expert tiles h2d: {e:?}")))?;
                    }
                    for b in &batches {
                        launch_moe_batch(
                            gpu,
                            k,
                            w,
                            ps,
                            il,
                            gd,
                            dd,
                            b.tile_offset as u32,
                            b.n_tiles,
                            bt_u,
                            if use_tc { MOE_PREFILL_TILE_TC } else { 0 },
                        )?;
                    }
                }
                ps.wave_event
                    .record(&gpu.stream)
                    .map_err(|e| ModelError(format!("wave event record: {e:?}")))?;
                g0 = g1;
            }

            if let Some(handle) = handle {
                match handle.join() {
                    Ok(r) => r?,
                    Err(_) => return Err(ModelError("cpu share worker panicked".into())),
                }
            }
            Ok(())
        });
        scoped?;

        // Upload the CPU-computed entries into their contribution slots on the
        // compute stream; weighted_add below consumes them in stream order.
        if !cpu_specs.is_empty() {
            for spec in &cpu_specs {
                for &e in &spec.entries {
                    let eu = e as usize;
                    unsafe {
                        cuda_core::memory::memcpy_htod_async(
                            ps.contribs.cu_deviceptr() + (eu * 2048 * 4) as u64,
                            cpu.contrib.as_ptr().add(eu * 2048),
                            2048 * 4,
                            gpu.stream.cu_stream(),
                        )
                    }
                    .map_err(|e| ModelError(format!("cpu contribs h2d: {e:?}")))?;
                }
            }
            cpu.event
                .record(&gpu.stream)
                .map_err(|e| ModelError(format!("cpu event record: {e:?}")))?;
            cpu.pending = true;
        }
        if cpu_debug {
            eprintln!(
                "cpu-share layer {il}: total {} experts, {} entries, gpu groups {}",
                cpu_specs.len(),
                cpu_entries,
                gpu_groups.len()
            );
        }

        k.weighted_add_batch(
            gpu,
            &mut ps.block_out,
            &ps.contribs,
            &ps.weights_m,
            n_used,
            a.n_embd as u32,
            bt_u,
        )?;
        k.shared_add_batch(
            gpu,
            &mut ps.block_out,
            &ps.sh,
            &ps.shgate,
            a.n_embd as u32,
            bt_u,
        )?;
        Ok(())
    })();
    ps.cpu = Some(cpu);
    res
}

/// PLE for a whole chunk, processed in tiles of `PLE_TILE` tokens: host-side
/// row hashing/gather, batched BF16 key/value projections, grouped norms,
/// batched gate, and a history-carrying conv tile. Preserves the per-token
/// PLE ring update and conv history exactly.
#[allow(clippy::too_many_arguments)]
fn ple_layer_batch(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    sess: &mut NvSession,
    chunk: &[u32],
) -> R<()> {
    let a = &w.arch;
    if a.ple_layers.is_empty() || chunk.is_empty() {
        return Ok(());
    }
    let il = a.ple_layers[0];
    let b = format!("blk.{il}.");
    let eps = a.rms_eps;
    let bt = chunk.len();
    let hc_dim_bytes = a.hc_dim * std::mem::size_of::<f32>();
    let hist_rows = ((a.ple_conv_kernel - 1) * a.ple_ngram) as u32;
    let inv_sqrt = 1.0 / (a.n_embd as f32).sqrt();
    let emb_stride = a.ple_embd;
    let mut off = 0usize;
    while off < bt {
        let n = (bt - off).min(PLE_TILE);
        // The pinned staging buffer is double-buffered; wait for the earlier
        // H2D from this slot before overwriting it on the host.
        let slot = ps.ple_emb_slot;
        if ps.ple_emb_pending[slot] {
            wait_event(&ps.ple_emb_events[slot])?;
            ps.ple_emb_pending[slot] = false;
        }
        // Hash the tile's token ring in order, then gather the scattered
        // engram rows in parallel (the 21 GiB table is file-backed: serial
        // gathers serialize random page faults).
        let mut row_list: Vec<[u32; 16]> = Vec::with_capacity(n);
        for i in 0..n {
            let tok = chunk[off + i];
            row_list.push(forward::ple_rows_hash(a, &sess.ple_toks, tok));
            sess.ple_toks.push_back(tok);
            while sess.ple_toks.len() > a.ple_ngram - 1 {
                sess.ple_toks.pop_front();
            }
        }
        {
            let host = ps.ple_emb_host[slot].as_mut_slice();
            let threads = std::thread::available_parallelism()
                .map(|v| v.get().clamp(1, 16))
                .unwrap_or(4)
                .min(n.max(1));
            if threads <= 1 || n < 8 {
                for i in 0..n {
                    w.ple_rows(
                        &row_list[i],
                        &mut host[i * emb_stride..(i + 1) * emb_stride],
                    )?;
                }
            } else {
                let per = n.div_ceil(threads);
                let result: R<()> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let mut rest = host;
                    let mut rows_rest = &row_list[..];
                    let mut i0 = 0usize;
                    while i0 < n {
                        let i1 = (i0 + per).min(n);
                        let take = i1 - i0;
                        let (buf, tail) = rest.split_at_mut(take * emb_stride);
                        rest = tail;
                        let (rows_chunk, rows_tail) = rows_rest.split_at(take);
                        rows_rest = rows_tail;
                        handles.push(scope.spawn(move || -> R<()> {
                            for k in 0..take {
                                w.ple_rows(
                                    &rows_chunk[k],
                                    &mut buf[k * emb_stride..(k + 1) * emb_stride],
                                )?;
                            }
                            Ok(())
                        }));
                        i0 = i1;
                    }
                    for h in handles {
                        match h.join() {
                            Ok(r) => r?,
                            Err(_) => {
                                return Err(ModelError("PLE gather worker panicked".into()));
                            }
                        }
                    }
                    Ok(())
                });
                result?;
            }
        }
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                ps.ple_emb_b.cu_deviceptr(),
                ps.ple_emb_host[slot].as_ptr(),
                n * emb_stride * std::mem::size_of::<f32>(),
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("ple emb batch h2d: {e:?}")))?;
        ps.ple_emb_events[slot]
            .record(&gpu.stream)
            .map_err(|e| ModelError(format!("ple emb event record: {e:?}")))?;
        ps.ple_emb_pending[slot] = true;
        ps.ple_emb_slot = slot ^ 1;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                ps.ple_res_b.cu_deviceptr(),
                ps.res.cu_deviceptr() + (off * hc_dim_bytes) as u64,
                n * hc_dim_bytes,
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("ple res batch copy in: {e:?}")))?;
        let n_u = n as u32;
        k.bf16_gemm(
            gpu,
            w.resident(&format!("{b}ple_key.weight"))?,
            &ps.ple_emb_b,
            &mut ps.ple_key_b,
            a.ple_embd as u32,
            a.hc_dim as u32,
            n_u,
        )?;
        k.bf16_gemm(
            gpu,
            w.resident(&format!("{b}ple_value.weight"))?,
            &ps.ple_emb_b,
            &mut ps.ple_val_b,
            a.ple_embd as u32,
            a.n_embd as u32,
            n_u,
        )?;
        k.hc_grouped_norm_batch(
            gpu,
            &ps.ple_res_b,
            w.resident_f32(&format!("{b}ple_norm_query.weight"))?,
            &mut ps.ple_query_b,
            a.n_embd as u32,
            a.hc_count as u32,
            eps,
            n_u,
        )?;
        k.hc_grouped_norm_batch(
            gpu,
            &ps.ple_key_b,
            w.resident_f32(&format!("{b}ple_norm_key.weight"))?,
            &mut ps.ple_key_n_b,
            a.n_embd as u32,
            a.hc_count as u32,
            eps,
            n_u,
        )?;
        k.ple_gate_batch(
            gpu,
            &ps.ple_key_n_b,
            &ps.ple_query_b,
            &ps.ple_val_b,
            &mut ps.ple_gated_b,
            a.n_embd as u32,
            a.hc_count as u32,
            inv_sqrt,
            n_u,
        )?;
        k.hc_grouped_norm_batch(
            gpu,
            &ps.ple_gated_b,
            w.resident_f32(&format!("{b}ple_norm_conv.weight"))?,
            &mut ps.ple_gn_b,
            a.n_embd as u32,
            a.hc_count as u32,
            eps,
            n_u,
        )?;
        k.ple_conv_batch(
            gpu,
            &ps.ple_gn_b,
            &mut sess.ple_hist,
            w.resident_f32(&format!("{b}ple_conv1d.weight"))?,
            &mut ps.ple_co,
            &mut ps.ple_res_b,
            &ps.ple_gated_b,
            a.hc_dim as u32,
            hist_rows,
            a.ple_ngram as u32,
            a.ple_conv_kernel as u32,
            n_u,
        )?;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                ps.res.cu_deviceptr() + (off * hc_dim_bytes) as u64,
                ps.ple_res_b.cu_deviceptr(),
                n * hc_dim_bytes,
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("ple res batch copy out: {e:?}")))?;
        off += n;
    }
    Ok(())
}

/// PLE step for one position of the chunk: copies the position's residual row
/// into the single-row PLE staging, runs the same sequence as the decode
/// `ple_step`, and copies the row back.
#[allow(clippy::too_many_arguments)]
fn ple_step_row(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    ps: &mut PrefillScratch,
    sess: &mut NvSession,
    tok: u32,
    p: usize,
) -> R<()> {
    let a = &w.arch;
    let il = a.ple_layers[0];
    let b = format!("blk.{il}.");
    let eps = a.rms_eps;
    let hc_dim_bytes = (a.hc_dim * std::mem::size_of::<f32>()) as u64;
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ps.ple_res.cu_deviceptr(),
            ps.res.cu_deviceptr() + (p as u64) * hc_dim_bytes,
            a.hc_dim * std::mem::size_of::<f32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("ple res copy in: {e:?}")))?;

    let rows = forward::ple_rows_hash(a, &sess.ple_toks, tok);
    w.ple_rows(&rows, &mut ps.ple_emb_host_single)?;
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            ps.ple_emb.cu_deviceptr(),
            ps.ple_emb_host_single.as_ptr(),
            ps.ple_emb_host_single.len() * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("emb h2d: {e:?}")))?;
    k.bf16_gemv(
        gpu,
        w.resident(&format!("{b}ple_key.weight"))?,
        &ps.ple_emb,
        &mut ps.ple_key,
        a.n_embd as u32,
    )?;
    k.bf16_gemv(
        gpu,
        w.resident(&format!("{b}ple_value.weight"))?,
        &ps.ple_emb,
        &mut ps.ple_val,
        a.n_embd as u32,
    )?;
    k.hc_grouped_norm(
        gpu,
        &ps.ple_res,
        w.resident_f32(&format!("{b}ple_norm_query.weight"))?,
        &mut ps.ple_query,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
    )?;
    k.hc_grouped_norm(
        gpu,
        &ps.ple_key,
        w.resident_f32(&format!("{b}ple_norm_key.weight"))?,
        &mut ps.ple_key_n,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
    )?;
    k.ple_gate(
        gpu,
        &ps.ple_key_n,
        &ps.ple_query,
        &ps.ple_val,
        &mut ps.ple_gated,
        a.n_embd as u32,
        a.hc_count as u32,
        1.0 / (a.n_embd as f32).sqrt(),
    )?;
    k.hc_grouped_norm(
        gpu,
        &ps.ple_gated,
        w.resident_f32(&format!("{b}ple_norm_conv.weight"))?,
        &mut ps.ple_gn,
        a.n_embd as u32,
        a.hc_count as u32,
        eps,
    )?;
    let hist_rows = ((a.ple_conv_kernel - 1) * a.ple_ngram) as u32;
    k.ple_conv(
        gpu,
        &ps.ple_gn,
        &mut sess.ple_hist,
        w.resident_f32(&format!("{b}ple_conv1d.weight"))?,
        &mut ps.ple_co,
        &mut ps.ple_res,
        &ps.ple_gated,
        a.hc_dim as u32,
        hist_rows,
        a.ple_ngram as u32,
        a.ple_conv_kernel as u32,
    )?;
    // advance the token ring
    sess.ple_toks.push_back(tok);
    while sess.ple_toks.len() > a.ple_ngram - 1 {
        sess.ple_toks.pop_front();
    }
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ps.res.cu_deviceptr() + (p as u64) * hc_dim_bytes,
            ps.ple_res.cu_deviceptr(),
            a.hc_dim * std::mem::size_of::<f32>(),
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("ple res copy out: {e:?}")))?;
    Ok(())
}
