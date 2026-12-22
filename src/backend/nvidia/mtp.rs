//! Multi-token-prediction (MTP) drafter for Qwen4-35B-A3B (`blk.40`).
//!
//! The drafter is one full-attention block with hyper-connections and a
//! 256-expert MoE, plus the `nextn` input projection and final hyper-connection
//! head. Its cell `i` consumes the target's final multi-stream residual at
//! position `i` and the token at position `i+1`, writes its K/V at rope
//! position `i`, and predicts the token at `i+2`. Draft tokens only steer
//! speculation; the target verify window decides every emitted token.

use std::collections::VecDeque;

use cuda_core::{DeviceBuffer, PinnedHostBuffer};

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::Gpu;
use crate::backend::nvidia::forward::{self, Scratch, DS_POS, DS_TOK, DS_WORDS};
use crate::backend::nvidia::kernels::NvKernels;
use crate::backend::nvidia::kv;
use crate::backend::nvidia::prefill::VerifyCapture;
use crate::backend::nvidia::session::NvSession;
use crate::backend::nvidia::uploader;
use crate::backend::nvidia::weights::NvWeights;
use crate::backend::R;

/// Draft KV ring length (power of two). Dense attention over the last cells
/// of this window; the drafter does not use the QSA indexer in this phase.
pub const MTP_WINDOW: usize = 4096;
pub const MTP_WINDOW_MASK: usize = MTP_WINDOW - 1;
/// Maximum drafts one speculative round may request (`--spec` clamped).
pub const MAX_SPEC_DRAFTS: usize = 8;
/// Maximum verify window rows (`MAX_SPEC_DRAFTS + 1`).
pub const MAX_SPEC_T: usize = MAX_SPEC_DRAFTS + 1;
/// Prompt target-residual ring cells filled into the drafter KV before the
/// first draft of a request (also caps the drafter's prompt attention context).
pub const PROMPT_CELLS: usize = 64;

const MTP_BLOCK: usize = 40;

/// Device pointer table for the MTP router's 256 resident experts:
/// `[expert][gate, up, down]` base addresses into the three raw Q5_K buffers.
pub struct MtpWeights {
    pub table: DeviceBuffer<u64>,
    pub n_expert: usize,
}

/// Size of one MTP cell's verifier snapshot (f32 elements) plus KV/window
/// buffers; used by the session preflight so the MTP state cannot push a
/// session past free VRAM.
pub fn state_vram_bytes(a: &Arch) -> usize {
    let n_rec = a.recurrent.iter().filter(|&&r| r).count();
    let ssm = n_rec * (a.ssm_state_elems + (a.ssm_conv_kernel - 1) * a.ssm_conv_channels);
    let ple = if a.ple_layers.is_empty() {
        0
    } else {
        (a.ple_conv_kernel - 1) * a.ple_ngram * a.hc_dim
    };
    let n_idx = (0..a.n_layer)
        .filter(|&il| !a.recurrent[il] && a.compress_ratios.get(il).copied().unwrap_or(0) > 0)
        .count();
    let ring: usize = (0..a.n_layer)
        .filter_map(|il| {
            if a.recurrent[il] {
                None
            } else {
                a.compress_ratios.get(il).copied().filter(|&r| r > 0)
            }
        })
        .map(|r| r * a.indexer_dim)
        .sum();
    let f32_elems = 2 * a.hc_dim // res_in + pending_target
        + MAX_SPEC_T * a.hc_dim // window_res
        + PROMPT_CELLS * a.hc_dim // prompt residual ring
        + 3 * a.n_embd // en, e2
        + 2 * a.hc_dim // hn, h2
        + a.n_expert
        + a.n_expert_used
        + ssm
        + ring
        + ple
        + n_rec * MAX_SPEC_T * a.ssm_conv_channels
        + n_rec * MAX_SPEC_T * 2 * a.ssm_v_heads
        + n_idx * MAX_SPEC_T * a.indexer_dim
        + MAX_SPEC_T * ple
        + MAX_SPEC_T * a.vocab;
    let u32_elems = DS_WORDS + a.n_expert_used;
    let u16_elems = 2 * MTP_WINDOW * a.n_head_kv * a.head_dim; // K + V
    f32_elems * 4 + u32_elems * 4 + u16_elems * 2
}

/// One MTP cell's KV ring, scratch and host-side spec state.
pub struct MtpState {
    pub res_in: DeviceBuffer<f32>,
    pub pending_target: DeviceBuffer<f32>,
    pub window_res: DeviceBuffer<f32>,
    pub prompt_res_ring: DeviceBuffer<f32>,
    pub en: DeviceBuffer<f32>,
    pub hn: DeviceBuffer<f32>,
    pub e2: DeviceBuffer<f32>,
    pub h2: DeviceBuffer<f32>,
    pub logits_r: DeviceBuffer<f32>,
    pub sel: DeviceBuffer<u32>,
    pub weights: DeviceBuffer<f32>,
    pub state: DeviceBuffer<u32>,
    pub kv_k: DeviceBuffer<u16>,
    pub kv_v: DeviceBuffer<u16>,
    pub ssm_snap: DeviceBuffer<f32>,
    pub ring_snap: DeviceBuffer<f32>,
    pub ple_snap: DeviceBuffer<f32>,
    /// per-row verify capture used to restore a rejected window without replay
    pub gdn_qkv_ckpt: DeviceBuffer<f32>,
    pub gdn_ba_ckpt: DeviceBuffer<f32>,
    pub idx_keys_ckpt: DeviceBuffer<f32>,
    pub ple_hist_ckpt: DeviceBuffer<f32>,
    pub verify_logits: DeviceBuffer<f32>,
    pub verify_logits_host: PinnedHostBuffer<f32>,
    /// first valid absolute KV cell in the draft ring
    pub floor: Option<usize>,
    /// cell position the stored `first_draft` / `res_in` were produced for
    pub primed_pos: Option<usize>,
    /// last target residual copied by `forward`
    pub pending_pos: Option<usize>,
    pub first_draft: Option<u32>,
    /// valid residual/token interval `[prompt_valid_start, prompt_valid_end)`
    pub prompt_valid_start: usize,
    pub prompt_valid_end: usize,
    pub prompt_tokens: VecDeque<u32>,
    pub prompt_filled_at: Option<usize>,
    pub saved: Option<VerifySaved>,
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
}

pub struct VerifySaved {
    pub start_pos: usize,
    pub window_len: usize,
    pub kv_ring_start: u32,
    pub kv_ring_end: u32,
    pub ple_toks: Vec<u32>,
    /// verify used the device-only PLE layer (`ple_gn_b` restore path)
    pub device_ple: bool,
}

fn alloc_f(gpu: &Gpu, n: usize) -> R<DeviceBuffer<f32>> {
    DeviceBuffer::zeroed(&gpu.stream, n)
        .map_err(|e| ModelError(format!("mtp scratch alloc: {e:?}")))
}
fn alloc_u32(gpu: &Gpu, n: usize) -> R<DeviceBuffer<u32>> {
    DeviceBuffer::zeroed(&gpu.stream, n)
        .map_err(|e| ModelError(format!("mtp scratch alloc: {e:?}")))
}
fn alloc_u16(gpu: &Gpu, n: usize) -> R<DeviceBuffer<u16>> {
    DeviceBuffer::zeroed(&gpu.stream, n)
        .map_err(|e| ModelError(format!("mtp scratch alloc: {e:?}")))
}

impl MtpState {
    pub fn new(gpu: &Gpu, a: &Arch) -> R<Self> {
        let n_rec = a.recurrent.iter().filter(|&&r| r).count();
        let ssm_elems = n_rec * (a.ssm_state_elems + (a.ssm_conv_kernel - 1) * a.ssm_conv_channels);
        let ring_elems: usize = (0..a.n_layer)
            .filter_map(|il| {
                if a.recurrent[il] {
                    None
                } else {
                    a.compress_ratios.get(il).copied().filter(|&r| r > 0)
                }
            })
            .map(|r| r * a.indexer_dim)
            .sum();
        let ple_elems = if a.ple_layers.is_empty() {
            0
        } else {
            (a.ple_conv_kernel - 1) * a.ple_ngram * a.hc_dim
        };
        let n_idx = (0..a.n_layer)
            .filter(|&il| !a.recurrent[il] && a.compress_ratios.get(il).copied().unwrap_or(0) > 0)
            .count();
        let ckpt_qkv = n_rec * MAX_SPEC_T * a.ssm_conv_channels;
        let ckpt_ba = n_rec * MAX_SPEC_T * 2 * a.ssm_v_heads;
        let ckpt_idx = n_idx * MAX_SPEC_T * a.indexer_dim;
        let ckpt_ple = MAX_SPEC_T * ple_elems;
        let kv_elems = MTP_WINDOW * a.n_head_kv * a.head_dim;
        Ok(MtpState {
            res_in: alloc_f(gpu, a.hc_dim)?,
            pending_target: alloc_f(gpu, a.hc_dim)?,
            window_res: alloc_f(gpu, MAX_SPEC_T * a.hc_dim)?,
            prompt_res_ring: alloc_f(gpu, PROMPT_CELLS * a.hc_dim)?,
            en: alloc_f(gpu, a.n_embd)?,
            hn: alloc_f(gpu, a.hc_dim)?,
            e2: alloc_f(gpu, a.n_embd)?,
            h2: alloc_f(gpu, a.hc_dim)?,
            logits_r: alloc_f(gpu, a.n_expert)?,
            sel: alloc_u32(gpu, a.n_expert_used)?,
            weights: alloc_f(gpu, a.n_expert_used)?,
            state: alloc_u32(gpu, DS_WORDS)?,
            kv_k: alloc_u16(gpu, kv_elems)?,
            kv_v: alloc_u16(gpu, kv_elems)?,
            ssm_snap: alloc_f(gpu, ssm_elems)?,
            ring_snap: alloc_f(gpu, ring_elems)?,
            ple_snap: alloc_f(gpu, ple_elems)?,
            gdn_qkv_ckpt: alloc_f(gpu, ckpt_qkv.max(1))?,
            gdn_ba_ckpt: alloc_f(gpu, ckpt_ba.max(1))?,
            idx_keys_ckpt: alloc_f(gpu, ckpt_idx.max(1))?,
            ple_hist_ckpt: alloc_f(gpu, ckpt_ple.max(1))?,
            verify_logits: alloc_f(gpu, MAX_SPEC_T * a.vocab)?,
            verify_logits_host: PinnedHostBuffer::zeroed(&gpu.ctx, MAX_SPEC_T * a.vocab)
                .map_err(|e| ModelError(format!("mtp verify logits pinned: {e:?}")))?,
            floor: None,
            primed_pos: None,
            pending_pos: None,
            first_draft: None,
            prompt_valid_start: 0,
            prompt_valid_end: 0,
            prompt_tokens: VecDeque::new(),
            prompt_filled_at: None,
            saved: None,
            rounds: 0,
            drafted: 0,
            accepted: 0,
        })
    }

    pub fn invalidate(&mut self) {
        self.floor = None;
        self.primed_pos = None;
        self.pending_pos = None;
        self.first_draft = None;
        self.prompt_valid_start = 0;
        self.prompt_valid_end = 0;
        self.prompt_tokens.clear();
        self.prompt_filled_at = None;
        self.saved = None;
    }
}

// ---- host requantization helpers (draft-only precision) --------------------

/// Quantize a row-major `[rows][cols]` f32 matrix to GGUF Q8_0 blocks
/// (`cols % 32 == 0`). Scale is the per-block max-abs / 127 rounded to f16;
/// codes use the dequantized scale so dequant(quant(x)) is well-defined.
pub fn quantize_q8_0_matrix(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert_eq!(cols % 32, 0);
    let nb = cols / 32;
    let mut out = Vec::with_capacity(rows * nb * 34);
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for b in 0..nb {
            let block = &row[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in block {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let dh = crate::dequant::fp32_to_fp16(d);
            let dq = crate::dequant::fp16_to_fp32(dh);
            out.extend_from_slice(&dh.to_le_bytes());
            let inv = if dq > 0.0 { 1.0 / dq } else { 0.0 };
            for &v in block {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    out
}

/// Dequantize a whole tensor payload and requantize it row-wise to Q8_0.
pub fn requant_tensor_q8_0(data: &[u8], dtype: u32, rows: usize, cols: usize) -> R<Vec<u8>> {
    let mut f = vec![0.0f32; rows * cols];
    crate::dequant::dequant_tensor(dtype, data, &mut f)
        .map_err(|e| ModelError(format!("mtp requant dequant: {e}")))?;
    Ok(quantize_q8_0_matrix(&f, rows, cols))
}

/// Split `nextn.eh_proj` (`[2N, N]`, row-major) into Q8_0 `fc_embedding`
/// (columns 0..N) and `fc_hidden` (columns N..2N).
pub fn split_eh_proj_q8_0(data: &[u8], dtype: u32, n: usize) -> R<(Vec<u8>, Vec<u8>)> {
    let mut f = vec![0.0f32; n * 2 * n];
    crate::dequant::dequant_tensor(dtype, data, &mut f)
        .map_err(|e| ModelError(format!("mtp eh_proj dequant: {e}")))?;
    let mut emb = vec![0.0f32; n * n];
    let mut hid = vec![0.0f32; n * n];
    for r in 0..n {
        emb[r * n..(r + 1) * n].copy_from_slice(&f[r * 2 * n..r * 2 * n + n]);
        hid[r * n..(r + 1) * n].copy_from_slice(&f[r * 2 * n + n..(r + 1) * 2 * n]);
    }
    Ok((
        quantize_q8_0_matrix(&emb, n, n),
        quantize_q8_0_matrix(&hid, n, n),
    ))
}

// ---- session snapshot (recurrent state + indexer raw rings + PLE) -----------

pub fn snapshot_verify(gpu: &Gpu, sess: &NvSession, ms: &mut MtpState) -> R<()> {
    let stream = gpu.stream.cu_stream();
    let mut off = 0usize;
    for (state, conv) in &sess.ssm {
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                ms.ssm_snap.cu_deviceptr() + (off * 4) as u64,
                state.cu_deviceptr(),
                state.len() * 4,
                stream,
            )
        }
        .map_err(|e| ModelError(format!("mtp snapshot ssm: {e:?}")))?;
        off += state.len();
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                ms.ssm_snap.cu_deviceptr() + (off * 4) as u64,
                conv.cu_deviceptr(),
                conv.len() * 4,
                stream,
            )
        }
        .map_err(|e| ModelError(format!("mtp snapshot conv: {e:?}")))?;
        off += conv.len();
    }
    if off > ms.ssm_snap.len() {
        return Err(ModelError("mtp snapshot: ssm buffer too small".into()));
    }
    let mut roff = 0usize;
    for (raw, _) in &sess.indexer {
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                ms.ring_snap.cu_deviceptr() + (roff * 4) as u64,
                raw.cu_deviceptr(),
                raw.len() * 4,
                stream,
            )
        }
        .map_err(|e| ModelError(format!("mtp snapshot indexer: {e:?}")))?;
        roff += raw.len();
    }
    if roff > ms.ring_snap.len() {
        return Err(ModelError("mtp snapshot: ring buffer too small".into()));
    }
    if !ms.ple_snap.is_empty() {
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                ms.ple_snap.cu_deviceptr(),
                sess.ple_hist.cu_deviceptr(),
                ms.ple_snap.len() * 4,
                stream,
            )
        }
        .map_err(|e| ModelError(format!("mtp snapshot ple: {e:?}")))?;
    }
    Ok(())
}

fn restore_snapshot(gpu: &Gpu, sess: &mut NvSession, ms: &MtpState) -> R<()> {
    let stream = gpu.stream.cu_stream();
    let mut off = 0usize;
    for (state, conv) in &sess.ssm {
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                state.cu_deviceptr(),
                ms.ssm_snap.cu_deviceptr() + (off * 4) as u64,
                state.len() * 4,
                stream,
            )
        }
        .map_err(|e| ModelError(format!("mtp restore ssm: {e:?}")))?;
        off += state.len();
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                conv.cu_deviceptr(),
                ms.ssm_snap.cu_deviceptr() + (off * 4) as u64,
                conv.len() * 4,
                stream,
            )
        }
        .map_err(|e| ModelError(format!("mtp restore conv: {e:?}")))?;
        off += conv.len();
    }
    let mut roff = 0usize;
    for (raw, _) in &sess.indexer {
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                raw.cu_deviceptr(),
                ms.ring_snap.cu_deviceptr() + (roff * 4) as u64,
                raw.len() * 4,
                stream,
            )
        }
        .map_err(|e| ModelError(format!("mtp restore indexer: {e:?}")))?;
        roff += raw.len();
    }
    if !ms.ple_snap.is_empty() {
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                sess.ple_hist.cu_deviceptr(),
                ms.ple_snap.cu_deviceptr(),
                ms.ple_snap.len() * 4,
                stream,
            )
        }
        .map_err(|e| ModelError(format!("mtp restore ple: {e:?}")))?;
    }
    Ok(())
}

/// Restore the session to the state after `accepted` verified rows using the
/// per-row checkpoint captured during verify (no model replay).
#[allow(clippy::too_many_arguments)]
fn restore_checkpoint(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    ps: &mut crate::backend::nvidia::prefill::PrefillScratch,
    sess: &mut NvSession,
    ms: &MtpState,
    saved: &VerifySaved,
    window: &[u32],
    accepted: usize,
) -> R<()> {
    let _ = s;
    let a = &w.arch;
    let start = saved.start_pos;
    restore_snapshot(gpu, sess, ms)?;
    sess.pos = start + accepted;
    sess.kv_ring_start = saved.kv_ring_start;
    sess.kv_ring_end = saved.kv_ring_end;
    if sess.kv_host_backed {
        let (rs, re) = kv::ring_range_after(
            saved.kv_ring_start,
            saved.kv_ring_end,
            start as u32,
            accepted as u32,
            sess.kv_resident as u32,
        );
        sess.kv_ring_start = rs;
        sess.kv_ring_end = re;
    }
    sess.ple_toks = saved.ple_toks.iter().copied().collect::<VecDeque<u32>>();
    if !a.ple_layers.is_empty() {
        let keep = a.ple_ngram.saturating_sub(1);
        for &tok in &window[..accepted] {
            sess.ple_toks.push_back(tok);
            while sess.ple_toks.len() > keep {
                sess.ple_toks.pop_front();
            }
        }
    }
    let cap = VerifyCapture {
        gdn_qkv: ms.gdn_qkv_ckpt.cu_deviceptr(),
        gdn_ba: ms.gdn_ba_ckpt.cu_deviceptr(),
        idx_keys: ms.idx_keys_ckpt.cu_deviceptr(),
        ple_hist: ms.ple_hist_ckpt.cu_deviceptr(),
        max_t: MAX_SPEC_T,
        conv_channels: a.ssm_conv_channels,
        ba_width: 2 * a.ssm_v_heads,
        idx_dim: a.indexer_dim,
    };
    let mut ssm_slot = 0usize;
    for il in 0..a.n_layer {
        if a.recurrent[il] {
            crate::backend::nvidia::prefill::restore_gdn_checkpoint(
                gpu, k, w, ps, sess, il, ssm_slot, accepted, cap,
            )?;
            ssm_slot += 1;
        }
    }
    let mut idx_slot = 0usize;
    for il in 0..a.n_layer {
        let ratio = a.compress_ratios.get(il).copied().unwrap_or(0);
        if !a.recurrent[il] && ratio > 0 {
            let raw = &sess.indexer[idx_slot].0;
            for t in 0..accepted {
                let slot = (start + t) % ratio;
                let src = ms.idx_keys_ckpt.cu_deviceptr()
                    + (((idx_slot * MAX_SPEC_T + t) * a.indexer_dim) * 4) as u64;
                unsafe {
                    cuda_core::memory::memcpy_dtod_async(
                        raw.cu_deviceptr() + ((slot * a.indexer_dim) * 4) as u64,
                        src,
                        a.indexer_dim * 4,
                        gpu.stream.cu_stream(),
                    )
                }
                .map_err(|e| ModelError(format!("indexer ring restore: {e:?}")))?;
            }
            idx_slot += 1;
        }
    }
    if !a.ple_layers.is_empty() {
        if saved.device_ple {
            crate::backend::nvidia::prefill::restore_ple_history(gpu, k, w, ps, sess, accepted)?;
        } else if !ms.ple_hist_ckpt.is_empty() {
            let hist = sess.ple_hist.len();
            let src = ms.ple_hist_ckpt.cu_deviceptr() + (((accepted - 1) * hist) * 4) as u64;
            unsafe {
                cuda_core::memory::memcpy_dtod_async(
                    sess.ple_hist.cu_deviceptr(),
                    src,
                    hist * 4,
                    gpu.stream.cu_stream(),
                )
            }
            .map_err(|e| ModelError(format!("ple hist restore: {e:?}")))?;
        }
    }
    Ok(())
}

/// Copy the target residual row that produced the last forwarded token into
/// `pending_target`, to seed the next MTP prime cell.
pub fn capture_pending(gpu: &Gpu, ms: &mut MtpState, src_ptr: u64, hc_dim: usize) -> R<()> {
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ms.pending_target.cu_deviceptr(),
            src_ptr,
            hc_dim * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("mtp pending residual copy: {e:?}")))?;
    Ok(())
}

/// Record a forwarded chunk's tokens and last target residuals in the prompt
/// ring (used to prefill the drafter KV before the first draft after a prompt
/// or after a plain forward). `src_ptr` points at `nrows` residual rows for
/// positions `start_pos .. start_pos + nrows`.
pub fn capture_prompt(
    gpu: &Gpu,
    ms: &mut MtpState,
    src_ptr: u64,
    nrows: usize,
    start_pos: usize,
    tokens: &[u32],
    hc_dim: usize,
) -> R<()> {
    if nrows == 0 || nrows != tokens.len() {
        return Err(ModelError("mtp capture_prompt: row/token mismatch".into()));
    }
    let end = start_pos + nrows;
    let keep = nrows.min(PROMPT_CELLS);
    let copy_start = end - keep;
    let src = src_ptr + ((copy_start - start_pos) * hc_dim * 4) as u64;
    for j in 0..keep {
        let pos = copy_start + j;
        let slot = pos & (PROMPT_CELLS - 1);
        let dst = ms.prompt_res_ring.cu_deviceptr() + (slot * hc_dim * 4) as u64;
        let srow = src + (j * hc_dim * 4) as u64;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(dst, srow, hc_dim * 4, gpu.stream.cu_stream())
        }
        .map_err(|e| ModelError(format!("mtp prompt residual copy: {e:?}")))?;
    }
    let contiguous =
        ms.prompt_valid_end == start_pos && ms.prompt_valid_end >= ms.prompt_valid_start;
    if contiguous {
        for &t in tokens {
            ms.prompt_tokens.push_back(t);
        }
        ms.prompt_valid_end = end;
        let new_start = ms.prompt_valid_start.max(end.saturating_sub(PROMPT_CELLS));
        while ms.prompt_valid_start < new_start {
            ms.prompt_tokens.pop_front();
            ms.prompt_valid_start += 1;
        }
        while ms.prompt_tokens.len() > ms.prompt_valid_end - ms.prompt_valid_start {
            ms.prompt_tokens.pop_front();
            ms.prompt_valid_start += 1;
        }
    } else {
        let vstart = start_pos.max(end.saturating_sub(PROMPT_CELLS));
        let skip = vstart - start_pos;
        ms.prompt_tokens.clear();
        for &t in &tokens[skip..] {
            ms.prompt_tokens.push_back(t);
        }
        ms.prompt_valid_start = vstart;
        ms.prompt_valid_end = end;
    }
    ms.prompt_filled_at = None;
    Ok(())
}

macro_rules! packed_gemv_mtp {
    ($gpu:expr, $k:expr, $s:ident, $w:expr, $row_off:expr, $rows:expr, $x:expr, $out:expr) => {
        forward::packed_gemm_tokens(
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

fn set_cell_state(gpu: &Gpu, ms: &MtpState, tok: u32, pos: usize) -> R<()> {
    let stream = &gpu.stream;
    uploader::write_u32(stream, ms.state.cu_deviceptr() + (DS_TOK * 4) as u64, tok)?;
    uploader::write_u32(
        stream,
        ms.state.cu_deviceptr() + (DS_POS * 4) as u64,
        pos as u32,
    )?;
    Ok(())
}

// ---- one drafter cell --------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn mtp_cell(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    ms: &mut MtpState,
    cell_pos: usize,
    tok: u32,
    want_logits: bool,
) -> R<Option<u32>> {
    let a = &w.arch;
    if a.n_mtp == 0 || w.mtp.is_none() {
        return Err(ModelError("mtp_cell: MTP weights are not loaded".into()));
    }
    let b = format!("blk.{MTP_BLOCK}.");
    let eps = a.rms_eps;
    let n = a.n_embd;
    let hc = a.hc_count;
    let hc_dim = a.hc_dim;
    let inv_hc = 1.0 / hc as f32;
    set_cell_state(gpu, ms, tok, cell_pos)?;

    // embedding + embedding projection
    k.q5k_dequant_row(
        gpu,
        w.resident("token_embd.weight")?,
        &mut s.x,
        &ms.state,
        (n / 256) as u32,
    )?;
    k.rms_norm(
        gpu,
        &s.x,
        w.resident_f32(&format!("{b}nextn.enorm.weight"))?,
        &mut ms.en,
        n as u32,
        eps,
    )?;
    let fc_emb = w.packed(&format!("{b}nextn.fc_embedding.weight"))?;
    packed_gemv_mtp!(gpu, k, s, fc_emb, 0, n, &ms.en, &mut ms.e2);

    // flat RMS over all HC streams, then fc_hidden per stream
    k.rms_norm(
        gpu,
        &ms.res_in,
        w.resident_f32(&format!("{b}nextn.hnorm.weight"))?,
        &mut ms.hn,
        hc_dim as u32,
        eps,
    )?;
    let fc_hid = w.packed(&format!("{b}nextn.fc_hidden.weight"))?;
    forward::packed_gemm_tokens(
        gpu,
        k,
        fc_hid,
        0,
        n,
        hc as u32,
        &ms.hn,
        &mut ms.h2,
        &mut s.s8_xq,
        &mut s.s8_xs,
        &mut s.s8_part,
    )?;
    k.mtp_add_bcast(gpu, &ms.h2, &ms.e2, &mut s.res, n as u32, hc as u32)?;

    // attention hyper-connection + attention
    forward::hc_mix(gpu, k, w, s, MTP_BLOCK, "attn")?;
    let nb = (n / 32) as u32;
    let wq = w.packed(&format!("{b}attn_q.weight"))?;
    packed_gemv_mtp!(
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
    packed_gemv_mtp!(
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
    packed_gemv_mtp!(
        gpu,
        k,
        s,
        wv,
        0,
        a.head_dim * a.n_head_kv,
        &s.mixed,
        &mut s.vv_a
    );
    k.qk_prep(
        gpu,
        &mut s.qg,
        &s.kk,
        &mut s.kn_a,
        w.resident_f32(&format!("{b}attn_q_norm.weight"))?,
        w.resident_f32(&format!("{b}attn_k_norm.weight"))?,
        &ms.state,
        w.theta_scale,
        eps,
        a.rope_dim_count as u32,
        a.n_head as u32,
        a.n_head_kv as u32,
    )?;
    let slot = (cell_pos & MTP_WINDOW_MASK) as u32;
    k.kv_append_batch(
        gpu,
        &s.kn_a,
        &s.vv_a,
        &mut ms.kv_k,
        &mut ms.kv_v,
        slot,
        &ms.state,
        MTP_WINDOW_MASK as u32,
        a.n_head_kv as u32,
        a.head_dim as u32,
        1,
    )?;
    if ms.floor.is_none_or(|f| cell_pos < f) {
        ms.floor = Some(cell_pos);
    }
    let first_cell = ms.floor.unwrap_or(cell_pos) as u32;
    k.mtp_attend_window(
        gpu,
        &s.qg,
        &ms.kv_k,
        &ms.kv_v,
        &mut s.attn_gated,
        cell_pos as u32,
        a.n_head as u32,
        a.n_head_kv as u32,
        a.gqa_group as u32,
        MTP_WINDOW_MASK as u32,
        first_cell,
    )?;
    let wo = w.packed(&format!("{b}attn_output.weight"))?;
    packed_gemv_mtp!(gpu, k, s, wo, 0, a.n_embd, &s.attn_gated, &mut s.block_out);
    forward::hc_combine(gpu, k, w, s)?;

    // FFN hyper-connection + MoE (all 256 experts resident)
    forward::hc_mix(gpu, k, w, s, MTP_BLOCK, "ffn")?;
    k.f32_gemv(
        gpu,
        w.resident_f32(&format!("{b}ffn_gate_inp.weight"))?,
        &s.mixed,
        &mut ms.logits_r,
        n as u32,
    )?;
    k.softmax_1d(gpu, &mut ms.logits_r, a.n_expert as u32)?;
    k.moe_router_topk_batch(
        gpu,
        &ms.logits_r,
        &mut ms.sel,
        &mut ms.weights,
        a.n_expert as u32,
        a.n_expert_used as u32,
        1,
    )?;
    let wg = w.packed(&format!("{b}ffn_gate_shexp.weight"))?;
    packed_gemv_mtp!(gpu, k, s, wg, 0, a.n_ff_shexp, &s.mixed, &mut s.g_sh);
    let wu = w.packed(&format!("{b}ffn_up_shexp.weight"))?;
    packed_gemv_mtp!(gpu, k, s, wu, 0, a.n_ff_shexp, &s.mixed, &mut s.sh);
    k.silu_mul(gpu, &mut s.g_sh, &s.sh)?;
    let wd = w.packed(&format!("{b}ffn_down_shexp.weight"))?;
    packed_gemv_mtp!(gpu, k, s, wd, 0, a.n_embd, &s.g_sh, &mut s.sh);
    k.vec_dot(
        gpu,
        &s.mixed,
        w.resident_f32(&format!("{b}ffn_gate_inp_shexp.weight"))?,
        &mut s.shgate,
        n as u32,
    )?;
    let mtp_weights = w.mtp.as_ref().expect("mtp weights");
    k.moe_gateup_silu_q5k(
        gpu,
        &mtp_weights.table,
        &ms.sel,
        0,
        a.n_expert as u32,
        &s.mixed,
        &mut s.act,
    )?;
    k.moe_down_q5k(
        gpu,
        &mtp_weights.table,
        &ms.sel,
        0,
        a.n_expert as u32,
        &s.act,
        &mut s.contribs,
    )?;
    k.weighted_add(
        gpu,
        &mut s.block_out,
        &s.contribs,
        &ms.weights,
        a.n_expert_used as u32,
        n as u32,
    )?;
    k.shared_add(gpu, &mut s.block_out, &s.sh, &s.shgate)?;
    forward::hc_combine(gpu, k, w, s)?;

    // final residual available to the next draft step / refresh
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ms.res_in.cu_deviceptr(),
            s.res.cu_deviceptr(),
            hc_dim * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("mtp res save: {e:?}")))?;

    if !want_logits {
        return Ok(None);
    }

    // final HC head + shared output head
    k.hc_grouped_norm(
        gpu,
        &s.res,
        w.resident_f32(&format!("{b}nextn.hc_head_norm.weight"))?,
        &mut s.xn,
        n as u32,
        hc as u32,
        eps,
    )?;
    let dn = w.packed(&format!("{b}nextn.hc_head_down.weight"))?;
    packed_gemv_mtp!(gpu, k, s, dn, 0, a.hc_low_rank, &s.xn, &mut s.lo);
    k.silu_scaled(gpu, &mut s.lo, inv_hc)?;
    let up = w.packed(&format!("{b}nextn.hc_head_up.weight"))?;
    packed_gemv_mtp!(gpu, k, s, up, 0, hc_dim, &s.lo, &mut s.gate);
    k.hc_mix_mean(
        gpu,
        &s.xn,
        &s.gate,
        &mut s.mixed,
        n as u32,
        hc as u32,
        inv_hc,
    )?;
    k.q8_gemv(
        gpu,
        w.resident("output.weight")?,
        &s.mixed,
        &mut s.logits,
        nb,
    )?;
    unsafe {
        cuda_core::memory::memcpy_dtoh_async(
            w.logits_pinned().as_ptr() as *mut f32,
            s.logits.cu_deviceptr(),
            a.vocab * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("mtp logits d2h: {e:?}")))?;
    gpu.stream
        .synchronize()
        .map_err(|e| ModelError(format!("mtp logits sync: {e:?}")))?;
    let logits = &w.logits_pinned().as_slice()[..a.vocab];
    let mut best = f32::NEG_INFINITY;
    let mut id = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            id = i as u32;
        }
    }
    Ok(Some(id))
}

// ---- speculative round helpers ----------------------------------------------

/// Produce up to `k` drafts after the pending target token. The session must
/// have the residual of the last forwarded token in `pending_target`.
#[allow(clippy::too_many_arguments)]
pub fn spec_drafts(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    sess: &NvSession,
    ms: &mut MtpState,
    pending: u32,
    k_req: usize,
) -> R<Vec<u32>> {
    let k_req = k_req
        .min(MAX_SPEC_DRAFTS)
        .min(sess.cap.saturating_sub(sess.pos + 1));
    if k_req == 0 {
        return Ok(Vec::new());
    }
    if sess.pos == 0 {
        return Err(ModelError("mtp: no target position to prime".into()));
    }
    let mut drafts: Vec<u32> = Vec::with_capacity(k_req);
    let last_pos = sess.pos - 1;
    if ms.primed_pos != Some(last_pos) || ms.first_draft.is_none() {
        if ms.pending_pos != Some(last_pos) {
            return Err(ModelError(format!(
                "mtp: stale target residual (have {:?}, need {last_pos})",
                ms.pending_pos
            )));
        }
        // First draft after a prompt/plain forward: fill drafter KV cells for
        // the last recorded prompt target residuals, pairing each R_i with
        // the token at position i+1.
        if ms.prompt_filled_at != Some(sess.pos) {
            if ms.prompt_valid_end == sess.pos && ms.prompt_valid_end > ms.prompt_valid_start {
                let first = ms.prompt_valid_start;
                let end = ms.prompt_valid_end;
                // cells first .. end-2 use prompt tokens; cell end-1 is primed
                // below from pending_target + pending token
                let last_fill = end.saturating_sub(2);
                if first <= last_fill {
                    for i in first..=last_fill {
                        let slot = i & (PROMPT_CELLS - 1);
                        let row =
                            ms.prompt_res_ring.cu_deviceptr() + (slot * w.arch.hc_dim * 4) as u64;
                        unsafe {
                            cuda_core::memory::memcpy_dtod_async(
                                ms.res_in.cu_deviceptr(),
                                row,
                                w.arch.hc_dim * 4,
                                gpu.stream.cu_stream(),
                            )
                        }
                        .map_err(|e| ModelError(format!("mtp prompt residual load: {e:?}")))?;
                        let tok =
                            ms.prompt_tokens
                                .get(i + 1 - first)
                                .copied()
                                .ok_or_else(|| {
                                    ModelError("mtp prompt token ring missing entry".into())
                                })?;
                        mtp_cell(gpu, k, w, s, ms, i, tok, false)?;
                    }
                }
            }
            ms.prompt_filled_at = Some(sess.pos);
        }
        // prime cell last_pos from the target residual + pending token
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                ms.res_in.cu_deviceptr(),
                ms.pending_target.cu_deviceptr(),
                w.arch.hc_dim * 4,
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("mtp prime residual copy: {e:?}")))?;
        let d = mtp_cell(gpu, k, w, s, ms, last_pos, pending, true)?
            .ok_or_else(|| ModelError("mtp prime produced no token".into()))?;
        ms.primed_pos = Some(last_pos);
        ms.first_draft = Some(d);
    }
    let d0 = ms
        .first_draft
        .take()
        .ok_or_else(|| ModelError("mtp: missing primed draft".into()))?;
    drafts.push(d0);
    for j in 1..k_req {
        let cell_pos = sess.pos + j - 1;
        let prev = drafts[j - 1];
        let d = mtp_cell(gpu, k, w, s, ms, cell_pos, prev, true)?
            .ok_or_else(|| ModelError("mtp: draft cell produced no token".into()))?;
        drafts.push(d);
    }
    ms.rounds += 1;
    ms.drafted += k_req as u64;
    Ok(drafts)
}

/// Commit the accepted prefix of a verify window and refresh the MTP KV for
/// the kept target rows. `next_tok` is the pending token after those rows.
#[allow(clippy::too_many_arguments)]
pub fn spec_commit(
    gpu: &Gpu,
    k: &NvKernels,
    w: &NvWeights,
    s: &mut Scratch,
    ps: &mut crate::backend::nvidia::prefill::PrefillScratch,
    sess: &mut NvSession,
    ms: &mut MtpState,
    window: &[u32],
    accepted: usize,
    next_tok: u32,
) -> R<()> {
    let saved = ms
        .saved
        .take()
        .ok_or_else(|| ModelError("mtp commit without an active verify".into()))?;
    if window.len() != saved.window_len || accepted == 0 || accepted > window.len() {
        return Err(ModelError(format!(
            "mtp commit: accepted {accepted} of window {}",
            window.len()
        )));
    }
    let start = saved.start_pos;
    if accepted < saved.window_len {
        restore_checkpoint(gpu, k, w, s, ps, sess, ms, &saved, window, accepted)?;
    }
    ms.accepted += accepted.saturating_sub(1) as u64;

    // Refresh cells start .. start+accepted-1 with the real target residuals.
    let hc_dim = w.arch.hc_dim;
    for j in 0..accepted {
        let cell_pos = start + j;
        let row_ptr = ms.window_res.cu_deviceptr() + (j * hc_dim * 4) as u64;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                ms.res_in.cu_deviceptr(),
                row_ptr,
                hc_dim * 4,
                gpu.stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("mtp refresh residual copy: {e:?}")))?;
        let tok = if j + 1 < accepted {
            window[j + 1]
        } else {
            next_tok
        };
        let last = j + 1 == accepted;
        let d = mtp_cell(gpu, k, w, s, ms, cell_pos, tok, last)?;
        if last {
            ms.first_draft = d;
            ms.primed_pos = Some(cell_pos);
        }
    }
    // pending_target holds the last accepted target residual
    let last_row = ms.window_res.cu_deviceptr() + ((accepted - 1) * hc_dim * 4) as u64;
    unsafe {
        cuda_core::memory::memcpy_dtod_async(
            ms.pending_target.cu_deviceptr(),
            last_row,
            hc_dim * 4,
            gpu.stream.cu_stream(),
        )
    }
    .map_err(|e| ModelError(format!("mtp pending save: {e:?}")))?;
    ms.pending_pos = Some(start + accepted - 1);

    // Only the target-fed accepted tokens enter the prefix history.
    sess.prefix_after_forward(&window[..accepted]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_requant_roundtrip_is_close() {
        let rows = 2usize;
        let cols = 64usize;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.37).sin() * 1.5)
            .collect();
        let q = quantize_q8_0_matrix(&src, rows, cols);
        assert_eq!(q.len(), rows * (cols / 32) * 34);
        let mut back = vec![0.0f32; rows * cols];
        crate::dequant::dequant_tensor(8, &q, &mut back).expect("dequant");
        let mut max_err = 0.0f32;
        for (&a, &b) in src.iter().zip(&back) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 0.02, "q8 requant error {max_err}");
    }
}
