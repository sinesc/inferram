//! Numerical primitives for the forward pass: scalar f32, single-threaded.
//!
//! Where the reference (llama.cpp/ggml) has an exact formula, this module
//! mirrors it operation for operation - notably:
//! - rms norm: squares summed in f64, mean and reciprocal sqrt in f32
//!   (`ggml_compute_forward_rms_norm_f32`);
//! - softplus: `x > 20 ? x : log(1 + exp(x))` (`ggml_compute_softplus_f32`);
//! - RoPE: IMROPE for text (all sections share the position), NEOX split pairs
//!   `(p, p + n_rot/2)`, theta accumulated iteratively in f32
//!   (`ggml_mrope_cache_init` + `rotate_pairs`);
//! - GDN q/k normalisation: `rms_norm(x, eps/n)` then `* 1/sqrt(n)`, i.e.
//!   `x / sqrt(sum(x^2) + eps)` with the reference's float rounding
//!   (`build_gdn_l2_norm`).
//!
//! Weight matvecs are fused dequant-dot: every weight element is touched
//! exactly once, quant blocks are dequantised into a small stack scratch and
//! dotted immediately. Weight layout is GGUF order: `[n_in, n_out, ...]` with
//! the input axis contiguous (ne0 fastest), so one output column is a
//! contiguous, block-aligned run of `n_in` elements.

use crate::dequant::{bf16_to_fp32, dequant_block, dequant_tensor, fp16_to_fp32};
use crate::gguf::block_geometry;

// ---- elementwise functions ---------------------------------------------------

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `ggml_compute_softplus_f32`: threshold 20, `log(1 + exp(x))` below.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// `1 / sqrt(mean(x^2) + eps)` with the reference's rounding: squares computed
/// and summed in f64 (`ggml_float`), mean cast to f32, sqrt/div in f32.
pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mut sum = 0.0f64;
    for &v in x {
        let sq = v * v;
        sum += sq as f64;
    }
    let mean = (sum / x.len() as f64) as f32;
    1.0 / (mean + eps).sqrt()
}

/// y = x * rms_scale(x) * gamma (gamma same length as x).
pub fn rms_norm_gamma(x: &[f32], gamma: &[f32], eps: f32, y: &mut [f32]) {
    let s = rms_scale(x, eps);
    for i in 0..x.len() {
        y[i] = x[i] * s * gamma[i];
    }
}

/// In-place softmax (max-subtracted, f32).
pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = x.iter().cloned().fold(f32::MIN, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Indices of the k largest values, descending by value, ties by lower index
/// first (stable, matches the reference's argsort-top-k ordering closely
/// enough for gating; exact ties in gating probabilities are measure-zero).
pub fn topk_desc(x: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| {
        x[b].partial_cmp(&x[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx
}

/// GDN q/k normalisation: `x / sqrt(sum(x^2) + eps)` with the reference's
/// two-step rounding (rms with eps/n in f32, then * 1/sqrt(n) in f32).
pub fn gdn_l2_norm(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x {
        let sq = v * v;
        sum += sq as f64;
    }
    let mean = (sum / n as f64) as f32;
    let scale1 = 1.0 / (mean + eps / n as f32).sqrt();
    let scale2 = 1.0 / (n as f32).sqrt();
    out.iter_mut()
        .zip(x)
        .for_each(|(o, &v)| *o = v * scale1 * scale2);
}

// ---- RoPE ---------------------------------------------------------------------

/// Theta decay per pair: `powf(freq_base, -2.0 / n_dims)` in f32, as the
/// reference computes it.
pub fn rope_theta_scale(freq_base: f64, n_dims: usize) -> f32 {
    (freq_base as f32).powf(-2.0 / n_dims as f32)
}

/// Rotate one head in place: NEOX split pairs `(p, p + half)` over the first
/// `n_rot` dims; theta for pair p is `pos * theta_scale^p`, accumulated in
/// f32 exactly like `ggml_mrope_cache_init`. For text tokens every IMROPE
/// section shares the same position, so the section pattern is irrelevant.
pub fn rope_text(x: &mut [f32], pos: usize, theta_scale: f32, n_rot: usize) {
    let half = n_rot / 2;
    let mut theta = pos as f32;
    for p in 0..half {
        let c = theta.cos();
        let s = theta.sin();
        let x0 = x[p];
        let x1 = x[p + half];
        x[p] = x0 * c - x1 * s;
        x[p + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

// ---- weight matvecs -------------------------------------------------------------

/// Dot one output column (a contiguous run of `nb` full quant blocks) against
/// `x`. Q8_0 uses a fused AVX2 path when available; everything else dequantises
/// into the caller-provided scratch and dots (scalar or AVX2).
#[inline]
fn column_dot(
    dtype: u32,
    col: &[u8],
    x: &[f32],
    nb: usize,
    elems: usize,
    bytes: usize,
    scr: &mut [f32],
) -> Result<f32, ()> {
    let mut acc = 0.0f32;
    if dtype == 8 && crate::simd::have_avx2() {
        // fused Q8_0: block layout is f16 scale + 32 signed bytes
        debug_assert_eq!((elems, bytes), (32, 34));
        for b in 0..nb {
            let src = &col[b * bytes..(b + 1) * bytes];
            let d = fp16_to_fp32(u16::from_le_bytes(src[0..2].try_into().unwrap()));
            acc += crate::simd::q8_block_dot(d, &src[2..34], &x[b * elems..(b + 1) * elems]);
        }
        return Ok(acc);
    }
    for b in 0..nb {
        let src = &col[b * bytes..(b + 1) * bytes];
        if !crate::simd::dequant_block_fast(dtype, src, scr) {
            dequant_block(dtype, src, scr).map_err(|_| ())?;
        }
        acc += crate::simd::dot(&scr[..elems], &x[b * elems..(b + 1) * elems]);
    }
    Ok(acc)
}

/// Output-buffer wrapper letting the pool's workers write disjoint index
/// ranges through one shared slice.
///
/// SAFETY invariant required of users: `crate::pool::parallel_for` hands each
/// claiming thread a half-open `(start, end)` range, claims are disjoint,
/// and parallel_for does not return until every claimed callback has
/// returned - so concurrent indexed writes never alias.
struct ParOut<'a>(std::cell::UnsafeCell<&'a mut [f32]>);
unsafe impl Sync for ParOut<'_> {}

impl<'a> ParOut<'a> {
    #[inline]
    fn set(&self, i: usize, v: f32) {
        // SAFETY: parallel_for hands out disjoint (start, end) ranges and the
        // caller blocks until every claimed callback returned, so indexed
        // writes never alias; no two threads write the same index.
        unsafe {
            let slice: &mut [f32] = &mut *(self.0.get());
            *slice.get_unchecked_mut(i) = v;
        }
    }
}

/// Minimum weight bytes before spinning up threads pays off (sync latency is
/// microseconds; below this the sequential path wins).
const PARALLEL_MIN_BYTES: usize = 512 * 1024;
/// Target weight bytes per work unit: keeps chunk counts high enough for
/// load balancing without churning the atomic claim counter.
const PARALLEL_CHUNK_BYTES: usize = 256 * 1024;

#[inline]
fn parallel_enough(total_bytes: usize) -> bool {
    total_bytes >= PARALLEL_MIN_BYTES && crate::pool::thread_count() > 1
}

/// Pick the chunk size (in OUTPUT COLUMNS) for a parallel matvec.
#[inline]
fn chunk_cols(bytes_per_col: usize) -> usize {
    (PARALLEL_CHUNK_BYTES / bytes_per_col.max(1)).max(1)
}

/// One output column for elementwise dtypes.
#[inline]
fn elem_col(dtype: u32, col: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..x.len() {
        let v = match dtype {
            0 => f32::from_le_bytes(col[i * 4..i * 4 + 4].try_into().unwrap()),
            1 => fp16_to_fp32(u16::from_le_bytes(
                col[i * 2..i * 2 + 2].try_into().unwrap(),
            )),
            _ => bf16_to_fp32(u16::from_le_bytes(
                col[i * 2..i * 2 + 2].try_into().unwrap(),
            )),
        };
        acc += x[i] * v;
    }
    acc
}

/// One row of a `[row_elems, n_rows]` weight tensor, dequantised to f32. Rows
/// are contiguous and block-aligned for every dtype this model uses.
pub fn dequant_row(dtype: u32, w: &[u8], row: usize, out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    match dtype {
        0 | 1 | 30 => {
            let esize = if dtype == 0 { 4 } else { 2 };
            let start = row * n * esize;
            let end = start
                .checked_add(n * esize)
                .ok_or_else(|| "row offset overflow".to_string())?;
            if w.len() < end {
                return Err("row beyond weight data".into());
            }
            dequant_tensor(dtype, &w[start..end], out).map_err(|e| e.to_string())
        }
        _ => {
            let (elems, bytes) =
                block_geometry(dtype).ok_or_else(|| format!("unknown dtype {}", dtype))?;
            if !n.is_multiple_of(elems as usize) {
                return Err("row length not block-aligned".into());
            }
            let nb = n / elems as usize;
            let col_bytes = nb * bytes as usize;
            let start = row
                .checked_mul(col_bytes)
                .ok_or_else(|| "row offset overflow".to_string())?;
            let end = start + col_bytes;
            if w.len() < end {
                return Err("row beyond weight data".into());
            }
            let mut scr = [0f32; 256];
            for b in 0..nb {
                let src = &w[start + b * bytes as usize..start + (b + 1) * bytes as usize];
                let dst = &mut scr[..elems as usize];
                dequant_block(dtype, src, dst).map_err(|e| e.to_string())?;
                out[b * elems as usize..(b + 1) * elems as usize].copy_from_slice(dst);
            }
            Ok(())
        }
    }
}

/// y[o] = sum_i x[i] * W(i, o) for elementwise dtypes (F32/F16/BF16),
/// W stored `[n_in, n_out]` with the input axis contiguous.
pub fn matvec_elem(
    dtype: u32,
    w: &[u8],
    x: &[f32],
    y: &mut [f32],
    n_in: usize,
    n_out: usize,
) -> Result<(), String> {
    let esize = match dtype {
        0 => 4,
        1 | 30 => 2,
        _ => return Err(format!("matvec_elem: dtype {} is a block type", dtype)),
    };
    let col_bytes = n_in * esize;
    let need = n_out.checked_mul(col_bytes).ok_or("weight size overflow")?;
    if w.len() < need {
        return Err("weight data shorter than n_in*n_out".into());
    }
    if parallel_enough(need) {
        let out = ParOut(std::cell::UnsafeCell::new(y));
        let cc = chunk_cols(col_bytes);
        crate::pool::parallel_for(n_out, cc, &|start, end| {
            for o in start..end {
                let col = &w[o * col_bytes..(o + 1) * col_bytes];
                out.set(o, elem_col(dtype, col, x));
            }
        });
    } else {
        for o in 0..n_out {
            let col = &w[o * col_bytes..(o + 1) * col_bytes];
            y[o] = elem_col(dtype, col, x);
        }
    }
    Ok(())
}

/// y[o] = sum_i x[i] * W(i, o) for block-quantised dtypes, fused: each output
/// column's quant blocks are dequantised into a scratch and dotted immediately,
/// so every weight byte is read exactly once and no f32 matrix is materialised.
/// `w` may be a byte range of a larger tensor (merged tensors are split along
/// the output axis, which keeps columns contiguous).
pub fn matvec_q(
    dtype: u32,
    w: &[u8],
    x: &[f32],
    y: &mut [f32],
    n_in: usize,
    n_out: usize,
) -> Result<(), String> {
    if matches!(dtype, 0 | 1 | 30) {
        return matvec_elem(dtype, w, x, y, n_in, n_out);
    }
    let (elems, bytes) = block_geometry(dtype).ok_or_else(|| format!("unknown dtype {}", dtype))?;
    let elems = elems as usize;
    let bytes = bytes as usize;
    if !n_in.is_multiple_of(elems) {
        return Err(format!(
            "n_in {} not a multiple of block size {}",
            n_in, elems
        ));
    }
    let nb = n_in / elems;
    let col_bytes = nb * bytes;
    let need = n_out.checked_mul(col_bytes).ok_or("weight size overflow")?;
    if w.len() < need {
        return Err("weight data shorter than n_in*n_out".into());
    }
    // Split output columns across the thread pool when there is enough work:
    // each column's accumulation order is untouched, so results stay
    // bit-identical to the sequential loop. dequant_block cannot fail here
    // (geometry validated above, every block full-size); workers record a
    // failure flag anyway and the post-join check honours the error contract.
    let failed = std::sync::atomic::AtomicBool::new(false);
    if parallel_enough(n_out * col_bytes) {
        let out = ParOut(std::cell::UnsafeCell::new(y));
        let cc = chunk_cols(col_bytes);
        let err = &failed;
        crate::pool::parallel_for(n_out, cc, &|start, end| {
            let mut scr = vec![0f32; elems];
            for o in start..end {
                let col = &w[o * col_bytes..(o + 1) * col_bytes];
                match column_dot(dtype, col, x, nb, elems, bytes, &mut scr) {
                    Ok(acc) => out.set(o, acc),
                    Err(()) => err.store(true, std::sync::atomic::Ordering::Relaxed),
                }
            }
        });
    } else {
        let mut scr = vec![0f32; elems];
        for o in 0..n_out {
            let col = &w[o * col_bytes..(o + 1) * col_bytes];
            let acc = column_dot(dtype, col, x, nb, elems, bytes, &mut scr)
                .map_err(|_| "dequant failed during matvec")?;
            y[o] = acc;
        }
    }
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("dequant failed during parallel matvec".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elementwise_values() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!((silu(0.0)).abs() < 1e-7);
        assert!((softplus(0.0) - (2.0f32).ln()).abs() < 1e-6);
        assert_eq!(softplus(25.0), 25.0); // threshold branch
        assert!((silu(2.0) - 2.0 * sigmoid(2.0)).abs() < 1e-6);
    }

    #[test]
    fn rms_matches_manual() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        // mean = (1+4+9+16)/4 = 7.5; scale = 1/sqrt(7.5 + 0)
        let expect = 1.0 / 7.5f32.sqrt();
        assert!((rms_scale(&x, 0.0) - expect).abs() < 1e-7);
    }

    #[test]
    fn topk_ties_lower_index_first() {
        let x = [0.5f32, 0.9, 0.5, 0.1, 0.9];
        assert_eq!(topk_desc(&x, 4), vec![1, 4, 0, 2]);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        softmax(&mut x);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(x[3] > x[0]);
    }

    #[test]
    fn rope_is_a_rotation() {
        // unit circle preserved per pair, unrotated dims untouched
        let mut x = vec![0.0f32; 256];
        x[0] = 1.0; // pair 0, first half
        let scale = rope_theta_scale(1e7, 64);
        rope_text(&mut x, 5, scale, 64);
        let r = (x[0] * x[0] + x[32] * x[32]).sqrt();
        assert!((r - 1.0).abs() < 1e-6);
        assert!((x[64] - 0.0).abs() < 1e-7); // past n_rot: untouched
                                             // pos = 0 -> theta = 0 -> identity
        let mut y = vec![0.3f32; 64];
        let orig = y.clone();
        rope_text(&mut y, 0, scale, 64);
        for i in 0..64 {
            assert!((y[i] - orig[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn gdn_l2_norm_unit_length() {
        let x = [3.0f32, 4.0];
        let mut out = [0.0f32; 2];
        gdn_l2_norm(&x, 1e-6, &mut out);
        // 3/5, 4/5 (eps negligible)
        assert!((out[0] - 0.6).abs() < 1e-6);
        assert!((out[1] - 0.8).abs() < 1e-6);
    }

    // f16 bit patterns for the synthetic scales below
    const F16_HALF: u16 = 0x3800;
    const F16_ONE: u16 = 0x3c00;

    #[test]
    fn matvec_matches_dequant_then_dot() {
        // synthetic Q8_0 block: scale 0.5, values 0..31
        let mut w = vec![0u8; 34];
        w[0..2].copy_from_slice(&F16_HALF.to_le_bytes());
        for i in 0..32 {
            w[2 + i] = (i as i8).to_le_bytes()[0];
        }
        let x: Vec<f32> = (0..32).map(|i| i as f32 + 1.0).collect();
        let mut y = [0.0f32; 1];
        matvec_q(8, &w, &x, &mut y, 32, 1).expect("matvec_q");
        // expected: sum_i 0.5*i*(i+1)
        let expect: f32 = (0..32).map(|i| 0.5 * i as f32 * (i as f32 + 1.0)).sum();
        assert!((y[0] - expect).abs() < 1e-3);
    }

    #[test]
    fn dequant_row_q8_0() {
        // two Q8_0 blocks (one row of a [64, n] tensor), scale 1, values 0..63
        let mut w = vec![0u8; 68];
        for blk in 0..2 {
            w[blk * 34..blk * 34 + 2].copy_from_slice(&F16_ONE.to_le_bytes());
            for i in 0..32 {
                w[blk * 34 + 2 + i] = ((blk * 32 + i) as i8).to_le_bytes()[0];
            }
        }
        let mut out = [0.0f32; 64];
        dequant_row(8, &w, 0, &mut out).expect("row");
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i as f32);
        }
    }
}
