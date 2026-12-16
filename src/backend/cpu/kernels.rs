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
    if dtype == 8 && crate::backend::cpu::simd::have_avx2() {
        // fused Q8_0: block layout is f16 scale + 32 signed bytes
        debug_assert_eq!((elems, bytes), (32, 34));
        for b in 0..nb {
            let src = &col[b * bytes..(b + 1) * bytes];
            let d = fp16_to_fp32(u16::from_le_bytes(src[0..2].try_into().unwrap()));
            acc += crate::backend::cpu::simd::q8_block_dot(
                d,
                &src[2..34],
                &x[b * elems..(b + 1) * elems],
            );
        }
        return Ok(acc);
    }
    for b in 0..nb {
        let src = &col[b * bytes..(b + 1) * bytes];
        if !crate::backend::cpu::simd::dequant_block_fast(dtype, src, scr) {
            dequant_block(dtype, src, scr).map_err(|_| ())?;
        }
        acc += crate::backend::cpu::simd::dot(&scr[..elems], &x[b * elems..(b + 1) * elems]);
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

/// y[b][o] = dot(x[b], W[:, o]) for b in 0..B - a batched matvec for chunked
/// prefill. W stored `[n_in, n_out]` with the input axis contiguous; `x` is
/// `[B * n_in]`, `y` is `[B * n_out]`, both row-major.
///
/// BIT-IDENTICAL CONTRACT: every (b, o) uses the same per-column kernel and
/// block accumulation order as `matvec_q`, so matmul_q over B rows equals B
/// independent matvec_q calls exactly (f32 bit-for-bit; verified by the
/// synthetic tests below and tests/matmul_real.rs against real tensors).
/// Weight bytes are dequantised once per column and reused across all B rows
/// - that amortisation is the whole point of batching.
pub fn matmul_q(
    dtype: u32,
    w: &[u8],
    x: &[f32],
    y: &mut [f32],
    b: usize,
    n_in: usize,
    n_out: usize,
) -> Result<(), String> {
    let need_x = b.checked_mul(n_in).ok_or("matmul_q: x size overflow")?;
    if x.len() < need_x {
        return Err(format!("matmul_q: x has {} < {} floats", x.len(), need_x));
    }
    let need_y = b.checked_mul(n_out).ok_or("matmul_q: y size overflow")?;
    if y.len() < need_y {
        return Err(format!("matmul_q: y has {} < {} floats", y.len(), need_y));
    }
    if matches!(dtype, 0 | 1 | 30) {
        return matmul_elem(dtype, w, x, y, b, n_in, n_out);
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
    let need_w = n_out
        .checked_mul(col_bytes)
        .ok_or("matmul_q: weight size overflow")?;
    if w.len() < need_w {
        return Err(format!(
            "matmul_q: weight data shorter than n_in*n_out ({} < {})",
            w.len(),
            need_w
        ));
    }
    // Same parallel shape as matvec_q: split OUTPUT COLUMNS, each worker
    // loops over all B rows for its columns. Per-(row, column) accumulation
    // order is untouched, so results are independent of thread count.
    let failed = std::sync::atomic::AtomicBool::new(false);
    if parallel_enough(n_out * col_bytes) {
        let out = ParOut(std::cell::UnsafeCell::new(y));
        let cc = chunk_cols(col_bytes);
        let err = &failed;
        crate::pool::parallel_for(n_out, cc, &|start, end| {
            let mut scr = vec![0f32; elems];
            let mut acc = vec![0f32; b];
            for o in start..end {
                let col = &w[o * col_bytes..(o + 1) * col_bytes];
                match column_dot_rows(dtype, col, x, b, n_in, nb, elems, bytes, &mut scr, &mut acc)
                {
                    Ok(()) => {
                        for (r, &v) in acc.iter().enumerate() {
                            out.set(r * n_out + o, v);
                        }
                    }
                    Err(()) => err.store(true, std::sync::atomic::Ordering::Relaxed),
                }
            }
        });
    } else {
        let mut scr = vec![0f32; elems];
        let mut acc = vec![0f32; b];
        for o in 0..n_out {
            let col = &w[o * col_bytes..(o + 1) * col_bytes];
            column_dot_rows(dtype, col, x, b, n_in, nb, elems, bytes, &mut scr, &mut acc)
                .map_err(|_| "dequant failed during matmul")?;
            for r in 0..b {
                y[r * n_out + o] = acc[r];
            }
        }
    }
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("dequant failed during parallel matmul".into());
    }
    Ok(())
}

/// Batched column dot for block-quantised dtypes: dequantise each quant block
/// into `scr` ONCE, then accumulate it against every row's x segment. The
/// per-row accumulation sequence (blocks in order, same per-block kernel)
/// matches `column_dot` exactly, so acc[r] is bit-identical to matvec_q's
/// output for row r. `acc` (len b) is zeroed here.
#[allow(clippy::too_many_arguments)]
fn column_dot_rows(
    dtype: u32,
    col: &[u8],
    x: &[f32],
    b: usize,
    n_in: usize,
    nb: usize,
    elems: usize,
    bytes: usize,
    scr: &mut [f32],
    acc: &mut [f32],
) -> Result<(), ()> {
    acc.iter_mut().for_each(|a| *a = 0.0);
    if dtype == 8 && crate::backend::cpu::simd::have_avx2() {
        // fused Q8_0: block layout is f16 scale + 32 signed bytes. The batched
        // kernel converts each block once for all rows instead of once per row;
        // bit-identical to the per-row q8_block_dot loop it replaces (see
        // simd::q8_column_blocks).
        debug_assert_eq!((elems, bytes), (32, 34));
        // SAFETY: AVX2+FMA detected above. `col` is exactly nb*34 bytes (the
        // caller checked w holds n_out*col_bytes), `x` has b rows of stride
        // n_in, and `acc` has b elements (zeroed above).
        unsafe { crate::backend::cpu::simd::q8_column_blocks(col, x, b, n_in, acc) };
        return Ok(());
    }
    for blk in 0..nb {
        let src = &col[blk * bytes..(blk + 1) * bytes];
        if !crate::backend::cpu::simd::dequant_block_fast(dtype, src, scr) {
            dequant_block(dtype, src, scr).map_err(|_| ())?;
        }
        for r in 0..b {
            let xs = &x[r * n_in + blk * elems..r * n_in + (blk + 1) * elems];
            acc[r] += crate::backend::cpu::simd::dot(&scr[..elems], xs);
        }
    }
    Ok(())
}

/// Batched matvec for elementwise dtypes (F32/F16/BF16). The per-element
/// weight conversion is amortised across rows; each row's accumulation order
/// matches `elem_col` exactly (acc += x[i] * v, i ascending).
fn matmul_elem(
    dtype: u32,
    w: &[u8],
    x: &[f32],
    y: &mut [f32],
    b: usize,
    n_in: usize,
    n_out: usize,
) -> Result<(), String> {
    let esize = if dtype == 0 { 4 } else { 2 };
    let col_bytes = n_in * esize;
    let need = n_out
        .checked_mul(col_bytes)
        .ok_or("matmul_elem: size overflow")?;
    if w.len() < need {
        return Err("matmul_elem: weight data shorter than n_in*n_out".to_string());
    }
    // Transpose x to [n_in, b] so the inner loop over batch rows is
    // contiguous. The raw layout x[r * n_in + i] strides by n_in (8 KB for
    // n_in=2048), defeating SIMD and hammering the cache; the transposed
    // slice x_t[i * b .. (i + 1) * b] is contiguous. The per-row accumulation
    // (i ascending, mul-then-add) is unchanged, so results are bit-identical
    // to the strided version and to matvec_elem's elem_col.
    let mut x_t = vec![0.0f32; n_in * b];
    for r in 0..b {
        let xr = &x[r * n_in..(r + 1) * n_in];
        for (i, &v) in xr.iter().enumerate() {
            x_t[i * b + r] = v;
        }
    }
    if parallel_enough(n_out * col_bytes) {
        let out = ParOut(std::cell::UnsafeCell::new(y));
        let cc = chunk_cols(col_bytes);
        let xt = &x_t;
        crate::pool::parallel_for(n_out, cc, &|start, end| {
            let mut acc = vec![0f32; b];
            for o in start..end {
                let col = &w[o * col_bytes..(o + 1) * col_bytes];
                elem_col_rows(dtype, col, xt, b, n_in, &mut acc);
                for (r, &v) in acc.iter().enumerate() {
                    out.set(r * n_out + o, v);
                }
            }
        });
    } else {
        let mut acc = vec![0f32; b];
        for o in 0..n_out {
            let col = &w[o * col_bytes..(o + 1) * col_bytes];
            elem_col_rows(dtype, col, &x_t, b, n_in, &mut acc);
            for r in 0..b {
                y[r * n_out + o] = acc[r];
            }
        }
    }
    Ok(())
}

fn elem_col_rows(dtype: u32, col: &[u8], x_t: &[f32], b: usize, n_in: usize, acc: &mut [f32]) {
    acc.iter_mut().for_each(|a| *a = 0.0);
    for i in 0..n_in {
        let v = match dtype {
            0 => f32::from_le_bytes(col[i * 4..i * 4 + 4].try_into().unwrap()),
            1 => fp16_to_fp32(u16::from_le_bytes(
                col[i * 2..i * 2 + 2].try_into().unwrap(),
            )),
            _ => bf16_to_fp32(u16::from_le_bytes(
                col[i * 2..i * 2 + 2].try_into().unwrap(),
            )),
        };
        // x_t[i * b .. (i + 1) * b] is input i across all b batch rows,
        // contiguous: this AXPY vectorizes. Rust does not contract mul+add
        // into FMA by default, so this stays mul-then-add in the same
        // i-ascending order as the old strided x[r * n_in + i] access -
        // results are bit-identical to matvec_elem's elem_col.
        let xt = &x_t[i * b..(i + 1) * b];
        for r in 0..b {
            acc[r] += xt[r] * v;
        }
    }
}

// ---- f32 x f32 matmuls (WY-form chunked GDN; see dev/plans/gdn-wy-chunk-plan.md) ----

/// Row-major f32 matmul with optional transposes: C[m,n] = op(A)[m,k] * op(B)[k,n]
/// (`op(X) = X` when the flag is false, `X^T` when true; `a` is [m,k] or [k,m],
/// `b` is [k,n] or [n,k], `c` is [m,n]).
///
/// Two strategies, both correct-first (bench before optimizing); `c` is
/// fully written in both:
/// - `tb = true` (and `ta = false`): every C[i,j] is a contiguous-row dot
///   product -> `simd::dot` (8-wide accumulators; deterministic).
/// - `tb = false`: rank-1 accumulation, k outer: C[i,:] = op(A)[i,0]*B[0,:]
///   then += for kk > 0 (contiguous in both b and c; auto-vectorizes). The
///   kk==0 assign (not accumulate) matters: callers may reuse the c buffer
///   across calls (the WY scan temps are reused per sub-chunk).
#[allow(clippy::too_many_arguments)]
pub fn matmul_f32(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
) {
    assert!(c.len() >= m * n);
    if tb {
        assert!(!ta, "matmul_f32: ta with tb not supported");
        for i in 0..m {
            for j in 0..n {
                c[i * n + j] =
                    crate::backend::cpu::simd::dot(&a[i * k..i * k + k], &b[j * k..j * k + k]);
            }
        }
    } else {
        for kk in 0..k {
            for i in 0..m {
                let av = if ta { a[kk * m + i] } else { a[i * k + kk] };
                let crow = &mut c[i * n..i * n + n];
                let brow = &b[kk * n..kk * n + n];
                if kk == 0 {
                    for j in 0..n {
                        crow[j] = av * brow[j];
                    }
                } else {
                    for j in 0..n {
                        crow[j] += av * brow[j];
                    }
                }
            }
        }
    }
}

/// In-place inverse of the unit lower triangular matrix I + A: writes T = (I+A)^-1
/// into `a` (a is [c,c] row-major, strictly lower part holding A). Column-wise
/// forward substitution; each T[i,j] is computed from untouched A entries and
/// already-written T[l,j] (l < i) before a[i,j] is overwritten.
pub fn tri_inv_unit_lower(a: &mut [f32], c: usize) {
    for j in 0..c {
        a[j * c + j] = 1.0;
        for i in (j + 1)..c {
            // T[i,j] = -( A[i,j]*T[j,j] + sum_{l=j+1..i-1} A[i,l]*T[l,j] )
            let mut s = a[i * c + j]; // A[i,j] * 1 (original value, read before write)
            for l in (j + 1)..i {
                s += a[i * c + l] * a[l * c + j];
            }
            a[i * c + j] = -s;
        }
    }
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

    /// Deterministic f32 stream in [-2, 2) for bit-identity tests.
    fn prand(seed: u64) -> crate::sampler::SplitMix64 {
        crate::sampler::SplitMix64::new(seed)
    }

    #[test]
    fn matmul_q8_bit_identical_to_matvec() {
        // synthetic Q8_0 weights [n_in=512, n_out]: valid f16 scales,
        // pseudo-random i8 values; every matmul row must equal the matching
        // per-row matvec_q bit-for-bit. Two sizes: below (sequential) and
        // above PARALLEL_MIN_BYTES (thread-pool) thresholds.
        for &(n_out, b) in &[(16usize, 8usize), (1024, 3)] {
            let n_in = 512usize;
            let col_bytes = (n_in / 32) * 34;
            let mut w = vec![0u8; n_out * col_bytes];
            let mut rng = prand(7 + n_out as u64);
            for o in 0..n_out {
                for blk in 0..n_in / 32 {
                    let off = o * col_bytes + blk * 34;
                    // scale: pick from a few sane f16 values (never NaN/inf)
                    let scale = [F16_HALF, F16_ONE, 0x3EAA][((rng.next_u64() >> 3) % 3) as usize];
                    w[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                    for i in 0..32 {
                        let q = ((rng.next_u64() >> 17) & 0xFF) as i8;
                        w[off + 2 + i] = q.to_le_bytes()[0];
                    }
                }
            }
            let mut x = vec![0.0f32; b * n_in];
            for v in x.iter_mut() {
                *v = ((rng.next_f64() - 0.5) * 4.0) as f32;
            }
            let mut y = vec![0.0f32; b * n_out];
            matmul_q(8, &w, &x, &mut y, b, n_in, n_out).expect("matmul_q");
            for r in 0..b {
                let mut want = vec![0.0f32; n_out];
                matvec_q(8, &w, &x[r * n_in..(r + 1) * n_in], &mut want, n_in, n_out)
                    .expect("matvec_q");
                for o in 0..n_out {
                    assert_eq!(
                        y[r * n_out + o].to_bits(),
                        want[o].to_bits(),
                        "n_out {} row {} col {}",
                        n_out,
                        r,
                        o
                    );
                }
            }
        }
    }

    #[test]
    fn matmul_elem_bit_identical_to_matvec() {
        // F32, F16 and BF16: random weights encoded per dtype; matmul rows
        // must match per-row matvec_q (which routes to matvec_elem) exactly
        for &dtype in &[0u32, 1, 30] {
            let (n_in, n_out, b) = (128usize, 7usize, 5usize);
            let esize = if dtype == 0 { 4 } else { 2 };
            let col_bytes = n_in * esize;
            let mut rng = prand(dtype as u64 + 11);
            let mut w = vec![0u8; n_out * col_bytes];
            for o in 0..n_out {
                for i in 0..n_in {
                    let v = (rng.next_f64() - 0.5) * 2.0;
                    match dtype {
                        0 => w[o * col_bytes + i * 4..o * col_bytes + i * 4 + 4]
                            .copy_from_slice(&(v as f32).to_le_bytes()),
                        1 => {
                            let h = crate::dequant::fp32_to_fp16(v as f32);
                            w[o * col_bytes + i * 2..o * col_bytes + i * 2 + 2]
                                .copy_from_slice(&h.to_le_bytes());
                        }
                        _ => {
                            // bf16: high 16 bits of the f32
                            let bits = (v as f32).to_bits() >> 16;
                            let u = bits as u16;
                            w[o * col_bytes + i * 2..o * col_bytes + i * 2 + 2]
                                .copy_from_slice(&u.to_le_bytes());
                        }
                    }
                }
            }
            let mut x = vec![0.0f32; b * n_in];
            for v in x.iter_mut() {
                *v = ((rng.next_f64() - 0.5) * 4.0) as f32;
            }
            let mut y = vec![0.0f32; b * n_out];
            matmul_q(dtype, &w, &x, &mut y, b, n_in, n_out).expect("matmul_q elem");
            for r in 0..b {
                let mut want = vec![0.0f32; n_out];
                matvec_q(
                    dtype,
                    &w,
                    &x[r * n_in..(r + 1) * n_in],
                    &mut want,
                    n_in,
                    n_out,
                )
                .expect("matvec_q elem");
                for o in 0..n_out {
                    assert_eq!(
                        y[r * n_out + o].to_bits(),
                        want[o].to_bits(),
                        "dtype {} row {} col {}",
                        dtype,
                        r,
                        o
                    );
                }
            }
        }
    }

    #[test]
    fn matmul_matches_dequant_then_dot() {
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

    fn ref_matmul(
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        ta: bool,
        tb: bool,
    ) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for kk in 0..k {
                    let av = if ta { a[kk * m + i] } else { a[i * k + kk] };
                    let bv = if tb { b[j * k + kk] } else { b[kk * n + j] };
                    s += av * bv;
                }
                c[i * n + j] = s;
            }
        }
        c
    }

    #[test]
    fn matmul_f32_all_transpose_combos() {
        // small odd shapes, deterministic pseudo-random inputs
        let mut seed = 0x1234u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / 8388608.0) - 1.0
        };
        for &(m, n, k) in &[(3usize, 5, 7), (5, 3, 9), (8, 8, 8), (1, 4, 13), (4, 1, 6)] {
            let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
            for &ta in &[false, true] {
                for &tb in &[false, true] {
                    if ta && tb {
                        continue; // not supported
                    }
                    let mut c = vec![0.0f32; m * n];
                    matmul_f32(&a, &b, &mut c, m, n, k, ta, tb);
                    let want = ref_matmul(&a, &b, m, n, k, ta, tb);
                    for i in 0..m * n {
                        let rel = (c[i] - want[i]).abs() / want[i].abs().max(1e-6);
                        assert!(
                            rel < 1e-4,
                            "m{m} n{n} k{k} ta{ta} tb{tb} [{i}]: {} vs {}",
                            c[i],
                            want[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tri_inv_unit_lower_matches_bruteforce() {
        // (I+A)^-1 * (I+A) = I, checked by matmul against identity
        for &c in &[1usize, 2, 3, 5, 8] {
            let mut a = vec![0.0f32; c * c];
            for i in 1..c {
                for j in 0..i {
                    a[i * c + j] = ((i * 7 + j * 13) as f32 / 100.0) - 0.5; // strictly lower
                }
            }
            let mut t = a.clone();
            tri_inv_unit_lower(&mut t, c);
            // unit diagonal
            for i in 0..c {
                assert_eq!(t[i * c + i], 1.0);
            }
            // strictly upper part zero
            for i in 0..c {
                for j in (i + 1)..c {
                    assert_eq!(t[i * c + j], 0.0);
                }
            }
            // (I+A) * T = I  (I+A is unit lower; a holds it after adding the diag)
            let mut ia = a.clone();
            for i in 0..c {
                ia[i * c + i] = 1.0;
            }
            let mut prod = vec![0.0f32; c * c];
            matmul_f32(&ia, &t, &mut prod, c, c, c, false, false);
            for i in 0..c {
                for j in 0..c {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (prod[i * c + j] - want).abs() < 1e-5,
                        "[{i},{j}]: {}",
                        prod[i * c + j]
                    );
                }
            }
        }
    }
}
