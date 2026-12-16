//! Device kernels for the inferram nvidia backend.
//!
//! Built separately from the host crate with the cuda-oxide toolchain
//! (`scripts/build-nv-kernels.sh`); the resulting PTX is checked into
//! `artifact/` and embedded by the host at compile time, so a plain
//! `cargo build --features nvidia` needs neither cuda-oxide nor nvcc - only
//! a CUDA driver at runtime.
//!
//! Kernel signatures use plain slices/scalars and no `#[launch_contract]`:
//! the host launches through the raw driver ABI (cuLaunchKernel), where
//! cuda-oxide scalarizes each slice to a (ptr, len) parameter pair. Bounds
//! are checked host-side before launch; in-kernel indexing stays
//! bounds-checked (no Lean proofs in this build).
//!
//! Numerics follow `backend::cpu::kernels` conventions; summation order
//! differs (per-lane partials + block butterfly), so host-side comparisons
//! use a small relative tolerance. Device math goes through libdevice
//! (`__nv_*`), a few ULP off glibc - fine under that policy, never for
//! bit-exact comparisons.

use cuda_device::{SharedArray, device, kernel, thread, warp};

// ---- quantized gemv -----------------------------------------------------------

/// Q8_0 dequant gemv: `out[r] = dot(dequant(w[r, :]), x)`.
///
/// One warp per output row; lanes stride the 32-element quant blocks
/// (34 bytes each: f16 scale + 32 i8), accumulate partial dots, and
/// butterfly-reduce across the warp. The expert axis is outermost in the
/// stacked expert tensors, so the same kernel serves whole-tensor
/// projections and single-expert slices alike.
#[kernel]
pub fn q8_gemv(w: &[u8], x: &[f32], out: &mut [f32], nb: u32) {
    let gid = thread::index_1d().get();
    let row = gid / 32;
    let lane = gid % 32;
    // row is uniform across the warp, so the collective stays convergent
    if row < out.len() {
        let nb = nb as usize;
        let mut acc = 0.0f32;
        let mut b = lane;
        while b < nb {
            let off = row * nb * 34 + b * 34;
            let scale_bits = (w[off] as u32) | ((w[off + 1] as u32) << 8);
            let d = cuda_device::convert::cvt_f32_f16x2_lo(scale_bits);
            let mut j = 0;
            while j < 32 {
                let q = w[off + 2 + j] as i8 as f32;
                acc += q * d * x[b * 32 + j];
                j += 1;
            }
            b += 32;
        }
        let sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            out[row] = sum;
        }
    }
}

// ---- elementwise -------------------------------------------------------------

/// IQ4_XS/IQ4_NL non-linear 4-bit codebook (mirrors dequant.rs).
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[device]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    (b[off] as u16) | ((b[off + 1] as u16) << 8)
}

/// f16 bit pattern -> f32 (hardware cvt; exact for all f16 values).
#[device]
fn f16_bits_to_f32(bits: u16) -> f32 {
    cuda_device::convert::cvt_f32_f16x2_lo(bits as u32)
}

/// Q5_K/Q4_K super-block scale/min extraction (mirrors dequant.rs).
#[device]
fn get_scale_min_k4(j: usize, q: &[u8], base: usize) -> (u8, u8) {
    if j < 4 {
        (q[base + j] & 63, q[base + j + 4] & 63)
    } else {
        (
            (q[base + j + 4] & 15) | ((q[base + j - 4] >> 6) << 4),
            (q[base + j + 4] >> 4) | ((q[base + j] >> 6) << 4),
        )
    }
}

/// Q5_K dequant gemv: `out[r] = dot(dequant(w[r, :]), x)`, 256-element
/// super-blocks of 176 bytes (d, dmin, scales[12], qh[32], qs[128]).
/// One warp per row; lanes stride super-blocks. Naive first cut - fused
/// dequant-dot, no shared-memory staging.
#[kernel]
pub fn q5k_gemv(w: &[u8], x: &[f32], out: &mut [f32], nb: u32) {
    let gid = thread::index_1d().get();
    let row = gid / 32;
    let lane = gid % 32;
    if row < out.len() {
        let nb = nb as usize;
        let mut acc = 0.0f32;
        let mut b = lane;
        while b < nb {
            let off = row * nb * 176 + b * 176;
            let d = f16_bits_to_f32(read_u16_le(w, off));
            let dmin = f16_bits_to_f32(read_u16_le(w, off + 2));
            let mut g = 0;
            while g < 4 {
                let (sc0, m0) = get_scale_min_k4(2 * g, w, off + 4);
                let (sc1, m1) = get_scale_min_k4(2 * g + 1, w, off + 4);
                let d0 = d * sc0 as f32;
                let n0 = dmin * m0 as f32;
                let d1 = d * sc1 as f32;
                let n1 = dmin * m1 as f32;
                let mut l = 0;
                while l < 32 {
                    let byte = w[off + 48 + 32 * g + l];
                    let qh = w[off + 16 + l];
                    let q0 = ((byte & 15) as i32) | ((((qh >> (2 * g)) & 1) as i32) << 4);
                    let q1 = ((byte >> 4) as i32) | ((((qh >> (2 * g + 1)) & 1) as i32) << 4);
                    let xb = b * 256 + 64 * g;
                    acc += (d0 * q0 as f32 - n0) * x[xb + l];
                    acc += (d1 * q1 as f32 - n1) * x[xb + 32 + l];
                    l += 1;
                }
                g += 1;
            }
            b += 32;
        }
        let sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            out[row] = sum;
        }
    }
}

/// IQ4_XS dequant gemv: 256-element blocks of 136 bytes (d, scales_h u16,
/// scales_l[4], qs[128]); `y = (d * (ls - 32)) * kvalue`. One warp per row.
#[kernel]
pub fn iq4xs_gemv(w: &[u8], x: &[f32], out: &mut [f32], nb: u32) {
    let gid = thread::index_1d().get();
    let row = gid / 32;
    let lane = gid % 32;
    if row < out.len() {
        let nb = nb as usize;
        let mut acc = 0.0f32;
        let mut b = lane;
        while b < nb {
            let off = row * nb * 136 + b * 136;
            let d = f16_bits_to_f32(read_u16_le(w, off));
            let sh = read_u16_le(w, off + 2);
            let mut ib = 0;
            while ib < 8 {
                let ls = (((w[off + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) as i32)
                    | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * ((ls - 32) as f32);
                let xb = b * 256 + 32 * ib;
                let mut j = 0;
                while j < 16 {
                    let q = w[off + 8 + 16 * ib + j];
                    acc += dl * KVALUES_IQ4NL[(q & 15) as usize] as f32 * x[xb + j];
                    acc += dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32 * x[xb + 16 + j];
                    j += 1;
                }
                ib += 1;
            }
            b += 32;
        }
        let sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            out[row] = sum;
        }
    }
}

/// BF16 gemv: `out[r] = dot(w[r, :] as f32, x)`, w is raw bf16 bit pairs.
/// One warp per row; lanes stride elements.
#[kernel]
pub fn bf16_gemv(w: &[u8], x: &[f32], out: &mut [f32], n_in: u32) {
    let gid = thread::index_1d().get();
    let row = gid / 32;
    let lane = gid % 32;
    if row < out.len() {
        let n = n_in as usize;
        let base = row * n;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < n {
            let bits = (w[base * 2 + 2 * i] as u16) | ((w[base * 2 + 2 * i + 1] as u16) << 8);
            // bf16 -> f32 is exact: place the bits in the high half
            acc += f32::from_bits((bits as u32) << 16) * x[i];
            i += 32;
        }
        let sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            out[row] = sum;
        }
    }
}

/// F32 gemv: `out[r] = dot(w[r, :], x)`. One warp per row.
#[kernel]
pub fn f32_gemv(w: &[f32], x: &[f32], out: &mut [f32], n_in: u32) {
    let gid = thread::index_1d().get();
    let row = gid / 32;
    let lane = gid % 32;
    if row < out.len() {
        let n = n_in as usize;
        let base = row * n;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < n {
            acc += w[base + i] * x[i];
            i += 32;
        }
        let sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            out[row] = sum;
        }
    }
}

// ---- elementwise (continued) -------------------------------------------------

/// `out[i] = x[i] * sigmoid(x[i])`, sigmoid = 1/(1+exp(-x)) as on CPU.
#[kernel]
pub fn silu(x: &[f32], out: &mut [f32]) {
    let i = thread::index_1d().get();
    if i < out.len() {
        let v = x[i];
        out[i] = v * (1.0 / (1.0 + (-v).exp()));
    }
}

// ---- norms (one row per block) ------------------------------------------------

/// Block-wide sum of `vals` over 256 threads (two-phase: warp butterfly,
/// thread 0 folds the 8 warp partials, second barrier broadcasts).
#[device]
fn block_sum_256(vals: f32) -> f32 {
    let tid = thread::index_1d().get() % 256;
    let warp_sum = warp::reduce_sum_f32(vals);
    static mut PART: SharedArray<f32, 8> = SharedArray::UNINIT;
    if tid % 32 == 0 {
        // SAFETY: one writer per slot (lane 0 of each warp)
        unsafe { PART[tid / 32] = warp_sum };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut s = 0.0f32;
        let mut w = 0;
        while w < 8 {
            // SAFETY: barrier above orders all writes; w < 8 = array size
            s += unsafe { PART[w] };
            w += 1;
        }
        // SAFETY: thread 0 has finished reading all slots; single writer
        unsafe { PART[0] = s };
    }
    thread::sync_threads();
    // SAFETY: second barrier orders the write above; all threads read it
    unsafe { PART[0] }
}

/// y[i] = x[i] * rms_scale(x) * gamma[i] over one row of n elements.
/// `1/sqrt(mean(x^2) + eps)`; CPU sums squares in f64, this accumulates in
/// f32 (within the differential-test tolerance).
#[kernel]
pub fn rms_norm(x: &[f32], gamma: &[f32], out: &mut [f32], n: u32, eps: f32) {
    let gid = thread::index_1d().get();
    let row = gid / 256;
    let tid = gid % 256;
    if row * n as usize + n as usize <= x.len() {
        let base = row * n as usize;
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < n as usize {
            let v = x[base + i];
            acc += v * v;
            i += 256;
        }
        let sum = block_sum_256(acc);
        let mean = sum / n as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        let mut i = tid;
        while i < n as usize {
            out[base + i] = x[base + i] * scale * gamma[i];
            i += 256;
        }
    }
}

/// GDN's two-step normalization: `out = x * (1/sqrt(mean + eps/n)) *
/// (1/sqrt(n))`, one row per block (mirrors cpu `gdn_l2_norm`).
#[kernel]
pub fn gdn_l2_norm(x: &[f32], out: &mut [f32], n: u32, eps: f32) {
    let gid = thread::index_1d().get();
    let row = gid / 256;
    let tid = gid % 256;
    if row * n as usize + n as usize <= x.len() {
        let base = row * n as usize;
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < n as usize {
            let v = x[base + i];
            acc += v * v;
            i += 256;
        }
        let sum = block_sum_256(acc);
        let mean = sum / n as f32;
        let scale1 = 1.0 / (mean + eps / n as f32).sqrt();
        let scale2 = 1.0 / (n as f32).sqrt();
        let mut i = tid;
        while i < n as usize {
            out[base + i] = x[base + i] * scale1 * scale2;
            i += 256;
        }
    }
}

// ---- rope ---------------------------------------------------------------------

/// Rotate each head in place, one thread per head: NEOX pairs (p, p+half)
/// over the first `n_rot` dims of every `head_dim`-wide head; theta starts
/// at `pos` and multiplies by `theta_scale` per pair (text IMROPE = plain
/// NEOX, all sections share the position). Mirrors cpu `rope_text`.
#[kernel]
pub fn rope(x: &mut [f32], head_dim: u32, n_rot: u32, pos: u32, theta_scale: f32) {
    let h = thread::index_1d().get();
    let n_heads = x.len() / head_dim as usize;
    if h < n_heads {
        let base = h * head_dim as usize;
        let half = (n_rot / 2) as usize;
        let mut theta = pos as f32;
        let mut p = 0;
        while p < half {
            let c = theta.cos();
            let s = theta.sin();
            let x0 = x[base + p];
            let x1 = x[base + p + half];
            x[base + p] = x0 * c - x1 * s;
            x[base + p + half] = x0 * s + x1 * c;
            theta *= theta_scale;
            p += 1;
        }
    }
}
// ---- attention (dense decode path; QSA selection beyond 2051 cells is later) ----

/// Block-wide max over 256 threads (two-phase, same shape as block_sum_256).
#[device]
fn block_max_256(vals: f32) -> f32 {
    let tid = thread::index_1d().get() % 256;
    let warp_max = warp::reduce_max_f32(vals);
    static mut PART: SharedArray<f32, 8> = SharedArray::UNINIT;
    if tid % 32 == 0 {
        // SAFETY: one writer per slot (lane 0 of each warp)
        unsafe { PART[tid / 32] = warp_max };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut m = f32::MIN;
        let mut w = 0;
        while w < 8 {
            // SAFETY: barrier above orders all writes; w < 8 = array size
            m = m.max(unsafe { PART[w] });
            w += 1;
        }
        // SAFETY: thread 0 has finished reading all slots; single writer
        unsafe { PART[0] = m };
    }
    thread::sync_threads();
    // SAFETY: second barrier orders the write above; all threads read it
    unsafe { PART[0] }
}

/// Per-head q/k prep for one decode token: rms-norm + rope the q half of
/// each `qg` head in place, and norm+rope the k heads into `kn`. One block
/// (256 threads = head_dim) per q head; blocks h < n_kv also handle k head
/// h. `head_dim` must be 256. Mirrors the q/k section of the CPU
/// `attn_position`.
#[kernel]
pub fn qk_prep(
    qg: &mut [f32],
    kk: &[f32],
    kn: &mut [f32],
    q_norm: &[f32],
    k_norm: &[f32],
    pos: u32,
    theta_scale: f32,
    eps: f32,
    n_rot: u32,
    n_head: u32,
    n_kv: u32,
) {
    const HD: usize = 256;
    let gid = thread::index_1d().get();
    let h = (gid / 256) as u32;
    let tid = gid % 256;
    if h < n_head {
        static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
        static mut SK: SharedArray<f32, HD> = SharedArray::UNINIT;
        // q half of the interleaved [q | gate] head block
        let q = qg[h as usize * 2 * HD + tid];
        let qs = 1.0 / ((block_sum_256(q * q) / HD as f32) + eps).sqrt();
        // SAFETY: one writer per slot; barrier below
        unsafe { SQ[tid] = q * qs * q_norm[tid] };
        if h < n_kv {
            let k = kk[h as usize * HD + tid];
            let ks = 1.0 / ((block_sum_256(k * k) / HD as f32) + eps).sqrt();
            // SAFETY: one writer per slot; barrier below
            unsafe { SK[tid] = k * ks * k_norm[tid] };
        }
        thread::sync_threads();
        // NEOX rope on pairs (p, p + n_rot/2); theta for pair p is the
        // iterative product pos * theta_scale^p (same f32 sequence as CPU)
        let half = (n_rot / 2) as usize;
        if (tid as usize) < half {
            let p = tid as usize;
            let mut theta = pos as f32;
            let mut j = 0;
            while j < p {
                theta *= theta_scale;
                j += 1;
            }
            let c = theta.cos();
            let s = theta.sin();
            let x0 = unsafe { SQ[p] };
            let x1 = unsafe { SQ[p + half] };
            // SAFETY: pairs are disjoint across threads; single writer each
            unsafe {
                SQ[p] = x0 * c - x1 * s;
                SQ[p + half] = x0 * s + x1 * c;
            }
            if h < n_kv {
                let y0 = unsafe { SK[p] };
                let y1 = unsafe { SK[p + half] };
                // SAFETY: as above
                unsafe {
                    SK[p] = y0 * c - y1 * s;
                    SK[p + half] = y0 * s + y1 * c;
                }
            }
        }
        thread::sync_threads();
        qg[h as usize * 2 * HD + tid] = unsafe { SQ[tid] };
        if h < n_kv {
            kn[h as usize * HD + tid] = unsafe { SK[tid] };
        }
    }
}

/// Append one token's normed+roped k and raw v to the f16 KV cache at
/// `pos`. One thread per (kv head, dim). Bit-exact vs the CPU's
/// fp32_to_fp16 (both RNE).
#[kernel]
pub fn kv_append(
    kn: &[f32],
    vv: &[f32],
    kv_k: &mut [u16],
    kv_v: &mut [u16],
    pos: u32,
    n_kv: u32,
    head_dim: u32,
) {
    let i = thread::index_1d().get();
    if i < (n_kv * head_dim) as usize {
        let base = pos as usize * n_kv as usize * head_dim as usize + i;
        let kf = cuda_device::convert::cvt_f16x2_f32(kn[i], 0.0);
        let vf = cuda_device::convert::cvt_f16x2_f32(vv[i], 0.0);
        // SAFETY: bounds checked above
        kv_k[base] = (kf & 0xFFFF) as u16;
        kv_v[base] = (vf & 0xFFFF) as u16;
    }
}

/// Dense causal GQA attention over cells 0..n_cells (the selection-covers-
/// everything case, n_cells <= 2051). One block (256 threads) per q head:
/// warp-per-cell score dots, block softmax, per-dim v accumulation, output
/// gate. `qg` heads must already be normed+roped ([q | gate] interleaved);
/// KV cache is f16 bits laid out [cell][n_kv * head_dim]. head_dim = 256.
#[kernel]
pub fn attend_dense(
    qg: &[f32],
    kv_k: &[u16],
    kv_v: &[u16],
    out: &mut [f32],
    n_cells: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
) {
    const HD: usize = 256;
    const MAX_CELLS: usize = 2051;
    let gid = thread::index_1d().get();
    let h = (gid / 256) as u32;
    let tid = gid % 256;
    if h >= n_head {
        return;
    }
    let h = h as usize;
    let n_cells = n_cells as usize;
    let kvh = (h / gqa_group as usize) as u32;
    let kq_scale = 1.0 / (HD as f32).sqrt();

    static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
    static mut SCORES: SharedArray<f32, MAX_CELLS> = SharedArray::UNINIT;
    // SAFETY: single writer per slot per block; barrier below
    unsafe { SQ[tid] = qg[h * 2 * HD + tid] };
    thread::sync_threads();

    // phase 1: scores. Warp w handles cells w, w+8, ...; lane l dots dims
    // l*8..l*8+8 of the cell's k head against the staged q.
    let warp = (tid / 32) as usize;
    let lane = tid % 32;
    let mut c = warp;
    while c < n_cells {
        let mut partial = 0.0f32;
        let mut j = 0;
        while j < 8 {
            let d = lane * 8 + j;
            // SAFETY: c < n_cells; d < 256 = head_dim
            let kb = unsafe { kv_k[c * n_kv as usize * HD + kvh as usize * HD + d] };
            let kf = cuda_device::convert::cvt_f32_f16x2_lo(kb as u32);
            // SAFETY: d < HD = shared size
            partial += unsafe { SQ[d] } * kf;
            j += 1;
        }
        let dot = warp::reduce_sum_f32(partial);
        if lane == 0 {
            // SAFETY: c < n_cells < MAX_CELLS
            unsafe { SCORES[c] = dot * kq_scale };
        }
        c += 8;
    }
    thread::sync_threads();

    // phase 2: softmax over SCORES[0..n_cells] (max-subtracted, f32)
    let mut m = f32::MIN;
    let mut i = tid;
    while i < n_cells {
        // SAFETY: i < n_cells < MAX_CELLS
        m = m.max(unsafe { SCORES[i] });
        i += 256;
    }
    let m = block_max_256(m);
    i = tid;
    while i < n_cells {
        // SAFETY: i < n_cells < MAX_CELLS
        unsafe { SCORES[i] = (unsafe { SCORES[i] } - m).exp() };
        i += 256;
    }
    thread::sync_threads();
    let mut sum = 0.0f32;
    i = tid;
    while i < n_cells {
        // SAFETY: i < n_cells < MAX_CELLS
        sum += unsafe { SCORES[i] };
        i += 256;
    }
    let sum = block_sum_256(sum);
    i = tid;
    while i < n_cells {
        // SAFETY: i < n_cells < MAX_CELLS
        unsafe { SCORES[i] = unsafe { SCORES[i] } / sum };
        i += 256;
    }
    thread::sync_threads();

    // phase 3: v accumulation (thread owns output dim tid) + output gate
    let mut acc = 0.0f32;
    let mut c = 0;
    while c < n_cells {
        // SAFETY: c < n_cells < MAX_CELLS; dim tid < HD
        let p = unsafe { SCORES[c] };
        let vb = unsafe { kv_v[c * n_kv as usize * HD + kvh as usize * HD + tid] };
        let vf = cuda_device::convert::cvt_f32_f16x2_lo(vb as u32);
        acc += p * vf;
        c += 1;
    }
    let gate = qg[h * 2 * HD + HD + tid];
    // SAFETY: out has n_head * HD elements; h < n_head
    out[h * HD + tid] = acc * (1.0 / (1.0 + (-gate).exp()));
}
