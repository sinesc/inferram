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