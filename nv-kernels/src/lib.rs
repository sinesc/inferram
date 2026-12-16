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