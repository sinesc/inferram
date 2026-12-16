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

use cuda_device::{kernel, thread, warp};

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