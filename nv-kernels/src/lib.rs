//! Device kernels for the inferram nvidia backend.
//!
//! Built separately from the host crate with the cuda-oxide toolchain
//! (`dev/scripts/build-nv-kernels.sh`); the resulting PTX is checked into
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

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32, SystemAtomicU32};
use cuda_device::barrier::nanosleep;
use cuda_device::convert::{cvt_bf16x2_f32, cvt_f16x2_f32};
use cuda_device::debug::globaltimer;
use cuda_device::fence::threadfence_system;
use cuda_device::vector::{F32x2, U32x4};
use cuda_device::{SharedArray, device, kernel, thread, warp, wmma};

// Indices into the host-written decode state slice (see forward.rs DecState).
const DS_TOK: usize = 0;
const DS_POS: usize = 1;
const DS_SEQ: usize = 2;
const DS_HEAD_BASE: usize = 3;
const DS_KV_RING_START: usize = 4;
const DS_KV_RING_END: usize = 5;
const DS_BT: usize = 6;

// ---- P10b capability spikes ---------------------------------------------------
//
// These exist to answer, before any of P10c..P10e is built, whether a *bounded*
// atomic spin loop survives cuda-oxide codegen and whether a value published by
// another stream (cuStreamWriteValue32 or an H2D) becomes visible to a thread that
// is already spinning. That is the shape `moe_wait` needs: one block waiting for a
// doorbell the upload path rings, so a token never needs the host to pause.

/// Thread 0 of every block waits until `flag[0]` is non-zero, then records 1 in
/// `status[block]`; if the spin budget runs out first it records 0 and returns.
/// The budget makes the loop testable in both directions: publish and observe, or
/// never publish and confirm the escape path (and that the compiler kept the poll).
#[kernel]
pub fn spike_wait(flag: &[DeviceAtomicU32], status: &mut [u32], budget: u32) {
    let gid = thread::index_1d().get();
    if gid % 256 != 0 {
        return;
    }
    let b = (gid / 256) as usize;
    let mut spins = 0u32;
    // an acquire load, so whatever the writer ordered before the flag is visible here
    while flag[0].load(AtomicOrdering::Acquire) == 0 {
        if spins >= budget {
            if b < status.len() {
                status[b] = 0;
            }
            return;
        }
        unsafe { nanosleep(200) };
        spins += 1;
    }
    if b < status.len() {
        status[b] = 1;
    }
}

/// Reads `flag[0]` once and stores it, so a `cuStreamWriteValue32` publication can be
/// checked for visibility without any spinning in the picture.
#[kernel]
pub fn spike_read(flag: &[u32], out: &mut [u32]) {
    let gid = thread::index_1d().get();
    if gid % 256 == 0 && ((gid / 256) as usize) < out.len() {
        out[(gid / 256) as usize] = flag[0];
    }
}

// ---- P10d capability spike: mapped pinned host memory -------------------------

/// Thread 0 writes `val` and `val + 1` into mapped pinned host memory, fences for
/// system observers, then publishes `head[0] = 1` with a system-scope release
/// store. This is exactly how the router publishes a routing-log entry: plain
/// stores the decode thread polls, ordered by one release store.
#[kernel]
pub fn spike_sys_write(log: &mut [u32], head: &[SystemAtomicU32], val: u32) {
    if thread::index_1d().get() != 0 {
        return;
    }
    log[0] = val;
    log[1] = val.wrapping_add(1);
    threadfence_system();
    head[0].store(1, AtomicOrdering::Release);
}

/// Thread 0 reads a mapped pinned host word with a system-scope acquire load, so
/// host -> device visibility through mapped memory can be checked without a copy.
#[kernel]
pub fn spike_sys_read(word: &[SystemAtomicU32], out: &mut [u32]) {
    if thread::index_1d().get() == 0 {
        out[0] = word[0].load(AtomicOrdering::Acquire);
    }
}

/// Publish a token-complete marker into mapped pinned host memory. Launched on
/// the compute stream after the logits D2H, so a decode thread that sees this
/// value knows every kernel and copy of the token has completed - no CUDA event
/// query per poll, just this word.
#[kernel]
pub fn mark_done(done: &[SystemAtomicU32], seq: u32) {
    if thread::index_1d().get() == 0 {
        done[0].store(seq, AtomicOrdering::Release);
    }
}

// ---- quantized gemv -----------------------------------------------------------

/// Q8_0 dequant gemv: `out[r] = dot(dequant(w[r, :]), x)`.
///
/// One warp per output row; lanes take *element positions* inside the current
/// 32-element quant block (34 bytes: f16 scale + 32 i8) and the block loop
/// strides forward. That makes every weight load 32 consecutive bytes (one
/// sector) and every activation load 128 consecutive bytes, whatever `nb` is:
/// dequant is `q * d`, so a row is one flat sum and needs no per-block
/// reduction. The earlier "one block per lane" form issued 32 single-byte loads
/// at a 34-byte inter-lane stride (32 sectors each) and left 24 of 32 lanes
/// idle for the HC tensors, where nb = 8.
///
/// The expert axis is outermost in the stacked expert tensors, so the same
/// kernel serves whole-tensor projections and single-expert slices alike.
///
/// `seg` splits one row's block range across `seg` warps (1, 2, 4 or 8, always
/// dividing the 8 warps of a block). Warp-per-element alone is optimal when
/// there are enough rows to fill the device, but the HC `inject` projection is
/// 4 rows x 8192 inputs: unsplit, each lane serially scans 256 sub-blocks and
/// the whole call runs on a single SM. The host sets `seg` from that trade-off.
#[kernel]
pub fn q8_gemv(w: &[u8], x: &[f32], out: &mut [f32], nb: u32, seg: u32) {
    let gid = thread::index_1d().get();
    let wid = (gid / 32) as usize;
    let lane = (gid % 32) as usize;
    let seg = seg.max(1).min(8) as usize;
    // block-local warp index: slots of one row are contiguous within a block
    let wb = wid % 8;
    let row = wid / seg;
    let part = wb % seg;
    let nb = nb as usize;
    let per = (nb + seg - 1) / seg;
    let lo = part * per;
    let hi = (lo + per).min(nb);
    let valid = row < out.len();
    // row is uniform across the warp, so the collective stays convergent
    let mut acc = 0.0f32;
    if valid && lo < hi {
        // Two blocks per warp instruction: lanes 0..15 take block b0, lanes
        // 16..31 block b0+1, and lane j of each half takes element positions
        // 2j and 2j+1. That makes the 32 quant bytes of a block 16 aligned
        // 2-byte loads (a 34-byte block only guarantees 2-byte alignment) and
        // pairs each with one 8-byte activation load (F32x2): 3 loads per 2
        // blocks instead of 8.
        let g = lane / 16;
        let j = lane % 16;
        let base = row * nb * 34;
        // SAFETY: x is a device allocation (256-byte aligned) holding at least
        // nb * 32 floats, so the F32x2 view covers nb * 16 pairs.
        let xv = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const F32x2, nb * 16) };
        let nfull = (hi - lo) / 2;
        let mut p = 0;
        while p < nfull {
            let b = lo + 2 * p + g;
            let o = base + b * 34;
            // SAFETY: o is even, o + 34 <= w.len() (host validates w >= rows*nb*34)
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xq = xv[b * 16 + j].to_array();
            acc += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
            acc += (q >> 8) as u8 as i8 as f32 * d * xq[1];
            p += 1;
        }
        // an odd block left over (nb odd) goes to the lower half-warp
        if ((hi - lo) & 1) != 0 && g == 0 {
            let b = hi - 1;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xq = xv[b * 16 + j].to_array();
            acc += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
            acc += (q >> 8) as u8 as i8 as f32 * d * xq[1];
        }
    }
    let sum = warp::reduce_sum_f32(acc);
    if seg == 1 {
        if valid && lane == 0 {
            out[row] = sum;
        }
        return;
    }
    // fold the seg partials of each row through shared memory
    static mut SLOT: SharedArray<f32, 8> = SharedArray::UNINIT;
    if lane == 0 {
        // SAFETY: wb < 8 because the launcher fixes blockDim.x = 256
        unsafe { SLOT[wb] = if valid { sum } else { 0.0 } };
    }
    thread::sync_threads();
    if part == 0 && valid && lane == 0 {
        let mut t = 0.0f32;
        let mut i = 0;
        while i < seg {
            // SAFETY: the barrier orders all writes; wb + i < 8 within this row's
            // contiguous slot run
            t += unsafe { SLOT[wb + i] };
            i += 1;
        }
        out[row] = t;
    }
}

/// Small-batch Q8_0 gemv: one warp scans each weight row once and computes
/// up to 8 tokens' dot products (`out[t*rows + r] = dot(w[r], x[t])`).
/// Arithmetic per (token, row) matches `q8_gemv` (same lane mapping, block
/// order, seg fold), so small verify chunks stay bit-exact with decode.
#[kernel]
pub fn q8_gemv_multi(w: &[u8], x: &[f32], out: &mut [f32], nb: u32, rows: u32, bt: u32, seg: u32) {
    let gid = thread::index_1d().get();
    let wid = (gid / 32) as usize;
    let lane = (gid % 32) as usize;
    let seg = seg.max(1).min(8) as usize;
    let wb = wid % 8;
    let row = wid / seg;
    let part = wb % seg;
    let nb = nb as usize;
    let rows = rows as usize;
    let bt = bt as usize;
    let per = (nb + seg - 1) / seg;
    let lo = part * per;
    let hi = (lo + per).min(nb);
    let valid = row < rows && bt <= 8;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    if valid && lo < hi {
        let g = lane / 16;
        let j = lane % 16;
        let base = row * nb * 34;
        let xlen = bt * nb * 16;
        let xv = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const F32x2, xlen) };
        let nfull = (hi - lo) / 2;
        let mut p = 0;
        while p < nfull {
            let b = lo + 2 * p + g;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let q0 = (q & 0xff) as u8 as i8 as f32 * d;
            let q1 = (q >> 8) as u8 as i8 as f32 * d;
            let xb = b * 16 + j;
            if bt > 0 {
                let xq = xv[xb].to_array();
                a0 += q0 * xq[0];
                a0 += q1 * xq[1];
            }
            if bt > 1 {
                let xq = xv[nb * 16 + xb].to_array();
                a1 += q0 * xq[0];
                a1 += q1 * xq[1];
            }
            if bt > 2 {
                let xq = xv[2 * nb * 16 + xb].to_array();
                a2 += q0 * xq[0];
                a2 += q1 * xq[1];
            }
            if bt > 3 {
                let xq = xv[3 * nb * 16 + xb].to_array();
                a3 += q0 * xq[0];
                a3 += q1 * xq[1];
            }
            if bt > 4 {
                let xq = xv[4 * nb * 16 + xb].to_array();
                a4 += q0 * xq[0];
                a4 += q1 * xq[1];
            }
            if bt > 5 {
                let xq = xv[5 * nb * 16 + xb].to_array();
                a5 += q0 * xq[0];
                a5 += q1 * xq[1];
            }
            if bt > 6 {
                let xq = xv[6 * nb * 16 + xb].to_array();
                a6 += q0 * xq[0];
                a6 += q1 * xq[1];
            }
            if bt > 7 {
                let xq = xv[7 * nb * 16 + xb].to_array();
                a7 += q0 * xq[0];
                a7 += q1 * xq[1];
            }
            p += 1;
        }
        if ((hi - lo) & 1) != 0 && g == 0 {
            let b = hi - 1;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let q0 = (q & 0xff) as u8 as i8 as f32 * d;
            let q1 = (q >> 8) as u8 as i8 as f32 * d;
            let xb = b * 16 + j;
            if bt > 0 {
                let xq = xv[xb].to_array();
                a0 += q0 * xq[0];
                a0 += q1 * xq[1];
            }
            if bt > 1 {
                let xq = xv[nb * 16 + xb].to_array();
                a1 += q0 * xq[0];
                a1 += q1 * xq[1];
            }
            if bt > 2 {
                let xq = xv[2 * nb * 16 + xb].to_array();
                a2 += q0 * xq[0];
                a2 += q1 * xq[1];
            }
            if bt > 3 {
                let xq = xv[3 * nb * 16 + xb].to_array();
                a3 += q0 * xq[0];
                a3 += q1 * xq[1];
            }
            if bt > 4 {
                let xq = xv[4 * nb * 16 + xb].to_array();
                a4 += q0 * xq[0];
                a4 += q1 * xq[1];
            }
            if bt > 5 {
                let xq = xv[5 * nb * 16 + xb].to_array();
                a5 += q0 * xq[0];
                a5 += q1 * xq[1];
            }
            if bt > 6 {
                let xq = xv[6 * nb * 16 + xb].to_array();
                a6 += q0 * xq[0];
                a6 += q1 * xq[1];
            }
            if bt > 7 {
                let xq = xv[7 * nb * 16 + xb].to_array();
                a7 += q0 * xq[0];
                a7 += q1 * xq[1];
            }
        }
    }
    let s0 = warp::reduce_sum_f32(a0);
    let s1 = warp::reduce_sum_f32(a1);
    let s2 = warp::reduce_sum_f32(a2);
    let s3 = warp::reduce_sum_f32(a3);
    let s4 = warp::reduce_sum_f32(a4);
    let s5 = warp::reduce_sum_f32(a5);
    let s6 = warp::reduce_sum_f32(a6);
    let s7 = warp::reduce_sum_f32(a7);
    if seg == 1 {
        if valid && lane == 0 {
            if bt > 0 {
                out[row] = s0;
            }
            if bt > 1 {
                out[rows + row] = s1;
            }
            if bt > 2 {
                out[2 * rows + row] = s2;
            }
            if bt > 3 {
                out[3 * rows + row] = s3;
            }
            if bt > 4 {
                out[4 * rows + row] = s4;
            }
            if bt > 5 {
                out[5 * rows + row] = s5;
            }
            if bt > 6 {
                out[6 * rows + row] = s6;
            }
            if bt > 7 {
                out[7 * rows + row] = s7;
            }
        }
        return;
    }
    static mut SLOTM: SharedArray<f32, 64> = SharedArray::UNINIT;
    if lane == 0 {
        let vals = [s0, s1, s2, s3, s4, s5, s6, s7];
        let mut t = 0;
        while t < bt {
            // SAFETY: wb < 8, t < 8, SLOTM has 64 slots
            unsafe {
                SLOTM[wb * 8 + t] = if valid { vals[t] } else { 0.0 };
            }
            t += 1;
        }
    }
    thread::sync_threads();
    if part == 0 && valid && lane == 0 {
        let mut t = 0;
        while t < bt {
            let mut s = 0.0f32;
            let mut i = 0;
            while i < seg {
                s += unsafe { SLOTM[(wb + i) * 8 + t] };
                i += 1;
            }
            out[t * rows + row] = s;
            t += 1;
        }
    }
}

/// Small-batch Q8_0 gemv, two rows x up to four tokens per warp.
///
/// Same per-(token, row) lane mapping, block order and `seg` split as
/// `q8_gemv`, so results are bit-identical to `q8_gemv`/`q8_gemv_multi`.
/// Computing two weight rows from one activation load halves the activation
/// traffic that made the one-row kernel L1-bound on small batches.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn q8_gemv_multi2(w: &[u8], x: &[f32], out: &mut [f32], nb: u32, rows: u32, bt: u32, seg: u32) {
    const R: usize = 2;
    const T: usize = 4;
    let gid = thread::index_1d().get();
    let wid = (gid / 32) as usize;
    let wb = wid % 8;
    let lane = (gid % 32) as usize;
    let seg = seg.max(1).min(8) as usize;
    let gpb = 8 / seg;
    let row_group = (wid / 8) * gpb + wb / seg;
    let part = wb % seg;
    let nb = nb as usize;
    let rows = rows as usize;
    let bt = bt as usize;
    let per = (nb + seg - 1) / seg;
    let lo = part * per;
    let hi = (lo + per).min(nb);
    let r0 = row_group * R;
    let valid_r0 = r0 < rows;
    let valid_r1 = r0 + 1 < rows;
    let valid_group = valid_r0;
    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;
    if valid_group && bt <= T && lo < hi {
        let g = lane / 16;
        let j = lane % 16;
        let rstride = nb * 34;
        let base0 = r0 * rstride;
        let base1 = base0 + rstride;
        let xlen = bt * nb * 16;
        // SAFETY: launcher validates x holds bt*nb*32 floats.
        let xv = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const F32x2, xlen) };
        let nfull = (hi - lo) / 2;
        let mut p = 0;
        while p < nfull {
            let b = lo + 2 * p + g;
            let o0 = base0 + b * 34;
            let o1 = base1 + b * 34;
            let d0 = f16_bits_to_f32(load_u16(w, o0));
            let q0 = load_u16(w, o0 + 2 + 2 * j);
            let d1 = f16_bits_to_f32(load_u16(w, o1));
            let q1 = load_u16(w, o1 + 2 + 2 * j);
            let p00 = (q0 & 0xff) as u8 as i8 as f32 * d0;
            let p01 = (q0 >> 8) as u8 as i8 as f32 * d0;
            let p10 = (q1 & 0xff) as u8 as i8 as f32 * d1;
            let p11 = (q1 >> 8) as u8 as i8 as f32 * d1;
            let xb = b * 16 + j;
            if bt > 0 {
                let xq = xv[xb].to_array();
                a00 += p00 * xq[0];
                a00 += p01 * xq[1];
                a10 += p10 * xq[0];
                a10 += p11 * xq[1];
            }
            if bt > 1 {
                let xq = xv[nb * 16 + xb].to_array();
                a01 += p00 * xq[0];
                a01 += p01 * xq[1];
                a11 += p10 * xq[0];
                a11 += p11 * xq[1];
            }
            if bt > 2 {
                let xq = xv[2 * nb * 16 + xb].to_array();
                a02 += p00 * xq[0];
                a02 += p01 * xq[1];
                a12 += p10 * xq[0];
                a12 += p11 * xq[1];
            }
            if bt > 3 {
                let xq = xv[3 * nb * 16 + xb].to_array();
                a03 += p00 * xq[0];
                a03 += p01 * xq[1];
                a13 += p10 * xq[0];
                a13 += p11 * xq[1];
            }
            p += 1;
        }
        if ((hi - lo) & 1) != 0 && g == 0 {
            let b = hi - 1;
            let o0 = base0 + b * 34;
            let o1 = base1 + b * 34;
            let d0 = f16_bits_to_f32(load_u16(w, o0));
            let q0 = load_u16(w, o0 + 2 + 2 * j);
            let d1 = f16_bits_to_f32(load_u16(w, o1));
            let q1 = load_u16(w, o1 + 2 + 2 * j);
            let p00 = (q0 & 0xff) as u8 as i8 as f32 * d0;
            let p01 = (q0 >> 8) as u8 as i8 as f32 * d0;
            let p10 = (q1 & 0xff) as u8 as i8 as f32 * d1;
            let p11 = (q1 >> 8) as u8 as i8 as f32 * d1;
            let xb = b * 16 + j;
            if bt > 0 {
                let xq = xv[xb].to_array();
                a00 += p00 * xq[0];
                a00 += p01 * xq[1];
                a10 += p10 * xq[0];
                a10 += p11 * xq[1];
            }
            if bt > 1 {
                let xq = xv[nb * 16 + xb].to_array();
                a01 += p00 * xq[0];
                a01 += p01 * xq[1];
                a11 += p10 * xq[0];
                a11 += p11 * xq[1];
            }
            if bt > 2 {
                let xq = xv[2 * nb * 16 + xb].to_array();
                a02 += p00 * xq[0];
                a02 += p01 * xq[1];
                a12 += p10 * xq[0];
                a12 += p11 * xq[1];
            }
            if bt > 3 {
                let xq = xv[3 * nb * 16 + xb].to_array();
                a03 += p00 * xq[0];
                a03 += p01 * xq[1];
                a13 += p10 * xq[0];
                a13 += p11 * xq[1];
            }
        }
    }
    let s00 = warp::reduce_sum_f32(a00);
    let s01 = warp::reduce_sum_f32(a01);
    let s02 = warp::reduce_sum_f32(a02);
    let s03 = warp::reduce_sum_f32(a03);
    let s10 = warp::reduce_sum_f32(a10);
    let s11 = warp::reduce_sum_f32(a11);
    let s12 = warp::reduce_sum_f32(a12);
    let s13 = warp::reduce_sum_f32(a13);
    if seg == 1 {
        if valid_group && lane == 0 {
            if valid_r1 {
                let vals = [s00, s01, s02, s03, s10, s11, s12, s13];
                let mut t = 0;
                while t < bt {
                    out[t * rows + r0] = vals[t];
                    out[t * rows + r0 + 1] = vals[4 + t];
                    t += 1;
                }
            } else {
                if bt > 0 {
                    out[r0] = s00;
                }
                if bt > 1 {
                    out[rows + r0] = s01;
                }
                if bt > 2 {
                    out[2 * rows + r0] = s02;
                }
                if bt > 3 {
                    out[3 * rows + r0] = s03;
                }
            }
        }
        return;
    }
    static mut SLOTM2: SharedArray<f32, 64> = SharedArray::UNINIT;
    if lane == 0 {
        let wb0 = wb * 8;
        // SAFETY: wb < 8, slots < 64; invalid groups write zeros
        unsafe {
            SLOTM2[wb0] = if valid_group { s00 } else { 0.0 };
            SLOTM2[wb0 + 1] = if valid_group { s01 } else { 0.0 };
            SLOTM2[wb0 + 2] = if valid_group { s02 } else { 0.0 };
            SLOTM2[wb0 + 3] = if valid_group { s03 } else { 0.0 };
            SLOTM2[wb0 + 4] = if valid_group && valid_r1 { s10 } else { 0.0 };
            SLOTM2[wb0 + 5] = if valid_group && valid_r1 { s11 } else { 0.0 };
            SLOTM2[wb0 + 6] = if valid_group && valid_r1 { s12 } else { 0.0 };
            SLOTM2[wb0 + 7] = if valid_group && valid_r1 { s13 } else { 0.0 };
        }
    }
    thread::sync_threads();
    if part == 0 && valid_group && lane == 0 {
        let base = (wb / seg) * seg * 8;
        let mut s0 = [0.0f32; 4];
        let mut s1 = [0.0f32; 4];
        let mut i = 0;
        while i < seg {
            let o = base + i * 8;
            // SAFETY: o + 7 < 64 for all warps in the block
            unsafe {
                s0[0] += SLOTM2[o];
                s0[1] += SLOTM2[o + 1];
                s0[2] += SLOTM2[o + 2];
                s0[3] += SLOTM2[o + 3];
                s1[0] += SLOTM2[o + 4];
                s1[1] += SLOTM2[o + 5];
                s1[2] += SLOTM2[o + 6];
                s1[3] += SLOTM2[o + 7];
            }
            i += 1;
        }
        let mut t = 0;
        while t < bt {
            out[t * rows + r0] = s0[t];
            if valid_r1 {
                out[t * rows + r0 + 1] = s1[t];
            }
            t += 1;
        }
    }
}

/// Seg=1 pair of Q8_0 gemvs over one contiguous row stack, specialized for
/// the GDN qkv+z projection (both parts have large row counts and nb=64, so
/// the launcher's `q8_seg` is 1 for both). One warp per row, a single branch
/// only on the output store; arithmetic matches two separate `q8_gemv` calls.
#[kernel]
pub fn q8_gemv_dual_seg1(w: &[u8], x: &[f32], out0: &mut [f32], out1: &mut [f32], nb: u32) {
    let gid = thread::index_1d().get();
    let wid = gid / 32;
    let lane = gid % 32;
    let row = wid;
    let nb = nb as usize;
    let rows0 = out0.len();
    let rows = rows0 + out1.len();
    let valid = row < rows;
    let mut acc = 0.0f32;
    if valid && nb > 0 {
        let g = lane / 16;
        let j = lane % 16;
        let base = row * nb * 34;
        // SAFETY: x holds at least nb*32 floats (launcher validates).
        let xv = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const F32x2, nb * 16) };
        let nfull = nb / 2;
        let mut p = 0;
        while p < nfull {
            let b = 2 * p + g;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xq = xv[b * 16 + j].to_array();
            acc += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
            acc += (q >> 8) as u8 as i8 as f32 * d * xq[1];
            p += 1;
        }
        if (nb & 1) != 0 && g == 0 {
            let b = nb - 1;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xq = xv[b * 16 + j].to_array();
            acc += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
            acc += (q >> 8) as u8 as i8 as f32 * d * xq[1];
        }
    }
    let sum = warp::reduce_sum_f32(acc);
    if valid && lane == 0 {
        if row < rows0 {
            out0[row] = sum;
        } else {
            out1[row - rows0] = sum;
        }
    }
}

/// Two independent Q8_0 gemvs from one launch. The weight matrix is a single
/// contiguous row stack `[rows0 | rows1]`; each part keeps its own segmentation
/// and block layout, so every row's reduction order and arithmetic are identical
/// to launching `q8_gemv` separately for `out0` and `out1`. Used for the HC
/// down+inject columns, GDN qkv+z and GDN beta+alpha pairs.
///
/// `silu0` applies the HC activation (`v = sum*scale0; v*sigmoid(v)`) to the
/// first output, folding `silu_scaled` into the down gemv.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn q8_gemv_dual(
    w: &[u8],
    x: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
    nb: u32,
    seg0: u32,
    seg1: u32,
    blocks0: u32,
    silu0: u32,
    scale0: f32,
) {
    let gid = thread::index_1d().get();
    let block = gid / 256;
    let wb = (gid % 256) / 32;
    let lane = gid % 32;
    let part1 = block >= blocks0 as usize;
    let lb = if part1 {
        block - blocks0 as usize
    } else {
        block
    };
    let seg = if part1 { seg1 } else { seg0 } as usize;
    let wid_local = lb * 8 + wb;
    let row = wid_local / seg;
    let part = wb % seg;
    let nb = nb as usize;
    let per = (nb + seg - 1) / seg;
    let lo = part * per;
    let hi = (lo + per).min(nb);
    let out_len = if part1 { out1.len() } else { out0.len() };
    let valid = row < out_len;
    let w_row = if part1 { out0.len() + row } else { row };
    let mut acc = 0.0f32;
    if valid && lo < hi {
        let g = lane / 16;
        let j = lane % 16;
        let base = w_row * nb * 34;
        // SAFETY: x holds at least nb*32 floats (launcher validates).
        let xv = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const F32x2, nb * 16) };
        let nfull = (hi - lo) / 2;
        let mut p = 0;
        while p < nfull {
            let b = lo + 2 * p + g;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xq = xv[b * 16 + j].to_array();
            acc += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
            acc += (q >> 8) as u8 as i8 as f32 * d * xq[1];
            p += 1;
        }
        if ((hi - lo) & 1) != 0 && g == 0 {
            let b = hi - 1;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xq = xv[b * 16 + j].to_array();
            acc += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
            acc += (q >> 8) as u8 as i8 as f32 * d * xq[1];
        }
    }
    let sum = warp::reduce_sum_f32(acc);
    if seg == 1 {
        if valid && lane == 0 {
            let val = if !part1 && silu0 != 0 {
                let v = sum * scale0;
                v * (1.0 / (1.0 + (-v).exp()))
            } else {
                sum
            };
            if part1 {
                out1[row] = val;
            } else {
                out0[row] = val;
            }
        }
        return;
    }
    static mut SLOT: SharedArray<f32, 8> = SharedArray::UNINIT;
    if lane == 0 {
        unsafe { SLOT[wb] = if valid { sum } else { 0.0 } };
    }
    thread::sync_threads();
    if part == 0 && valid && lane == 0 {
        let mut t = 0.0f32;
        let mut i = 0;
        while i < seg {
            t += unsafe { SLOT[wb + i] };
            i += 1;
        }
        let val = if !part1 && silu0 != 0 {
            let v = t * scale0;
            v * (1.0 / (1.0 + (-v).exp()))
        } else {
            t
        };
        if part1 {
            out1[row] = val;
        } else {
            out0[row] = val;
        }
    }
}

/// Fused HC up projection + `hc_mix_mean`: one warp per embedding element
/// computes the `hc_count` gate dot products (same 1-warp-per-row Q8_0 order as
/// `q8_gemv` with seg=1) and immediately reduces them with `xn` into `mixed`.
/// Avoids writing and re-reading the `hc_dim` gate buffer and removes one launch
/// per HC mix.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn q8_gemv_up_mix(
    w: &[u8],
    lo: &[f32],
    xn: &[f32],
    mixed: &mut [f32],
    n: u32,
    hc_count: u32,
    nb: u32,
    inv_hc: f32,
) {
    let gid = thread::index_1d().get();
    let wid = gid / 32;
    let lane = (gid % 32) as usize;
    let e = wid;
    let n = n as usize;
    if e >= n {
        return;
    }
    let nb = nb as usize;
    // SAFETY: lo holds at least nb*32 floats (launcher validates).
    let xv = unsafe { core::slice::from_raw_parts(lo.as_ptr() as *const F32x2, nb * 16) };
    let g0 = lane / 16;
    let j = lane % 16;
    let nfull = nb / 2;
    let mut s = 0.0f32;
    let mut c = 0;
    while c < hc_count as usize {
        let row = c * n + e;
        let base = row * nb * 34;
        let mut acc = 0.0f32;
        let mut p = 0;
        while p < nfull {
            let b = 2 * p + g0;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xq = xv[b * 16 + j].to_array();
            acc += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
            acc += (q >> 8) as u8 as i8 as f32 * d * xq[1];
            p += 1;
        }
        if (nb & 1) != 0 && g0 == 0 {
            let b = nb - 1;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xq = xv[b * 16 + j].to_array();
            acc += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
            acc += (q >> 8) as u8 as i8 as f32 * d * xq[1];
        }
        let gate = warp::reduce_sum_f32(acc);
        s += unsafe { xn[row] } * (1.0 / (1.0 + (-gate).exp()));
        c += 1;
    }
    if lane == 0 {
        mixed[e] = s * inv_hc;
    }
}

/// Fused shared-expert gate/up projections + silu multiply: same row/block
/// arithmetic as two `q8_gemv` calls with `out = silu(gate) * up`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn q8_gemv_gateup_silu(wg: &[u8], wu: &[u8], x: &[f32], out: &mut [f32], nb: u32, seg: u32) {
    let gid = thread::index_1d().get();
    let wid = gid / 32;
    let lane = (gid % 32) as usize;
    let seg = seg.max(1).min(8) as usize;
    let wb = wid % 8;
    let row = wid / seg;
    let part = wb % seg;
    let nb = nb as usize;
    let per = (nb + seg - 1) / seg;
    let lo = part * per;
    let hi = (lo + per).min(nb);
    let valid = row < out.len();
    let mut accg = 0.0f32;
    let mut accu = 0.0f32;
    if valid && lo < hi {
        let g = lane / 16;
        let j = lane % 16;
        let base = row * nb * 34;
        // SAFETY: x holds at least nb*32 floats (launcher validates).
        let xv = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const F32x2, nb * 16) };
        let nfull = (hi - lo) / 2;
        let mut p = 0;
        while p < nfull {
            let b = lo + 2 * p + g;
            let o = base + b * 34;
            let xq = xv[b * 16 + j].to_array();
            let qg = load_u16(wg, o + 2 + 2 * j);
            let dg = f16_bits_to_f32(load_u16(wg, o));
            accg += (qg & 0xff) as u8 as i8 as f32 * dg * xq[0];
            accg += (qg >> 8) as u8 as i8 as f32 * dg * xq[1];
            let qu = load_u16(wu, o + 2 + 2 * j);
            let du = f16_bits_to_f32(load_u16(wu, o));
            accu += (qu & 0xff) as u8 as i8 as f32 * du * xq[0];
            accu += (qu >> 8) as u8 as i8 as f32 * du * xq[1];
            p += 1;
        }
        if ((hi - lo) & 1) != 0 && g == 0 {
            let b = hi - 1;
            let o = base + b * 34;
            let xq = xv[b * 16 + j].to_array();
            let qg = load_u16(wg, o + 2 + 2 * j);
            let dg = f16_bits_to_f32(load_u16(wg, o));
            accg += (qg & 0xff) as u8 as i8 as f32 * dg * xq[0];
            accg += (qg >> 8) as u8 as i8 as f32 * dg * xq[1];
            let qu = load_u16(wu, o + 2 + 2 * j);
            let du = f16_bits_to_f32(load_u16(wu, o));
            accu += (qu & 0xff) as u8 as i8 as f32 * du * xq[0];
            accu += (qu >> 8) as u8 as i8 as f32 * du * xq[1];
        }
    }
    let sumg = warp::reduce_sum_f32(accg);
    let sumu = warp::reduce_sum_f32(accu);
    if seg == 1 {
        if valid && lane == 0 {
            out[row] = sumg * (1.0 / (1.0 + (-sumg).exp())) * sumu;
        }
        return;
    }
    static mut SLOTG: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut SLOTU: SharedArray<f32, 8> = SharedArray::UNINIT;
    if lane == 0 {
        unsafe {
            SLOTG[wb] = if valid { sumg } else { 0.0 };
            SLOTU[wb] = if valid { sumu } else { 0.0 };
        };
    }
    thread::sync_threads();
    if part == 0 && valid && lane == 0 {
        let mut tg = 0.0f32;
        let mut tu = 0.0f32;
        let mut i = 0;
        while i < seg {
            tg += unsafe { SLOTG[wb + i] };
            tu += unsafe { SLOTU[wb + i] };
            i += 1;
        }
        out[row] = tg * (1.0 / (1.0 + (-tg).exp())) * tu;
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

/// One aligned 2-byte load (the caller guarantees `off` is even): halves the
/// LSU instruction count of the f16 scale reads versus two byte loads.
#[device]
fn load_u16(b: &[u8], off: usize) -> u16 {
    // SAFETY: caller guarantees off + 2 <= b.len() and 2-byte alignment
    unsafe { *(b.as_ptr().add(off) as *const u16) }
}

/// One aligned 4-byte load (the caller guarantees `off` is a multiple of 4).
#[device]
fn load_u32(b: &[u8], off: usize) -> u32 {
    // SAFETY: caller guarantees off + 4 <= b.len() and 4-byte alignment
    unsafe { *(b.as_ptr().add(off) as *const u32) }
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

/// Q4_K dequant gemv: 256-element blocks of 144 bytes (d, dmin, scales[12],
/// qs[128]); `y = (d * sc) * q - dmin * m`. One warp per row.
#[kernel]
pub fn q4k_gemv(w: &[u8], x: &[f32], out: &mut [f32], nb: u32) {
    let gid = thread::index_1d().get();
    let row = gid / 32;
    let lane = gid % 32;
    if row < out.len() {
        let nb = nb as usize;
        let mut acc = 0.0f32;
        let mut b = lane;
        while b < nb {
            let off = row * nb * 144 + b * 144;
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
                    let byte = w[off + 16 + 32 * g + l];
                    let xb = b * 256 + 64 * g;
                    acc += (d0 * (byte & 15) as f32 - n0) * x[xb + l];
                    acc += (d1 * (byte >> 4) as f32 - n1) * x[xb + 32 + l];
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

/// Q6_K dequant gemv: 256-element blocks of 210 bytes (ql[128], qh[64],
/// scales[16] i8, d); `y = d * s * q`. One warp per row.
#[kernel]
pub fn q6k_gemv(w: &[u8], x: &[f32], out: &mut [f32], nb: u32) {
    let gid = thread::index_1d().get();
    let row = gid / 32;
    let lane = gid % 32;
    if row < out.len() {
        let nb = nb as usize;
        let mut acc = 0.0f32;
        let mut b = lane;
        while b < nb {
            let off = row * nb * 210 + b * 210;
            let d = f16_bits_to_f32(read_u16_le(w, off + 208));
            let xb0 = b * 256;
            let mut n = 0;
            while n < 2 {
                let mut l = 0;
                while l < 32 {
                    let h = w[off + 128 + 32 * n + l];
                    let a = w[off + 64 * n + l];
                    let c = w[off + 64 * n + 32 + l];
                    let q0 = (((a & 15) | ((h & 3) << 4)) as i32) - 32;
                    let q1 = (((c & 15) | (((h >> 2) & 3) << 4)) as i32) - 32;
                    let q2 = (((a >> 4) | (((h >> 4) & 3) << 4)) as i32) - 32;
                    let q3 = (((c >> 4) | (((h >> 6) & 3) << 4)) as i32) - 32;
                    let s = 8 * n + (l >> 4);
                    let o = xb0 + 128 * n + l;
                    acc += (d * w[off + 192 + s] as i8 as f32) * q0 as f32 * x[o];
                    acc += (d * w[off + 192 + s + 2] as i8 as f32) * q1 as f32 * x[o + 32];
                    acc += (d * w[off + 192 + s + 4] as i8 as f32) * q2 as f32 * x[o + 64];
                    acc += (d * w[off + 192 + s + 6] as i8 as f32) * q3 as f32 * x[o + 96];
                    l += 1;
                }
                n += 1;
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
pub fn rope(x: &mut [f32], head_dim: u32, n_rot: u32, state: &[u32], theta_scale: f32) {
    let h = thread::index_1d().get();
    let n_heads = x.len() / head_dim as usize;
    if h < n_heads {
        let base = h * head_dim as usize;
        let half = (n_rot / 2) as usize;
        let mut theta = state[DS_POS] as f32;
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
// ---- QSA lightning indexer (block pooling + scoring) ---------------------------

/// Pool one indexer block's raw keys: mean over rows `start..end`, then
/// `rms_norm(k_norm)`, then rope at the block's FIRST position. Mirrors
/// `cpu::model::qsa_pool_block` (including the single-thread ascending sum for the
/// rms scale, so pooled keys match the host within libdevice tolerance).
/// One block of 256 threads; `dim <= 128` (shared-array size, host-checked).
#[kernel]
pub fn indexer_pool(
    keys: &[f32],    // raw keys, [position][dim]
    k_norm: &[f32],  // [dim]
    out: &mut [f32], // [dim] pooled key row (a row inside the session's blocks buffer)
    start: u32,      // first row of the block
    end: u32,        // one past the last present row
    dim: u32,
    eps: f32,
    theta_scale: f32,
    n_rot: u32,
    rope_pos: u32, // the block's first position
) {
    let tid = thread::index_1d().get() % 256;
    let d = dim as usize;
    let rows = (end - start) as usize;
    static mut X: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
    if tid < d {
        // column-wise mean, rows in ascending order (the CPU's loop order)
        let mut sum = 0.0f32;
        let mut m = 0;
        while m < rows {
            sum += keys[(start as usize + m) * d + tid];
            m += 1;
        }
        // SAFETY: tid < d <= 128 = shared array size
        unsafe { X[tid] = sum / rows as f32 };
    }
    thread::sync_threads();
    if tid == 0 {
        // one thread over the dims, squares summed in f64: exactly
        // cpu::kernels::rms_scale, whose f32-of-f64 mean a plain f32 block
        // reduction would not reproduce. The pooled keys drive selection, where
        // agreement with the reference matters more than on any other path.
        let mut ss = 0.0f64;
        let mut i = 0;
        while i < d {
            // SAFETY: i < d <= 128
            let v = unsafe { X[i] };
            ss += (v * v) as f64;
            i += 1;
        }
        let mean = (ss / d as f64) as f32;
        // SAFETY: single writer, read after the barrier below
        unsafe { SCALE[0] = 1.0 / (mean + eps).sqrt() };
    }
    thread::sync_threads();
    if tid < d {
        // SAFETY: barrier above; tid < d <= 128
        let s = unsafe { SCALE[0] };
        // rms_norm_gamma operand order: x * scale * gamma
        out[tid] = unsafe { X[tid] } * s * k_norm[tid];
    }
    thread::sync_threads();
    if tid == 0 {
        // NEOX rope over the first n_rot dims, same theta sequence as `rope`
        let half = (n_rot / 2) as usize;
        let mut theta = rope_pos as f32;
        let mut p = 0;
        while p < half {
            let c = theta.cos();
            let sn = theta.sin();
            let x0 = out[p];
            let x1 = out[p + half];
            out[p] = x0 * c - x1 * sn;
            out[p + half] = x0 * sn + x1 * c;
            theta *= theta_scale;
            p += 1;
        }
    }
}

/// Copy this position's raw indexer key into the session cache. State-driven so
/// the dense decode graph has no position-dependent device pointer in a kernel
/// argument.
#[kernel]
pub fn indexer_key_store_state(
    keys: &mut [f32],
    idx_k: &[f32],
    state: &[u32],
    ratio: u32,
    dim: u32,
) {
    let d = dim as usize;
    let r = ratio as usize;
    if d == 0 || r == 0 || r * d > keys.len() || idx_k.len() < d {
        return;
    }
    let slot = state[DS_POS] as usize % r;
    let tid = thread::index_1d().get();
    if tid < d {
        keys[slot * d + tid] = idx_k[tid];
    }
}

/// State-guarded indexer block pooling: `tail == 0` pools the block completed at
/// `n = pos + 1`, `tail != 0` pools the partial tail block once selection is
/// active (`n > width`). No-op when its condition does not hold. Same arithmetic
/// as `indexer_pool`.
#[kernel]
pub fn indexer_pool_state(
    keys: &[f32],
    k_norm: &[f32],
    blocks: &mut [f32],
    state: &[u32],
    ratio: u32,
    width: u32,
    tail: u32,
    dim: u32,
    eps: f32,
    theta_scale: f32,
    n_rot: u32,
) {
    let n = state[DS_POS] + 1;
    if ratio == 0 {
        return;
    }
    let d = dim as usize;
    if d == 0 || d > 128 || k_norm.len() < d {
        return;
    }
    let (blk, start, end) = if tail == 0 {
        if !n.is_multiple_of(ratio) {
            return;
        }
        let blk = (n / ratio - 1) as usize;
        let start = blk * ratio as usize;
        (blk, start, start + ratio as usize)
    } else {
        if n <= width || n.is_multiple_of(ratio) {
            return;
        }
        let blk = (n / ratio) as usize;
        let start = blk * ratio as usize;
        (blk, start, n as usize)
    };
    let rows = end.saturating_sub(start);
    if end <= start
        || rows > ratio as usize
        || rows * d > keys.len()
        || (blk + 1) * d > blocks.len()
    {
        return;
    }
    let out_base = blk * d;
    let tid = thread::index_1d().get() % 256;
    static mut X: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
    if tid < d {
        let mut sum = 0.0f32;
        let mut m = 0;
        while m < rows {
            sum += keys[m as usize * d + tid];
            m += 1;
        }
        unsafe { X[tid] = sum / rows as f32 };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut ss = 0.0f64;
        let mut i = 0;
        while i < d {
            let v = unsafe { X[i] };
            ss += (v * v) as f64;
            i += 1;
        }
        let mean = (ss / d as f64) as f32;
        unsafe { SCALE[0] = 1.0 / (mean + eps).sqrt() };
    }
    thread::sync_threads();
    if tid < d {
        let s = unsafe { SCALE[0] };
        unsafe {
            blocks[out_base + tid] = X[tid] * s * k_norm[tid];
        }
    }
    thread::sync_threads();
    if tid == 0 {
        let half = (n_rot / 2) as usize;
        let mut theta = start as f32;
        let mut p = 0;
        while p < half {
            let c = theta.cos();
            let sn = theta.sin();
            let x0 = blocks[out_base + p];
            let x1 = blocks[out_base + p + half];
            blocks[out_base + p] = x0 * c - x1 * sn;
            blocks[out_base + p + half] = x0 * sn + x1 * c;
            theta *= theta_scale;
            p += 1;
        }
    }
}

/// Assemble the extended raw-key buffer (`prefix` old ring rows + `bt` new
/// rows) with a state-driven prefix, so captured graphs keep fixed geometry.
#[kernel]
pub fn indexer_keys_ext_batch_state(
    idx_k: &[f32],
    ring: &[f32],
    ext: &mut [f32],
    state: &[u32],
    bt: u32,
    ratio: u32,
    dim: u32,
) {
    let r = ratio as usize;
    let d = dim as usize;
    if r == 0 || d == 0 {
        return;
    }
    let pos0 = state[DS_POS] as usize;
    let prefix = pos0 % r;
    let total = prefix + bt as usize;
    let i = thread::index_1d().get();
    if i >= total * d {
        return;
    }
    let row = i / d;
    let col = i % d;
    let val = if row < prefix {
        ring[row * d + col]
    } else {
        idx_k[(row - prefix) * d + col]
    };
    unsafe { ext[i] = val };
}

/// State-driven completed-block pooling: the completed block count inside the
/// chunk is derived from `state[DS_POS]` and `bt`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn indexer_pool_complete_batch_dyn(
    keys: &[f32],
    k_norm: &[f32],
    blocks: &mut [f32],
    state: &[u32],
    bt: u32,
    ratio: u32,
    dim: u32,
    eps: f32,
    theta_scale: f32,
    n_rot: u32,
) {
    let r = ratio as usize;
    let pos0 = state[DS_POS] as usize;
    let d = dim as usize;
    if r == 0 || d == 0 || d > 128 {
        return;
    }
    let count = (pos0 + bt as usize) / r - pos0 / r;
    let gid = thread::index_1d().get();
    let j = (gid / 256) as usize;
    let tid = gid % 256;
    if j >= count || k_norm.len() < d || n_rot as usize > d {
        return;
    }
    let rel_start = j * r;
    let rows = r;
    if (rel_start + rows) * d > keys.len() {
        return;
    }
    let abs_blk = pos0 / r + j;
    let out_base = abs_blk * d;
    if out_base + d > blocks.len() {
        return;
    }
    static mut X: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
    if (tid as usize) < d {
        let mut sum = 0.0f32;
        let mut m = 0;
        while m < rows {
            sum += keys[(rel_start + m) * d + tid as usize];
            m += 1;
        }
        unsafe { X[tid as usize] = sum / rows as f32 };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut ss = 0.0f64;
        let mut i = 0;
        while i < d {
            let v = unsafe { X[i] };
            ss += (v * v) as f64;
            i += 1;
        }
        let mean = (ss / d as f64) as f32;
        unsafe { SCALE[0] = 1.0 / (mean + eps).sqrt() };
    }
    thread::sync_threads();
    if (tid as usize) < d {
        let s = unsafe { SCALE[0] };
        unsafe {
            blocks[out_base + tid as usize] = X[tid as usize] * s * k_norm[tid as usize];
        }
    }
    thread::sync_threads();
    if tid == 0 {
        let half = (n_rot / 2) as usize;
        let start = (abs_blk * r) as u32;
        let mut theta = start as f32;
        let mut p = 0;
        while p < half {
            let c = theta.cos();
            let sn = theta.sin();
            let x0 = unsafe { blocks[out_base + p] };
            let x1 = unsafe { blocks[out_base + p + half] };
            unsafe {
                blocks[out_base + p] = x0 * c - x1 * sn;
                blocks[out_base + p + half] = x0 * sn + x1 * c;
            }
            theta *= theta_scale;
            p += 1;
        }
    }
}

/// Save the chunk's trailing raw keys from `ext` into the per-block raw ring
/// with state-driven positions (fixed grid over `ratio * dim`).
#[kernel]
pub fn indexer_ring_save_batch_state(
    ext: &[f32],
    ring: &mut [f32],
    state: &[u32],
    bt: u32,
    ratio: u32,
    dim: u32,
) {
    let r = ratio as usize;
    let d = dim as usize;
    if r == 0 || d == 0 {
        return;
    }
    let pos0 = state[DS_POS] as usize;
    let prefix = pos0 % r;
    let total = prefix + bt as usize;
    let keep = r.min(total);
    let gid = thread::index_1d().get();
    let i = gid / d;
    let col = gid % d;
    if i >= keep {
        return;
    }
    let row = total - keep + i;
    let slot = row % r;
    let src = row * d + col;
    let dst = slot * d + col;
    if src < ext.len() && dst < ring.len() {
        unsafe { ring[dst] = ext[src] };
    }
}

/// Batched pooling of every block completed inside a prefill chunk. Block
/// index `j` is the absolute block `floor(pos0/ratio) + j`, whose rows live at
/// `j*ratio ..` in the chunk's extended raw-key buffer. Same arithmetic as
/// `indexer_pool` (mean -> rms_norm(k_norm) -> rope at the block start).
#[kernel]
pub fn indexer_pool_complete_batch(
    keys: &[f32],
    k_norm: &[f32],
    blocks: &mut [f32],
    state: &[u32],
    count: u32,
    ratio: u32,
    dim: u32,
    eps: f32,
    theta_scale: f32,
    n_rot: u32,
) {
    let r = ratio as usize;
    let pos0 = state[DS_POS];
    let d = dim as usize;
    if r == 0 || d == 0 || d > 128 {
        return;
    }
    let gid = thread::index_1d().get();
    let j = (gid / 256) as usize;
    let tid = gid % 256;
    if j >= count as usize || k_norm.len() < d || n_rot as usize > d {
        return;
    }
    let rel_start = j * r;
    let rows = r;
    if (rel_start + rows) * d > keys.len() {
        return;
    }
    let abs_blk = pos0 as usize / r + j;
    let out_base = abs_blk * d;
    if out_base + d > blocks.len() {
        return;
    }
    static mut X: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
    if (tid as usize) < d {
        let mut sum = 0.0f32;
        let mut m = 0;
        while m < rows {
            sum += keys[(rel_start + m) * d + tid as usize];
            m += 1;
        }
        unsafe { X[tid as usize] = sum / rows as f32 };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut ss = 0.0f64;
        let mut i = 0;
        while i < d {
            let v = unsafe { X[i] };
            ss += (v * v) as f64;
            i += 1;
        }
        let mean = (ss / d as f64) as f32;
        unsafe { SCALE[0] = 1.0 / (mean + eps).sqrt() };
    }
    thread::sync_threads();
    if (tid as usize) < d {
        let s = unsafe { SCALE[0] };
        unsafe {
            blocks[out_base + tid as usize] = X[tid as usize] * s * k_norm[tid as usize];
        }
    }
    thread::sync_threads();
    if tid == 0 {
        let half = (n_rot / 2) as usize;
        let start = (abs_blk * r) as u32;
        let mut theta = start as f32;
        let mut p = 0;
        while p < half {
            let c = theta.cos();
            let sn = theta.sin();
            let x0 = unsafe { blocks[out_base + p] };
            let x1 = unsafe { blocks[out_base + p + half] };
            unsafe {
                blocks[out_base + p] = x0 * c - x1 * sn;
                blocks[out_base + p + half] = x0 * sn + x1 * c;
            }
            theta *= theta_scale;
            p += 1;
        }
    }
}

/// Batched partial-tail pooling: one block per chunk token; writes the partial
/// tail pooled row for tokens where `n_cached > width` and `n_cached % ratio != 0`
/// into `tails[token * dim ..]`. Same arithmetic as `indexer_pool`.
#[kernel]
pub fn indexer_pool_tail_batch(
    keys: &[f32],
    k_norm: &[f32],
    tails: &mut [f32],
    state: &[u32],
    _prefix: u32,
    bt: u32,
    ratio: u32,
    width: u32,
    dim: u32,
    eps: f32,
    theta_scale: f32,
    n_rot: u32,
) {
    let r = ratio as usize;
    let pos0 = state[DS_POS];
    let d = dim as usize;
    if r == 0 || d == 0 || d > 128 {
        return;
    }
    let prefix = pos0 as usize % r;
    let gid = thread::index_1d().get();
    let p = (gid / 256) as usize;
    let tid = gid % 256;
    if p >= bt as usize || k_norm.len() < d || n_rot as usize > d {
        return;
    }
    let n_cached = pos0 as usize + p + 1;
    if n_cached <= width as usize || n_cached % r == 0 {
        return;
    }
    let ext_pos = prefix + p + 1;
    let rel_start = (ext_pos / r) * r;
    let rows = ext_pos - rel_start;
    if rows == 0 || (rel_start + rows) * d > keys.len() {
        return;
    }
    let out_base = p * d;
    if out_base + d > tails.len() {
        return;
    }
    static mut X: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
    if (tid as usize) < d {
        let mut sum = 0.0f32;
        let mut m = 0;
        while m < rows {
            sum += keys[(rel_start + m) * d + tid as usize];
            m += 1;
        }
        unsafe { X[tid as usize] = sum / rows as f32 };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut ss = 0.0f64;
        let mut i = 0;
        while i < d {
            let v = unsafe { X[i] };
            ss += (v * v) as f64;
            i += 1;
        }
        let mean = (ss / d as f64) as f32;
        unsafe { SCALE[0] = 1.0 / (mean + eps).sqrt() };
    }
    thread::sync_threads();
    if (tid as usize) < d {
        let s = unsafe { SCALE[0] };
        unsafe {
            tails[out_base + tid as usize] = X[tid as usize] * s * k_norm[tid as usize];
        }
    }
    thread::sync_threads();
    if tid == 0 {
        let half = (n_rot / 2) as usize;
        let base = pos0 - prefix as u32;
        let start = base + rel_start as u32;
        let mut theta = start as f32;
        let mut i = 0;
        while i < half {
            let c = theta.cos();
            let sn = theta.sin();
            let x0 = unsafe { tails[out_base + i] };
            let x1 = unsafe { tails[out_base + i + half] };
            unsafe {
                tails[out_base + i] = x0 * c - x1 * sn;
                tails[out_base + i + half] = x0 * sn + x1 * c;
            }
            theta *= theta_scale;
            i += 1;
        }
    }
}

/// Batched indexer scoring for a prefill chunk: warp per (token, block) over
/// the chunk's completed blocks plus the token's partial-tail row. Writes
/// `scores[t * stride + j]`; the partial tail's `+1e9` bias stays on the host.
#[kernel]
pub fn indexer_score_batch(
    blocks: &[f32],
    tails: &[f32],
    q_idx: &[f32],
    scores: &mut [f32],
    state: &[u32],
    bt: u32,
    grid_x: u32,
    ratio: u32,
    heads: u32,
    dim: u32,
    stride: u32,
    tok_start: u32,
) {
    let r = ratio as usize;
    let pos0 = state[DS_POS];
    let d = dim as usize;
    let nh = heads as usize;
    if r == 0 || d == 0 || nh == 0 || grid_x == 0 {
        return;
    }
    let total_bt = state[DS_BT] as usize;
    let stride = if total_bt > 0 {
        (pos0 as usize + total_bt + r - 1) / r
    } else {
        stride as usize
    };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = gid % 256;
    let warp = (tid / 32) as usize;
    let lane = tid % 32;
    if nh == 4 && d == 128 {
        // Fast path for the real Qwen geometry: `grid_x` warps per token,
        // each looping over pooled blocks with stride `grid_x`. The query
        // fragment stays in registers; arithmetic per block is unchanged.
        let gx = grid_x as usize;
        let gw = blk * 8 + warp;
        let t = gw / gx;
        let cx = gw % gx;
        if t >= bt as usize {
            return;
        }
        let qt = t + tok_start as usize;
        let n_cached = pos0 as usize + qt + 1;
        let nb = n_cached.div_ceil(r);
        let n_full = n_cached / r;
        let qbase = qt * nh * d;
        if qbase + nh * d > q_idx.len() {
            return;
        }
        let sbase = t * stride;
        if sbase + nb > scores.len() {
            return;
        }
        let q0 = q_idx[qbase + lane];
        let q1 = q_idx[qbase + lane + 32];
        let q2 = q_idx[qbase + lane + 64];
        let q3 = q_idx[qbase + lane + 96];
        let q4 = q_idx[qbase + 128 + lane];
        let q5 = q_idx[qbase + 128 + lane + 32];
        let q6 = q_idx[qbase + 128 + lane + 64];
        let q7 = q_idx[qbase + 128 + lane + 96];
        let q8 = q_idx[qbase + 256 + lane];
        let q9 = q_idx[qbase + 256 + lane + 32];
        let q10 = q_idx[qbase + 256 + lane + 64];
        let q11 = q_idx[qbase + 256 + lane + 96];
        let q12 = q_idx[qbase + 384 + lane];
        let q13 = q_idx[qbase + 384 + lane + 32];
        let q14 = q_idx[qbase + 384 + lane + 64];
        let q15 = q_idx[qbase + 384 + lane + 96];
        let mut j = cx;
        while j < nb {
            let (kb, ok) = if j < n_full {
                if (j + 1) * d <= blocks.len() {
                    (j * d, true)
                } else {
                    (0, false)
                }
            } else if qt * d + d <= tails.len() {
                (qt * d, true)
            } else {
                (0, false)
            };
            if ok {
                let kl = if j < n_full {
                    blocks[kb + lane]
                } else {
                    tails[kb + lane]
                };
                let k1 = if j < n_full {
                    blocks[kb + lane + 32]
                } else {
                    tails[kb + lane + 32]
                };
                let k2 = if j < n_full {
                    blocks[kb + lane + 64]
                } else {
                    tails[kb + lane + 64]
                };
                let k3 = if j < n_full {
                    blocks[kb + lane + 96]
                } else {
                    tails[kb + lane + 96]
                };
                let mut s0 = 0.0f32;
                s0 += q0 * kl;
                s0 += q1 * k1;
                s0 += q2 * k2;
                s0 += q3 * k3;
                let r0 = warp::reduce_sum_f32(s0).max(0.0);
                let mut s1 = 0.0f32;
                s1 += q4 * kl;
                s1 += q5 * k1;
                s1 += q6 * k2;
                s1 += q7 * k3;
                let r1 = warp::reduce_sum_f32(s1).max(0.0);
                let mut s2 = 0.0f32;
                s2 += q8 * kl;
                s2 += q9 * k1;
                s2 += q10 * k2;
                s2 += q11 * k3;
                let r2 = warp::reduce_sum_f32(s2).max(0.0);
                let mut s3 = 0.0f32;
                s3 += q12 * kl;
                s3 += q13 * k1;
                s3 += q14 * k2;
                s3 += q15 * k3;
                let r3 = warp::reduce_sum_f32(s3).max(0.0);
                if lane == 0 {
                    scores[sbase + j] = r0 + r1 + r2 + r3;
                }
            }
            j += gx;
        }
        return;
    }
    let gx = grid_x as usize;
    let t = blk / gx;
    let cx = blk % gx;
    if t >= bt as usize {
        return;
    }
    let qt = t + tok_start as usize;
    let n_cached = pos0 as usize + qt + 1;
    let nb = n_cached.div_ceil(r);
    let n_full = n_cached / r;
    let qbase = qt * nh * d;
    if qbase + nh * d > q_idx.len() {
        return;
    }
    let sbase = t * stride;
    if sbase + nb > scores.len() {
        return;
    }
    let mut j = cx * 8 + warp;
    while j < nb {
        let (key_base, key_ok) = if j < n_full {
            if (j + 1) * d <= blocks.len() {
                (j * d, true)
            } else {
                (0, false)
            }
        } else if qt * d + d <= tails.len() {
            (qt * d, true)
        } else {
            (0, false)
        };
        if key_ok {
            let mut score = 0.0f32;
            let mut h = 0;
            while h < nh {
                let mut dot = 0.0f32;
                let mut i = lane;
                while i < d {
                    dot += q_idx[qbase + h * d + i] * {
                        if j < n_full {
                            blocks[key_base + i]
                        } else {
                            tails[key_base + i]
                        }
                    };
                    i += 32;
                }
                let sum = warp::reduce_sum_f32(dot);
                score += sum.max(0.0);
                h += 1;
            }
            if lane == 0 {
                scores[sbase + j] = score;
            }
        }
        j += gx * 8;
    }
}

const QSA_SELECT_MAX_KEYS: usize = 4096;
static mut QSA_KEYS: SharedArray<u64, QSA_SELECT_MAX_KEYS> = SharedArray::UNINIT;
static mut QSA_CTRL: SharedArray<u64, 4> = SharedArray::UNINIT;
static mut QSA_WSUM: SharedArray<u32, 8> = SharedArray::UNINIT;

/// Device-side QSA cell selection for a prefill chunk. One block per token:
/// orders blocks by `(score desc, block id asc)` with the reference's `+1e9`
/// partial-tail bias and expands the winning blocks into ascending cell ids,
/// exactly matching `qsa_select::cells_from_blocks_into`. Requires nb <= 4096
/// (the host falls back to the CPU selector for wider score rows).
#[kernel]
pub fn qsa_select_batch(
    scores: &[f32],
    cells: &mut [u32],
    counts: &mut [u32],
    pos0: u32,
    tok_start: u32,
    gn: u32,
    ratio: u32,
    width: u32,
    stride: u32,
) {
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let r = ratio as usize;
    let w = width as usize;
    let st = stride as usize;
    if blk >= gn as usize || r == 0 || w == 0 || st == 0 {
        return;
    }
    let qt = tok_start as usize + blk;
    let n_cached = pos0 as usize + qt + 1;
    let cell_base = qt * w;
    if cell_base + w > cells.len() || qt >= counts.len() {
        return;
    }
    if n_cached <= w {
        let mut i = tid;
        while i < n_cached {
            cells[cell_base + i] = i as u32;
            i += 256;
        }
        if tid == 0 {
            counts[qt] = n_cached as u32;
        }
        return;
    }
    let nb = n_cached.div_ceil(r);
    let sb = blk * st;
    if nb == 0 || nb > QSA_SELECT_MAX_KEYS || sb + nb > scores.len() {
        if tid == 0 {
            counts[qt] = 0;
        }
        return;
    }
    let last = nb - 1;
    let last_cells = n_cached - last * r;
    let tail_bias = n_cached > w && n_cached % r != 0;
    let mut p2 = 1usize;
    while p2 < nb {
        p2 <<= 1;
    }
    let mut i = tid;
    while i < p2 {
        let key = if i < nb {
            let mut s = scores[sb + i];
            if i == last && tail_bias {
                s += 1e9f32;
            }
            let u = s.to_bits();
            let fk = if (u & 0x8000_0000) != 0 {
                !u
            } else {
                u ^ 0x8000_0000
            };
            let sk = u32::MAX - fk;
            ((sk as u64) << 32) | i as u64
        } else {
            u64::MAX
        };
        unsafe { QSA_KEYS[i] = key };
        i += 256;
    }
    thread::sync_threads();
    // Bitonic sort ascending over the padded key array.
    let mut k = 2usize;
    while k <= p2 {
        let mut j = k >> 1;
        while j > 0 {
            let mut idx = tid;
            while idx < p2 {
                let ixj = idx ^ j;
                if ixj > idx {
                    let dir = (idx & k) == 0;
                    let a = unsafe { QSA_KEYS[idx] };
                    let b = unsafe { QSA_KEYS[ixj] };
                    if (a > b) == dir {
                        unsafe {
                            QSA_KEYS[idx] = b;
                            QSA_KEYS[ixj] = a;
                        }
                    }
                }
                idx += 256;
            }
            thread::sync_threads();
            j >>= 1;
        }
        k <<= 1;
    }
    if tid == 0 {
        let mut remaining = w;
        let mut boundary_bi = usize::MAX;
        let mut boundary_take = 0usize;
        let mut used = 0usize;
        let mut idx = 0usize;
        while idx < nb {
            let key = unsafe { QSA_KEYS[idx] };
            let bi = (key & 0xffff_ffff) as usize;
            let count = if bi == last { last_cells } else { r };
            if count >= remaining {
                boundary_bi = bi;
                boundary_take = remaining;
                used = idx + 1;
                break;
            }
            remaining -= count;
            used += 1;
            idx += 1;
        }
        let threshold = if used > 0 {
            unsafe { QSA_KEYS[used - 1] }
        } else {
            u64::MAX
        };
        unsafe {
            QSA_CTRL[0] = threshold;
            QSA_CTRL[1] = boundary_bi as u64;
            QSA_CTRL[2] = boundary_take as u64;
        }
    }
    thread::sync_threads();
    let threshold = unsafe { QSA_CTRL[0] };
    let boundary_bi = unsafe { QSA_CTRL[1] } as usize;
    let boundary_take = unsafe { QSA_CTRL[2] } as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let mut carry = 0usize;
    let mut c0 = 0usize;
    while c0 < nb {
        let b = c0 + tid;
        let mut count = 0u32;
        if b < nb {
            let mut s = scores[sb + b];
            if b == last && tail_bias {
                s += 1e9f32;
            }
            let u = s.to_bits();
            let fk = if (u & 0x8000_0000) != 0 {
                !u
            } else {
                u ^ 0x8000_0000
            };
            let sk = u32::MAX - fk;
            let key = ((sk as u64) << 32) | b as u64;
            if key <= threshold {
                let cnt = if b == boundary_bi {
                    boundary_take
                } else if b == last {
                    last_cells
                } else {
                    r
                };
                count = cnt as u32;
            }
        }
        // Inclusive warp prefix sum of this block's selected cell count.
        let mut inc = count;
        let mut d = 1u32;
        while d < 32 {
            let t = warp::shuffle_up(inc, d);
            if lane >= d as usize {
                inc += t;
            }
            d <<= 1;
        }
        if lane == 31 {
            unsafe { QSA_WSUM[wid] = inc };
        }
        thread::sync_threads();
        let mut wp = 0u32;
        let mut wi = 0usize;
        while wi < wid {
            wp += unsafe { QSA_WSUM[wi] };
            wi += 1;
        }
        let mut ws = 0u32;
        let mut wj = 0usize;
        while wj < 8 {
            ws += unsafe { QSA_WSUM[wj] };
            wj += 1;
        }
        if count > 0 {
            let off = carry + (wp + inc - count) as usize;
            let start = (b * r) as u32;
            let mut q = 0u32;
            while q < count {
                cells[cell_base + off + q as usize] = start + q;
                q += 1;
            }
        }
        carry += ws as usize;
        thread::sync_threads();
        c0 += 256;
    }
    if tid == 0 {
        counts[qt] = carry as u32;
    }
}

/// Score pooled indexer blocks against the query:
/// `scores[b] = sum_h relu(dot(q_h, block_b))` - relu per head, then summed, the
/// reference's order. One thread per block with heads and dims ascending, so the
/// accumulation sequence matches `cpu::model::qsa_score_and_select`'s `score_of`.
/// Selection itself runs on the host (`qsa_select::cells_from_blocks`); the partial
/// tail block's `+1e9` bias is applied there, not here.
#[kernel]
pub fn indexer_score(
    blocks: &[f32],     // [n_blocks][dim] pooled block keys
    q_idx: &[f32],      // [n_heads][dim] normed + roped query
    scores: &mut [f32], // [n_blocks]
    n_heads: u32,
    dim: u32,
) {
    let t = thread::index_1d().get();
    if t < scores.len() {
        let d = dim as usize;
        let mut score = 0.0f32;
        let mut h = 0;
        while h < n_heads as usize {
            let mut dot = 0.0f32;
            let mut i = 0;
            while i < d {
                dot += q_idx[h * d + i] * blocks[t * d + i];
                i += 1;
            }
            score += dot.max(0.0);
            h += 1;
        }
        scores[t] = score;
    }
}

/// State-driven variant of `indexer_score`: scores the first
/// `(state[DS_POS] + 1).div_ceil(ratio)` blocks; threads beyond that no-op.
/// Launched on a fixed grid sized for the whole scores buffer so a captured
/// graph keeps constant launch geometry while the block count grows.
#[kernel]
pub fn indexer_score_state(
    blocks: &[f32],
    q_idx: &[f32],
    scores: &mut [f32],
    state: &[u32],
    ratio: u32,
    n_heads: u32,
    dim: u32,
) {
    let gid = thread::index_1d().get();
    let block = gid / 256;
    let tid = gid % 256;
    let d = dim as usize;
    let nh = n_heads as usize;
    if ratio == 0 || d == 0 || nh == 0 {
        return;
    }
    // Fixed grid chosen from the score buffer capacity, independent of the
    // context position (segment CUDA graphs replay the same grid/args every
    // token). Column-major thread->block mapping spreads even a short context's
    // active blocks across ~32-256 SMs instead of concentrating them in the
    // first few blocks; each thread still walks dims in ascending order so the
    // arithmetic is bit-identical to the old one-thread-per-block mapping.
    let max_blocks = scores.len();
    if max_blocks == 0 {
        return;
    }
    let grid = max_blocks
        .div_ceil(32)
        .min(256)
        .max(max_blocks.div_ceil(256))
        .max(1);
    let t = block + tid * grid;
    let n = state[DS_POS] + 1;
    let nb = ((n as usize) + ratio as usize - 1) / ratio as usize;
    if t >= nb || t >= max_blocks || (t + 1) * d > blocks.len() || q_idx.len() < nh * d {
        return;
    }
    let mut score = 0.0f32;
    let mut h = 0;
    while h < nh {
        let mut dot = 0.0f32;
        let mut i = 0;
        while i < d {
            dot += q_idx[h * d + i] * blocks[t * d + i];
            i += 1;
        }
        score += dot.max(0.0);
        h += 1;
    }
    scores[t] = score;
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
    state: &[u32],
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
            let mut theta = state[DS_POS] as f32;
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
    state: &[u32],
    n_kv: u32,
    head_dim: u32,
) {
    let i = thread::index_1d().get();
    let n = (n_kv * head_dim) as usize;
    if n == 0 || kn.len() < n || vv.len() < n {
        return;
    }
    let pos = state[DS_POS] as usize;
    if pos >= kv_k.len() / n || pos >= kv_v.len() / n {
        return;
    }
    if i < n {
        let base = pos * n + i;
        let kf = cuda_device::convert::cvt_f16x2_f32(kn[i], 0.0);
        let vf = cuda_device::convert::cvt_f16x2_f32(vv[i], 0.0);
        // SAFETY: bounds checked above
        kv_k[base] = (kf & 0xFFFF) as u16;
        kv_v[base] = (vf & 0xFFFF) as u16;
    }
}

/// Causal GQA attention over `n_cells` cells of the KV cache. `cells` selects
/// which: an empty slice is the dense case (cell `c` is cache row `c`, the
/// selection-covers-everything regime), otherwise `cells[c]` is the cache row for
/// slot `c` - the QSA-selected set, always ascending and at most 2051 long.
/// One block (256 threads) per q head: warp-per-cell score dots, block softmax,
/// per-dim v accumulation, output gate. `qg` heads must already be
/// normed+roped ([q | gate] interleaved); KV cache is f16 bits [cell][n_kv*hd].
#[kernel]
pub fn attend_dense(
    qg: &[f32],
    kv_k: &[u16],
    kv_v: &[u16],
    cells: &[u32],
    out: &mut [f32],
    state: &[u32],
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
    // dense decode derives its causal length from the device state; the selected
    // path carries the fixed selection width in `n_cells`
    let use_cells = cells.len() > 0;
    let n_cells = if use_cells {
        n_cells as usize
    } else {
        state[DS_POS] as usize + 1
    };
    if n_cells == 0 || n_cells > MAX_CELLS {
        return;
    }
    if use_cells && n_cells > cells.len() {
        return;
    }
    let need = n_cells * n_kv as usize * HD;
    if kv_k.len() < need
        || kv_v.len() < need
        || qg.len() < n_head as usize * 2 * HD
        || out.len() < n_head as usize * HD
    {
        return;
    }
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
        // the selected cell's cache row (identity when no cell list was passed)
        let cc = if use_cells { cells[c] as usize } else { c };
        while j < 8 {
            let d = lane * 8 + j;
            // SAFETY: c < n_cells <= cells.len(); d < 256 = head_dim
            let kb = kv_k[cc * n_kv as usize * HD + kvh as usize * HD + d];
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
        let cc = if use_cells { cells[c] as usize } else { c };
        let vb = unsafe { kv_v[cc * n_kv as usize * HD + kvh as usize * HD + tid] };
        let vf = cuda_device::convert::cvt_f32_f16x2_lo(vb as u32);
        acc += p * vf;
        c += 1;
    }
    let gate = qg[h * 2 * HD + HD + tid];
    // SAFETY: out has n_head * HD elements; h < n_head
    out[h * HD + tid] = acc * (1.0 / (1.0 + (-gate).exp()));
}

/// MTP input mix: res[c*n + i] = h2[c*n + i] + e2[i] (broadcast embedding
/// projection over the hyper-connection streams).
#[kernel]
pub fn mtp_add_bcast(h2: &[f32], e2: &[f32], res: &mut [f32], n: u32, hc: u32) {
    let i = thread::index_1d().get();
    let n = n as usize;
    let total = hc as usize * n;
    if i < total {
        let c = i / n;
        let e = i % n;
        // SAFETY: e < n = e2 len; i < hc*n = h2/res len
        unsafe {
            res[i] = h2[i] + e2[e];
        }
        let _ = c;
    }
}

/// MTP drafter attention over a ring of `window_mask + 1` f16 KV cells.
/// Causal range is `[max(first_cell, pos+1-window) ..= pos]` (absolute cell
/// positions); cache row = absolute cell & window_mask. Same arithmetic/order
/// as `attend_dense`; one block per q head.
#[kernel]
pub fn mtp_attend_window(
    qg: &[f32],
    kv_k: &[u16],
    kv_v: &[u16],
    out: &mut [f32],
    pos: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    window_mask: u32,
    first_cell: u32,
) {
    const HD: usize = 256;
    const MAX_W: usize = 4096;
    let gid = thread::index_1d().get();
    let h = (gid / 256) as u32;
    let tid = gid % 256;
    if h >= n_head {
        return;
    }
    let h = h as usize;
    let pos = pos as usize;
    let window = window_mask as usize + 1;
    let lo = (first_cell as usize).max((pos + 1).saturating_sub(window));
    if lo > pos {
        return;
    }
    let n_cells = pos + 1 - lo;
    if n_cells == 0 || n_cells > MAX_W || n_cells > window {
        return;
    }
    let need = window * n_kv as usize * HD;
    if kv_k.len() < need
        || kv_v.len() < need
        || qg.len() < n_head as usize * 2 * HD
        || out.len() < n_head as usize * HD
    {
        return;
    }
    let kvh = (h / gqa_group as usize) as u32;
    let kq_scale = 1.0 / (HD as f32).sqrt();

    static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
    static mut SCORES: SharedArray<f32, MAX_W> = SharedArray::UNINIT;
    // SAFETY: single writer per tid; barrier below
    unsafe { SQ[tid] = qg[h * 2 * HD + tid] };
    thread::sync_threads();

    let warp = (tid / 32) as usize;
    let lane = tid % 32;
    let mut c = warp;
    while c < n_cells {
        let abs = lo + c;
        let slot = abs & window_mask as usize;
        let mut partial = 0.0f32;
        let mut j = 0;
        while j < 8 {
            let d = lane * 8 + j;
            // SAFETY: slot < window, kvh < n_kv, d < HD
            let kb = kv_k[slot * n_kv as usize * HD + kvh as usize * HD + d];
            let kf = cuda_device::convert::cvt_f32_f16x2_lo(kb as u32);
            // SAFETY: d < HD = shared size
            partial += unsafe { SQ[d] } * kf;
            j += 1;
        }
        let dot = warp::reduce_sum_f32(partial);
        if lane == 0 {
            // SAFETY: c < n_cells <= MAX_W
            unsafe { SCORES[c] = dot * kq_scale };
        }
        c += 8;
    }
    thread::sync_threads();

    let mut m = f32::MIN;
    let mut i = tid;
    while i < n_cells {
        // SAFETY: i < n_cells <= MAX_W
        m = m.max(unsafe { SCORES[i] });
        i += 256;
    }
    let m = block_max_256(m);
    i = tid;
    while i < n_cells {
        // SAFETY: i < n_cells <= MAX_W
        unsafe { SCORES[i] = (unsafe { SCORES[i] } - m).exp() };
        i += 256;
    }
    thread::sync_threads();
    let mut sum = 0.0f32;
    i = tid;
    while i < n_cells {
        // SAFETY: i < n_cells <= MAX_W
        sum += unsafe { SCORES[i] };
        i += 256;
    }
    let sum = block_sum_256(sum);
    i = tid;
    while i < n_cells {
        // SAFETY: i < n_cells <= MAX_W
        unsafe { SCORES[i] = unsafe { SCORES[i] } / sum };
        i += 256;
    }
    thread::sync_threads();

    let mut acc = 0.0f32;
    let mut c = 0;
    while c < n_cells {
        let p = unsafe { SCORES[c] };
        let abs = lo + c;
        let slot = abs & window_mask as usize;
        // SAFETY: c < n_cells; slot < window; dim tid < HD
        let vb = kv_v[slot * n_kv as usize * HD + kvh as usize * HD + tid];
        let vf = cuda_device::convert::cvt_f32_f16x2_lo(vb as u32);
        acc += p * vf;
        c += 1;
    }
    let gate = qg[h * 2 * HD + HD + tid];
    // SAFETY: out has n_head * HD elements; h < n_head
    out[h * HD + tid] = acc * (1.0 / (1.0 + (-gate).exp()));
}

// ---- GDN (delta-rule SSM) decode step ------------------------------------------

/// Causal depthwise conv + silu over [hist | qkv], fused with the history
/// shift: one thread per channel. The thread loads ALL of its channel's
/// history rows first (into registers), computes the conv, then writes the
/// shifted history - each thread owns its channel column across every row,
/// so the in-place shift is race-free by construction. `w` is the transposed
/// conv weight [kern][ch]; `hist` holds the last (kern-1) rows, oldest
/// first, and becomes [hist[1..], qkv] on return. Mirrors the conv section
/// of the CPU `ssm_step` plus its history shift. kern must be <= 8.
#[kernel]
pub fn gdn_conv(
    conv_out: &mut [f32],
    hist: &mut [f32],
    qkv: &[f32],
    w: &[f32],
    ch: u32,
    kern: u32,
) {
    let c = thread::index_1d().get();
    if c < ch as usize {
        let kern = kern as usize;
        let ch = ch as usize;
        // load this channel's history rows first (shift overwrites them)
        let mut hv = [0.0f32; 8];
        let mut k = 0;
        while k < kern - 1 {
            // SAFETY: c < ch; hist has (kern-1)*ch elements
            hv[k] = unsafe { hist[k * ch + c] };
            k += 1;
        }
        let mut acc = 0.0f32;
        k = 0;
        while k < kern {
            // SAFETY: k < kern <= 8; w is [kern][ch]
            let v = if k + 1 < kern {
                hv[k]
            } else {
                unsafe { qkv[c] }
            };
            acc += unsafe { w[k * ch + c] } * v;
            k += 1;
        }
        let x = acc;
        // SAFETY: c < ch = conv_out length
        conv_out[c] = x * (1.0 / (1.0 + (-x).exp()));
        // shift: hist' = [hist[1..], qkv]
        k = 0;
        while k < kern - 1 {
            // SAFETY: c < ch; bounds as above
            if k + 1 < kern - 1 {
                unsafe { hist[k * ch + c] = hv[k + 1] };
            } else {
                unsafe { hist[k * ch + c] = unsafe { qkv[c] } };
            }
            k += 1;
        }
    }
}

/// beta = sigmoid(beta_raw); g = softplus(alpha + dt_bias) * ssm_a (softplus
/// threshold 20, as the CPU). One thread per v-head.
#[kernel]
pub fn gdn_beta_g(
    beta_raw: &[f32],
    alpha_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    beta: &mut [f32],
    g: &mut [f32],
    vh: u32,
) {
    let h = thread::index_1d().get();
    if h < vh as usize {
        // SAFETY: h < vh <= each buffer's length
        let b = unsafe { beta_raw[h] };
        let a = unsafe { alpha_raw[h] + unsafe { dt_bias[h] } };
        let sp = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
        let ssm_a_h = unsafe { ssm_a[h] };
        unsafe {
            beta[h] = 1.0 / (1.0 + (-b).exp());
            g[h] = sp * ssm_a_h;
        }
    }
}

/// The delta-rule recurrence for one decode token: one block per v-head, eight
/// warps per block, each warp owning a contiguous chunk of rows (`st / 8`) and
/// each lane four columns of every row (lane, lane+32, lane+64, lane+96).
///
/// A row is held in four registers between the `sk` dot and the rank-1 update,
/// so the state is read and written **once** per token instead of twice, and
/// lane-adjacent columns make the loads/stores coalesced (the earlier
/// one-thread-per-row mapping strided a warp's 32 lanes by `st` floats, touching
/// 32 cache lines per instruction). Per row j of head h (layout
/// S[h*st*st + j*st + i], i contiguous):
///   decay: S *= exp(g[h]);  sk_j = dot(row_j, k);  d_j = (v_j - sk_j)*beta
///   S[j] += k * d_j;  o_j = dot(S[j], q) * (1/sqrt(st))
/// qn/kn are indexed by h % kh (GDN head sharing); vv/beta/g by h. st must be
/// 128 (the host launcher enforces it).
#[kernel]
pub fn gdn_recurrence(
    state: &mut [f32],
    qn: &[f32],
    kn: &[f32],
    vv: &[f32],
    beta: &[f32],
    g: &[f32],
    out: &mut [f32],
    st: u32,
    kh: u32,
    vh: u32,
) {
    const ST: usize = 128;
    const WARPS: usize = 8;
    let gid = thread::index_1d().get();
    let block = gid / 256;
    let tid = gid % 256;
    let warp = tid / 32;
    let lane = tid % 32;
    let h = block as u32;
    if h >= vh {
        return;
    }
    let hh = h as usize;
    let khead = (h % kh) as usize;
    static mut SK: SharedArray<f32, ST> = SharedArray::UNINIT;
    static mut SQ: SharedArray<f32, ST> = SharedArray::UNINIT;
    static mut SV: SharedArray<f32, ST> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 2> = SharedArray::UNINIT; // [beta, exp(g)]
    // SAFETY: kn/qn have kh*st elements, vv/beta/g have vh elements, h < vh
    unsafe {
        if tid < ST {
            SK[tid] = kn[khead * ST + tid];
            SQ[tid] = qn[khead * ST + tid];
            SV[tid] = vv[hh * ST + tid];
        }
        if tid == 0 {
            SB[0] = beta[hh];
            SB[1] = g[hh].exp();
        }
    }
    thread::sync_threads();
    let beta_h = unsafe { SB[0] };
    let decay = unsafe { SB[1] };
    // SAFETY: all four indices are < ST
    let (k0, k1, k2, k3) = unsafe { (SK[lane], SK[lane + 32], SK[lane + 64], SK[lane + 96]) };
    let (q0, q1, q2, q3) = unsafe { (SQ[lane], SQ[lane + 32], SQ[lane + 64], SQ[lane + 96]) };
    let qscale = 1.0 / (st as f32).sqrt();
    let rows = ST / WARPS;
    let base = hh * ST * ST;
    let mut r = 0;
    while r < rows {
        let j = warp * rows + r;
        let row = base + j * ST;
        // SAFETY: row + 95 < (h+1)*ST*ST <= state.len(); j < ST
        let mut s0 = unsafe { state[row + lane] } * decay;
        let mut s1 = unsafe { state[row + lane + 32] } * decay;
        let mut s2 = unsafe { state[row + lane + 64] } * decay;
        let mut s3 = unsafe { state[row + lane + 96] } * decay;
        let sk = warp::reduce_sum_f32(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        let vj = unsafe { SV[j] };
        let d_j = (vj - sk) * beta_h;
        s0 += k0 * d_j;
        s1 += k1 * d_j;
        s2 += k2 * d_j;
        s3 += k3 * d_j;
        let o = warp::reduce_sum_f32(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);
        // SAFETY: as above
        unsafe {
            state[row + lane] = s0;
            state[row + lane + 32] = s1;
            state[row + lane + 64] = s2;
            state[row + lane + 96] = s3;
        }
        if lane == 0 {
            // SAFETY: j < ST, h < vh
            unsafe { out[hh * ST + j] = o * qscale };
        }
        r += 1;
    }
}

/// In-place `x[i] *= sigmoid(z[i])` (the gated-norm tail). One thread per
/// element.
#[kernel]
pub fn sigmoid_mul(x: &mut [f32], z: &[f32]) {
    let i = thread::index_1d().get();
    if i < x.len() && i < z.len() {
        // SAFETY: bounds checked
        let zi = unsafe { z[i] };
        // SAFETY: bounds checked
        x[i] = unsafe { x[i] } * (1.0 / (1.0 + (-zi).exp()));
    }
}

// ---- MoE decode step ------------------------------------------------------------

/// In-place softmax over `x[0..n]` (max-subtracted, f32), one block of
/// 256 threads, n <= 256 (router logits). Mirrors cpu `softmax`.
#[kernel]
pub fn softmax_1d(x: &mut [f32], n: u32) {
    let tid = thread::index_1d().get() % 256;
    let n = n as usize;
    if tid < n {
        // SAFETY: tid < n
        let v = unsafe { x[tid] };
        let m = block_max_256(if tid < n { v } else { f32::MIN });
        // SAFETY: tid < n
        unsafe { x[tid] = (v - m).exp() };
    } else {
        let _ = block_max_256(f32::MIN); // keep the barrier uniform
    }
    thread::sync_threads();
    let mut sum = 0.0f32;
    if tid < n {
        // SAFETY: tid < n
        sum = unsafe { x[tid] };
    }
    let sum = block_sum_256(sum);
    if tid < n {
        // SAFETY: tid < n
        unsafe { x[tid] = unsafe { x[tid] } / sum };
    }
}

/// True when candidate `(v, id)` wins over `(bv, bi)` under (value desc, id
/// asc) order - the exact comparator of the serial selection sort it
/// replaces. `id == u32::MAX` marks "no candidate" and never wins.
#[device]
fn beats(v: f32, id: u32, bv: f32, bi: u32) -> bool {
    if id == u32::MAX {
        return false;
    }
    if bi == u32::MAX {
        return true;
    }
    v > bv || (v == bv && id < bi)
}

/// Router top-k + renormalisation: `sel` gets the k expert ids in descending
/// logit order (ties -> lower id, as the CPU comparator), `weights` the
/// renormalised probabilities clamped at 6.103515625e-5. One warp of 32
/// threads, each holding 8 candidates; k rounds of warp-shuffle argmax under
/// the (value desc, id asc) order with no block barriers. The order is a
/// strict total order over distinct ids, so the parallel argmax
/// yields exactly the serial selection sort's sequence. Thread 0
/// renormalises in selection order so the fp accumulation matches the
/// serial reference. n <= 256.
#[kernel]
pub fn moe_router_topk(
    logits: &[f32],
    sel: &mut [u32],
    weights: &mut [f32],
    doorbell: &[DeviceAtomicU32],
    mask_out: &mut [u32],
    log_out: &mut [u32],
    head_out: &[SystemAtomicU32],
    state: &[u32],
    layer: u32,
    n: u32,
    k: u32,
) {
    let head_value = state[DS_HEAD_BASE] + layer + 1;
    let gid = thread::index_1d().get();
    // one warp keeps up to 256 candidates (8 per lane) and selects k winners
    // with warp-shuffle argmax rounds, no block barriers
    if gid >= 32 {
        return;
    }
    let lane = gid;
    let sbase = (layer * k) as usize;
    let n_us = n as usize;
    let n_sel = k as usize;
    let mut vals = [f32::NEG_INFINITY; 8];
    let mut r = 0;
    while r < 8 {
        let id = lane + 32 * r;
        if id < n_us {
            // SAFETY: id < n <= logits.len() (launcher validates)
            vals[r] = unsafe { logits[id] };
        }
        r += 1;
    }
    let mut dead = 0u32;
    let mut s = 0;
    while s < n_sel {
        let mut bv = f32::NEG_INFINITY;
        let mut bi = u32::MAX;
        let mut br = 0usize;
        let mut r = 0;
        while r < 8 {
            if (dead & (1 << r)) == 0 {
                let id = lane + 32 * r;
                let v = vals[r];
                if beats(v, if id < n_us { id as u32 } else { u32::MAX }, bv, bi) {
                    bv = v;
                    bi = id as u32;
                    br = r;
                }
            }
            r += 1;
        }
        let mut rv = bv;
        let mut ri = bi;
        let mut delta = 16u32;
        while delta >= 1 {
            let ov = f32::from_bits(warp::shuffle_down_sync(u32::MAX, rv.to_bits(), delta));
            let oi = warp::shuffle_down_sync(u32::MAX, ri, delta);
            if (lane + delta as usize) < 32 && beats(ov, oi, rv, ri) {
                rv = ov;
                ri = oi;
            }
            delta /= 2;
        }
        let win = warp::shuffle_sync(u32::MAX, ri, 0);
        if bi == win {
            dead |= 1 << br;
        }
        if lane == 0 {
            // SAFETY: single writer; s < k and sbase + s < sel.len() (host checks)
            unsafe { sel[sbase + s] = win };
        }
        s += 1;
    }

    // renormalise in selection order (fp accumulation order matches the
    // serial reference)
    if lane == 0 {
        let mut wsum = 0.0f32;
        let mut q = 0;
        while q < n_sel {
            // SAFETY: q < k; sel entries are valid ids < n
            wsum += unsafe { logits[sel[sbase + q] as usize] };
            q += 1;
        }
        let denom = if wsum > 6.103515625e-5 {
            wsum
        } else {
            6.103515625e-5
        };
        q = 0;
        while q < n_sel {
            // SAFETY: q < k <= weights.len()
            unsafe {
                weights[q] = logits[sel[sbase + q] as usize] / denom;
            }
            q += 1;
        }

        // Publish: which of the k selected experts are resident right now (`mask`,
        // also read by `moe_wait` on the fast path) and the selection itself to
        // the decode thread, which lives in mapped pinned host memory. The log
        // entry is only valid once the release store of `head_out` is observed,
        // which is why the system fence sits between the two.
        let mut mask = 0u32;
        let mut q = 0;
        while q < n_sel {
            // SAFETY: q < k
            let eid = unsafe { sel[sbase + q] };
            // SAFETY: q < k and log_out.len() >= 2 + k (host checks)
            unsafe {
                log_out[2 + q] = eid;
            }
            if doorbell[eid as usize].load(AtomicOrdering::Acquire) == 0 {
                mask |= 1 << q;
            }
            q += 1;
        }
        log_out[0] = layer;
        log_out[1] = mask;
        mask_out[0] = mask;
        // the release store alone orders the stores above per the PTX memory
        // model; the explicit system fence is belt-and-braces for observers on
        // the host CPU, and measured free (removing it changed nothing)
        threadfence_system();
        head_out[0].store(head_value, AtomicOrdering::Release);
    }
}

/// Wait until every expert this layer selected has a published doorbell, i.e. its
/// upload landed in a slab slot and `uploader::write_doorbell` rang the bell after
/// the copies. One block, thread 0 only: it occupies one warp instead of every
/// block of the fused gemvs, keeps the gemv kernels free of a polling path, and is
/// a single node in a captured graph.
///
/// The router already computed which ids were missing at routing time (`mask`);
/// when it says every id is resident this returns after one load. `mask == 0` is
/// the overwhelmingly common case (93.9% hit rate), so the fast path is the one
/// that must be cheap.
///
/// Exits: 1 = all published (proceed), 0 = wall-clock timeout expired (a lost
/// job - the host reports the failure), 2 = cooperative stop (host cancelled
/// the token). `timeout_us` is microseconds via `%globaltimer`.
#[kernel]
pub fn moe_wait(
    doorbell: &[DeviceAtomicU32],
    mask: &[u32],
    sel: &[u32],
    stop: &[SystemAtomicU32],
    status: &mut [u32],
    k: u32,
    timeout_us: u32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let m = mask[0];
    if m == 0 {
        status[0] = 1;
        return;
    }
    let start_ns = globaltimer();
    let timeout_ns = timeout_us as u64 * 1000;
    let mut spins = 0u32;
    loop {
        // poll the stop flag sparingly: it lives in host memory, so every read
        // crosses PCIe
        if (spins & 63) == 0 && stop[0].load(AtomicOrdering::Acquire) != 0 {
            status[0] = 2;
            return;
        }
        let mut missing = 0u32;
        let mut q = 0u32;
        while q < k {
            if ((m >> q) & 1) != 0 {
                let eid = sel[q as usize] as usize;
                if doorbell[eid].load(AtomicOrdering::Acquire) == 0 {
                    missing += 1;
                }
            }
            q += 1;
        }
        if missing == 0 {
            status[0] = 1;
            return;
        }
        spins = spins.wrapping_add(1);
        if globaltimer().wrapping_sub(start_ns) >= timeout_ns {
            status[0] = 0;
            return;
        }
        unsafe { nanosleep(200) };
    }
}

/// Dot product of one Q4_K row (`nsb` super-blocks of 256 elements, 144 bytes
/// each) against `x[..]`, cooperatively across a warp.
///
/// Lane `p` takes element position `p` of every 32-element sub-block, so a warp
/// load spans 32 consecutive weight bytes and 32 consecutive activations rather
/// than 32 single-byte gathers at a 144-byte inter-lane stride. A row is one
/// flat sum (the sub-block scale and min fold into each term), so the caller
/// needs only a single butterfly reduce whatever `nsb` is.
///
/// The scale/min bytes are decoded once per super-block into eight `(d*sc,
/// dmin*m)` pairs, and the payload byte of a sub-block pair is loaded once and
/// split into its two nibbles: the kernel is instruction-issue bound on the
/// small expert shapes, so the per-element work is two FMAs.
#[device]
fn q4k_row_dot(w: &[u8], off: usize, x: &[f32], p: usize, nsb: usize) -> f32 {
    let mut acc = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        let o = off + sb * 144;
        let d = f16_bits_to_f32(load_u16(w, o));
        let dmin = f16_bits_to_f32(load_u16(w, o + 2));
        // 12 scale bytes at o+4: low 6 bits of bytes 0..4 are scales 0..3,
        // low 6 bits of bytes 4..8 are mins 0..3, and the high bits of those
        // bytes carry the top 2 bits of scales/mins 4..7 (see get_scale_min_k4).
        // Three 4-byte loads instead of twelve byte loads: the kernel is LSU
        // instruction bound, not bandwidth bound.
        let sw0 = load_u32(w, o + 4);
        let sw1 = load_u32(w, o + 8);
        let sw2 = load_u32(w, o + 12);
        let q0 = sw0 as u8;
        let q1 = (sw0 >> 8) as u8;
        let q2 = (sw0 >> 16) as u8;
        let q3 = (sw0 >> 24) as u8;
        let q4 = sw1 as u8;
        let q5 = (sw1 >> 8) as u8;
        let q6 = (sw1 >> 16) as u8;
        let q7 = (sw1 >> 24) as u8;
        let q8 = sw2 as u8;
        let q9 = (sw2 >> 8) as u8;
        let q10 = (sw2 >> 16) as u8;
        let q11 = (sw2 >> 24) as u8;
        let ds0 = d * (q0 & 63) as f32;
        let dm0 = dmin * (q4 & 63) as f32;
        let ds1 = d * (q1 & 63) as f32;
        let dm1 = dmin * (q5 & 63) as f32;
        let ds2 = d * (q2 & 63) as f32;
        let dm2 = dmin * (q6 & 63) as f32;
        let ds3 = d * (q3 & 63) as f32;
        let dm3 = dmin * (q7 & 63) as f32;
        let ds4 = d * ((q8 & 15) | ((q0 >> 6) << 4)) as f32;
        let dm4 = dmin * ((q8 >> 4) | ((q4 >> 6) << 4)) as f32;
        let ds5 = d * ((q9 & 15) | ((q1 >> 6) << 4)) as f32;
        let dm5 = dmin * ((q9 >> 4) | ((q5 >> 6) << 4)) as f32;
        let ds6 = d * ((q10 & 15) | ((q2 >> 6) << 4)) as f32;
        let dm6 = dmin * ((q10 >> 4) | ((q6 >> 6) << 4)) as f32;
        let ds7 = d * ((q11 & 15) | ((q3 >> 6) << 4)) as f32;
        let dm7 = dmin * ((q11 >> 4) | ((q7 >> 6) << 4)) as f32;
        let xb = sb * 256 + p;
        let b0 = w[o + 16 + p];
        acc += (ds0 * (b0 & 15) as f32 - dm0) * x[xb];
        acc += (ds1 * (b0 >> 4) as f32 - dm1) * x[xb + 32];
        let b1 = w[o + 48 + p];
        acc += (ds2 * (b1 & 15) as f32 - dm2) * x[xb + 64];
        acc += (ds3 * (b1 >> 4) as f32 - dm3) * x[xb + 96];
        let b2 = w[o + 80 + p];
        acc += (ds4 * (b2 & 15) as f32 - dm4) * x[xb + 128];
        acc += (ds5 * (b2 >> 4) as f32 - dm5) * x[xb + 160];
        let b3 = w[o + 112 + p];
        acc += (ds6 * (b3 & 15) as f32 - dm6) * x[xb + 192];
        acc += (ds7 * (b3 >> 4) as f32 - dm7) * x[xb + 224];
        sb += 1;
    }
    acc
}

/// Row dot for Q5_K (256 elements, 176 bytes per super-block: the 5th bit of
/// each nibble lives in a separate 32-byte bit array). Warp-cooperative like
/// `q4k_row_dot`; `p` selects the element position and bit plane. Same scale
/// hoisting and nibble-pair loads; the 5th bit is ORed into each nibble before
/// the conversion.
#[device]
fn q5k_row_dot(w: &[u8], off: usize, x: &[f32], p: usize, nsb: usize) -> f32 {
    let mut acc = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        let o = off + sb * 176;
        let d = f16_bits_to_f32(load_u16(w, o));
        let dmin = f16_bits_to_f32(load_u16(w, o + 2));
        let qh = w[o + 16 + p];
        let sw0 = load_u32(w, o + 4);
        let sw1 = load_u32(w, o + 8);
        let sw2 = load_u32(w, o + 12);
        let q0 = sw0 as u8;
        let q1 = (sw0 >> 8) as u8;
        let q2 = (sw0 >> 16) as u8;
        let q3 = (sw0 >> 24) as u8;
        let q4 = sw1 as u8;
        let q5 = (sw1 >> 8) as u8;
        let q6 = (sw1 >> 16) as u8;
        let q7 = (sw1 >> 24) as u8;
        let q8 = sw2 as u8;
        let q9 = (sw2 >> 8) as u8;
        let q10 = (sw2 >> 16) as u8;
        let q11 = (sw2 >> 24) as u8;
        let ds0 = d * (q0 & 63) as f32;
        let dm0 = dmin * (q4 & 63) as f32;
        let ds1 = d * (q1 & 63) as f32;
        let dm1 = dmin * (q5 & 63) as f32;
        let ds2 = d * (q2 & 63) as f32;
        let dm2 = dmin * (q6 & 63) as f32;
        let ds3 = d * (q3 & 63) as f32;
        let dm3 = dmin * (q7 & 63) as f32;
        let ds4 = d * ((q8 & 15) | ((q0 >> 6) << 4)) as f32;
        let dm4 = dmin * ((q8 >> 4) | ((q4 >> 6) << 4)) as f32;
        let ds5 = d * ((q9 & 15) | ((q1 >> 6) << 4)) as f32;
        let dm5 = dmin * ((q9 >> 4) | ((q5 >> 6) << 4)) as f32;
        let ds6 = d * ((q10 & 15) | ((q2 >> 6) << 4)) as f32;
        let dm6 = dmin * ((q10 >> 4) | ((q6 >> 6) << 4)) as f32;
        let ds7 = d * ((q11 & 15) | ((q3 >> 6) << 4)) as f32;
        let dm7 = dmin * ((q11 >> 4) | ((q7 >> 6) << 4)) as f32;
        let xb = sb * 256 + p;
        let b0 = w[o + 48 + p];
        let h0 = ((qh & 1) << 4) as u8;
        let h1 = (((qh >> 1) & 1) << 4) as u8;
        acc += (ds0 * ((b0 & 15) | h0) as f32 - dm0) * x[xb];
        acc += (ds1 * ((b0 >> 4) | h1) as f32 - dm1) * x[xb + 32];
        let b1 = w[o + 80 + p];
        let h2 = (((qh >> 2) & 1) << 4) as u8;
        let h3 = (((qh >> 3) & 1) << 4) as u8;
        acc += (ds2 * ((b1 & 15) | h2) as f32 - dm2) * x[xb + 64];
        acc += (ds3 * ((b1 >> 4) | h3) as f32 - dm3) * x[xb + 96];
        let b2 = w[o + 112 + p];
        let h4 = (((qh >> 4) & 1) << 4) as u8;
        let h5 = (((qh >> 5) & 1) << 4) as u8;
        acc += (ds4 * ((b2 & 15) | h4) as f32 - dm4) * x[xb + 128];
        acc += (ds5 * ((b2 >> 4) | h5) as f32 - dm5) * x[xb + 160];
        let b3 = w[o + 144 + p];
        let h6 = (((qh >> 6) & 1) << 4) as u8;
        let h7 = (((qh >> 7) & 1) << 4) as u8;
        acc += (ds6 * ((b3 & 15) | h6) as f32 - dm6) * x[xb + 192];
        acc += (ds7 * ((b3 >> 4) | h7) as f32 - dm7) * x[xb + 224];
        sb += 1;
    }
    acc
}

/// Row dot for Q6_K (256 elements, 210 bytes per super-block: 128 low-nibble
/// bytes, 32 bytes holding the top two bits of each 4-bit pair, 16 signed
/// scales, one f16 d). Element `128n + 32m + p` comes from `ql` bytes `64n + p`
/// (m even) or `64n + 32 + p` (m odd) and the `h` bit pair `128 + 32n + p`.
#[device]
fn q6k_row_dot(w: &[u8], off: usize, x: &[f32], p: usize, nsb: usize) -> f32 {
    let mut acc = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        let o = off + sb * 210;
        let d = f16_bits_to_f32(read_u16_le(w, o + 208));
        let mut t = 0;
        while t < 8 {
            let n = t / 4;
            let m = t % 4;
            let a = w[o + 64 * n + p];
            let c = w[o + 64 * n + 32 + p];
            let h = w[o + 128 + 32 * n + p];
            let raw = if m == 0 {
                (a & 15) | ((h & 3) << 4)
            } else if m == 1 {
                (c & 15) | (((h >> 2) & 3) << 4)
            } else if m == 2 {
                (a >> 4) | (((h >> 4) & 3) << 4)
            } else {
                (c >> 4) | (((h >> 6) & 3) << 4)
            };
            let q = (raw as i32) - 32;
            let s = 8 * n + (p >> 4) + 2 * m;
            acc += (d * w[o + 192 + s] as i8 as f32) * q as f32 * x[sb * 256 + t * 32 + p];
            t += 1;
        }
        sb += 1;
    }
    acc
}

/// Row dot for IQ4_XS (256 elements, 136 bytes per super-block: f16 d, 16 sub
/// block high bits, 8 six-bit scale offsets, 128 nibbles indexed into the
/// codebook). Byte `16ib + (p & 15)` carries elements `32ib + p` (low nibble
/// for p < 16) and `32ib + p` (high nibble for p >= 16).
#[device]
fn iq4xs_row_dot(w: &[u8], off: usize, x: &[f32], p: usize, nsb: usize) -> f32 {
    let mut acc = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        let o = off + sb * 136;
        let d = f16_bits_to_f32(read_u16_le(w, o));
        let sh = read_u16_le(w, o + 2);
        let mut ib = 0;
        while ib < 8 {
            let ls = (((w[o + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) as i32)
                | ((((sh >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            let q = w[o + 8 + 16 * ib + (p & 15)];
            let n = if p < 16 {
                (q & 15) as usize
            } else {
                (q >> 4) as usize
            };
            acc += dl * KVALUES_IQ4NL[n] as f32 * x[sb * 256 + 32 * ib + p];
            ib += 1;
        }
        sb += 1;
    }
    acc
}

/// Q4_K row dot against four token activations at once. Same super-block
/// loop and per-token term order as `q4k_row_dot`; the weight decode is shared
/// across the four tokens.
#[device]
fn q4k_row_dot_t4(
    w: &[u8],
    off: usize,
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    p: usize,
    nsb: usize,
) -> (f32, f32, f32, f32) {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        let o = off + sb * 144;
        let d = f16_bits_to_f32(load_u16(w, o));
        let dmin = f16_bits_to_f32(load_u16(w, o + 2));
        let sw0 = load_u32(w, o + 4);
        let sw1 = load_u32(w, o + 8);
        let sw2 = load_u32(w, o + 12);
        let q0 = sw0 as u8;
        let q1 = (sw0 >> 8) as u8;
        let q2 = (sw0 >> 16) as u8;
        let q3 = (sw0 >> 24) as u8;
        let q4 = sw1 as u8;
        let q5 = (sw1 >> 8) as u8;
        let q6 = (sw1 >> 16) as u8;
        let q7 = (sw1 >> 24) as u8;
        let q8 = sw2 as u8;
        let q9 = (sw2 >> 8) as u8;
        let q10 = (sw2 >> 16) as u8;
        let q11 = (sw2 >> 24) as u8;
        let ds0 = d * (q0 & 63) as f32;
        let dm0 = dmin * (q4 & 63) as f32;
        let ds1 = d * (q1 & 63) as f32;
        let dm1 = dmin * (q5 & 63) as f32;
        let ds2 = d * (q2 & 63) as f32;
        let dm2 = dmin * (q6 & 63) as f32;
        let ds3 = d * (q3 & 63) as f32;
        let dm3 = dmin * (q7 & 63) as f32;
        let ds4 = d * ((q8 & 15) | ((q0 >> 6) << 4)) as f32;
        let dm4 = dmin * ((q8 >> 4) | ((q4 >> 6) << 4)) as f32;
        let ds5 = d * ((q9 & 15) | ((q1 >> 6) << 4)) as f32;
        let dm5 = dmin * ((q9 >> 4) | ((q5 >> 6) << 4)) as f32;
        let ds6 = d * ((q10 & 15) | ((q2 >> 6) << 4)) as f32;
        let dm6 = dmin * ((q10 >> 4) | ((q6 >> 6) << 4)) as f32;
        let ds7 = d * ((q11 & 15) | ((q3 >> 6) << 4)) as f32;
        let dm7 = dmin * ((q11 >> 4) | ((q7 >> 6) << 4)) as f32;
        let xb = sb * 256 + p;
        let b0 = w[o + 16 + p];
        let v0 = ds0 * (b0 & 15) as f32 - dm0;
        a0 += v0 * x0[xb];
        a1 += v0 * x1[xb];
        a2 += v0 * x2[xb];
        a3 += v0 * x3[xb];
        let v1 = ds1 * (b0 >> 4) as f32 - dm1;
        a0 += v1 * x0[xb + 32];
        a1 += v1 * x1[xb + 32];
        a2 += v1 * x2[xb + 32];
        a3 += v1 * x3[xb + 32];
        let b1 = w[o + 48 + p];
        let v2 = ds2 * (b1 & 15) as f32 - dm2;
        a0 += v2 * x0[xb + 64];
        a1 += v2 * x1[xb + 64];
        a2 += v2 * x2[xb + 64];
        a3 += v2 * x3[xb + 64];
        let v3 = ds3 * (b1 >> 4) as f32 - dm3;
        a0 += v3 * x0[xb + 96];
        a1 += v3 * x1[xb + 96];
        a2 += v3 * x2[xb + 96];
        a3 += v3 * x3[xb + 96];
        let b2 = w[o + 80 + p];
        let v4 = ds4 * (b2 & 15) as f32 - dm4;
        a0 += v4 * x0[xb + 128];
        a1 += v4 * x1[xb + 128];
        a2 += v4 * x2[xb + 128];
        a3 += v4 * x3[xb + 128];
        let v5 = ds5 * (b2 >> 4) as f32 - dm5;
        a0 += v5 * x0[xb + 160];
        a1 += v5 * x1[xb + 160];
        a2 += v5 * x2[xb + 160];
        a3 += v5 * x3[xb + 160];
        let b3 = w[o + 112 + p];
        let v6 = ds6 * (b3 & 15) as f32 - dm6;
        a0 += v6 * x0[xb + 192];
        a1 += v6 * x1[xb + 192];
        a2 += v6 * x2[xb + 192];
        a3 += v6 * x3[xb + 192];
        let v7 = ds7 * (b3 >> 4) as f32 - dm7;
        a0 += v7 * x0[xb + 224];
        a1 += v7 * x1[xb + 224];
        a2 += v7 * x2[xb + 224];
        a3 += v7 * x3[xb + 224];
        sb += 1;
    }
    (a0, a1, a2, a3)
}

/// Q5_K row dot against four token activations at once.
#[device]
fn q5k_row_dot_t4(
    w: &[u8],
    off: usize,
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    p: usize,
    nsb: usize,
) -> (f32, f32, f32, f32) {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        let o = off + sb * 176;
        let d = f16_bits_to_f32(load_u16(w, o));
        let dmin = f16_bits_to_f32(load_u16(w, o + 2));
        let qh = w[o + 16 + p];
        let sw0 = load_u32(w, o + 4);
        let sw1 = load_u32(w, o + 8);
        let sw2 = load_u32(w, o + 12);
        let q0 = sw0 as u8;
        let q1 = (sw0 >> 8) as u8;
        let q2 = (sw0 >> 16) as u8;
        let q3 = (sw0 >> 24) as u8;
        let q4 = sw1 as u8;
        let q5 = (sw1 >> 8) as u8;
        let q6 = (sw1 >> 16) as u8;
        let q7 = (sw1 >> 24) as u8;
        let q8 = sw2 as u8;
        let q9 = (sw2 >> 8) as u8;
        let q10 = (sw2 >> 16) as u8;
        let q11 = (sw2 >> 24) as u8;
        let ds0 = d * (q0 & 63) as f32;
        let dm0 = dmin * (q4 & 63) as f32;
        let ds1 = d * (q1 & 63) as f32;
        let dm1 = dmin * (q5 & 63) as f32;
        let ds2 = d * (q2 & 63) as f32;
        let dm2 = dmin * (q6 & 63) as f32;
        let ds3 = d * (q3 & 63) as f32;
        let dm3 = dmin * (q7 & 63) as f32;
        let ds4 = d * ((q8 & 15) | ((q0 >> 6) << 4)) as f32;
        let dm4 = dmin * ((q8 >> 4) | ((q4 >> 6) << 4)) as f32;
        let ds5 = d * ((q9 & 15) | ((q1 >> 6) << 4)) as f32;
        let dm5 = dmin * ((q9 >> 4) | ((q5 >> 6) << 4)) as f32;
        let ds6 = d * ((q10 & 15) | ((q2 >> 6) << 4)) as f32;
        let dm6 = dmin * ((q10 >> 4) | ((q6 >> 6) << 4)) as f32;
        let ds7 = d * ((q11 & 15) | ((q3 >> 6) << 4)) as f32;
        let dm7 = dmin * ((q11 >> 4) | ((q7 >> 6) << 4)) as f32;
        let xb = sb * 256 + p;
        let b0 = w[o + 48 + p];
        let h0 = ((qh & 1) << 4) as u8;
        let h1 = (((qh >> 1) & 1) << 4) as u8;
        let v0 = ds0 * ((b0 & 15) | h0) as f32 - dm0;
        a0 += v0 * x0[xb];
        a1 += v0 * x1[xb];
        a2 += v0 * x2[xb];
        a3 += v0 * x3[xb];
        let v1 = ds1 * ((b0 >> 4) | h1) as f32 - dm1;
        a0 += v1 * x0[xb + 32];
        a1 += v1 * x1[xb + 32];
        a2 += v1 * x2[xb + 32];
        a3 += v1 * x3[xb + 32];
        let b1 = w[o + 80 + p];
        let h2 = (((qh >> 2) & 1) << 4) as u8;
        let h3 = (((qh >> 3) & 1) << 4) as u8;
        let v2 = ds2 * ((b1 & 15) | h2) as f32 - dm2;
        a0 += v2 * x0[xb + 64];
        a1 += v2 * x1[xb + 64];
        a2 += v2 * x2[xb + 64];
        a3 += v2 * x3[xb + 64];
        let v3 = ds3 * ((b1 >> 4) | h3) as f32 - dm3;
        a0 += v3 * x0[xb + 96];
        a1 += v3 * x1[xb + 96];
        a2 += v3 * x2[xb + 96];
        a3 += v3 * x3[xb + 96];
        let b2 = w[o + 112 + p];
        let h4 = (((qh >> 4) & 1) << 4) as u8;
        let h5 = (((qh >> 5) & 1) << 4) as u8;
        let v4 = ds4 * ((b2 & 15) | h4) as f32 - dm4;
        a0 += v4 * x0[xb + 128];
        a1 += v4 * x1[xb + 128];
        a2 += v4 * x2[xb + 128];
        a3 += v4 * x3[xb + 128];
        let v5 = ds5 * ((b2 >> 4) | h5) as f32 - dm5;
        a0 += v5 * x0[xb + 160];
        a1 += v5 * x1[xb + 160];
        a2 += v5 * x2[xb + 160];
        a3 += v5 * x3[xb + 160];
        let b3 = w[o + 144 + p];
        let h6 = (((qh >> 6) & 1) << 4) as u8;
        let h7 = (((qh >> 7) & 1) << 4) as u8;
        let v6 = ds6 * ((b3 & 15) | h6) as f32 - dm6;
        a0 += v6 * x0[xb + 192];
        a1 += v6 * x1[xb + 192];
        a2 += v6 * x2[xb + 192];
        a3 += v6 * x3[xb + 192];
        let v7 = ds7 * ((b3 >> 4) | h7) as f32 - dm7;
        a0 += v7 * x0[xb + 224];
        a1 += v7 * x1[xb + 224];
        a2 += v7 * x2[xb + 224];
        a3 += v7 * x3[xb + 224];
        sb += 1;
    }
    (a0, a1, a2, a3)
}

/// Q6_K row dot against four token activations at once.
#[device]
fn q6k_row_dot_t4(
    w: &[u8],
    off: usize,
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    p: usize,
    nsb: usize,
) -> (f32, f32, f32, f32) {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        let o = off + sb * 210;
        let d = f16_bits_to_f32(read_u16_le(w, o + 208));
        let mut t = 0;
        while t < 8 {
            let n = t / 4;
            let m = t % 4;
            let a = w[o + 64 * n + p];
            let c = w[o + 64 * n + 32 + p];
            let h = w[o + 128 + 32 * n + p];
            let raw = if m == 0 {
                (a & 15) | ((h & 3) << 4)
            } else if m == 1 {
                (c & 15) | (((h >> 2) & 3) << 4)
            } else if m == 2 {
                (a >> 4) | (((h >> 4) & 3) << 4)
            } else {
                (c >> 4) | (((h >> 6) & 3) << 4)
            };
            let q = (raw as i32) - 32;
            let s = 8 * n + (p >> 4) + 2 * m;
            let v = (d * w[o + 192 + s] as i8 as f32) * q as f32;
            let xb = sb * 256 + t * 32 + p;
            a0 += v * x0[xb];
            a1 += v * x1[xb];
            a2 += v * x2[xb];
            a3 += v * x3[xb];
            t += 1;
        }
        sb += 1;
    }
    (a0, a1, a2, a3)
}

/// IQ4_XS row dot against four token activations at once.
#[device]
fn iq4xs_row_dot_t4(
    w: &[u8],
    off: usize,
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    p: usize,
    nsb: usize,
) -> (f32, f32, f32, f32) {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        let o = off + sb * 136;
        let d = f16_bits_to_f32(read_u16_le(w, o));
        let sh = read_u16_le(w, o + 2);
        let mut ib = 0;
        while ib < 8 {
            let ls = (((w[o + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) as i32)
                | ((((sh >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            let q = w[o + 8 + 16 * ib + (p & 15)];
            let n = if p < 16 {
                (q & 15) as usize
            } else {
                (q >> 4) as usize
            };
            let v = dl * KVALUES_IQ4NL[n] as f32;
            let xb = sb * 256 + 32 * ib + p;
            a0 += v * x0[xb];
            a1 += v * x1[xb];
            a2 += v * x2[xb];
            a3 += v * x3[xb];
            ib += 1;
        }
        sb += 1;
    }
    (a0, a1, a2, a3)
}

/// Fused gate+up+silu for all experts of one MoE layer (Q4_K variant).
/// qwen4exp geometry: n_embd = 2048 (8 super-blocks per row), n_ff_exp = 512
/// output rows per expert, n_expert_used = 8.
/// `table[(layer * 8 + e) * 3 + {0,1}]` holds the gate/up base pointers for
/// selection slot `e`; the kernels deref them (device-side indirection).
/// Block = 256 threads = 8 rows, one warp per row; grid = 8 * 512 / 8 = 512.
/// Output `act[e * 512 + row] = silu(gate) * up`.
#[kernel]
pub fn moe_gateup_silu_q4k(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    x: &[f32],
    act: &mut [f32],
) {
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 144;

    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;

    let expert = blk / BPE;
    let row = (blk % BPE) * RPB + tid / 32;

    // `sel` is the whole per-layer selection array; this layer's k ids start at
    // `layer * 8`. The slot table is indexed by *expert id*, not selection
    // position: the kernel resolves the pointer itself, so a cache hit needs no
    // host work.
    let eid = sel[layer as usize * 8 + expert] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    // a zero entry means the host gave up on this layer (wait budget expired or
    // the token was cancelled): contribute nothing and let the host report the
    // failure instead of dereferencing a null address
    if table[tbase] == 0 {
        return;
    }
    // SAFETY: the table holds valid device pointers to resident expert blobs;
    // BLOB is the exact Q4_K gate/up size for this geometry.
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };

    let ro = row * SB * 144;
    let pg = warp::reduce_sum_f32(q4k_row_dot(w, ro, x, lane, SB));
    let pu = warp::reduce_sum_f32(q4k_row_dot(u, ro, x, lane, SB));

    if lane == 0 {
        let o = expert * ROWS + row;
        // silu(pg) * pu, matching silu_mul's exact expression
        act[o] = pg * (1.0 / (1.0 + (-pg).exp())) * pu;
    }
}

/// Fused gate+up+silu, IQ4_XS variant (layers 0-7). Geometry as in
/// `moe_gateup_silu_q4k`; super-blocks are 136 bytes.
#[kernel]
pub fn moe_gateup_silu_iq4xs(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    x: &[f32],
    act: &mut [f32],
) {
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 136;

    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;

    let expert = blk / BPE;
    let row = (blk % BPE) * RPB + tid / 32;

    // `sel` is the whole per-layer selection array; this layer's k ids start at
    // `layer * 8`. The slot table is indexed by *expert id*, not selection
    // position: the kernel resolves the pointer itself, so a cache hit needs no
    // host work.
    let eid = sel[layer as usize * 8 + expert] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    // SAFETY: table holds valid device pointers; BLOB is the IQ4_XS gate/up size
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };

    let ro = row * SB * 136;
    let pg = warp::reduce_sum_f32(iq4xs_row_dot(w, ro, x, lane, SB));
    let pu = warp::reduce_sum_f32(iq4xs_row_dot(u, ro, x, lane, SB));

    if lane == 0 {
        let o = expert * ROWS + row;
        act[o] = pg * (1.0 / (1.0 + (-pg).exp())) * pu;
    }
}

/// Fused gate+up+silu, Q5_K variant (layers 32-39). Geometry as in
/// `moe_gateup_silu_q4k`; super-blocks are 176 bytes.
#[kernel]
pub fn moe_gateup_silu_q5k(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    x: &[f32],
    act: &mut [f32],
) {
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 176;

    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;

    let expert = blk / BPE;
    let row = (blk % BPE) * RPB + tid / 32;

    // `sel` is the whole per-layer selection array; this layer's k ids start at
    // `layer * 8`. The slot table is indexed by *expert id*, not selection
    // position: the kernel resolves the pointer itself, so a cache hit needs no
    // host work.
    let eid = sel[layer as usize * 8 + expert] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    // SAFETY: table holds valid device pointers; BLOB is the Q5_K gate/up size
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };

    let ro = row * SB * 176;
    let pg = warp::reduce_sum_f32(q5k_row_dot(w, ro, x, lane, SB));
    let pu = warp::reduce_sum_f32(q5k_row_dot(u, ro, x, lane, SB));

    if lane == 0 {
        let o = expert * ROWS + row;
        act[o] = pg * (1.0 / (1.0 + (-pg).exp())) * pu;
    }
}

/// Fused down-proj for all experts of one MoE layer (Q5_K variant), writing
/// straight into the contribs slot. Geometry: input n_ff_exp = 512 (2
/// super-blocks per row), output n_embd = 2048 rows per expert, 8 experts.
/// Block = 256 threads = 8 rows, one warp per row; grid = 8 * 2048 / 8 = 2048.
/// `act` holds all experts' activations ([8 * 512]); expert `e` reads
/// `act[e * 512 ..]` and writes `contribs[e * 2048 + row]`.
#[kernel]
pub fn moe_down_q5k(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    act: &[f32],
    contribs: &mut [f32],
) {
    const SB: usize = 2;
    const ROWS: usize = 2048;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 176;
    const NIN: usize = SB * 256;

    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;

    let expert = blk / BPE;
    let row = (blk % BPE) * RPB + tid / 32;

    // `sel` is the whole per-layer selection array; this layer's k ids start at
    // `layer * 8`. The slot table is indexed by *expert id*, not selection
    // position: the kernel resolves the pointer itself, so a cache hit needs no
    // host work.
    let eid = sel[layer as usize * 8 + expert] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    // SAFETY: table holds a valid device pointer; BLOB is the Q5_K down size
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, BLOB) };
    // SAFETY: the launcher guarantees act.len() >= 8 * 512
    let xa = &act[expert * NIN..expert * NIN + NIN];

    let pd = warp::reduce_sum_f32(q5k_row_dot(w, row * SB * 176, xa, lane, SB));
    if lane == 0 {
        contribs[expert * ROWS + row] = pd;
    }
}

/// Fused down-proj for all experts of one MoE layer (Q6_K variant, layers
/// 32-39). Geometry as in `moe_down_q5k`; super-blocks are 210 bytes.
#[kernel]
pub fn moe_down_q6k(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    act: &[f32],
    contribs: &mut [f32],
) {
    const SB: usize = 2;
    const ROWS: usize = 2048;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 210;
    const NIN: usize = SB * 256;

    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;

    let expert = blk / BPE;
    let row = (blk % BPE) * RPB + tid / 32;

    // `sel` is the whole per-layer selection array; this layer's k ids start at
    // `layer * 8`. The slot table is indexed by *expert id*, not selection
    // position: the kernel resolves the pointer itself, so a cache hit needs no
    // host work.
    let eid = sel[layer as usize * 8 + expert] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    // SAFETY: table holds a valid device pointer; BLOB is the Q6_K down size
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, BLOB) };
    // SAFETY: the launcher guarantees act.len() >= 8 * 512
    let xa = &act[expert * NIN..expert * NIN + NIN];

    let pd = warp::reduce_sum_f32(q6k_row_dot(w, row * SB * 210, xa, lane, SB));
    if lane == 0 {
        contribs[expert * ROWS + row] = pd;
    }
}

/// In-place `x[i] = silu(x[i]) * y[i]` (the gate/up activation), one thread
/// per element.
#[kernel]
pub fn silu_mul(x: &mut [f32], y: &[f32]) {
    let i = thread::index_1d().get();
    if i < x.len() && i < y.len() {
        // SAFETY: bounds checked
        let xi = unsafe { x[i] };
        // SAFETY: bounds checked
        let v = xi * (1.0 / (1.0 + (-xi).exp())) * unsafe { y[i] };
        // SAFETY: bounds checked
        unsafe { x[i] = v };
    }
}

/// `out[0] = dot(a[0..n], b[0..n])`, one block, n <= 65536 (shared-expert
/// gate). CPU accumulates sequentially; the block reduce differs in order
/// (within the differential-test tolerance).
#[kernel]
pub fn vec_dot(a: &[f32], b: &[f32], out: &mut [f32], n: u32) {
    let tid = thread::index_1d().get() % 256;
    let n = n as usize;
    let mut acc = 0.0f32;
    let mut i = tid;
    while i < n {
        // SAFETY: i < n; a/b have n elements
        acc += unsafe { a[i] } * unsafe { b[i] };
        i += 256;
    }
    let sum = block_sum_256(acc);
    if tid == 0 {
        // SAFETY: out has 1 element
        unsafe { out[0] = sum };
    }
}

/// `out[j] = sum_ei contribs[ei * n + j] * weights[ei]`, summed in top-k
/// slot order (matching the CPU's sequential accumulation). One thread per
/// output element.
#[allow(clippy::too_many_arguments)] // ABI wrapper
#[kernel]
pub fn weighted_add(out: &mut [f32], contribs: &[f32], weights: &[f32], n_sel: u32, n: u32) {
    let j = thread::index_1d().get();
    if j < n as usize {
        let mut acc = 0.0f32;
        let mut ei = 0;
        while ei < n_sel as usize {
            // SAFETY: j < n; contribs has n_sel*n; weights has n_sel
            acc += unsafe { contribs[ei * n as usize + j] } * unsafe { weights[ei] };
            ei += 1;
        }
        // SAFETY: j < n = out length
        out[j] = acc;
    }
}

/// `out[j] += sh[j] * sigmoid(shgate[0])` (shared-expert tail). One thread
/// per element.
#[kernel]
pub fn shared_add(out: &mut [f32], sh: &[f32], shgate: &[f32]) {
    let j = thread::index_1d().get();
    if j < out.len() && j < sh.len() && !shgate.is_empty() {
        // SAFETY: bounds checked
        let g = 1.0 / (1.0 + (-unsafe { shgate[0] }).exp());
        // SAFETY: bounds checked
        unsafe { out[j] = unsafe { out[j] } + unsafe { sh[j] } * g };
    }
}

// ---- hyper-connection (HC) mixers ------------------------------------------------

/// Grouped rms-norm + gamma over the HC streams: one block (256 threads) per
/// stream c; `xn[c*n + e] = res[c*n + e] * rms_scale(res[c*n..]) * gamma[c*n
/// + e]`. n = 2048 (8 elements per thread). Mirrors the grouped-norm section
/// of the CPU `hc_mix` / `hc_mix_final`.
#[kernel]
pub fn hc_grouped_norm(
    res: &[f32],
    gamma: &[f32],
    xn: &mut [f32],
    n: u32,
    hc_count: u32,
    eps: f32,
) {
    let gid = thread::index_1d().get();
    let c = (gid / 256) as u32;
    let tid = gid % 256;
    if c < hc_count {
        let n = n as usize;
        let base = c as usize * n;
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < n {
            // SAFETY: base + i < (c+1)*n <= res length
            let v = unsafe { res[base + i] };
            acc += v * v;
            i += 256;
        }
        let sum = block_sum_256(acc);
        let scale = 1.0 / ((sum / n as f32) + eps).sqrt();
        i = tid;
        while i < n {
            // SAFETY: bounds as above
            unsafe {
                xn[base + i] = res[base + i] * scale * gamma[base + i];
            }
            i += 256;
        }
    }
}

/// In-place `x[i] = silu(x[i] * scale)` (the HC down-projection activation).
#[kernel]
pub fn silu_scaled(x: &mut [f32], scale: f32) {
    let i = thread::index_1d().get();
    if i < x.len() {
        // SAFETY: bounds checked
        let v = unsafe { x[i] } * scale;
        // SAFETY: bounds checked
        unsafe { x[i] = v * (1.0 / (1.0 + (-v).exp())) };
    }
}

/// `mixed[e] = (sum_c xn[c*n + e] * sigmoid(gate[c*n + e])) * inv_hc`, one
/// thread per embedding element.
#[kernel]
pub fn hc_mix_mean(
    xn: &[f32],
    gate: &[f32],
    mixed: &mut [f32],
    n: u32,
    hc_count: u32,
    inv_hc: f32,
) {
    let e = thread::index_1d().get();
    if e < n as usize {
        let n = n as usize;
        let mut s = 0.0f32;
        let mut c = 0;
        while c < hc_count as usize {
            // SAFETY: c*n + e < hc_count*n = buffer length
            let g = unsafe { gate[c * n + e] };
            // SAFETY: as above
            s += unsafe { xn[c * n + e] } * (1.0 / (1.0 + (-g).exp()));
            c += 1;
        }
        // SAFETY: e < n = mixed length
        unsafe { mixed[e] = s * inv_hc };
    }
}

/// HC combine: `res[c*n + e] += block_out[e] * 2*sigmoid(inject[c] * inv_hc)`.
/// One thread per (stream, element).
#[kernel]
pub fn hc_combine(
    res: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    n: u32,
    hc_count: u32,
    inv_hc: f32,
) {
    let i = thread::index_1d().get();
    let total = hc_count as usize * n as usize;
    if i < total {
        let n = n as usize;
        let c = i / n;
        let e = i % n;
        // SAFETY: c < hc_count (i < total); e < n
        let w = 2.0 * (1.0 / (1.0 + (-unsafe { inject[c] } * inv_hc).exp()));
        // SAFETY: e < n = block_out length
        let bo = unsafe { block_out[e] };
        // SAFETY: i < total = res length
        unsafe { res[i] = unsafe { res[i] } + bo * w };
    }
}

// ---- embedding / PLE -------------------------------------------------------------

/// Q5_K row dequant: `out[b*256 + e] = dequant(block b of w, e)` for
/// `n_blocks` super-blocks (one block of 256 threads per row; thread t
/// handles elements 64g+l and 64g+32+l of super-block g = t/64, l = t%32).
/// Mirrors dequant.rs `dequant_q5_k` element mapping exactly.
#[kernel]
pub fn q5k_dequant_row(w: &[u8], out: &mut [f32], state: &[u32], n_blocks: u32) {
    let tid = thread::index_1d().get() % 256;
    let g = (tid / 64) as usize; // super-block group 0..3
    let l = tid % 64; // 0..63; lo at l, hi at l%32 within the group
    let l = l % 32;
    let nb = n_blocks as usize;
    let row_off_blocks = state[DS_TOK] as usize * nb;
    if nb == 0 || (row_off_blocks + nb) * 176 > w.len() || nb * 256 > out.len() {
        return;
    }
    let mut b = 0;
    while b < nb {
        let off = (row_off_blocks + b) * 176;
        let d = f16_bits_to_f32(read_u16_le(w, off));
        let dmin = f16_bits_to_f32(read_u16_le(w, off + 2));
        let (sc0, m0) = get_scale_min_k4(2 * g, w, off + 4);
        let (sc1, m1) = get_scale_min_k4(2 * g + 1, w, off + 4);
        let d0 = d * sc0 as f32;
        let n0 = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let n1 = dmin * m1 as f32;
        let byte = unsafe { w[off + 48 + 32 * g + l] };
        let qh = unsafe { w[off + 16 + l] };
        let q0 = ((byte & 15) as i32) | ((((qh >> (2 * g)) & 1) as i32) << 4);
        let q1 = ((byte >> 4) as i32) | ((((qh >> (2 * g + 1)) & 1) as i32) << 4);
        // SAFETY: b < n_blocks; out covers n_blocks*256 elements
        unsafe {
            out[b * 256 + 64 * g + l] = d0 * q0 as f32 - n0;
            out[b * 256 + 64 * g + 32 + l] = d1 * q1 as f32 - n1;
        }
        b += 1;
    }
}

/// PLE gating: per stream c, `s = dot(key[c], query[c]) * inv_sqrt`, signed
/// sqrt magnitude, `gate = sigmoid(sgn*mag)`, `gated[c*n+i] = value[i]*gate`.
/// One block (256 threads) per stream; n = 2048 (8 elements per thread).
#[kernel]
pub fn ple_gate(
    key: &[f32],
    query: &[f32],
    value: &[f32],
    gated: &mut [f32],
    n: u32,
    hc_count: u32,
    inv_sqrt: f32,
) {
    static mut G: SharedArray<f32, 1> = SharedArray::UNINIT;
    let gid = thread::index_1d().get();
    let c = (gid / 256) as u32;
    let tid = gid % 256;
    if c < hc_count {
        let n = n as usize;
        let base = c as usize * n;
        let mut s = 0.0f32;
        let mut i = tid;
        while i < n {
            // SAFETY: base + i < (c+1)*n
            s += unsafe { key[base + i] } * unsafe { query[base + i] };
            i += 256;
        }
        let s = block_sum_256(s) * inv_sqrt;
        if tid == 0 {
            let mag = if s.abs() > 1e-6 {
                s.abs().sqrt()
            } else {
                (1e-6f32).sqrt()
            };
            let sgn = if s > 0.0 {
                1.0
            } else if s < 0.0 {
                -1.0
            } else {
                0.0
            };
            // SAFETY: single writer; barrier below
            unsafe { G[0] = 1.0 / (1.0 + (-sgn * mag).exp()) };
        }
        thread::sync_threads();
        let gate = unsafe { G[0] };
        let mut i = tid;
        while i < n {
            // SAFETY: bounds as above; value has n elements
            unsafe { gated[base + i] = value[i] * gate };
            i += 256;
        }
    }
}

/// Batched PLE gate: one block per (token, hc group). Same arithmetic as
/// `ple_gate` per token/group, writing `gated[token][hc][n]`.
#[kernel]
pub fn ple_gate_batch(
    key: &[f32],
    query: &[f32],
    value: &[f32],
    gated: &mut [f32],
    n: u32,
    hc_count: u32,
    inv_sqrt: f32,
    bt: u32,
) {
    static mut G: SharedArray<f32, 1> = SharedArray::UNINIT;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let hc = hc_count as usize;
    let t = blk / hc;
    let c = blk % hc;
    if t >= bt as usize {
        return;
    }
    let n = n as usize;
    let base = (t * hc + c) * n;
    let mut s = 0.0f32;
    let mut i = tid;
    while i < n {
        s += unsafe { key[base + i] } * unsafe { query[base + i] };
        i += 256;
    }
    let s = block_sum_256(s) * inv_sqrt;
    if tid == 0 {
        let mag = if s.abs() > 1e-6 {
            s.abs().sqrt()
        } else {
            (1e-6f32).sqrt()
        };
        let sgn = if s > 0.0 {
            1.0
        } else if s < 0.0 {
            -1.0
        } else {
            0.0
        };
        unsafe { G[0] = 1.0 / (1.0 + (-sgn * mag).exp()) };
    }
    thread::sync_threads();
    let gate = unsafe { G[0] };
    let vbase = t * n;
    i = tid;
    while i < n {
        unsafe {
            gated[base + i] = value[vbase + i] * gate;
        }
        i += 256;
    }
}

/// Batched PLE conv + silu + residual inject across a token tile: one thread
/// per channel walks the tile in order, carrying the history in registers and
/// writing the final history back once. Same per-token arithmetic as `ple_conv`.
#[kernel]
pub fn ple_conv_batch(
    gn: &[f32],
    hist: &mut [f32],
    w: &[f32],
    conv_out: &mut [f32],
    res: &mut [f32],
    gated: &[f32],
    ch: u32,
    hist_rows: u32,
    dil: u32,
    kern: u32,
    bt: u32,
) {
    let c = thread::index_1d().get();
    if c < ch as usize {
        let ch = ch as usize;
        let hist_rows = hist_rows as usize;
        let mut hv = [0.0f32; 16];
        let mut i = 0;
        while i < hist_rows {
            hv[i] = unsafe { hist[i * ch + c] };
            i += 1;
        }
        let mut p = 0usize;
        while p < bt as usize {
            let off = p * ch + c;
            let gn_v = unsafe { gn[off] };
            let mut acc = 0.0f32;
            let mut k = 0;
            while k < kern as usize {
                let back = (kern as usize - 1 - k) * dil as usize;
                let wk = unsafe { w[k * ch + c] };
                let v = if back == 0 {
                    gn_v
                } else {
                    hv[hist_rows - back]
                };
                acc += wk * v;
                k += 1;
            }
            let co = acc * (1.0 / (1.0 + (-acc).exp()));
            // Store the convolution output just like `ple_conv`; besides matching
            // its outputs this keeps the multiply separate from the residual add
            // (no FMA contraction), preserving bit-exact parity with `ple_conv`.
            unsafe {
                conv_out[c] = co;
            }
            i = 0;
            while i < hist_rows - 1 {
                hv[i] = hv[i + 1];
                i += 1;
            }
            hv[hist_rows - 1] = gn_v;
            unsafe {
                res[off] = res[off] + gated[off] + co;
            }
            p += 1;
        }
        i = 0;
        while i < hist_rows {
            unsafe { hist[i * ch + c] = hv[i] };
            i += 1;
        }
    }
}

/// PLE dilated causal depthwise conv + silu, fused with the history shift
/// and the residual inject: `res[c] += gated[c] + conv_out[c]`. One thread
/// per channel; the thread loads all of its channel's history rows into
/// registers first, so the in-place shift is race-free by column ownership
/// (same pattern as gdn_conv). Tap k reads (kern-1-k)*dil rows back (gn when
/// zero). hist_rows must be <= 16.
#[kernel]
pub fn ple_conv(
    gn: &[f32],
    hist: &mut [f32],
    w: &[f32],
    conv_out: &mut [f32],
    res: &mut [f32],
    gated: &[f32],
    ch: u32,
    hist_rows: u32,
    dil: u32,
    kern: u32,
) {
    let c = thread::index_1d().get();
    if c < ch as usize {
        let ch = ch as usize;
        let hist_rows = hist_rows as usize;
        let mut hv = [0.0f32; 16];
        let mut i = 0;
        while i < hist_rows {
            // SAFETY: c < ch; hist has hist_rows*ch elements
            hv[i] = unsafe { hist[i * ch + c] };
            i += 1;
        }
        let gn_v = unsafe { gn[c] };
        let mut acc = 0.0f32;
        let mut k = 0;
        while k < kern as usize {
            let back = (kern as usize - 1 - k) * dil as usize;
            // SAFETY: k < kern <= 16; w is [kern][ch]
            let wk = unsafe { w[k * ch + c] };
            let v = if back == 0 {
                gn_v
            } else {
                // SAFETY: hist_rows - back in 0..hist_rows (tap geometry)
                hv[hist_rows - back]
            };
            acc += wk * v;
            k += 1;
        }
        let x = acc;
        let co = x * (1.0 / (1.0 + (-x).exp()));
        // SAFETY: c < ch = conv_out length
        conv_out[c] = co;
        // shift: hist' = [hist[1..], gn]
        i = 0;
        while i < hist_rows - 1 {
            // SAFETY: column ownership; i+1 < hist_rows
            unsafe { hist[i * ch + c] = hv[i + 1] };
            i += 1;
        }
        // SAFETY: last row index < hist_rows*ch
        unsafe { hist[(hist_rows - 1) * ch + c] = gn_v };
        // inject: res[c] += gated[c] + conv_out[c]
        // SAFETY: c < ch = res/gated length
        unsafe { res[c] = unsafe { res[c] } + unsafe { gated[c] } + co };
    }
}

// ---- forward-pass glue ------------------------------------------------------------

/// Broadcast one embedding row into the HC streams: `res[c*n + i] = x[i]`
/// (the wide residual starts with identical streams). One thread per element.
#[kernel]
pub fn hc_bcast(x: &[f32], res: &mut [f32], n: u32, hc_count: u32) {
    let i = thread::index_1d().get();
    let total = hc_count as usize * n as usize;
    if i < total {
        // SAFETY: i < total; x has n elements
        let v = unsafe { x[i % n as usize] };
        // SAFETY: i < total = res length
        unsafe { res[i] = v };
    }
}

// ---- batched prefill (P11) ------------------------------------------------------
//
// Per-row copies of the decode kernels with an explicit batch size `bt`
// (never derived from slice len: the host scratch holds `cap_b` rows and the
// last chunk is usually shorter). Each preserves the single-token kernel's
// per-(token, row/element) accumulation order.

/// Batched Q8_0 gemv: `out[t*rows + r] = dot(dequant(w[r,:]), x[t,:])`.
/// Same arithmetic per (t, r) as `q8_gemv` (same two-blocks-per-step lane
/// mapping, block order, `seg` split and shared-memory fold order).
///
/// Shape: a warp computes R = 4 output rows for a tile of TILE = 8 tokens, so
/// one x load (F32x2) feeds 4 weight rows and each weight load is reused
/// across 8 tokens. Blocks are row-group-major so all token tiles of a row
/// group run concurrently and share the weight lines in L2. The hot path has
/// no per-row/per-token branches (guarded loads inside the row loop serialized
/// the memory latency per row).
#[kernel]
pub fn q8_gemm(w: &[u8], x: &[f32], out: &mut [f32], nb: u32, rows: u32, bt: u32, seg: u32) {
    const TILE: usize = 8;
    const R: usize = 4;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let wb = (gid / 32) as usize % 8;
    let lane = (gid % 32) as usize;
    let seg = seg.max(1).min(8) as usize;
    let gpb = 8 / seg;
    let rows = rows as usize;
    let bt = bt as usize;
    let nb = nb as usize;
    let ntiles = (bt + TILE - 1) / TILE;
    let rpb = gpb * R;
    let bpt = (rows + rpb - 1) / rpb;
    let rg = blk / ntiles;
    if rg >= bpt {
        return;
    }
    let tile = blk % ntiles;
    let grp = wb / seg;
    let part = wb % seg;
    let row0 = rg * rpb + grp * R;
    let b0 = tile * TILE;
    let ntok = if b0 < bt { (bt - b0).min(TILE) } else { 0 };
    let per = (nb + seg - 1) / seg;
    let lo = part * per;
    let hi = (lo + per).min(nb);
    let nfull = if lo < hi { (hi - lo) / 2 } else { 0 };
    let nsteps = per / 2;
    let g = lane / 16;
    let j = lane % 16;
    let rstride = nb * 34;
    let mut a_0_0 = 0.0f32;
    let mut a_0_1 = 0.0f32;
    let mut a_0_2 = 0.0f32;
    let mut a_0_3 = 0.0f32;
    let mut a_0_4 = 0.0f32;
    let mut a_0_5 = 0.0f32;
    let mut a_0_6 = 0.0f32;
    let mut a_0_7 = 0.0f32;
    let mut a_1_0 = 0.0f32;
    let mut a_1_1 = 0.0f32;
    let mut a_1_2 = 0.0f32;
    let mut a_1_3 = 0.0f32;
    let mut a_1_4 = 0.0f32;
    let mut a_1_5 = 0.0f32;
    let mut a_1_6 = 0.0f32;
    let mut a_1_7 = 0.0f32;
    let mut a_2_0 = 0.0f32;
    let mut a_2_1 = 0.0f32;
    let mut a_2_2 = 0.0f32;
    let mut a_2_3 = 0.0f32;
    let mut a_2_4 = 0.0f32;
    let mut a_2_5 = 0.0f32;
    let mut a_2_6 = 0.0f32;
    let mut a_2_7 = 0.0f32;
    let mut a_3_0 = 0.0f32;
    let mut a_3_1 = 0.0f32;
    let mut a_3_2 = 0.0f32;
    let mut a_3_3 = 0.0f32;
    let mut a_3_4 = 0.0f32;
    let mut a_3_5 = 0.0f32;
    let mut a_3_6 = 0.0f32;
    let mut a_3_7 = 0.0f32;
    // SAFETY: x is a device allocation (256-byte aligned) with bt*nb*32 floats
    let xv = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const F32x2, bt * nb * 16) };
    if ntok == TILE && row0 + R <= rows {
        // fast path: full tile and full row group, no guards inside the step
        let mut p = 0;
        while p < nsteps {
            if p < nfull {
                let b = lo + 2 * p + g;
                let xb = b * 16 + j;
                let x0 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                let x1 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                let x2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                let x3 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                let x4 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                let x5 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                let x6 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                let x7 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                let bbase = (row0 * nb + b) * 34;
                let o0 = bbase + 0 * rstride;
                let d0 = f16_bits_to_f32(load_u16(w, o0));
                let q0 = load_u16(w, o0 + 2 + 2 * j);
                let o1 = bbase + 1 * rstride;
                let d1 = f16_bits_to_f32(load_u16(w, o1));
                let q1 = load_u16(w, o1 + 2 + 2 * j);
                let o2 = bbase + 2 * rstride;
                let d2 = f16_bits_to_f32(load_u16(w, o2));
                let q2 = load_u16(w, o2 + 2 + 2 * j);
                let o3 = bbase + 3 * rstride;
                let d3 = f16_bits_to_f32(load_u16(w, o3));
                let q3 = load_u16(w, o3 + 2 + 2 * j);
                let q0_0 = (q0 & 0xff) as u8 as i8 as f32 * d0;
                let q0_1 = (q0 >> 8) as u8 as i8 as f32 * d0;
                let q1_0 = (q1 & 0xff) as u8 as i8 as f32 * d1;
                let q1_1 = (q1 >> 8) as u8 as i8 as f32 * d1;
                let q2_0 = (q2 & 0xff) as u8 as i8 as f32 * d2;
                let q2_1 = (q2 >> 8) as u8 as i8 as f32 * d2;
                let q3_0 = (q3 & 0xff) as u8 as i8 as f32 * d3;
                let q3_1 = (q3 >> 8) as u8 as i8 as f32 * d3;
                a_0_0 += q0_0 * x0[0];
                a_0_0 += q0_1 * x0[1];
                a_0_1 += q0_0 * x1[0];
                a_0_1 += q0_1 * x1[1];
                a_0_2 += q0_0 * x2[0];
                a_0_2 += q0_1 * x2[1];
                a_0_3 += q0_0 * x3[0];
                a_0_3 += q0_1 * x3[1];
                a_0_4 += q0_0 * x4[0];
                a_0_4 += q0_1 * x4[1];
                a_0_5 += q0_0 * x5[0];
                a_0_5 += q0_1 * x5[1];
                a_0_6 += q0_0 * x6[0];
                a_0_6 += q0_1 * x6[1];
                a_0_7 += q0_0 * x7[0];
                a_0_7 += q0_1 * x7[1];
                a_1_0 += q1_0 * x0[0];
                a_1_0 += q1_1 * x0[1];
                a_1_1 += q1_0 * x1[0];
                a_1_1 += q1_1 * x1[1];
                a_1_2 += q1_0 * x2[0];
                a_1_2 += q1_1 * x2[1];
                a_1_3 += q1_0 * x3[0];
                a_1_3 += q1_1 * x3[1];
                a_1_4 += q1_0 * x4[0];
                a_1_4 += q1_1 * x4[1];
                a_1_5 += q1_0 * x5[0];
                a_1_5 += q1_1 * x5[1];
                a_1_6 += q1_0 * x6[0];
                a_1_6 += q1_1 * x6[1];
                a_1_7 += q1_0 * x7[0];
                a_1_7 += q1_1 * x7[1];
                a_2_0 += q2_0 * x0[0];
                a_2_0 += q2_1 * x0[1];
                a_2_1 += q2_0 * x1[0];
                a_2_1 += q2_1 * x1[1];
                a_2_2 += q2_0 * x2[0];
                a_2_2 += q2_1 * x2[1];
                a_2_3 += q2_0 * x3[0];
                a_2_3 += q2_1 * x3[1];
                a_2_4 += q2_0 * x4[0];
                a_2_4 += q2_1 * x4[1];
                a_2_5 += q2_0 * x5[0];
                a_2_5 += q2_1 * x5[1];
                a_2_6 += q2_0 * x6[0];
                a_2_6 += q2_1 * x6[1];
                a_2_7 += q2_0 * x7[0];
                a_2_7 += q2_1 * x7[1];
                a_3_0 += q3_0 * x0[0];
                a_3_0 += q3_1 * x0[1];
                a_3_1 += q3_0 * x1[0];
                a_3_1 += q3_1 * x1[1];
                a_3_2 += q3_0 * x2[0];
                a_3_2 += q3_1 * x2[1];
                a_3_3 += q3_0 * x3[0];
                a_3_3 += q3_1 * x3[1];
                a_3_4 += q3_0 * x4[0];
                a_3_4 += q3_1 * x4[1];
                a_3_5 += q3_0 * x5[0];
                a_3_5 += q3_1 * x5[1];
                a_3_6 += q3_0 * x6[0];
                a_3_6 += q3_1 * x6[1];
                a_3_7 += q3_0 * x7[0];
                a_3_7 += q3_1 * x7[1];
            }
            p += 1;
        }
        // odd trailing block per part (lower half-warp only, as q8_gemv)
        if ((hi - lo) & 1) != 0 && g == 0 {
            let b = hi - 1;
            let xb = b * 16 + j;
            let xt0 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
            let xt1 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
            let xt2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
            let xt3 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
            let xt4 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
            let xt5 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
            let xt6 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
            let xt7 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
            let bbase = (row0 * nb + b) * 34;
            let ot0 = bbase + 0 * rstride;
            let dt0 = f16_bits_to_f32(load_u16(w, ot0));
            let qt0 = load_u16(w, ot0 + 2 + 2 * j);
            let qd0_0 = (qt0 & 0xff) as u8 as i8 as f32 * dt0;
            let qd0_1 = (qt0 >> 8) as u8 as i8 as f32 * dt0;
            let ot1 = bbase + 1 * rstride;
            let dt1 = f16_bits_to_f32(load_u16(w, ot1));
            let qt1 = load_u16(w, ot1 + 2 + 2 * j);
            let qd1_0 = (qt1 & 0xff) as u8 as i8 as f32 * dt1;
            let qd1_1 = (qt1 >> 8) as u8 as i8 as f32 * dt1;
            let ot2 = bbase + 2 * rstride;
            let dt2 = f16_bits_to_f32(load_u16(w, ot2));
            let qt2 = load_u16(w, ot2 + 2 + 2 * j);
            let qd2_0 = (qt2 & 0xff) as u8 as i8 as f32 * dt2;
            let qd2_1 = (qt2 >> 8) as u8 as i8 as f32 * dt2;
            let ot3 = bbase + 3 * rstride;
            let dt3 = f16_bits_to_f32(load_u16(w, ot3));
            let qt3 = load_u16(w, ot3 + 2 + 2 * j);
            let qd3_0 = (qt3 & 0xff) as u8 as i8 as f32 * dt3;
            let qd3_1 = (qt3 >> 8) as u8 as i8 as f32 * dt3;
            a_0_0 += qd0_0 * xt0[0];
            a_0_0 += qd0_1 * xt0[1];
            a_0_1 += qd0_0 * xt1[0];
            a_0_1 += qd0_1 * xt1[1];
            a_0_2 += qd0_0 * xt2[0];
            a_0_2 += qd0_1 * xt2[1];
            a_0_3 += qd0_0 * xt3[0];
            a_0_3 += qd0_1 * xt3[1];
            a_0_4 += qd0_0 * xt4[0];
            a_0_4 += qd0_1 * xt4[1];
            a_0_5 += qd0_0 * xt5[0];
            a_0_5 += qd0_1 * xt5[1];
            a_0_6 += qd0_0 * xt6[0];
            a_0_6 += qd0_1 * xt6[1];
            a_0_7 += qd0_0 * xt7[0];
            a_0_7 += qd0_1 * xt7[1];
            a_1_0 += qd1_0 * xt0[0];
            a_1_0 += qd1_1 * xt0[1];
            a_1_1 += qd1_0 * xt1[0];
            a_1_1 += qd1_1 * xt1[1];
            a_1_2 += qd1_0 * xt2[0];
            a_1_2 += qd1_1 * xt2[1];
            a_1_3 += qd1_0 * xt3[0];
            a_1_3 += qd1_1 * xt3[1];
            a_1_4 += qd1_0 * xt4[0];
            a_1_4 += qd1_1 * xt4[1];
            a_1_5 += qd1_0 * xt5[0];
            a_1_5 += qd1_1 * xt5[1];
            a_1_6 += qd1_0 * xt6[0];
            a_1_6 += qd1_1 * xt6[1];
            a_1_7 += qd1_0 * xt7[0];
            a_1_7 += qd1_1 * xt7[1];
            a_2_0 += qd2_0 * xt0[0];
            a_2_0 += qd2_1 * xt0[1];
            a_2_1 += qd2_0 * xt1[0];
            a_2_1 += qd2_1 * xt1[1];
            a_2_2 += qd2_0 * xt2[0];
            a_2_2 += qd2_1 * xt2[1];
            a_2_3 += qd2_0 * xt3[0];
            a_2_3 += qd2_1 * xt3[1];
            a_2_4 += qd2_0 * xt4[0];
            a_2_4 += qd2_1 * xt4[1];
            a_2_5 += qd2_0 * xt5[0];
            a_2_5 += qd2_1 * xt5[1];
            a_2_6 += qd2_0 * xt6[0];
            a_2_6 += qd2_1 * xt6[1];
            a_2_7 += qd2_0 * xt7[0];
            a_2_7 += qd2_1 * xt7[1];
            a_3_0 += qd3_0 * xt0[0];
            a_3_0 += qd3_1 * xt0[1];
            a_3_1 += qd3_0 * xt1[0];
            a_3_1 += qd3_1 * xt1[1];
            a_3_2 += qd3_0 * xt2[0];
            a_3_2 += qd3_1 * xt2[1];
            a_3_3 += qd3_0 * xt3[0];
            a_3_3 += qd3_1 * xt3[1];
            a_3_4 += qd3_0 * xt4[0];
            a_3_4 += qd3_1 * xt4[1];
            a_3_5 += qd3_0 * xt5[0];
            a_3_5 += qd3_1 * xt5[1];
            a_3_6 += qd3_0 * xt6[0];
            a_3_6 += qd3_1 * xt6[1];
            a_3_7 += qd3_0 * xt7[0];
            a_3_7 += qd3_1 * xt7[1];
        }
    } else {
        // guarded path: partial token tile or partial row group
        let mut p = 0;
        while p < nsteps {
            if p < nfull && row0 < rows && ntok > 0 {
                let b = lo + 2 * p + g;
                let xb = b * 16 + j;
                if row0 + 0 < rows {
                    let o = (row0 + 0) * nb * 34 + b * 34;
                    let d = f16_bits_to_f32(load_u16(w, o));
                    let q = load_u16(w, o + 2 + 2 * j);
                    let qd0 = (q & 0xff) as u8 as i8 as f32 * d;
                    let qd1 = (q >> 8) as u8 as i8 as f32 * d;
                    if ntok > 0 {
                        let xv2 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                        a_0_0 += qd0 * xv2[0];
                        a_0_0 += qd1 * xv2[1];
                    }
                    if ntok > 1 {
                        let xv2 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                        a_0_1 += qd0 * xv2[0];
                        a_0_1 += qd1 * xv2[1];
                    }
                    if ntok > 2 {
                        let xv2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                        a_0_2 += qd0 * xv2[0];
                        a_0_2 += qd1 * xv2[1];
                    }
                    if ntok > 3 {
                        let xv2 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                        a_0_3 += qd0 * xv2[0];
                        a_0_3 += qd1 * xv2[1];
                    }
                    if ntok > 4 {
                        let xv2 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                        a_0_4 += qd0 * xv2[0];
                        a_0_4 += qd1 * xv2[1];
                    }
                    if ntok > 5 {
                        let xv2 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                        a_0_5 += qd0 * xv2[0];
                        a_0_5 += qd1 * xv2[1];
                    }
                    if ntok > 6 {
                        let xv2 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                        a_0_6 += qd0 * xv2[0];
                        a_0_6 += qd1 * xv2[1];
                    }
                    if ntok > 7 {
                        let xv2 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                        a_0_7 += qd0 * xv2[0];
                        a_0_7 += qd1 * xv2[1];
                    }
                }
                if row0 + 1 < rows {
                    let o = (row0 + 1) * nb * 34 + b * 34;
                    let d = f16_bits_to_f32(load_u16(w, o));
                    let q = load_u16(w, o + 2 + 2 * j);
                    let qd0 = (q & 0xff) as u8 as i8 as f32 * d;
                    let qd1 = (q >> 8) as u8 as i8 as f32 * d;
                    if ntok > 0 {
                        let xv2 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                        a_1_0 += qd0 * xv2[0];
                        a_1_0 += qd1 * xv2[1];
                    }
                    if ntok > 1 {
                        let xv2 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                        a_1_1 += qd0 * xv2[0];
                        a_1_1 += qd1 * xv2[1];
                    }
                    if ntok > 2 {
                        let xv2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                        a_1_2 += qd0 * xv2[0];
                        a_1_2 += qd1 * xv2[1];
                    }
                    if ntok > 3 {
                        let xv2 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                        a_1_3 += qd0 * xv2[0];
                        a_1_3 += qd1 * xv2[1];
                    }
                    if ntok > 4 {
                        let xv2 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                        a_1_4 += qd0 * xv2[0];
                        a_1_4 += qd1 * xv2[1];
                    }
                    if ntok > 5 {
                        let xv2 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                        a_1_5 += qd0 * xv2[0];
                        a_1_5 += qd1 * xv2[1];
                    }
                    if ntok > 6 {
                        let xv2 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                        a_1_6 += qd0 * xv2[0];
                        a_1_6 += qd1 * xv2[1];
                    }
                    if ntok > 7 {
                        let xv2 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                        a_1_7 += qd0 * xv2[0];
                        a_1_7 += qd1 * xv2[1];
                    }
                }
                if row0 + 2 < rows {
                    let o = (row0 + 2) * nb * 34 + b * 34;
                    let d = f16_bits_to_f32(load_u16(w, o));
                    let q = load_u16(w, o + 2 + 2 * j);
                    let qd0 = (q & 0xff) as u8 as i8 as f32 * d;
                    let qd1 = (q >> 8) as u8 as i8 as f32 * d;
                    if ntok > 0 {
                        let xv2 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                        a_2_0 += qd0 * xv2[0];
                        a_2_0 += qd1 * xv2[1];
                    }
                    if ntok > 1 {
                        let xv2 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                        a_2_1 += qd0 * xv2[0];
                        a_2_1 += qd1 * xv2[1];
                    }
                    if ntok > 2 {
                        let xv2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                        a_2_2 += qd0 * xv2[0];
                        a_2_2 += qd1 * xv2[1];
                    }
                    if ntok > 3 {
                        let xv2 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                        a_2_3 += qd0 * xv2[0];
                        a_2_3 += qd1 * xv2[1];
                    }
                    if ntok > 4 {
                        let xv2 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                        a_2_4 += qd0 * xv2[0];
                        a_2_4 += qd1 * xv2[1];
                    }
                    if ntok > 5 {
                        let xv2 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                        a_2_5 += qd0 * xv2[0];
                        a_2_5 += qd1 * xv2[1];
                    }
                    if ntok > 6 {
                        let xv2 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                        a_2_6 += qd0 * xv2[0];
                        a_2_6 += qd1 * xv2[1];
                    }
                    if ntok > 7 {
                        let xv2 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                        a_2_7 += qd0 * xv2[0];
                        a_2_7 += qd1 * xv2[1];
                    }
                }
                if row0 + 3 < rows {
                    let o = (row0 + 3) * nb * 34 + b * 34;
                    let d = f16_bits_to_f32(load_u16(w, o));
                    let q = load_u16(w, o + 2 + 2 * j);
                    let qd0 = (q & 0xff) as u8 as i8 as f32 * d;
                    let qd1 = (q >> 8) as u8 as i8 as f32 * d;
                    if ntok > 0 {
                        let xv2 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                        a_3_0 += qd0 * xv2[0];
                        a_3_0 += qd1 * xv2[1];
                    }
                    if ntok > 1 {
                        let xv2 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                        a_3_1 += qd0 * xv2[0];
                        a_3_1 += qd1 * xv2[1];
                    }
                    if ntok > 2 {
                        let xv2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                        a_3_2 += qd0 * xv2[0];
                        a_3_2 += qd1 * xv2[1];
                    }
                    if ntok > 3 {
                        let xv2 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                        a_3_3 += qd0 * xv2[0];
                        a_3_3 += qd1 * xv2[1];
                    }
                    if ntok > 4 {
                        let xv2 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                        a_3_4 += qd0 * xv2[0];
                        a_3_4 += qd1 * xv2[1];
                    }
                    if ntok > 5 {
                        let xv2 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                        a_3_5 += qd0 * xv2[0];
                        a_3_5 += qd1 * xv2[1];
                    }
                    if ntok > 6 {
                        let xv2 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                        a_3_6 += qd0 * xv2[0];
                        a_3_6 += qd1 * xv2[1];
                    }
                    if ntok > 7 {
                        let xv2 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                        a_3_7 += qd0 * xv2[0];
                        a_3_7 += qd1 * xv2[1];
                    }
                }
            }
            p += 1;
        }
        if ((hi - lo) & 1) != 0 && g == 0 && row0 < rows && ntok > 0 {
            let b = hi - 1;
            let xb = b * 16 + j;
            if row0 + 0 < rows {
                let o = (row0 + 0) * nb * 34 + b * 34;
                let d = f16_bits_to_f32(load_u16(w, o));
                let q = load_u16(w, o + 2 + 2 * j);
                let qd0 = (q & 0xff) as u8 as i8 as f32 * d;
                let qd1 = (q >> 8) as u8 as i8 as f32 * d;
                if ntok > 0 {
                    let xv2 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                    a_0_0 += qd0 * xv2[0];
                    a_0_0 += qd1 * xv2[1];
                }
                if ntok > 1 {
                    let xv2 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                    a_0_1 += qd0 * xv2[0];
                    a_0_1 += qd1 * xv2[1];
                }
                if ntok > 2 {
                    let xv2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                    a_0_2 += qd0 * xv2[0];
                    a_0_2 += qd1 * xv2[1];
                }
                if ntok > 3 {
                    let xv2 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                    a_0_3 += qd0 * xv2[0];
                    a_0_3 += qd1 * xv2[1];
                }
                if ntok > 4 {
                    let xv2 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                    a_0_4 += qd0 * xv2[0];
                    a_0_4 += qd1 * xv2[1];
                }
                if ntok > 5 {
                    let xv2 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                    a_0_5 += qd0 * xv2[0];
                    a_0_5 += qd1 * xv2[1];
                }
                if ntok > 6 {
                    let xv2 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                    a_0_6 += qd0 * xv2[0];
                    a_0_6 += qd1 * xv2[1];
                }
                if ntok > 7 {
                    let xv2 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                    a_0_7 += qd0 * xv2[0];
                    a_0_7 += qd1 * xv2[1];
                }
            }
            if row0 + 1 < rows {
                let o = (row0 + 1) * nb * 34 + b * 34;
                let d = f16_bits_to_f32(load_u16(w, o));
                let q = load_u16(w, o + 2 + 2 * j);
                let qd0 = (q & 0xff) as u8 as i8 as f32 * d;
                let qd1 = (q >> 8) as u8 as i8 as f32 * d;
                if ntok > 0 {
                    let xv2 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                    a_1_0 += qd0 * xv2[0];
                    a_1_0 += qd1 * xv2[1];
                }
                if ntok > 1 {
                    let xv2 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                    a_1_1 += qd0 * xv2[0];
                    a_1_1 += qd1 * xv2[1];
                }
                if ntok > 2 {
                    let xv2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                    a_1_2 += qd0 * xv2[0];
                    a_1_2 += qd1 * xv2[1];
                }
                if ntok > 3 {
                    let xv2 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                    a_1_3 += qd0 * xv2[0];
                    a_1_3 += qd1 * xv2[1];
                }
                if ntok > 4 {
                    let xv2 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                    a_1_4 += qd0 * xv2[0];
                    a_1_4 += qd1 * xv2[1];
                }
                if ntok > 5 {
                    let xv2 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                    a_1_5 += qd0 * xv2[0];
                    a_1_5 += qd1 * xv2[1];
                }
                if ntok > 6 {
                    let xv2 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                    a_1_6 += qd0 * xv2[0];
                    a_1_6 += qd1 * xv2[1];
                }
                if ntok > 7 {
                    let xv2 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                    a_1_7 += qd0 * xv2[0];
                    a_1_7 += qd1 * xv2[1];
                }
            }
            if row0 + 2 < rows {
                let o = (row0 + 2) * nb * 34 + b * 34;
                let d = f16_bits_to_f32(load_u16(w, o));
                let q = load_u16(w, o + 2 + 2 * j);
                let qd0 = (q & 0xff) as u8 as i8 as f32 * d;
                let qd1 = (q >> 8) as u8 as i8 as f32 * d;
                if ntok > 0 {
                    let xv2 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                    a_2_0 += qd0 * xv2[0];
                    a_2_0 += qd1 * xv2[1];
                }
                if ntok > 1 {
                    let xv2 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                    a_2_1 += qd0 * xv2[0];
                    a_2_1 += qd1 * xv2[1];
                }
                if ntok > 2 {
                    let xv2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                    a_2_2 += qd0 * xv2[0];
                    a_2_2 += qd1 * xv2[1];
                }
                if ntok > 3 {
                    let xv2 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                    a_2_3 += qd0 * xv2[0];
                    a_2_3 += qd1 * xv2[1];
                }
                if ntok > 4 {
                    let xv2 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                    a_2_4 += qd0 * xv2[0];
                    a_2_4 += qd1 * xv2[1];
                }
                if ntok > 5 {
                    let xv2 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                    a_2_5 += qd0 * xv2[0];
                    a_2_5 += qd1 * xv2[1];
                }
                if ntok > 6 {
                    let xv2 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                    a_2_6 += qd0 * xv2[0];
                    a_2_6 += qd1 * xv2[1];
                }
                if ntok > 7 {
                    let xv2 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                    a_2_7 += qd0 * xv2[0];
                    a_2_7 += qd1 * xv2[1];
                }
            }
            if row0 + 3 < rows {
                let o = (row0 + 3) * nb * 34 + b * 34;
                let d = f16_bits_to_f32(load_u16(w, o));
                let q = load_u16(w, o + 2 + 2 * j);
                let qd0 = (q & 0xff) as u8 as i8 as f32 * d;
                let qd1 = (q >> 8) as u8 as i8 as f32 * d;
                if ntok > 0 {
                    let xv2 = unsafe { xv[(b0 + 0) * nb * 16 + xb] }.to_array();
                    a_3_0 += qd0 * xv2[0];
                    a_3_0 += qd1 * xv2[1];
                }
                if ntok > 1 {
                    let xv2 = unsafe { xv[(b0 + 1) * nb * 16 + xb] }.to_array();
                    a_3_1 += qd0 * xv2[0];
                    a_3_1 += qd1 * xv2[1];
                }
                if ntok > 2 {
                    let xv2 = unsafe { xv[(b0 + 2) * nb * 16 + xb] }.to_array();
                    a_3_2 += qd0 * xv2[0];
                    a_3_2 += qd1 * xv2[1];
                }
                if ntok > 3 {
                    let xv2 = unsafe { xv[(b0 + 3) * nb * 16 + xb] }.to_array();
                    a_3_3 += qd0 * xv2[0];
                    a_3_3 += qd1 * xv2[1];
                }
                if ntok > 4 {
                    let xv2 = unsafe { xv[(b0 + 4) * nb * 16 + xb] }.to_array();
                    a_3_4 += qd0 * xv2[0];
                    a_3_4 += qd1 * xv2[1];
                }
                if ntok > 5 {
                    let xv2 = unsafe { xv[(b0 + 5) * nb * 16 + xb] }.to_array();
                    a_3_5 += qd0 * xv2[0];
                    a_3_5 += qd1 * xv2[1];
                }
                if ntok > 6 {
                    let xv2 = unsafe { xv[(b0 + 6) * nb * 16 + xb] }.to_array();
                    a_3_6 += qd0 * xv2[0];
                    a_3_6 += qd1 * xv2[1];
                }
                if ntok > 7 {
                    let xv2 = unsafe { xv[(b0 + 7) * nb * 16 + xb] }.to_array();
                    a_3_7 += qd0 * xv2[0];
                    a_3_7 += qd1 * xv2[1];
                }
            }
        }
    }
    let s_0_0 = warp::reduce_sum_f32(a_0_0);
    let s_0_1 = warp::reduce_sum_f32(a_0_1);
    let s_0_2 = warp::reduce_sum_f32(a_0_2);
    let s_0_3 = warp::reduce_sum_f32(a_0_3);
    let s_0_4 = warp::reduce_sum_f32(a_0_4);
    let s_0_5 = warp::reduce_sum_f32(a_0_5);
    let s_0_6 = warp::reduce_sum_f32(a_0_6);
    let s_0_7 = warp::reduce_sum_f32(a_0_7);
    let s_1_0 = warp::reduce_sum_f32(a_1_0);
    let s_1_1 = warp::reduce_sum_f32(a_1_1);
    let s_1_2 = warp::reduce_sum_f32(a_1_2);
    let s_1_3 = warp::reduce_sum_f32(a_1_3);
    let s_1_4 = warp::reduce_sum_f32(a_1_4);
    let s_1_5 = warp::reduce_sum_f32(a_1_5);
    let s_1_6 = warp::reduce_sum_f32(a_1_6);
    let s_1_7 = warp::reduce_sum_f32(a_1_7);
    let s_2_0 = warp::reduce_sum_f32(a_2_0);
    let s_2_1 = warp::reduce_sum_f32(a_2_1);
    let s_2_2 = warp::reduce_sum_f32(a_2_2);
    let s_2_3 = warp::reduce_sum_f32(a_2_3);
    let s_2_4 = warp::reduce_sum_f32(a_2_4);
    let s_2_5 = warp::reduce_sum_f32(a_2_5);
    let s_2_6 = warp::reduce_sum_f32(a_2_6);
    let s_2_7 = warp::reduce_sum_f32(a_2_7);
    let s_3_0 = warp::reduce_sum_f32(a_3_0);
    let s_3_1 = warp::reduce_sum_f32(a_3_1);
    let s_3_2 = warp::reduce_sum_f32(a_3_2);
    let s_3_3 = warp::reduce_sum_f32(a_3_3);
    let s_3_4 = warp::reduce_sum_f32(a_3_4);
    let s_3_5 = warp::reduce_sum_f32(a_3_5);
    let s_3_6 = warp::reduce_sum_f32(a_3_6);
    let s_3_7 = warp::reduce_sum_f32(a_3_7);
    if seg == 1 {
        if lane == 0 {
            if row0 + 0 < rows {
                if ntok > 0 {
                    unsafe {
                        out[(b0 + 0) * rows + row0 + 0] = s_0_0;
                    }
                }
                if ntok > 1 {
                    unsafe {
                        out[(b0 + 1) * rows + row0 + 0] = s_0_1;
                    }
                }
                if ntok > 2 {
                    unsafe {
                        out[(b0 + 2) * rows + row0 + 0] = s_0_2;
                    }
                }
                if ntok > 3 {
                    unsafe {
                        out[(b0 + 3) * rows + row0 + 0] = s_0_3;
                    }
                }
                if ntok > 4 {
                    unsafe {
                        out[(b0 + 4) * rows + row0 + 0] = s_0_4;
                    }
                }
                if ntok > 5 {
                    unsafe {
                        out[(b0 + 5) * rows + row0 + 0] = s_0_5;
                    }
                }
                if ntok > 6 {
                    unsafe {
                        out[(b0 + 6) * rows + row0 + 0] = s_0_6;
                    }
                }
                if ntok > 7 {
                    unsafe {
                        out[(b0 + 7) * rows + row0 + 0] = s_0_7;
                    }
                }
            }
            if row0 + 1 < rows {
                if ntok > 0 {
                    unsafe {
                        out[(b0 + 0) * rows + row0 + 1] = s_1_0;
                    }
                }
                if ntok > 1 {
                    unsafe {
                        out[(b0 + 1) * rows + row0 + 1] = s_1_1;
                    }
                }
                if ntok > 2 {
                    unsafe {
                        out[(b0 + 2) * rows + row0 + 1] = s_1_2;
                    }
                }
                if ntok > 3 {
                    unsafe {
                        out[(b0 + 3) * rows + row0 + 1] = s_1_3;
                    }
                }
                if ntok > 4 {
                    unsafe {
                        out[(b0 + 4) * rows + row0 + 1] = s_1_4;
                    }
                }
                if ntok > 5 {
                    unsafe {
                        out[(b0 + 5) * rows + row0 + 1] = s_1_5;
                    }
                }
                if ntok > 6 {
                    unsafe {
                        out[(b0 + 6) * rows + row0 + 1] = s_1_6;
                    }
                }
                if ntok > 7 {
                    unsafe {
                        out[(b0 + 7) * rows + row0 + 1] = s_1_7;
                    }
                }
            }
            if row0 + 2 < rows {
                if ntok > 0 {
                    unsafe {
                        out[(b0 + 0) * rows + row0 + 2] = s_2_0;
                    }
                }
                if ntok > 1 {
                    unsafe {
                        out[(b0 + 1) * rows + row0 + 2] = s_2_1;
                    }
                }
                if ntok > 2 {
                    unsafe {
                        out[(b0 + 2) * rows + row0 + 2] = s_2_2;
                    }
                }
                if ntok > 3 {
                    unsafe {
                        out[(b0 + 3) * rows + row0 + 2] = s_2_3;
                    }
                }
                if ntok > 4 {
                    unsafe {
                        out[(b0 + 4) * rows + row0 + 2] = s_2_4;
                    }
                }
                if ntok > 5 {
                    unsafe {
                        out[(b0 + 5) * rows + row0 + 2] = s_2_5;
                    }
                }
                if ntok > 6 {
                    unsafe {
                        out[(b0 + 6) * rows + row0 + 2] = s_2_6;
                    }
                }
                if ntok > 7 {
                    unsafe {
                        out[(b0 + 7) * rows + row0 + 2] = s_2_7;
                    }
                }
            }
            if row0 + 3 < rows {
                if ntok > 0 {
                    unsafe {
                        out[(b0 + 0) * rows + row0 + 3] = s_3_0;
                    }
                }
                if ntok > 1 {
                    unsafe {
                        out[(b0 + 1) * rows + row0 + 3] = s_3_1;
                    }
                }
                if ntok > 2 {
                    unsafe {
                        out[(b0 + 2) * rows + row0 + 3] = s_3_2;
                    }
                }
                if ntok > 3 {
                    unsafe {
                        out[(b0 + 3) * rows + row0 + 3] = s_3_3;
                    }
                }
                if ntok > 4 {
                    unsafe {
                        out[(b0 + 4) * rows + row0 + 3] = s_3_4;
                    }
                }
                if ntok > 5 {
                    unsafe {
                        out[(b0 + 5) * rows + row0 + 3] = s_3_5;
                    }
                }
                if ntok > 6 {
                    unsafe {
                        out[(b0 + 6) * rows + row0 + 3] = s_3_6;
                    }
                }
                if ntok > 7 {
                    unsafe {
                        out[(b0 + 7) * rows + row0 + 3] = s_3_7;
                    }
                }
            }
        }
        return;
    }
    static mut SLOT: SharedArray<f32, 256> = SharedArray::UNINIT;
    if lane == 0 {
        unsafe {
            SLOT[(wb * 4 + 0) * 8 + 0] = s_0_0;
        }
        unsafe {
            SLOT[(wb * 4 + 0) * 8 + 1] = s_0_1;
        }
        unsafe {
            SLOT[(wb * 4 + 0) * 8 + 2] = s_0_2;
        }
        unsafe {
            SLOT[(wb * 4 + 0) * 8 + 3] = s_0_3;
        }
        unsafe {
            SLOT[(wb * 4 + 0) * 8 + 4] = s_0_4;
        }
        unsafe {
            SLOT[(wb * 4 + 0) * 8 + 5] = s_0_5;
        }
        unsafe {
            SLOT[(wb * 4 + 0) * 8 + 6] = s_0_6;
        }
        unsafe {
            SLOT[(wb * 4 + 0) * 8 + 7] = s_0_7;
        }
        unsafe {
            SLOT[(wb * 4 + 1) * 8 + 0] = s_1_0;
        }
        unsafe {
            SLOT[(wb * 4 + 1) * 8 + 1] = s_1_1;
        }
        unsafe {
            SLOT[(wb * 4 + 1) * 8 + 2] = s_1_2;
        }
        unsafe {
            SLOT[(wb * 4 + 1) * 8 + 3] = s_1_3;
        }
        unsafe {
            SLOT[(wb * 4 + 1) * 8 + 4] = s_1_4;
        }
        unsafe {
            SLOT[(wb * 4 + 1) * 8 + 5] = s_1_5;
        }
        unsafe {
            SLOT[(wb * 4 + 1) * 8 + 6] = s_1_6;
        }
        unsafe {
            SLOT[(wb * 4 + 1) * 8 + 7] = s_1_7;
        }
        unsafe {
            SLOT[(wb * 4 + 2) * 8 + 0] = s_2_0;
        }
        unsafe {
            SLOT[(wb * 4 + 2) * 8 + 1] = s_2_1;
        }
        unsafe {
            SLOT[(wb * 4 + 2) * 8 + 2] = s_2_2;
        }
        unsafe {
            SLOT[(wb * 4 + 2) * 8 + 3] = s_2_3;
        }
        unsafe {
            SLOT[(wb * 4 + 2) * 8 + 4] = s_2_4;
        }
        unsafe {
            SLOT[(wb * 4 + 2) * 8 + 5] = s_2_5;
        }
        unsafe {
            SLOT[(wb * 4 + 2) * 8 + 6] = s_2_6;
        }
        unsafe {
            SLOT[(wb * 4 + 2) * 8 + 7] = s_2_7;
        }
        unsafe {
            SLOT[(wb * 4 + 3) * 8 + 0] = s_3_0;
        }
        unsafe {
            SLOT[(wb * 4 + 3) * 8 + 1] = s_3_1;
        }
        unsafe {
            SLOT[(wb * 4 + 3) * 8 + 2] = s_3_2;
        }
        unsafe {
            SLOT[(wb * 4 + 3) * 8 + 3] = s_3_3;
        }
        unsafe {
            SLOT[(wb * 4 + 3) * 8 + 4] = s_3_4;
        }
        unsafe {
            SLOT[(wb * 4 + 3) * 8 + 5] = s_3_5;
        }
        unsafe {
            SLOT[(wb * 4 + 3) * 8 + 6] = s_3_6;
        }
        unsafe {
            SLOT[(wb * 4 + 3) * 8 + 7] = s_3_7;
        }
    }
    thread::sync_threads();
    if part == 0 && lane == 0 {
        let gbase = grp * seg;
        if row0 + 0 < rows {
            if ntok > 0 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 0) * 8 + 0] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 0) * rows + row0 + 0] = acc;
                }
            }
            if ntok > 1 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 0) * 8 + 1] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 1) * rows + row0 + 0] = acc;
                }
            }
            if ntok > 2 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 0) * 8 + 2] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 2) * rows + row0 + 0] = acc;
                }
            }
            if ntok > 3 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 0) * 8 + 3] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 3) * rows + row0 + 0] = acc;
                }
            }
            if ntok > 4 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 0) * 8 + 4] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 4) * rows + row0 + 0] = acc;
                }
            }
            if ntok > 5 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 0) * 8 + 5] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 5) * rows + row0 + 0] = acc;
                }
            }
            if ntok > 6 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 0) * 8 + 6] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 6) * rows + row0 + 0] = acc;
                }
            }
            if ntok > 7 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 0) * 8 + 7] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 7) * rows + row0 + 0] = acc;
                }
            }
        }
        if row0 + 1 < rows {
            if ntok > 0 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 1) * 8 + 0] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 0) * rows + row0 + 1] = acc;
                }
            }
            if ntok > 1 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 1) * 8 + 1] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 1) * rows + row0 + 1] = acc;
                }
            }
            if ntok > 2 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 1) * 8 + 2] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 2) * rows + row0 + 1] = acc;
                }
            }
            if ntok > 3 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 1) * 8 + 3] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 3) * rows + row0 + 1] = acc;
                }
            }
            if ntok > 4 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 1) * 8 + 4] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 4) * rows + row0 + 1] = acc;
                }
            }
            if ntok > 5 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 1) * 8 + 5] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 5) * rows + row0 + 1] = acc;
                }
            }
            if ntok > 6 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 1) * 8 + 6] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 6) * rows + row0 + 1] = acc;
                }
            }
            if ntok > 7 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 1) * 8 + 7] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 7) * rows + row0 + 1] = acc;
                }
            }
        }
        if row0 + 2 < rows {
            if ntok > 0 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 2) * 8 + 0] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 0) * rows + row0 + 2] = acc;
                }
            }
            if ntok > 1 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 2) * 8 + 1] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 1) * rows + row0 + 2] = acc;
                }
            }
            if ntok > 2 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 2) * 8 + 2] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 2) * rows + row0 + 2] = acc;
                }
            }
            if ntok > 3 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 2) * 8 + 3] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 3) * rows + row0 + 2] = acc;
                }
            }
            if ntok > 4 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 2) * 8 + 4] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 4) * rows + row0 + 2] = acc;
                }
            }
            if ntok > 5 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 2) * 8 + 5] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 5) * rows + row0 + 2] = acc;
                }
            }
            if ntok > 6 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 2) * 8 + 6] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 6) * rows + row0 + 2] = acc;
                }
            }
            if ntok > 7 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 2) * 8 + 7] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 7) * rows + row0 + 2] = acc;
                }
            }
        }
        if row0 + 3 < rows {
            if ntok > 0 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 3) * 8 + 0] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 0) * rows + row0 + 3] = acc;
                }
            }
            if ntok > 1 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 3) * 8 + 1] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 1) * rows + row0 + 3] = acc;
                }
            }
            if ntok > 2 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 3) * 8 + 2] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 2) * rows + row0 + 3] = acc;
                }
            }
            if ntok > 3 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 3) * 8 + 3] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 3) * rows + row0 + 3] = acc;
                }
            }
            if ntok > 4 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 3) * 8 + 4] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 4) * rows + row0 + 3] = acc;
                }
            }
            if ntok > 5 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 3) * 8 + 5] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 5) * rows + row0 + 3] = acc;
                }
            }
            if ntok > 6 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 3) * 8 + 6] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 6) * rows + row0 + 3] = acc;
                }
            }
            if ntok > 7 {
                let mut acc = 0.0f32;
                let mut i = 0;
                while i < seg {
                    acc += unsafe { SLOT[((gbase + i) * 4 + 3) * 8 + 7] };
                    i += 1;
                }
                unsafe {
                    out[(b0 + 7) * rows + row0 + 3] = acc;
                }
            }
        }
    }
}

/// Convert an f32 row-major buffer to packed BF16 pairs (`u32`, first argument
/// in the low half). `n` is the number of pairs (element count / 2).
#[kernel]
pub fn f32_to_bf16(x: &[f32], out: &mut [u32], n: u32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        let lo = unsafe { x[2 * i] };
        let hi = unsafe { x[2 * i + 1] };
        unsafe { out[i] = cvt_bf16x2_f32(lo, hi) };
    }
}

/// Dequantize a Q8_0 matrix `[rows][nb*32]` into packed BF16 pairs (`u32`).
/// Output length is rows*nb*16 u32 (two BF16 values per word).
#[kernel]
pub fn q8_dequant_bf16(w: &[u8], out: &mut [u32], nb: u32, rows: u32) {
    let i = thread::index_1d().get();
    let nbu = nb as usize;
    let rows_u = rows as usize;
    if nbu == 0 || rows_u == 0 {
        return;
    }
    let total = rows_u * nbu * 16;
    if i < total {
        let blk = i / 16;
        let pair = i % 16;
        let row = blk / nbu;
        let b = blk % nbu;
        let off = (row * nbu + b) * 34;
        let d = f16_bits_to_f32(load_u16(w, off));
        let p = off + 2 + pair * 2;
        let lo = (unsafe { w[p] } as i8 as f32) * d;
        let hi = (unsafe { w[p + 1] } as i8 as f32) * d;
        unsafe { out[i] = cvt_bf16x2_f32(lo, hi) };
    }
}

/// Tensor-core batched Q8_0 GEMM: `out[t*rows + r] = dot(dequant(w[r,:]), x[t,:])`
/// using BF16 inputs and FP32 accumulation (`mma.sync.m16n8k16.f32.bf16.bf16.f32`).
/// Block = 64 tokens x 64 rows; 8 warps cover 4 M slices x 2 N slices (each
/// warp 16 tokens x 32 rows, four m16n8k16 N-subtiles). Q8_0 weights and F32
/// activations are converted to BF16 in shared memory once per 32-element K
/// block; the shared row stride is 20 u32 (40 BF16) so the fragment loads for
/// rows 0..7 hit all 32 banks without conflicts. Padded M/N lanes are zero and
/// not written. Host dispatch only selects this for bt >= 32 and rows >= 64.
#[kernel]
pub fn q8_gemm_tc(w: &[u8], x: &[f32], out: &mut [f32], nb: u32, rows: u32, bt: u32) {
    const STRIDE: usize = 20;
    const NT: usize = 128;
    static mut SA: SharedArray<u32, 1280> = SharedArray::UNINIT;
    static mut SW: SharedArray<u32, 2560> = SharedArray::UNINIT;

    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rows = rows as usize;
    let bt = bt as usize;
    let nb = nb as usize;

    let n_m = (bt + 63) / 64;
    let n_n = (rows + NT - 1) / NT;
    let m_tile = blk % n_m;
    let n_tile = blk / n_m;
    if n_tile >= n_n {
        return;
    }
    let warp_m = wid / 2;
    let warp_n = wid % 2;
    let m0 = m_tile * 64;
    let n0 = n_tile * NT;

    let mut c0 = [0.0f32; 4];
    let mut c1 = [0.0f32; 4];
    let mut c2 = [0.0f32; 4];
    let mut c3 = [0.0f32; 4];
    let mut c4 = [0.0f32; 4];
    let mut c5 = [0.0f32; 4];
    let mut c6 = [0.0f32; 4];
    let mut c7 = [0.0f32; 4];

    let mut b = 0usize;
    while b < nb {
        // Weight dequant: two rows per thread (128 rows x 4 threads/row).
        let qs = tid % 4;
        let mut rh = 0usize;
        while rh < 2 {
            let row = rh * 64 + tid / 4;
            let wrow = n0 + row;
            let sw = row * STRIDE + qs * 4;
            if wrow < rows {
                let off = (wrow * nb + b) * 34;
                let d = f16_bits_to_f32(load_u16(w, off));
                let pay = off + 2 + qs * 8;
                let mut m = 0;
                while m < 4 {
                    let p = load_u16(w, pay + 2 * m);
                    let lo = (p & 0xff) as u8 as i8 as f32 * d;
                    let hi = (p >> 8) as u8 as i8 as f32 * d;
                    unsafe {
                        SW[sw + m] = cvt_bf16x2_f32(lo, hi);
                    }
                    m += 1;
                }
            } else {
                let mut m = 0;
                while m < 4 {
                    unsafe {
                        SW[sw + m] = 0;
                    }
                    m += 1;
                }
            }
            rh += 1;
        }
        // Activation conversion: 256 threads x 4 pairs = 64 tokens x 16 pairs.
        let mut it = 0;
        while it < 4 {
            let pidx = it * 256 + tid;
            let tok = pidx / 16;
            let kp = pidx % 16;
            let gtok = m0 + tok;
            let v = if gtok < bt {
                let o = gtok * (nb * 32) + b * 32 + kp * 2;
                let lo = unsafe { x[o] };
                let hi = unsafe { x[o + 1] };
                cvt_bf16x2_f32(lo, hi)
            } else {
                0
            };
            unsafe {
                SA[tok * STRIDE + kp] = v;
            }
            it += 1;
        }
        thread::sync_threads();

        let r0 = warp_m * 16 + group;
        let wr0 = warp_n * 64 + group;
        let mut kk = 0;
        while kk < 2 {
            let ap = kk * 8 + tig;
            let a = unsafe {
                [
                    SA[r0 * STRIDE + ap],
                    SA[(r0 + 8) * STRIDE + ap],
                    SA[r0 * STRIDE + ap + 4],
                    SA[(r0 + 8) * STRIDE + ap + 4],
                ]
            };
            let b0 = unsafe { [SW[wr0 * STRIDE + ap], SW[wr0 * STRIDE + ap + 4]] };
            c0 = unsafe { wmma::mma_m16n8k16_f32_bf16(c0, a, b0) };
            let b1 = unsafe { [SW[(wr0 + 8) * STRIDE + ap], SW[(wr0 + 8) * STRIDE + ap + 4]] };
            c1 = unsafe { wmma::mma_m16n8k16_f32_bf16(c1, a, b1) };
            let b2 = unsafe {
                [
                    SW[(wr0 + 16) * STRIDE + ap],
                    SW[(wr0 + 16) * STRIDE + ap + 4],
                ]
            };
            c2 = unsafe { wmma::mma_m16n8k16_f32_bf16(c2, a, b2) };
            let b3 = unsafe {
                [
                    SW[(wr0 + 24) * STRIDE + ap],
                    SW[(wr0 + 24) * STRIDE + ap + 4],
                ]
            };
            c3 = unsafe { wmma::mma_m16n8k16_f32_bf16(c3, a, b3) };
            let b4 = unsafe {
                [
                    SW[(wr0 + 32) * STRIDE + ap],
                    SW[(wr0 + 32) * STRIDE + ap + 4],
                ]
            };
            c4 = unsafe { wmma::mma_m16n8k16_f32_bf16(c4, a, b4) };
            let b5 = unsafe {
                [
                    SW[(wr0 + 40) * STRIDE + ap],
                    SW[(wr0 + 40) * STRIDE + ap + 4],
                ]
            };
            c5 = unsafe { wmma::mma_m16n8k16_f32_bf16(c5, a, b5) };
            let b6 = unsafe {
                [
                    SW[(wr0 + 48) * STRIDE + ap],
                    SW[(wr0 + 48) * STRIDE + ap + 4],
                ]
            };
            c6 = unsafe { wmma::mma_m16n8k16_f32_bf16(c6, a, b6) };
            let b7 = unsafe {
                [
                    SW[(wr0 + 56) * STRIDE + ap],
                    SW[(wr0 + 56) * STRIDE + ap + 4],
                ]
            };
            c7 = unsafe { wmma::mma_m16n8k16_f32_bf16(c7, a, b7) };
            kk += 1;
        }
        thread::sync_threads();
        b += 1;
    }

    // Epilogue: C fragment register j is at (group + 8*(j>=2), tig*2 + j&1).
    let tok_base = m0 + warp_m * 16 + group;
    let n_base = n0 + warp_n * 64;
    let mut j = 0;
    while j < 4 {
        let tok = tok_base + if j >= 2 { 8 } else { 0 };
        let col = tig * 2 + (j & 1);
        if tok < bt {
            let mut write = |ns: usize, val: f32| {
                let row = n_base + ns * 8 + col;
                if row < rows {
                    unsafe {
                        out[tok * rows + row] = val;
                    }
                }
            };
            write(0, c0[j]);
            write(1, c1[j]);
            write(2, c2[j]);
            write(3, c3[j]);
            write(4, c4[j]);
            write(5, c5[j]);
            write(6, c6[j]);
            write(7, c7[j]);
        }
        j += 1;
    }
}

/// Batched F32 gemv (router): warp per (row, tile of 8 tokens), same per-lane
/// `i += 32` order and warp reduce as `f32_gemv`.
/// Tensor-core batched BF16-weight GEMM: `out[t*rows + r] = dot(w[r,:], x[t,:])`
/// where `w` is BF16 weights and `x` is F32 (converted to BF16 in shared).
/// Block = 64 tokens x 64 rows, same fragment/shared layout as `q8_gemm_tc`.
#[kernel]
pub fn bf16_gemm_tc(
    w: &[u8],
    x: &[f32],
    out: &mut [f32],
    n_in: u32,
    rows: u32,
    bt: u32,
    split: u32,
) {
    const STRIDE: usize = 20;
    static mut SA: SharedArray<u32, 1280> = SharedArray::UNINIT;
    static mut SA2: SharedArray<u32, 1280> = SharedArray::UNINIT;
    static mut SW: SharedArray<u32, 1280> = SharedArray::UNINIT;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rows = rows as usize;
    let bt = bt as usize;
    let n_in = n_in as usize;
    if n_in == 0 || !n_in.is_multiple_of(32) {
        return;
    }
    let nb = n_in / 32;
    let n_m = (bt + 63) / 64;
    let n_n = (rows + 63) / 64;
    let m_tile = blk % n_m;
    let n_tile = blk / n_m;
    if n_tile >= n_n {
        return;
    }
    let warp_m = wid / 2;
    let warp_n = wid % 2;
    let m0 = m_tile * 64;
    let n0 = n_tile * 64;
    let mut c0 = [0.0f32; 4];
    let mut c1 = [0.0f32; 4];
    let mut c2 = [0.0f32; 4];
    let mut c3 = [0.0f32; 4];
    let mut b = 0usize;
    while b < nb {
        let row = tid / 4;
        let qs = tid % 4;
        let wrow = n0 + row;
        let sw = row * STRIDE + qs * 4;
        if wrow < rows {
            let u32_row = n_in / 2;
            let base_u32 = wrow * u32_row + b * 16 + qs * 4;
            let mut m = 0;
            while m < 4 {
                let val = if qs * 4 + m < 16 && b * 16 + qs * 4 + m < u32_row {
                    load_u32(w, (base_u32 + m) * 4)
                } else {
                    0
                };
                unsafe { SW[sw + m] = val };
                m += 1;
            }
        } else {
            let mut m = 0;
            while m < 4 {
                unsafe { SW[sw + m] = 0 };
                m += 1;
            }
        }
        let mut it = 0;
        while it < 4 {
            let pidx = it * 256 + tid;
            let tok = pidx / 16;
            let kp = pidx % 16;
            let gtok = m0 + tok;
            if gtok < bt {
                let o = gtok * n_in + b * 32 + kp * 2;
                let lo = unsafe { x[o] };
                let hi = unsafe { x[o + 1] };
                let v = cvt_bf16x2_f32(lo, hi);
                unsafe { SA[tok * STRIDE + kp] = v };
                if split != 0 {
                    let h0 = f32::from_bits((v & 0xffff) << 16);
                    let h1 = f32::from_bits(v & 0xffff_0000);
                    let v2 = cvt_bf16x2_f32(lo - h0, hi - h1);
                    unsafe { SA2[tok * STRIDE + kp] = v2 };
                }
            } else {
                unsafe {
                    SA[tok * STRIDE + kp] = 0;
                    if split != 0 {
                        SA2[tok * STRIDE + kp] = 0;
                    }
                }
            }
            it += 1;
        }
        thread::sync_threads();
        let r0 = warp_m * 16 + group;
        let wr0 = warp_n * 32 + group;
        let mut kk = 0;
        while kk < 2 {
            let ap = kk * 8 + tig;
            let a = unsafe {
                [
                    SA[r0 * STRIDE + ap],
                    SA[(r0 + 8) * STRIDE + ap],
                    SA[r0 * STRIDE + ap + 4],
                    SA[(r0 + 8) * STRIDE + ap + 4],
                ]
            };
            let b0 = unsafe { [SW[wr0 * STRIDE + ap], SW[wr0 * STRIDE + ap + 4]] };
            c0 = unsafe { wmma::mma_m16n8k16_f32_bf16(c0, a, b0) };
            let b1 = unsafe { [SW[(wr0 + 8) * STRIDE + ap], SW[(wr0 + 8) * STRIDE + ap + 4]] };
            c1 = unsafe { wmma::mma_m16n8k16_f32_bf16(c1, a, b1) };
            let b2 = unsafe {
                [
                    SW[(wr0 + 16) * STRIDE + ap],
                    SW[(wr0 + 16) * STRIDE + ap + 4],
                ]
            };
            c2 = unsafe { wmma::mma_m16n8k16_f32_bf16(c2, a, b2) };
            let b3 = unsafe {
                [
                    SW[(wr0 + 24) * STRIDE + ap],
                    SW[(wr0 + 24) * STRIDE + ap + 4],
                ]
            };
            c3 = unsafe { wmma::mma_m16n8k16_f32_bf16(c3, a, b3) };
            if split != 0 {
                let a2 = unsafe {
                    [
                        SA2[r0 * STRIDE + ap],
                        SA2[(r0 + 8) * STRIDE + ap],
                        SA2[r0 * STRIDE + ap + 4],
                        SA2[(r0 + 8) * STRIDE + ap + 4],
                    ]
                };
                c0 = unsafe { wmma::mma_m16n8k16_f32_bf16(c0, a2, b0) };
                c1 = unsafe { wmma::mma_m16n8k16_f32_bf16(c1, a2, b1) };
                c2 = unsafe { wmma::mma_m16n8k16_f32_bf16(c2, a2, b2) };
                c3 = unsafe { wmma::mma_m16n8k16_f32_bf16(c3, a2, b3) };
            }
            kk += 1;
        }
        thread::sync_threads();
        b += 1;
    }
    let tok_base = m0 + warp_m * 16 + group;
    let n_base = n0 + warp_n * 32;
    let mut j = 0;
    while j < 4 {
        let tok = tok_base + if j >= 2 { 8 } else { 0 };
        let col = tig * 2 + (j & 1);
        if tok < bt {
            let mut write = |ns: usize, val: f32| {
                let row = n_base + ns * 8 + col;
                if row < rows {
                    unsafe { out[tok * rows + row] = val };
                }
            };
            write(0, c0[j]);
            write(1, c1[j]);
            write(2, c2[j]);
            write(3, c3[j]);
        }
        j += 1;
    }
}

/// Batched F32 gemv (router): warp per (row, tile of 8 tokens), same per-lane
/// `i += 32` order and warp reduce as `f32_gemv`.
#[kernel]
pub fn f32_gemm(w: &[f32], x: &[f32], out: &mut [f32], n_in: u32, rows: u32, bt: u32) {
    const TILE: usize = 8;
    let gid = thread::index_1d().get();
    let wid = (gid / 32) as usize;
    let lane = (gid % 32) as usize;
    let rows = rows as usize;
    let bt = bt as usize;
    let ntiles = (bt + TILE - 1) / TILE;
    let tile = wid % ntiles;
    let row = wid / ntiles;
    if row >= rows {
        return;
    }
    let b0 = tile * TILE;
    let ntok = (bt - b0).min(TILE);
    let n = n_in as usize;
    let base = row * n;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    let mut i = lane;
    while i < n {
        let wv = unsafe { w[base + i] };
        if ntok > 0 {
            a0 += wv * unsafe { x[b0 * n + i] };
        }
        if ntok > 1 {
            a1 += wv * unsafe { x[(b0 + 1) * n + i] };
        }
        if ntok > 2 {
            a2 += wv * unsafe { x[(b0 + 2) * n + i] };
        }
        if ntok > 3 {
            a3 += wv * unsafe { x[(b0 + 3) * n + i] };
        }
        if ntok > 4 {
            a4 += wv * unsafe { x[(b0 + 4) * n + i] };
        }
        if ntok > 5 {
            a5 += wv * unsafe { x[(b0 + 5) * n + i] };
        }
        if ntok > 6 {
            a6 += wv * unsafe { x[(b0 + 6) * n + i] };
        }
        if ntok > 7 {
            a7 += wv * unsafe { x[(b0 + 7) * n + i] };
        }
        i += 32;
    }
    let s0 = warp::reduce_sum_f32(a0);
    let s1 = warp::reduce_sum_f32(a1);
    let s2 = warp::reduce_sum_f32(a2);
    let s3 = warp::reduce_sum_f32(a3);
    let s4 = warp::reduce_sum_f32(a4);
    let s5 = warp::reduce_sum_f32(a5);
    let s6 = warp::reduce_sum_f32(a6);
    let s7 = warp::reduce_sum_f32(a7);
    if lane == 0 {
        if ntok > 0 {
            unsafe { out[b0 * rows + row] = s0 };
        }
        if ntok > 1 {
            unsafe { out[(b0 + 1) * rows + row] = s1 };
        }
        if ntok > 2 {
            unsafe { out[(b0 + 2) * rows + row] = s2 };
        }
        if ntok > 3 {
            unsafe { out[(b0 + 3) * rows + row] = s3 };
        }
        if ntok > 4 {
            unsafe { out[(b0 + 4) * rows + row] = s4 };
        }
        if ntok > 5 {
            unsafe { out[(b0 + 5) * rows + row] = s5 };
        }
        if ntok > 6 {
            unsafe { out[(b0 + 6) * rows + row] = s6 };
        }
        if ntok > 7 {
            unsafe { out[(b0 + 7) * rows + row] = s7 };
        }
    }
}

/// Batched BF16 gemv: warp per (row, tile of 8 tokens), same order as
/// `bf16_gemv`.
#[kernel]
pub fn bf16_gemm(w: &[u8], x: &[f32], out: &mut [f32], n_in: u32, rows: u32, bt: u32) {
    const TILE: usize = 8;
    let gid = thread::index_1d().get();
    let wid = (gid / 32) as usize;
    let lane = (gid % 32) as usize;
    let rows = rows as usize;
    let bt = bt as usize;
    let ntiles = (bt + TILE - 1) / TILE;
    let tile = wid % ntiles;
    let row = wid / ntiles;
    if row >= rows {
        return;
    }
    let b0 = tile * TILE;
    let ntok = (bt - b0).min(TILE);
    let n = n_in as usize;
    let base = row * n;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    let mut i = lane;
    while i < n {
        let bits = (unsafe { w[base * 2 + 2 * i] } as u16)
            | ((unsafe { w[base * 2 + 2 * i + 1] } as u16) << 8);
        let wv = f32::from_bits((bits as u32) << 16);
        if ntok > 0 {
            a0 += wv * unsafe { x[b0 * n + i] };
        }
        if ntok > 1 {
            a1 += wv * unsafe { x[(b0 + 1) * n + i] };
        }
        if ntok > 2 {
            a2 += wv * unsafe { x[(b0 + 2) * n + i] };
        }
        if ntok > 3 {
            a3 += wv * unsafe { x[(b0 + 3) * n + i] };
        }
        if ntok > 4 {
            a4 += wv * unsafe { x[(b0 + 4) * n + i] };
        }
        if ntok > 5 {
            a5 += wv * unsafe { x[(b0 + 5) * n + i] };
        }
        if ntok > 6 {
            a6 += wv * unsafe { x[(b0 + 6) * n + i] };
        }
        if ntok > 7 {
            a7 += wv * unsafe { x[(b0 + 7) * n + i] };
        }
        i += 32;
    }
    let s0 = warp::reduce_sum_f32(a0);
    let s1 = warp::reduce_sum_f32(a1);
    let s2 = warp::reduce_sum_f32(a2);
    let s3 = warp::reduce_sum_f32(a3);
    let s4 = warp::reduce_sum_f32(a4);
    let s5 = warp::reduce_sum_f32(a5);
    let s6 = warp::reduce_sum_f32(a6);
    let s7 = warp::reduce_sum_f32(a7);
    if lane == 0 {
        if ntok > 0 {
            unsafe { out[b0 * rows + row] = s0 };
        }
        if ntok > 1 {
            unsafe { out[(b0 + 1) * rows + row] = s1 };
        }
        if ntok > 2 {
            unsafe { out[(b0 + 2) * rows + row] = s2 };
        }
        if ntok > 3 {
            unsafe { out[(b0 + 3) * rows + row] = s3 };
        }
        if ntok > 4 {
            unsafe { out[(b0 + 4) * rows + row] = s4 };
        }
        if ntok > 5 {
            unsafe { out[(b0 + 5) * rows + row] = s5 };
        }
        if ntok > 6 {
            unsafe { out[(b0 + 6) * rows + row] = s6 };
        }
        if ntok > 7 {
            unsafe { out[(b0 + 7) * rows + row] = s7 };
        }
    }
}

/// Batched embedding row dequant: block per token, `rows[t]` is the token id
/// (row index in blocks). Mirrors `q5k_dequant_row` per row.
#[kernel]
pub fn q5k_embed_batch(w: &[u8], out: &mut [f32], rows: &[u32], n_blocks: u32, bt: u32) {
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    if blk >= bt as usize {
        return;
    }
    let g = (tid / 64) as usize;
    let l = tid % 64;
    let l = l % 32;
    let nb = n_blocks as usize;
    let row_base = unsafe { rows[blk] } as usize * nb;
    let out_base = blk * nb * 256;
    let mut b = 0;
    while b < nb {
        let off = (row_base + b) * 176;
        let d = f16_bits_to_f32(read_u16_le(w, off));
        let dmin = f16_bits_to_f32(read_u16_le(w, off + 2));
        let (sc0, m0) = get_scale_min_k4(2 * g, w, off + 4);
        let (sc1, m1) = get_scale_min_k4(2 * g + 1, w, off + 4);
        let d0 = d * sc0 as f32;
        let n0 = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let n1 = dmin * m1 as f32;
        let byte = unsafe { w[off + 48 + 32 * g + l] };
        let qh = unsafe { w[off + 16 + l] };
        let q0 = ((byte & 15) as i32) | ((((qh >> (2 * g)) & 1) as i32) << 4);
        let q1 = ((byte >> 4) as i32) | ((((qh >> (2 * g + 1)) & 1) as i32) << 4);
        unsafe {
            out[out_base + b * 256 + 64 * g + l] = d0 * q0 as f32 - n0;
            out[out_base + b * 256 + 64 * g + 32 + l] = d1 * q1 as f32 - n1;
        }
        b += 1;
    }
}

/// Batched `vec_dot`: block per token, same strided loop and block sum.
#[kernel]
pub fn vec_dot_batch(a: &[f32], b: &[f32], out: &mut [f32], n: u32, bt: u32) {
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    if blk >= bt as usize {
        return;
    }
    let n = n as usize;
    let base = blk * n;
    let mut acc = 0.0f32;
    let mut i = tid;
    while i < n {
        acc += unsafe { a[base + i] } * unsafe { b[i] };
        i += 256;
    }
    let sum = block_sum_256(acc);
    if tid == 0 {
        unsafe { out[blk] = sum };
    }
}

/// Batched `hc_bcast`: `res[t*HC*n + c*n + i] = x[t*n + i]`.
#[kernel]
pub fn hc_bcast_batch(x: &[f32], res: &mut [f32], n: u32, hc_count: u32, bt: u32) {
    let i = thread::index_1d().get();
    let n = n as usize;
    let hc = hc_count as usize;
    let per = hc * n;
    if i < bt as usize * per {
        let t = i / per;
        let e = (i % per) % n;
        unsafe { res[i] = x[t * n + e] };
    }
}

/// Batched `hc_grouped_norm`: block per (token, stream), same body.
#[kernel]
pub fn hc_grouped_norm_batch(
    res: &[f32],
    gamma: &[f32],
    xn: &mut [f32],
    n: u32,
    hc_count: u32,
    eps: f32,
    bt: u32,
) {
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let hc = hc_count as usize;
    let t = blk / hc;
    let c = blk % hc;
    if t >= bt as usize {
        return;
    }
    let n = n as usize;
    let base = (t * hc + c) * n;
    let gbase = c * n;
    let mut acc = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = unsafe { res[base + i] };
        acc += v * v;
        i += 256;
    }
    let sum = block_sum_256(acc);
    let scale = 1.0 / ((sum / n as f32) + eps).sqrt();
    i = tid;
    while i < n {
        unsafe {
            xn[base + i] = res[base + i] * scale * gamma[gbase + i];
        }
        i += 256;
    }
}

/// Batched `hc_mix_mean`: thread per (token, embd element).
#[kernel]
pub fn hc_mix_mean_batch(
    xn: &[f32],
    gate: &[f32],
    mixed: &mut [f32],
    n: u32,
    hc_count: u32,
    inv_hc: f32,
    bt: u32,
) {
    let i = thread::index_1d().get();
    let n = n as usize;
    let hc = hc_count as usize;
    if i < bt as usize * n {
        let t = i / n;
        let e = i % n;
        let base = t * hc * n;
        let mut s = 0.0f32;
        let mut c = 0;
        while c < hc {
            let g = unsafe { gate[base + c * n + e] };
            s += unsafe { xn[base + c * n + e] } * (1.0 / (1.0 + (-g).exp()));
            c += 1;
        }
        unsafe { mixed[i] = s * inv_hc };
    }
}

/// Fused `hc_combine` + `hc_grouped_norm`: updates the residual streams with
/// the block output and immediately RMS-normalizes the updated rows into `xn`.
/// Saves a full residual read and one launch between every mixer and the next
/// HC mix.
#[kernel]
pub fn hc_combine_norm_batch(
    res: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    gamma: &[f32],
    xn: &mut [f32],
    n: u32,
    hc_count: u32,
    eps: f32,
    inv_hc: f32,
    bt: u32,
) {
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let hc = hc_count as usize;
    let t = blk / hc;
    let c = blk % hc;
    if t >= bt as usize {
        return;
    }
    let n = n as usize;
    let base = (t * hc + c) * n;
    let gbase = c * n;
    let w = 2.0 * (1.0 / (1.0 + (-unsafe { inject[t * hc + c] } * inv_hc).exp()));
    let mut acc = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = unsafe { res[base + i] + block_out[t * n + i] * w };
        unsafe { res[base + i] = v };
        acc += v * v;
        i += 256;
    }
    let sum = block_sum_256(acc);
    let scale = 1.0 / ((sum / n as f32) + eps).sqrt();
    i = tid;
    while i < n {
        unsafe {
            xn[base + i] = res[base + i] * scale * gamma[gbase + i];
        }
        i += 256;
    }
}

/// Batched `hc_combine`.
#[kernel]
pub fn hc_combine_batch(
    res: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    n: u32,
    hc_count: u32,
    inv_hc: f32,
    bt: u32,
) {
    let i = thread::index_1d().get();
    let n = n as usize;
    let hc = hc_count as usize;
    let per = hc * n;
    if i < bt as usize * per {
        let t = i / per;
        let rem = i % per;
        let c = rem / n;
        let e = rem % n;
        let w = 2.0 * (1.0 / (1.0 + (-unsafe { inject[t * hc + c] } * inv_hc).exp()));
        unsafe {
            res[i] = res[i] + block_out[t * n + e] * w;
        }
    }
}

/// Batched `weighted_add`: thread per (token, element), same slot order.
#[kernel]
pub fn weighted_add_batch(
    out: &mut [f32],
    contribs: &[f32],
    weights: &[f32],
    n_sel: u32,
    n: u32,
    bt: u32,
) {
    let i = thread::index_1d().get();
    let n = n as usize;
    let k = n_sel as usize;
    if i < bt as usize * n {
        let t = i / n;
        let j = i % n;
        let mut acc = 0.0f32;
        let mut ei = 0;
        while ei < k {
            acc += unsafe { contribs[(t * k + ei) * n + j] } * unsafe { weights[t * k + ei] };
            ei += 1;
        }
        unsafe { out[i] = acc };
    }
}

/// Batched `shared_add`: thread per (token, element).
#[kernel]
pub fn shared_add_batch(out: &mut [f32], sh: &[f32], shgate: &[f32], n: u32, bt: u32) {
    let i = thread::index_1d().get();
    let n = n as usize;
    if i < bt as usize * n {
        let t = i / n;
        let g = 1.0 / (1.0 + (-unsafe { shgate[t] }).exp());
        unsafe { out[i] = out[i] + sh[i] * g };
    }
}

/// Batched `softmax_1d`: block per row (n <= 256).
#[kernel]
pub fn softmax_rows(x: &mut [f32], n: u32, bt: u32) {
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    if blk >= bt as usize {
        return;
    }
    let n = n as usize;
    let base = blk * n;
    let mut v = f32::MIN;
    if tid < n {
        v = unsafe { x[base + tid] };
    }
    let m = block_max_256(v);
    if tid < n {
        unsafe { x[base + tid] = (unsafe { x[base + tid] } - m).exp() };
    }
    thread::sync_threads();
    let mut s = 0.0f32;
    if tid < n {
        s = unsafe { x[base + tid] };
    }
    let sum = block_sum_256(s);
    if tid < n {
        unsafe { x[base + tid] = unsafe { x[base + tid] } / sum };
    }
}

/// Batched `rms_norm`: block per row of length `n`, `nrows` rows.
#[kernel]
pub fn rms_norm_rows(x: &[f32], gamma: &[f32], out: &mut [f32], n: u32, eps: f32, nrows: u32) {
    let gid = thread::index_1d().get();
    let row = gid / 256;
    let tid = gid % 256;
    if row >= nrows as usize {
        return;
    }
    let n = n as usize;
    let base = row * n;
    let mut acc = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = unsafe { x[base + i] };
        acc += v * v;
        i += 256;
    }
    let sum = block_sum_256(acc);
    let mean = sum / n as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    i = tid;
    while i < n {
        unsafe { out[base + i] = x[base + i] * scale * gamma[i] };
        i += 256;
    }
}

/// Batched `sigmoid_mul` over `bt * n` elements.
#[kernel]
pub fn sigmoid_mul_rows(x: &mut [f32], z: &[f32], n: u32, bt: u32) {
    let i = thread::index_1d().get();
    if i < bt as usize * n as usize {
        let zi = unsafe { z[i] };
        unsafe { x[i] = x[i] * (1.0 / (1.0 + (-zi).exp())) };
    }
}

/// Batched `silu_mul` over `bt * n` elements.
#[kernel]
pub fn silu_mul_rows(x: &mut [f32], y: &[f32], n: u32, bt: u32) {
    let i = thread::index_1d().get();
    if i < bt as usize * n as usize {
        let xi = unsafe { x[i] };
        let v = xi * (1.0 / (1.0 + (-xi).exp())) * unsafe { y[i] };
        unsafe { x[i] = v };
    }
}

/// Batched `silu_scaled` over `bt * n` elements.
#[kernel]
pub fn silu_scaled_rows(x: &mut [f32], scale: f32, n: u32, bt: u32) {
    let i = thread::index_1d().get();
    if i < bt as usize * n as usize {
        let v = unsafe { x[i] } * scale;
        unsafe { x[i] = v * (1.0 / (1.0 + (-v).exp())) };
    }
}

/// Batched `gdn_beta_g` over `bt * vh` heads.
#[kernel]
pub fn gdn_beta_g_batch(
    beta_raw: &[f32],
    alpha_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    beta: &mut [f32],
    g: &mut [f32],
    vh: u32,
    bt: u32,
) {
    let i = thread::index_1d().get();
    let vh = vh as usize;
    if i < bt as usize * vh {
        let h = i % vh;
        let b = unsafe { beta_raw[i] };
        let a = unsafe { alpha_raw[i] + dt_bias[h] };
        let sp = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
        let ssm_a_h = unsafe { ssm_a[h] };
        unsafe {
            beta[i] = 1.0 / (1.0 + (-b).exp());
            g[i] = sp * ssm_a_h;
        }
    }
}

/// Combined beta/alpha prefill gate: `ba_raw` has per-token rows
/// `[beta_raw vh][alpha_raw vh]` from one fused Q8 GEMM.
#[kernel]
pub fn gdn_beta_g_batch_comb(
    ba_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    beta: &mut [f32],
    g: &mut [f32],
    vh: u32,
    bt: u32,
) {
    let i = thread::index_1d().get();
    let vh = vh as usize;
    if i < bt as usize * vh {
        let h = i % vh;
        let row = (i / vh) * 2 * vh;
        let b = unsafe { ba_raw[row + h] };
        let a = unsafe { ba_raw[row + vh + h] + dt_bias[h] };
        let sp = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
        let ssm_a_h = unsafe { ssm_a[h] };
        unsafe {
            beta[i] = 1.0 / (1.0 + (-b).exp());
            g[i] = sp * ssm_a_h;
        }
    }
}

/// Batched `gdn_conv`: 32 channels x 32 positions per block, with the
/// `kern-1` history rows staged into shared memory. The convolution is FIR
/// over the raw qkv stream, so positions are independent; block `y == 0`
/// also writes the shifted history for the next chunk. Same per-position
/// arithmetic/order as `gdn_conv`.
#[kernel]
pub fn gdn_conv_batch(
    conv_out: &mut [f32],
    hist: &mut [f32],
    qkv: &[f32],
    w: &[f32],
    ch: u32,
    kern: u32,
    bt: u32,
    ch_tiles: u32,
) {
    const CT: usize = 32;
    const PT: usize = 32;
    static mut SQ: SharedArray<f32, 1280> = SharedArray::UNINIT;
    let gid = thread::index_1d().get();
    let block = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let ch = ch as usize;
    let kern = kern as usize;
    let bt = bt as usize;
    let ct = ch_tiles.max(1) as usize;
    if ch == 0 || kern == 0 || kern > 8 || bt == 0 {
        return;
    }
    let bx = block % ct;
    let by = block / ct;
    let c0 = bx * CT;
    let p0 = by * PT;
    if c0 >= ch || p0 >= bt {
        return;
    }
    let rows = PT + kern - 1;
    let mut idx = tid;
    while idx < rows * CT {
        let r = idx / CT;
        let cl = idx % CT;
        let cg = c0 + cl;
        let pos = p0 as isize + r as isize - (kern as isize - 1);
        let v = if cg < ch {
            if pos >= 0 {
                let p = pos as usize;
                if p < bt {
                    unsafe { qkv[p * ch + cg] }
                } else {
                    0.0
                }
            } else {
                let hj = (pos + kern as isize - 1) as usize;
                if hj < kern - 1 {
                    unsafe { hist[hj * ch + cg] }
                } else {
                    0.0
                }
            }
        } else {
            0.0
        };
        unsafe { SQ[idx] = v };
        idx += 256;
    }
    thread::sync_threads();
    let cl = tid % CT;
    let pl = tid / CT;
    let c = c0 + cl;
    if by == 0 && tid < CT && c < ch {
        let mut j = 0usize;
        while j < kern - 1 {
            let pos = bt as isize - (kern as isize - 1) + j as isize;
            let v = if pos >= 0 {
                unsafe { qkv[pos as usize * ch + c] }
            } else {
                let hj = (pos + kern as isize - 1) as usize;
                unsafe { hist[hj * ch + c] }
            };
            unsafe { hist[j * ch + c] = v };
            j += 1;
        }
    }
    if c >= ch {
        return;
    }
    let mut wv = [0.0f32; 8];
    let mut k = 0usize;
    while k < kern {
        wv[k] = unsafe { w[k * ch + c] };
        k += 1;
    }
    let mut rep = 0usize;
    while rep < PT / 8 {
        let local = pl + rep * 8;
        let p = p0 + local;
        if p < bt {
            let mut acc = 0.0f32;
            k = 0;
            while k < kern {
                let v = unsafe { SQ[(local + k) * CT + cl] };
                acc += wv[k] * v;
                k += 1;
            }
            let x = acc;
            unsafe { conv_out[p * ch + c] = x * (1.0 / (1.0 + (-x).exp())) };
        }
        rep += 1;
    }
}

/// Batched GDN q/k L2 norms: one block per (token, head, q-or-k). Reads the q
/// region at `t*ch_stride + head*st` and the k region at
/// `t*ch_stride + q_elems + head*st`. Same body as `gdn_l2_norm`.
#[kernel]
pub fn gdn_l2_norm_qk_batch(
    g_conv: &[f32],
    qn: &mut [f32],
    kn: &mut [f32],
    ch_stride: u32,
    q_elems: u32,
    kh: u32,
    st: u32,
    eps: f32,
    bt: u32,
) {
    let gid = thread::index_1d().get();
    let row = gid / 256;
    let tid = gid % 256;
    let kh = kh as usize;
    let n = st as usize;
    if row >= bt as usize * 2 * kh {
        return;
    }
    let t = row / (2 * kh);
    let r = row % (2 * kh);
    if r < kh {
        let xbase = t * ch_stride as usize + r * n;
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < n {
            let v = unsafe { g_conv[xbase + i] };
            acc += v * v;
            i += 256;
        }
        let sum = block_sum_256(acc);
        let mean = sum / n as f32;
        let scale1 = 1.0 / (mean + eps / n as f32).sqrt();
        let scale2 = 1.0 / (n as f32).sqrt();
        let obase = (t * kh + r) * n;
        i = tid;
        while i < n {
            unsafe { qn[obase + i] = g_conv[xbase + i] * scale1 * scale2 };
            i += 256;
        }
    } else {
        let head = r - kh;
        let xbase = t * ch_stride as usize + q_elems as usize + head * n;
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < n {
            let v = unsafe { g_conv[xbase + i] };
            acc += v * v;
            i += 256;
        }
        let sum = block_sum_256(acc);
        let mean = sum / n as f32;
        let scale1 = 1.0 / (mean + eps / n as f32).sqrt();
        let scale2 = 1.0 / (n as f32).sqrt();
        let obase = (t * kh + head) * n;
        i = tid;
        while i < n {
            unsafe { kn[obase + i] = g_conv[xbase + i] * scale1 * scale2 };
            i += 256;
        }
    }
}

/// Batched `gdn_recurrence`: one block per v-head (as the single-token
/// kernel), looping positions inside. State is read/written per position ->
/// bit-identical per position. `v` is read directly from `g_conv` at
/// `p*ch_stride + v_off + h*st`.
#[kernel]
pub fn gdn_recurrence_batch(
    state: &mut [f32],
    qn: &[f32],
    kn: &[f32],
    g_conv: &[f32],
    v_off: u32,
    ch_stride: u32,
    beta: &[f32],
    g: &[f32],
    out: &mut [f32],
    st: u32,
    kh: u32,
    vh: u32,
    bt: u32,
) {
    const ST: usize = 128;
    const WARPS: usize = 8;
    const RB: usize = 8;
    const TP: usize = 8;
    const ROWS_BLOCK: usize = ST / RB;
    const RPW: usize = ROWS_BLOCK / WARPS;
    static mut SK: SharedArray<f32, 1024> = SharedArray::UNINIT;
    static mut SQ: SharedArray<f32, 1024> = SharedArray::UNINIT;
    static mut SV: SharedArray<f32, 1024> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 16> = SharedArray::UNINIT;
    let gid = thread::index_1d().get();
    let block = (gid / 256) as usize;
    let tid = gid % 256;
    let warp = tid / 32;
    let lane = tid % 32;
    let h = (block / RB) as u32;
    let rb = block % RB;
    if h >= vh {
        return;
    }
    let hh = h as usize;
    let khead = (h % kh) as usize;
    let kh = kh as usize;
    let vhu = vh as usize;
    let qscale = 1.0 / (st as f32).sqrt();
    let j0 = rb * ROWS_BLOCK + warp * RPW;
    let j1 = j0 + 1;
    let base = hh * ST * ST;
    let row0 = base + j0 * ST;
    let row1 = base + j1 * ST;
    let mut a0 = unsafe { state[row0 + lane] };
    let mut a1 = unsafe { state[row0 + lane + 32] };
    let mut a2 = unsafe { state[row0 + lane + 64] };
    let mut a3 = unsafe { state[row0 + lane + 96] };
    let mut b0 = unsafe { state[row1 + lane] };
    let mut b1 = unsafe { state[row1 + lane + 32] };
    let mut b2 = unsafe { state[row1 + lane + 64] };
    let mut b3 = unsafe { state[row1 + lane + 96] };
    let mut p = 0usize;
    while p < bt as usize {
        let n_chunk = (bt as usize - p).min(TP);
        let mut idx = tid;
        while idx < TP * ST {
            let tt = idx / ST;
            let d = idx % ST;
            let (kv, qv, vv) = if tt < n_chunk {
                let tok = p + tt;
                unsafe {
                    (
                        kn[(tok * kh + khead) * ST + d],
                        qn[(tok * kh + khead) * ST + d],
                        g_conv[tok * ch_stride as usize + v_off as usize + hh * ST + d],
                    )
                }
            } else {
                (0.0, 0.0, 0.0)
            };
            unsafe {
                SK[idx] = kv;
                SQ[idx] = qv;
                SV[idx] = vv;
            }
            idx += 256;
        }
        if tid < TP {
            let tt = tid;
            if tt < n_chunk {
                let tok = p + tt;
                unsafe {
                    SB[tt] = beta[tok * vhu + hh];
                    SB[TP + tt] = g[tok * vhu + hh].exp();
                }
            } else {
                unsafe {
                    SB[tt] = 0.0;
                    SB[TP + tt] = 0.0;
                }
            }
        }
        thread::sync_threads();
        let mut tt = 0usize;
        while tt < n_chunk {
            let off = tt * ST;
            let beta_h = unsafe { SB[tt] };
            let decay = unsafe { SB[TP + tt] };
            let k0 = unsafe { SK[off + lane] };
            let k1 = unsafe { SK[off + lane + 32] };
            let k2 = unsafe { SK[off + lane + 64] };
            let k3 = unsafe { SK[off + lane + 96] };
            let q0 = unsafe { SQ[off + lane] };
            let q1 = unsafe { SQ[off + lane + 32] };
            let q2 = unsafe { SQ[off + lane + 64] };
            let q3 = unsafe { SQ[off + lane + 96] };

            a0 *= decay;
            a1 *= decay;
            a2 *= decay;
            a3 *= decay;
            let sk_a = warp::reduce_sum_f32(a0 * k0 + a1 * k1 + a2 * k2 + a3 * k3);
            let d_a = (unsafe { SV[off + j0] } - sk_a) * beta_h;
            a0 += k0 * d_a;
            a1 += k1 * d_a;
            a2 += k2 * d_a;
            a3 += k3 * d_a;
            let o_a = warp::reduce_sum_f32(a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3);

            b0 *= decay;
            b1 *= decay;
            b2 *= decay;
            b3 *= decay;
            let sk_b = warp::reduce_sum_f32(b0 * k0 + b1 * k1 + b2 * k2 + b3 * k3);
            let d_b = (unsafe { SV[off + j1] } - sk_b) * beta_h;
            b0 += k0 * d_b;
            b1 += k1 * d_b;
            b2 += k2 * d_b;
            b3 += k3 * d_b;
            let o_b = warp::reduce_sum_f32(b0 * q0 + b1 * q1 + b2 * q2 + b3 * q3);

            if lane == 0 {
                let tok = p + tt;
                unsafe {
                    out[tok * vhu * ST + hh * ST + j0] = o_a * qscale;
                    out[tok * vhu * ST + hh * ST + j1] = o_b * qscale;
                }
            }
            tt += 1;
        }
        thread::sync_threads();
        p += n_chunk;
    }
    unsafe {
        state[row0 + lane] = a0;
        state[row0 + lane + 32] = a1;
        state[row0 + lane + 64] = a2;
        state[row0 + lane + 96] = a3;
        state[row1 + lane] = b0;
        state[row1 + lane + 32] = b1;
        state[row1 + lane + 64] = b2;
        state[row1 + lane + 96] = b3;
    }
}

/// WY-form GDN prep (phase 2.3): one block per (sub-chunk, k-head).
/// Computes gamma, T = (I+A)^-1 and P per v-head into device scratch;
/// `tinv`/`pmat` are stored transposed (column-major: [s*32+t]) so the scan
/// kernel's lane-per-token loads are coalesced. C=32, st=128 fixed.
#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn gdn_wy_prep_batch(
    qn: &[f32],
    kn: &[f32],
    beta: &[f32],
    g: &[f32],
    gamma: &mut [f32],
    tinv: &mut [f32],
    pmat: &mut [f32],
    bt: u32,
    kh: u32,
    vh: u32,
) {
    const C: usize = 32;
    const ST: usize = 128;
    static mut K_T: SharedArray<f32, 4096> = SharedArray::UNINIT;
    static mut WORK: SharedArray<f32, 4096> = SharedArray::UNINIT;
    static mut GAMMA: SharedArray<f32, 32> = SharedArray::UNINIT;
    let gid = thread::index_1d().get();
    let block = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let kh_u = kh as usize;
    let vh_u = vh as usize;
    let bt_u = bt as usize;
    let khi = block % kh_u;
    let si = block / kh_u;
    if vh_u == 0 || kh_u == 0 || si * C >= bt_u {
        return;
    }
    // K transposed [d][t] in shared (also read by QK against global Q).
    let mut idx = tid;
    while idx < C * ST {
        let t = idx / ST;
        let d = idx % ST;
        let tok = si * C + t;
        let v = if tok < bt_u {
            unsafe { kn[(tok * kh_u + khi) * ST + d] }
        } else {
            0.0
        };
        unsafe {
            K_T[d * C + t] = v;
        }
        idx += 256;
    }
    thread::sync_threads();
    // KK = K K^T into WORK[0..1024], QK = Q K^T into WORK[1024..2048].
    let mut p = tid;
    while p < C * C {
        let t = p / C;
        let i = p % C;
        let tok = si * C + t;
        let mut kk = 0.0f32;
        let mut qk = 0.0f32;
        let mut d = 0usize;
        while d < ST {
            let kt = unsafe { K_T[d * C + t] };
            let ki = unsafe { K_T[d * C + i] };
            kk += kt * ki;
            let qv = if tok < bt_u {
                unsafe { qn[(tok * kh_u + khi) * ST + d] }
            } else {
                0.0
            };
            qk += qv * ki;
            d += 1;
        }
        unsafe {
            WORK[p] = kk;
            WORK[1024 + p] = qk;
        }
        p += 256;
    }
    thread::sync_threads();
    let mut h = khi;
    while h < vh_u {
        let out_slice = (si * vh_u + h) * (C * C);
        if tid == 0 {
            let mut acc = 0.0f32;
            let mut t = 0usize;
            while t < C {
                let tok = si * C + t;
                let gv = if tok < bt_u {
                    unsafe { g[tok * vh_u + h] }
                } else {
                    0.0
                };
                acc += gv;
                unsafe {
                    GAMMA[t] = acc;
                    gamma[(si * vh_u + h) * C + t] = acc;
                }
                t += 1;
            }
        }
        thread::sync_threads();
        // A into WORK[2048..3072]; P transposed into global pmat.
        let mut p = tid;
        while p < C * C {
            let t = p / C;
            let i = p % C;
            let gt = unsafe { GAMMA[t] };
            let gi = unsafe { GAMMA[i] };
            let e = (gt - gi).exp();
            let tok = si * C + t;
            let b = if tok < bt_u {
                unsafe { beta[tok * vh_u + h] }
            } else {
                0.0
            };
            let kk = unsafe { WORK[p] };
            let qk = unsafe { WORK[1024 + p] };
            unsafe {
                WORK[2048 + p] = if i < t { b * e * kk } else { 0.0 };
                pmat[out_slice + i * C + t] = if i <= t { e * qk } else { 0.0 };
            }
            p += 256;
        }
        thread::sync_threads();
        // T = (I+A)^-1 into WORK[3072..4096]: one thread per column.
        if tid < C {
            let j = tid;
            let mut z = 0usize;
            while z < j {
                unsafe {
                    WORK[3072 + z * C + j] = 0.0;
                }
                z += 1;
            }
            let mut i = j;
            while i < C {
                let mut s = if i == j {
                    1.0f32
                } else {
                    unsafe { WORK[2048 + i * C + j] }
                };
                if i > j {
                    let mut l = j + 1;
                    while l < i {
                        let a = unsafe { WORK[2048 + i * C + l] };
                        let t_lj = unsafe { WORK[3072 + l * C + j] };
                        s += a * t_lj;
                        l += 1;
                    }
                    s = -s;
                }
                unsafe {
                    WORK[3072 + i * C + j] = s;
                }
                i += 1;
            }
        }
        thread::sync_threads();
        // Store T transposed: tinv[col*C + row].
        let mut p = tid;
        while p < C * C {
            let row = p / C;
            let col = p % C;
            let v = unsafe { WORK[3072 + p] };
            unsafe {
                tinv[out_slice + col * C + row] = v;
            }
            p += 256;
        }
        thread::sync_threads();
        h += kh_u;
    }
}

/// WY-form GDN scan (phase 2.3): one block per (v-head, 16 value rows),
/// looping sub-chunks C=32 in order. S K^T / S Q^T and the state update run
/// on FP16 tensor cores (m16n8k16, FP32 accumulate); T Y / P D are small
/// per-sub-chunk f32 matmuls computed by the warps.
#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn gdn_wy_scan_batch(
    state: &mut [f32],
    qn: &[f32],
    kn: &[f32],
    g_conv: &[f32],
    beta: &[f32],
    gamma: &[f32],
    tinv: &[f32],
    pmat: &[f32],
    out: &mut [f32],
    v_off: u32,
    ch_stride: u32,
    bt: u32,
    kh: u32,
    vh: u32,
) {
    const C: usize = 32;
    const ST: usize = 128;
    const RPB: usize = 16;
    const NRB: usize = ST / RPB;
    // Packed f16 word strides (bank-conflict free for the 8x4 lane layout).
    const KWS: usize = 68; // 64 words = 128 keys, padded
    const TWS: usize = 20; // 16 words = 32 tokens, padded
    static mut S_S: SharedArray<f32, 2048> = SharedArray::UNINIT;
    static mut S_KB: SharedArray<u32, { 32 * 68 }> = SharedArray::UNINIT;
    static mut S_QB: SharedArray<u32, { 32 * 68 }> = SharedArray::UNINIT;
    static mut S_SB: SharedArray<u32, { 16 * 68 }> = SharedArray::UNINIT;
    static mut S_WD: SharedArray<u32, { 16 * 20 }> = SharedArray::UNINIT;
    static mut S_KST: SharedArray<u32, { 128 * 20 }> = SharedArray::UNINIT;
    static mut S_QS: SharedArray<f32, 512> = SharedArray::UNINIT;
    static mut S_Y: SharedArray<f32, 512> = SharedArray::UNINIT;
    static mut S_D: SharedArray<f32, 512> = SharedArray::UNINIT;
    static mut S_AUX: SharedArray<f32, 100> = SharedArray::UNINIT;
    let kb_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S_KB) };
    let qb_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S_QB) };
    let sb_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S_SB) };
    let wd_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S_WD) };
    let kst_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S_KST) };
    let gid = thread::index_1d().get();
    let block = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let warp = tid / 32;
    let lane = tid % 32;
    let group = lane / 4;
    let tig = lane % 4;
    let kh_u = kh as usize;
    let vh_u = vh as usize;
    let bt_u = bt as usize;
    let v_off_u = v_off as usize;
    let ch_u = ch_stride as usize;
    let h = block / NRB;
    let jb = block % NRB;
    if h >= vh_u || warp >= 8 {
        return;
    }
    let khead = h % kh_u;
    let j0 = jb * RPB;
    let state_base = h * ST * ST;
    let mut idx = tid;
    while idx < RPB * ST {
        let jr = idx / ST;
        let i = idx % ST;
        unsafe {
            S_S[idx] = state[state_base + (j0 + jr) * ST + i];
        }
        idx += 256;
    }
    thread::sync_threads();
    let n_sub = bt_u.div_ceil(C);
    let qscale = 1.0f32 / (ST as f32).sqrt();
    let mut si = 0usize;
    while si < n_sub {
        // Stage K/Q (f16 packed words along the 128 keys) and the state tile.
        let mut idx = tid;
        while idx < C * 64 {
            let t = idx / 64;
            let w = idx % 64;
            let tok = si * C + t;
            let (k0, k1, q0, q1) = if tok < bt_u {
                let off = (tok * kh_u + khead) * ST + 2 * w;
                unsafe { (kn[off], kn[off + 1], qn[off], qn[off + 1]) }
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            unsafe {
                S_KB[t * KWS + w] = cvt_f16x2_f32(k0, k1);
                S_QB[t * KWS + w] = cvt_f16x2_f32(q0, q1);
            }
            idx += 256;
        }
        let mut idx = tid;
        while idx < RPB * 64 {
            let jr = idx / 64;
            let w = idx % 64;
            let lo = unsafe { S_S[jr * ST + 2 * w] };
            let hi = unsafe { S_S[jr * ST + 2 * w + 1] };
            unsafe {
                S_SB[jr * KWS + w] = cvt_f16x2_f32(lo, hi);
            }
            idx += 256;
        }
        if tid < C {
            let t = tid;
            let tok = si * C + t;
            let b = if tok < bt_u {
                unsafe { beta[tok * vh_u + h] }
            } else {
                0.0
            };
            let gt = unsafe { gamma[(si * vh_u + h) * C + t] };
            let sigma = unsafe { gamma[(si * vh_u + h) * C + C - 1] };
            unsafe {
                S_AUX[t] = b;
                S_AUX[32 + t] = gt.exp();
                S_AUX[64 + t] = (sigma - gt).exp();
                if t == 0 {
                    S_AUX[96] = sigma.exp();
                }
            }
        }
        thread::sync_threads();
        // SK (warps 0..3) and QS (warps 4..7): M=tokens(32), N=value rows(16),
        // K=keys(128). Each warp: 16 tokens x 8 value rows x 8 K16 steps.
        {
            let is_q = warp >= 4;
            let wlocal = warp & 3;
            let tk_half = wlocal & 1;
            let row_half = wlocal >> 1;
            let a_src = if is_q { qb_p } else { kb_p };
            let b_src = sb_p;
            let r0 = tk_half * 16 + group;
            let b0row = row_half * 8 + group;
            let mut c = [0.0f32; 4];
            let mut kk = 0usize;
            while kk < 8 {
                let ap = kk * 8 + tig;
                let a = unsafe {
                    [
                        *a_src.add(r0 * KWS + ap),
                        *a_src.add((r0 + 8) * KWS + ap),
                        *a_src.add(r0 * KWS + ap + 4),
                        *a_src.add((r0 + 8) * KWS + ap + 4),
                    ]
                };
                let b = unsafe {
                    [
                        *b_src.add(b0row * KWS + ap),
                        *b_src.add(b0row * KWS + ap + 4),
                    ]
                };
                c = unsafe { wmma::mma_m16n8k16_f32_f16(c, a, b) };
                kk += 1;
            }
            let mut j = 0usize;
            while j < 4 {
                let tok = tk_half * 16 + group + if j >= 2 { 8 } else { 0 };
                let jr = row_half * 8 + tig * 2 + (j & 1);
                let v = c[j];
                if is_q {
                    unsafe {
                        S_QS[jr * C + tok] = v;
                    }
                } else {
                    let tok_g = si * C + tok;
                    let vv = if tok_g < bt_u {
                        unsafe { g_conv[tok_g * ch_u + v_off_u + h * ST + j0 + jr] }
                    } else {
                        0.0
                    };
                    let beta_l = unsafe { S_AUX[tok] };
                    let eg_l = unsafe { S_AUX[32 + tok] };
                    unsafe {
                        S_Y[jr * C + tok] = beta_l * (vv - eg_l * v);
                    }
                }
                j += 1;
            }
        }
        thread::sync_threads();
        // D = T * Y. T transposed: tinv[s*C + t].
        let tbase = (si * vh_u + h) * (C * C);
        let mut idx = tid;
        while idx < RPB * C {
            let jr = idx / C;
            let t = idx % C;
            let mut acc = 0.0f32;
            let mut s = 0usize;
            while s < C {
                let tv = unsafe { tinv[tbase + s * C + t] };
                acc += tv * unsafe { S_Y[jr * C + s] };
                s += 1;
            }
            unsafe {
                S_D[jr * C + t] = acc;
            }
            idx += 256;
        }
        thread::sync_threads();
        // O = eg*QS + P*D (P transposed: pmat[s*C + t]); write valid outputs.
        let pbase = (si * vh_u + h) * (C * C);
        let mut idx = tid;
        while idx < RPB * C {
            let jr = idx / C;
            let t = idx % C;
            let tok = si * C + t;
            if tok < bt_u {
                let mut acc = 0.0f32;
                let mut s = 0usize;
                while s < C {
                    let pv = unsafe { pmat[pbase + s * C + t] };
                    acc += pv * unsafe { S_D[jr * C + s] };
                    s += 1;
                }
                let eg_l = unsafe { S_AUX[32 + t] };
                let qs = unsafe { S_QS[jr * C + t] };
                unsafe {
                    out[tok * vh_u * ST + h * ST + j0 + jr] = (acc + eg_l * qs) * qscale;
                }
            }
            idx += 256;
        }
        // Stage FP16 operands for the state update: WD (j x tokens) and K
        // transposed (keys x tokens). Both are independent of the T*Y pass.
        let mut idx = tid;
        while idx < RPB * 16 {
            let jr = idx / 16;
            let w = idx % 16;
            let d0 = unsafe { S_D[jr * C + 2 * w] };
            let d1 = unsafe { S_D[jr * C + 2 * w + 1] };
            let w0 = unsafe { S_AUX[64 + 2 * w] };
            let w1 = unsafe { S_AUX[64 + 2 * w + 1] };
            unsafe {
                S_WD[jr * TWS + w] = cvt_f16x2_f32(w0 * d0, w1 * d1);
            }
            idx += 256;
        }
        let mut idx = tid;
        while idx < ST * 16 {
            let i = idx / 16;
            let w = idx % 16;
            let tok0 = si * C + 2 * w;
            let (k0, k1) = if tok0 + 1 < bt_u {
                unsafe {
                    (
                        kn[(tok0 * kh_u + khead) * ST + i],
                        kn[((tok0 + 1) * kh_u + khead) * ST + i],
                    )
                }
            } else if tok0 < bt_u {
                unsafe { (kn[(tok0 * kh_u + khead) * ST + i], 0.0) }
            } else {
                (0.0, 0.0)
            };
            unsafe {
                S_KST[i * TWS + w] = cvt_f16x2_f32(k0, k1);
            }
            idx += 256;
        }
        thread::sync_threads();
        // State update: M=value rows(16), N=keys(128), K=tokens(32);
        // each warp owns 16 keys (two n8 tiles).
        {
            let r0 = group;
            let mut c0 = [0.0f32; 4];
            let mut c1 = [0.0f32; 4];
            let mut kk = 0usize;
            while kk < 2 {
                let ap = kk * 8 + tig;
                let a = unsafe {
                    [
                        *wd_p.add(r0 * TWS + ap),
                        *wd_p.add((r0 + 8) * TWS + ap),
                        *wd_p.add(r0 * TWS + ap + 4),
                        *wd_p.add((r0 + 8) * TWS + ap + 4),
                    ]
                };
                let n0 = warp * 16 + group;
                let n1 = n0 + 8;
                let b0 = unsafe { [*kst_p.add(n0 * TWS + ap), *kst_p.add(n0 * TWS + ap + 4)] };
                let b1 = unsafe { [*kst_p.add(n1 * TWS + ap), *kst_p.add(n1 * TWS + ap + 4)] };
                c0 = unsafe { wmma::mma_m16n8k16_f32_f16(c0, a, b0) };
                c1 = unsafe { wmma::mma_m16n8k16_f32_f16(c1, a, b1) };
                kk += 1;
            }
            let es = unsafe { S_AUX[96] };
            let mut j = 0usize;
            while j < 4 {
                let jr = group + if j >= 2 { 8 } else { 0 };
                let key0 = warp * 16 + tig * 2 + (j & 1);
                let key1 = key0 + 8;
                unsafe {
                    let p0 = jr * ST + key0;
                    S_S[p0] = es * S_S[p0] + c0[j];
                    let p1 = jr * ST + key1;
                    S_S[p1] = es * S_S[p1] + c1[j];
                }
                j += 1;
            }
        }
        thread::sync_threads();
        si += 1;
    }
    let mut idx = tid;
    while idx < RPB * ST {
        let jr = idx / ST;
        let i = idx % ST;
        unsafe {
            state[state_base + (j0 + jr) * ST + i] = S_S[idx];
        }
        idx += 256;
    }
}

/// Batched `qk_prep`: block per (token, q head), pos = pos0 + token.
#[kernel]
pub fn qk_prep_batch(
    qg: &mut [f32],
    kk: &[f32],
    kn: &mut [f32],
    q_norm: &[f32],
    k_norm: &[f32],
    state: &[u32],
    theta_scale: f32,
    eps: f32,
    n_rot: u32,
    n_head: u32,
    n_kv: u32,
    bt: u32,
) {
    const HD: usize = 256;
    let pos0 = state[DS_POS];
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let nh = n_head as usize;
    let nkv = n_kv as usize;
    let t = blk / nh;
    let h = blk % nh;
    if t >= bt as usize {
        return;
    }
    let pos = pos0 + t as u32;
    let qbase = (t * nh + h) * 2 * HD;
    static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
    static mut SK: SharedArray<f32, HD> = SharedArray::UNINIT;
    let q = unsafe { qg[qbase + tid] };
    let qs = 1.0 / ((block_sum_256(q * q) / HD as f32) + eps).sqrt();
    unsafe { SQ[tid] = q * qs * q_norm[tid] };
    if h < nkv {
        let kbase = (t * nkv + h) * HD;
        let k = unsafe { kk[kbase + tid] };
        let ks = 1.0 / ((block_sum_256(k * k) / HD as f32) + eps).sqrt();
        unsafe { SK[tid] = k * ks * k_norm[tid] };
    }
    thread::sync_threads();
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
        unsafe {
            SQ[p] = x0 * c - x1 * s;
            SQ[p + half] = x0 * s + x1 * c;
        }
        if h < nkv {
            let y0 = unsafe { SK[p] };
            let y1 = unsafe { SK[p + half] };
            unsafe {
                SK[p] = y0 * c - y1 * s;
                SK[p + half] = y0 * s + y1 * c;
            }
        }
    }
    thread::sync_threads();
    unsafe { qg[qbase + tid] = SQ[tid] };
    if h < nkv {
        let kbase = (t * nkv + h) * HD;
        unsafe { kn[kbase + tid] = SK[tid] };
    }
}

/// Batched `kv_append`: thread per (token, kv head, dim), row pos0 + token.
#[kernel]
pub fn kv_append_batch(
    kn: &[f32],
    vv: &[f32],
    kv_k: &mut [u16],
    kv_v: &mut [u16],
    state: &[u32],
    ring_mask: u32,
    n_kv: u32,
    head_dim: u32,
    bt: u32,
) {
    let i = thread::index_1d().get();
    let pos0 = state[DS_POS];
    let pos0 = if ring_mask == 0 {
        pos0
    } else {
        pos0 & ring_mask
    };
    let per = n_kv as usize * head_dim as usize;
    if i < bt as usize * per {
        let t = i / per;
        let rem = i % per;
        let base = (pos0 as usize + t) * per + rem;
        let kf = cuda_device::convert::cvt_f16x2_f32(unsafe { kn[i] }, 0.0);
        let vf = cuda_device::convert::cvt_f16x2_f32(unsafe { vv[i] }, 0.0);
        unsafe {
            kv_k[base] = (kf & 0xFFFF) as u16;
            kv_v[base] = (vf & 0xFFFF) as u16;
        }
    }
}

/// Batched attention: block per (token, q head), body of `attend_dense`. If
/// `cells` is empty the dense causal path is used with `n_cells = pos0+t+1`;
/// otherwise `counts[t]` cells from `cells[t*width ..]`.
#[kernel]
pub fn attend_batch(
    qg: &[f32],
    kv_k: &[u16],
    kv_v: &[u16],
    cells: &[u32],
    counts: &[u32],
    out: &mut [f32],
    state: &[u32],
    width: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    bt: u32,
) {
    const HD: usize = 256;
    let pos0 = state[DS_POS];
    let ring_start = state[DS_KV_RING_START];
    let ring_end = state[DS_KV_RING_END];
    const MAX_CELLS: usize = 2051;
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let nh = n_head as usize;
    let t = blk / nh;
    let h = blk % nh;
    if t >= bt as usize {
        return;
    }
    let use_cells = cells.len() > 0;
    let n_cells = if use_cells {
        (unsafe { counts[t] }) as usize
    } else {
        pos0 as usize + t + 1
    };
    let kvh = (h / gqa_group as usize) as u32;
    let kq_scale = 1.0 / (HD as f32).sqrt();
    let qbase = (t * nh + h) * 2 * HD;
    let obase = (t * nh + h) * HD;
    let cbase = t * width as usize;
    static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
    static mut SCORES: SharedArray<f32, MAX_CELLS> = SharedArray::UNINIT;
    unsafe { SQ[tid] = qg[qbase + tid] };
    thread::sync_threads();
    let warp = (tid / 32) as usize;
    let lane = tid % 32;
    let mut c = warp;
    while c < n_cells {
        let cc = if use_cells {
            (unsafe { cells[cbase + c] }) as usize
        } else {
            c
        };
        let mut partial = 0.0f32;
        let mut j = 0;
        while j < 8 {
            let d = lane * 8 + j;
            let kb = unsafe { kv_k[cc * n_kv as usize * HD + kvh as usize * HD + d] };
            let kf = cuda_device::convert::cvt_f32_f16x2_lo(kb as u32);
            partial += unsafe { SQ[d] } * kf;
            j += 1;
        }
        let dot = warp::reduce_sum_f32(partial);
        if lane == 0 {
            unsafe { SCORES[c] = dot * kq_scale };
        }
        c += 8;
    }
    thread::sync_threads();
    let mut m = f32::MIN;
    let mut i = tid;
    while i < n_cells {
        m = m.max(unsafe { SCORES[i] });
        i += 256;
    }
    let m = block_max_256(m);
    i = tid;
    while i < n_cells {
        unsafe { SCORES[i] = (unsafe { SCORES[i] } - m).exp() };
        i += 256;
    }
    thread::sync_threads();
    let mut sum = 0.0f32;
    i = tid;
    while i < n_cells {
        sum += unsafe { SCORES[i] };
        i += 256;
    }
    let sum = block_sum_256(sum);
    i = tid;
    while i < n_cells {
        unsafe { SCORES[i] = unsafe { SCORES[i] } / sum };
        i += 256;
    }
    thread::sync_threads();
    let mut acc = 0.0f32;
    let mut c = 0;
    while c < n_cells {
        let p = unsafe { SCORES[c] };
        let cc = if use_cells {
            (unsafe { cells[cbase + c] }) as usize
        } else {
            c
        };
        let vb = unsafe { kv_v[cc * n_kv as usize * HD + kvh as usize * HD + tid] };
        let vf = cuda_device::convert::cvt_f32_f16x2_lo(vb as u32);
        acc += p * vf;
        c += 1;
    }
    let gate = unsafe { qg[qbase + HD + tid] };
    unsafe { out[obase + tid] = acc * (1.0 / (1.0 + (-gate).exp())) };
}

// ---- host-backed KV cache ---------------------------------------------------
//
// Full-context KV rows live in pinned, device-mapped host memory; VRAM keeps
// a sliding ring of the most recent `kv_resident` cells. A row is either:
//   fp16 (format=0): K u16[elems] | V u16[elems]                       (2048 B)
//   int8 (format=1): K i8[elems] | V i8[elems] | K scales | V scales   (1056 B)
// where scales are one f16 per 64 values, K scales first then V scales.
// Attention reads the ring when the cell is in the valid ring range, otherwise
// the mapped host row (correctness fallback for old/evicted cells).

#[inline]
fn kv_read_u16(row: *const u8, off: usize) -> u16 {
    // SAFETY: callers bound `off` inside the row
    let lo = unsafe { *row.add(off) } as u32;
    let hi = unsafe { *row.add(off + 1) } as u32;
    (lo | (hi << 8)) as u16
}

#[inline]
fn kv_write_u16(row: *mut u8, off: usize, v: u16) {
    // SAFETY: callers bound `off` inside the row
    unsafe {
        *row.add(off) = (v & 0xff) as u8;
        *row.add(off + 1) = (v >> 8) as u8;
    }
}

#[inline]
fn kv_row_ptr<'a>(
    host: &'a [u8],
    ring: &'a [u8],
    stage_kv: &'a [u8],
    stage_table: &[u32],
    row_bytes: usize,
    ring_mask: usize,
    ring_start: u32,
    ring_end: u32,
    cell: u32,
) -> *const u8 {
    let valid = ring_start <= ring_end && cell >= ring_start && cell <= ring_end;
    if !ring.is_empty() && valid {
        let slot = (cell as usize) & ring_mask;
        // SAFETY: slot < ring len / row_bytes (power-of-two ring <= cap)
        return unsafe { ring.as_ptr().add(slot * row_bytes) };
    }
    // Staged old blocks: block directory entry -> slot in stage_kv. A block
    // that is not staged (or the empty table) falls through to mapped host.
    let block = (cell as usize) / 64;
    if !stage_kv.is_empty() && block < stage_table.len() {
        let slot = unsafe { *stage_table.as_ptr().add(block) };
        if slot != u32::MAX {
            let stride = 64 * row_bytes;
            let off = (slot as usize) * stride + ((cell as usize) & 63) * row_bytes;
            if off + row_bytes <= stage_kv.len() {
                // SAFETY: slot/offset bounds checked against stage_kv length
                return unsafe { stage_kv.as_ptr().add(off) };
            }
        }
    }
    // SAFETY: cell < cap (host backing covers cap)
    unsafe { host.as_ptr().add(cell as usize * row_bytes) }
}

#[inline]
fn kv_elem(row: *const u8, elems: usize, elem: usize, format: u32) -> f32 {
    if format == 1 {
        let q = unsafe { *row.add(elem) } as i8 as f32;
        let sc_off = 2 * elems + (elem / 64) * 2;
        let bits = kv_read_u16(row, sc_off) as u32;
        q * cuda_device::convert::cvt_f32_f16x2_lo(bits)
    } else {
        let bits = kv_read_u16(row, elem * 2) as u32;
        cuda_device::convert::cvt_f32_f16x2_lo(bits)
    }
}

#[inline]
fn kv_v_elem(row: *const u8, elems: usize, elem: usize, format: u32) -> f32 {
    if format == 1 {
        let q = unsafe { *row.add(elems + elem) } as i8 as f32;
        let sc_off = 2 * elems + (elems / 64) * 2 + (elem / 64) * 2;
        let bits = kv_read_u16(row, sc_off) as u32;
        q * cuda_device::convert::cvt_f32_f16x2_lo(bits)
    } else {
        let bits = kv_read_u16(row, elems * 2 + elem * 2) as u32;
        cuda_device::convert::cvt_f32_f16x2_lo(bits)
    }
}

/// Host-backed KV append for one decode token (position from state).
#[kernel]
pub fn kv_append_host_f16_state(
    kn: &[f32],
    vv: &[f32],
    host_kv: &mut [u8],
    ring_kv: &mut [u8],
    state: &[u32],
    n_kv: u32,
    head_dim: u32,
    ring_mask: u32,
) {
    let elems = (n_kv * head_dim) as usize;
    let row_bytes = elems * 4;
    let pos = state[DS_POS] as usize;
    let i = thread::index_1d().get();
    if elems == 0 || i >= elems || (pos + 1) * row_bytes > host_kv.len() {
        return;
    }
    let kf = cuda_device::convert::cvt_f16x2_f32(unsafe { kn[i] }, 0.0) as u16;
    let vf = cuda_device::convert::cvt_f16x2_f32(unsafe { vv[i] }, 0.0) as u16;
    let hp = host_kv.as_mut_ptr();
    // SAFETY: host row bounds checked above
    unsafe {
        kv_write_u16(hp.add(pos * row_bytes), i * 2, kf);
        kv_write_u16(hp.add(pos * row_bytes), elems * 2 + i * 2, vf);
    }
    let slot = pos & ring_mask as usize;
    if (slot + 1) * row_bytes <= ring_kv.len() {
        let rp = ring_kv.as_mut_ptr();
        // SAFETY: ring slot bounds checked
        unsafe {
            kv_write_u16(rp.add(slot * row_bytes), i * 2, kf);
            kv_write_u16(rp.add(slot * row_bytes), elems * 2 + i * 2, vf);
        }
    }
}

#[kernel]
pub fn kv_append_host_f16_batch(
    kn: &[f32],
    vv: &[f32],
    host_kv: &mut [u8],
    ring_kv: &mut [u8],
    state: &[u32],
    n_kv: u32,
    head_dim: u32,
    ring_mask: u32,
    bt: u32,
) {
    let elems = (n_kv * head_dim) as usize;
    let pos0 = state[DS_POS];
    let row_bytes = elems * 4;
    let gid = thread::index_1d().get();
    let total = bt as usize * elems;
    if elems == 0 || gid >= total {
        return;
    }
    let t = gid / elems;
    let i = gid % elems;
    let pos = pos0 as usize + t;
    if (pos + 1) * row_bytes > host_kv.len() {
        return;
    }
    let ring_cells = ring_kv.len() / row_bytes;
    let keep_from = if bt as usize > ring_cells {
        pos0 as usize + bt as usize - ring_cells
    } else {
        pos0 as usize
    };
    let kf = cuda_device::convert::cvt_f16x2_f32(unsafe { kn[gid] }, 0.0) as u16;
    let vf = cuda_device::convert::cvt_f16x2_f32(unsafe { vv[gid] }, 0.0) as u16;
    let hp = host_kv.as_mut_ptr();
    // SAFETY: bounds checked above
    unsafe {
        kv_write_u16(hp.add(pos * row_bytes), i * 2, kf);
        kv_write_u16(hp.add(pos * row_bytes), elems * 2 + i * 2, vf);
    }
    let slot = pos & ring_mask as usize;
    if pos >= keep_from && (slot + 1) * row_bytes <= ring_kv.len() {
        let rp = ring_kv.as_mut_ptr();
        // SAFETY: ring slot bounds checked
        unsafe {
            kv_write_u16(rp.add(slot * row_bytes), i * 2, kf);
            kv_write_u16(rp.add(slot * row_bytes), elems * 2 + i * 2, vf);
        }
    }
}

#[inline]
fn kv_quant_group(src: *const f32, n: usize) -> (f32, u32) {
    let mut amax = 0.0f32;
    let mut i = 0;
    while i < n {
        let v = unsafe { *src.add(i) };
        let a = if v < 0.0 { -v } else { v };
        if a > amax {
            amax = a;
        }
        i += 1;
    }
    let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let bits = cuda_device::convert::cvt_f16x2_f32(scale, 0.0);
    (inv, bits)
}

#[inline]
fn kv_quant_val(x: f32, inv: f32) -> i8 {
    let v = x * inv;
    let r = if v >= 0.0 {
        (v + 0.5) as i32
    } else {
        (v - 0.5) as i32
    };
    let c = if r > 127 {
        127
    } else if r < -127 {
        -127
    } else {
        r
    };
    c as i8
}

#[kernel]
pub fn kv_append_host_q8_state(
    kn: &[f32],
    vv: &[f32],
    host_kv: &mut [u8],
    ring_kv: &mut [u8],
    state: &[u32],
    n_kv: u32,
    head_dim: u32,
    ring_mask: u32,
) {
    let elems = (n_kv * head_dim) as usize;
    if elems == 0 || head_dim == 0 || head_dim % 64 != 0 {
        return;
    }
    let groups = (n_kv * (head_dim / 64)) as usize;
    let row_bytes = elems * 2 + (elems / 64) * 4;
    let pos = state[DS_POS] as usize;
    let gid = thread::index_1d().get();
    if gid >= groups || (pos + 1) * row_bytes > host_kv.len() {
        return;
    }
    let gph = (head_dim / 64) as usize;
    let kvh = gid / gph;
    let g = gid % gph;
    let elem0 = kvh * head_dim as usize + g * 64;
    let (invk, sk) = kv_quant_group(unsafe { kn.as_ptr().add(elem0) }, 64);
    let (invv, sv) = kv_quant_group(unsafe { vv.as_ptr().add(elem0) }, 64);
    let hp = host_kv.as_mut_ptr();
    let hrow = hp.wrapping_add(pos * row_bytes);
    let slot = pos & ring_mask as usize;
    let rrow = ring_kv.as_mut_ptr().wrapping_add(slot * row_bytes);
    let ksc_off = 2 * elems + gid * 2;
    let vsc_off = 2 * elems + (elems / 64) * 2 + gid * 2;
    unsafe {
        kv_write_u16(hrow, ksc_off, sk as u16);
        kv_write_u16(hrow, vsc_off, sv as u16);
    }
    let mut j = 0;
    while j < 64 {
        let kq = kv_quant_val(unsafe { kn[elem0 + j] }, invk);
        let vq = kv_quant_val(unsafe { vv[elem0 + j] }, invv);
        // SAFETY: row bounds validated by pos check; ring len is a whole ring
        unsafe {
            *hrow.add(elem0 + j) = kq as u8;
            *hrow.add(elems + elem0 + j) = vq as u8;
        }
        if (slot + 1) * row_bytes <= ring_kv.len() {
            unsafe {
                *rrow.add(elem0 + j) = kq as u8;
                *rrow.add(elems + elem0 + j) = vq as u8;
            }
        }
        j += 1;
    }
    if (slot + 1) * row_bytes <= ring_kv.len() {
        unsafe {
            kv_write_u16(rrow, ksc_off, sk as u16);
            kv_write_u16(rrow, vsc_off, sv as u16);
        }
    }
}

#[kernel]
pub fn kv_append_host_q8_batch(
    kn: &[f32],
    vv: &[f32],
    host_kv: &mut [u8],
    ring_kv: &mut [u8],
    state: &[u32],
    n_kv: u32,
    head_dim: u32,
    ring_mask: u32,
    bt: u32,
) {
    const WARPS: usize = 8;
    let pos0 = state[DS_POS];
    let elems = (n_kv * head_dim) as usize;
    if elems == 0 || head_dim == 0 || head_dim % 64 != 0 || bt == 0 {
        return;
    }
    let gph = (head_dim / 64) as usize;
    let groups_per_tok = n_kv as usize * gph;
    let row_bytes = elems * 2 + (elems / 64) * 4;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = gid % 256;
    let warp = tid / 32;
    let lane = tid % 32;
    let t = blk;
    if t >= bt as usize {
        return;
    }
    let pos = pos0 as usize + t;
    if (pos + 1) * row_bytes > host_kv.len() {
        return;
    }
    let ring_cells = ring_kv.len() / row_bytes;
    let keep_from = if bt as usize > ring_cells {
        pos0 as usize + bt as usize - ring_cells
    } else {
        pos0 as usize
    };
    let slot = pos & ring_mask as usize;
    let ring_ok = (slot + 1) * row_bytes <= ring_kv.len();
    let write_ring = ring_ok && pos >= keep_from;
    let hp = host_kv.as_mut_ptr();
    let hrow = hp.wrapping_add(pos * row_bytes);
    let rrow = ring_kv.as_mut_ptr().wrapping_add(slot * row_bytes);
    let tok_off = t * elems;
    let mut gi = warp;
    while gi < groups_per_tok {
        let kvh = gi / gph;
        let g = gi % gph;
        let elem0 = kvh * head_dim as usize + g * 64;
        let off = tok_off + elem0;
        let k0 = unsafe { kn[off + lane] };
        let k1 = unsafe { kn[off + lane + 32] };
        let v0 = unsafe { vv[off + lane] };
        let v1 = unsafe { vv[off + lane + 32] };
        let ak0 = if k0 < 0.0 { -k0 } else { k0 };
        let ak1 = if k1 < 0.0 { -k1 } else { k1 };
        let av0 = if v0 < 0.0 { -v0 } else { v0 };
        let av1 = if v1 < 0.0 { -v1 } else { v1 };
        let local_k = if ak0 > ak1 { ak0 } else { ak1 };
        let local_v = if av0 > av1 { av0 } else { av1 };
        let amax_k = warp::reduce_max_f32(local_k);
        let amax_v = warp::reduce_max_f32(local_v);
        let scale_k = if amax_k > 0.0 { amax_k / 127.0 } else { 0.0 };
        let scale_v = if amax_v > 0.0 { amax_v / 127.0 } else { 0.0 };
        let inv_k = if scale_k > 0.0 { 1.0 / scale_k } else { 0.0 };
        let inv_v = if scale_v > 0.0 { 1.0 / scale_v } else { 0.0 };
        let sk = cuda_device::convert::cvt_f16x2_f32(scale_k, 0.0) as u16;
        let sv = cuda_device::convert::cvt_f16x2_f32(scale_v, 0.0) as u16;
        let kq0 = kv_quant_val(k0, inv_k) as u8;
        let kq1 = kv_quant_val(k1, inv_k) as u8;
        let vq0 = kv_quant_val(v0, inv_v) as u8;
        let vq1 = kv_quant_val(v1, inv_v) as u8;
        let ksc_off = 2 * elems + gi * 2;
        let vsc_off = 2 * elems + (elems / 64) * 2 + gi * 2;
        unsafe {
            *hrow.add(elem0 + lane) = kq0;
            *hrow.add(elem0 + lane + 32) = kq1;
            *hrow.add(elems + elem0 + lane) = vq0;
            *hrow.add(elems + elem0 + lane + 32) = vq1;
            if lane == 0 {
                kv_write_u16(hrow, ksc_off, sk);
                kv_write_u16(hrow, vsc_off, sv);
            }
            if write_ring {
                *rrow.add(elem0 + lane) = kq0;
                *rrow.add(elem0 + lane + 32) = kq1;
                *rrow.add(elems + elem0 + lane) = vq0;
                *rrow.add(elems + elem0 + lane + 32) = vq1;
                if lane == 0 {
                    kv_write_u16(rrow, ksc_off, sk);
                    kv_write_u16(rrow, vsc_off, sv);
                }
            }
        }
        gi += WARPS;
    }
}

/// Causal GQA attention over host-backed KV rows (ring hit, host fallback).
#[kernel]
pub fn attend_dense_host(
    qg: &[f32],
    host_kv: &[u8],
    ring_kv: &[u8],
    stage_kv: &[u8],
    stage_table: &[u32],
    cells: &[u32],
    out: &mut [f32],
    state: &[u32],
    n_cells: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    ring_mask: u32,
    format: u32,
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
    let use_cells = cells.len() > 0;
    let n_cells = if use_cells {
        n_cells as usize
    } else {
        state[DS_POS] as usize + 1
    };
    if n_cells == 0 || n_cells > MAX_CELLS {
        return;
    }
    if use_cells && n_cells > cells.len() {
        return;
    }
    let elems = n_kv as usize * HD;
    let row_bytes = if format == 1 {
        elems * 2 + (elems / 64) * 4
    } else {
        elems * 4
    };
    if host_kv.len() / row_bytes < 1
        || qg.len() < n_head as usize * 2 * HD
        || out.len() < n_head as usize * HD
    {
        return;
    }
    let ring_start = state[DS_KV_RING_START];
    let ring_end = state[DS_KV_RING_END];
    let kvh = (h / gqa_group as usize) as usize;
    let kv_off = kvh * HD;
    let kq_scale = 1.0 / (HD as f32).sqrt();
    static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
    static mut SCORES: SharedArray<f32, MAX_CELLS> = SharedArray::UNINIT;
    unsafe { SQ[tid] = qg[h * 2 * HD + tid] };
    thread::sync_threads();
    let warp = (tid / 32) as usize;
    let lane = tid % 32;
    let mut c = warp;
    while c < n_cells {
        let cc = if use_cells {
            unsafe { cells[c] }
        } else {
            c as u32
        };
        let row = kv_row_ptr(
            host_kv,
            ring_kv,
            stage_kv,
            stage_table,
            row_bytes,
            ring_mask as usize,
            ring_start,
            ring_end,
            cc,
        );
        let mut partial = 0.0f32;
        let mut j = 0;
        while j < 8 {
            let d = lane * 8 + j;
            let kf = kv_elem(row, elems, kv_off + d, format);
            partial += unsafe { SQ[d] } * kf;
            j += 1;
        }
        let dot = warp::reduce_sum_f32(partial);
        if lane == 0 {
            unsafe { SCORES[c] = dot * kq_scale };
        }
        c += 8;
    }
    thread::sync_threads();
    let mut m = f32::MIN;
    let mut i = tid;
    while i < n_cells {
        m = m.max(unsafe { SCORES[i] });
        i += 256;
    }
    let m = block_max_256(m);
    i = tid;
    while i < n_cells {
        unsafe { SCORES[i] = (unsafe { SCORES[i] } - m).exp() };
        i += 256;
    }
    thread::sync_threads();
    let mut sum = 0.0f32;
    i = tid;
    while i < n_cells {
        sum += unsafe { SCORES[i] };
        i += 256;
    }
    let sum = block_sum_256(sum);
    i = tid;
    while i < n_cells {
        unsafe { SCORES[i] = unsafe { SCORES[i] } / sum };
        i += 256;
    }
    thread::sync_threads();
    let mut acc = 0.0f32;
    let mut c = 0;
    while c < n_cells {
        let p = unsafe { SCORES[c] };
        let cc = if use_cells {
            unsafe { cells[c] }
        } else {
            c as u32
        };
        let row = kv_row_ptr(
            host_kv,
            ring_kv,
            stage_kv,
            stage_table,
            row_bytes,
            ring_mask as usize,
            ring_start,
            ring_end,
            cc,
        );
        let vf = kv_v_elem(row, elems, kv_off + tid, format);
        acc += p * vf;
        c += 1;
    }
    let gate = unsafe { qg[h * 2 * HD + HD + tid] };
    unsafe { out[h * HD + tid] = acc * (1.0 / (1.0 + (-gate).exp())) };
}

/// Decode selection attention, score phase (device FP16 KV): one block per
/// (128-cell chunk, query head), chunk-major so the heads sharing a KV head
/// read the same cache rows while they are hot in L2. Each warp scores cells
/// with the same per-cell lane*8+j dot order as `attend_dense`; each lane
/// reads its 8 contiguous FP16 dims with one 16-byte vector load.
#[kernel]
pub fn attend_select_score_dev(
    qg: &[f32],
    kv_k: &[u16],
    cells: &[u32],
    scores: &mut [f32],
    n_cells: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    chunks: u32,
) {
    const HD: usize = 256;
    const CHUNK: usize = 128;
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let h = (blk % n_head as usize) as usize;
    let chunk = blk / n_head as usize;
    if chunk >= chunks as usize {
        return;
    }
    let n_cells = n_cells as usize;
    let c0 = chunk * CHUNK;
    let c1 = (c0 + CHUNK).min(n_cells);
    if c0 >= c1 {
        return;
    }
    let kvh = h / gqa_group as usize;
    let kv_off = kvh * HD;
    let kq_scale = 1.0 / (HD as f32).sqrt();
    let nkv = n_kv as usize;
    static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
    unsafe { SQ[tid] = qg[h * 2 * HD + tid] };
    thread::sync_threads();
    let warp = tid / 32;
    let lane = tid % 32;
    let mut c = c0 + warp;
    while c < c1 {
        let cc = unsafe { cells[c] } as usize;
        let row = cc * nkv * HD + kv_off + lane * 8;
        // 16 contiguous FP16 values per 8 dims: one aligned U32x4 load.
        let raw = unsafe { *(kv_k.as_ptr().add(row) as *const U32x4) }.to_array();
        let mut partial = 0.0f32;
        let mut j = 0;
        while j < 8 {
            let bits = ((raw[j / 2] >> (16 * (j % 2))) & 0xffff) as u32;
            let kf = cuda_device::convert::cvt_f32_f16x2_lo(bits);
            let d = lane * 8 + j;
            partial += unsafe { SQ[d] } * kf;
            j += 1;
        }
        let dot = warp::reduce_sum_f32(partial);
        if lane == 0 {
            unsafe { scores[h * n_cells + c] = dot * kq_scale };
        }
        c += 8;
    }
}

/// Decode selection attention, score phase (host-backed/ring/staged FP16 or
/// INT8 KV): same chunk-major grid and dot order as the device variant, with
/// the per-row pointer resolved through `kv_row_ptr`. INT8 rows load their
/// lane's scale once per cell (all 8 codes share one 64-value scale group)
/// and read the 8 codes as two aligned u32 words.
#[kernel]
pub fn attend_select_score_host(
    qg: &[f32],
    host_kv: &[u8],
    ring_kv: &[u8],
    stage_kv: &[u8],
    stage_table: &[u32],
    cells: &[u32],
    scores: &mut [f32],
    state: &[u32],
    n_cells: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    ring_mask: u32,
    format: u32,
    chunks: u32,
) {
    const HD: usize = 256;
    const CHUNK: usize = 128;
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let h = (blk % n_head as usize) as usize;
    let chunk = blk / n_head as usize;
    if chunk >= chunks as usize {
        return;
    }
    let n_cells = n_cells as usize;
    let c0 = chunk * CHUNK;
    let c1 = (c0 + CHUNK).min(n_cells);
    if c0 >= c1 {
        return;
    }
    let elems = n_kv as usize * HD;
    let row_bytes = if format == 1 {
        elems * 2 + (elems / 64) * 4
    } else {
        elems * 4
    };
    if host_kv.len() / row_bytes < 1 {
        return;
    }
    let ring_start = state[DS_KV_RING_START];
    let ring_end = state[DS_KV_RING_END];
    let kvh = h / gqa_group as usize;
    let kv_off = kvh * HD;
    let kq_scale = 1.0 / (HD as f32).sqrt();
    static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
    static mut ROWP: SharedArray<u64, CHUNK> = SharedArray::UNINIT;
    unsafe { SQ[tid] = qg[h * 2 * HD + tid] };
    if tid < CHUNK {
        let c = c0 + tid;
        let rp = if c < c1 {
            let cc = unsafe { cells[c] };
            kv_row_ptr(
                host_kv,
                ring_kv,
                stage_kv,
                stage_table,
                row_bytes,
                ring_mask as usize,
                ring_start,
                ring_end,
                cc,
            ) as usize as u64
        } else {
            0
        };
        unsafe { ROWP[tid] = rp };
    }
    thread::sync_threads();
    let warp = tid / 32;
    let lane = tid % 32;
    let mut c = c0 + warp;
    while c < c1 {
        let row = unsafe { ROWP[c - c0] } as usize as *const u8;
        let mut partial = 0.0f32;
        if format == 1 {
            let off = kv_off + lane * 8;
            let sc = cuda_device::convert::cvt_f32_f16x2_lo(kv_read_u16(
                row,
                2 * elems + (off / 64) * 2,
            ) as u32);
            let lo = unsafe { *(row.add(off) as *const u32) };
            let hi = unsafe { *(row.add(off + 4) as *const u32) };
            let mut j = 0;
            while j < 8 {
                let w = if j < 4 { lo } else { hi };
                let byte = ((w >> (8 * (j & 3))) & 0xff) as u8;
                let q = byte as i8 as f32;
                let d = lane * 8 + j;
                partial += unsafe { SQ[d] } * (q * sc);
                j += 1;
            }
        } else {
            let off = kv_off * 2 + lane * 16;
            let a = unsafe { *(row.add(off) as *const u32) };
            let b = unsafe { *(row.add(off + 4) as *const u32) };
            let cc2 = unsafe { *(row.add(off + 8) as *const u32) };
            let dd = unsafe { *(row.add(off + 12) as *const u32) };
            let mut j = 0;
            while j < 8 {
                let w = if j < 2 {
                    a
                } else if j < 4 {
                    b
                } else if j < 6 {
                    cc2
                } else {
                    dd
                };
                let bits = ((w >> (16 * (j & 1))) & 0xffff) as u32;
                let kf = cuda_device::convert::cvt_f32_f16x2_lo(bits);
                let d = lane * 8 + j;
                partial += unsafe { SQ[d] } * kf;
                j += 1;
            }
        }
        let dot = warp::reduce_sum_f32(partial);
        if lane == 0 {
            unsafe { scores[h * n_cells + c] = dot * kq_scale };
        }
        c += 8;
    }
}

/// Decode selection attention, softmax phase: one 256-thread block per head
/// over the global score array. Same loop/reduction order as `attend_dense`.
#[kernel]
pub fn attend_select_softmax(scores: &mut [f32], n_cells: u32, n_head: u32) {
    let gid = thread::index_1d().get();
    let h = (gid / 256) as usize;
    let tid = gid % 256;
    if h >= n_head as usize {
        return;
    }
    let n = n_cells as usize;
    let base = h * n;
    let mut m = f32::MIN;
    let mut i = tid;
    while i < n {
        m = m.max(unsafe { scores[base + i] });
        i += 256;
    }
    let m = block_max_256(m);
    i = tid;
    while i < n {
        unsafe { scores[base + i] = (scores[base + i] - m).exp() };
        i += 256;
    }
    thread::sync_threads();
    let mut sum = 0.0f32;
    i = tid;
    while i < n {
        sum += unsafe { scores[base + i] };
        i += 256;
    }
    let sum = block_sum_256(sum);
    i = tid;
    while i < n {
        unsafe { scores[base + i] = scores[base + i] / sum };
        i += 256;
    }
}

/// Decode selection attention, V accumulation phase (device FP16 KV): one
/// block per (256-cell chunk, head), 256 threads = one per head dim. Each
/// thread accumulates its chunk's cells in ascending order and writes a
/// chunk partial; `attend_select_finalize` sums the partials in chunk order.
#[kernel]
pub fn attend_select_v_dev(
    kv_v: &[u16],
    cells: &[u32],
    probs: &[f32],
    partial: &mut [f32],
    n_cells: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    chunks: u32,
) {
    const HD: usize = 256;
    const CHUNK: usize = 256;
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let h = (blk % n_head as usize) as usize;
    let chunk = blk / n_head as usize;
    if chunk >= chunks as usize {
        return;
    }
    let n_cells = n_cells as usize;
    let c0 = chunk * CHUNK;
    let c1 = (c0 + CHUNK).min(n_cells);
    if c0 >= c1 {
        return;
    }
    let kvh = h / gqa_group as usize;
    let kv_off = kvh * HD;
    let nkv = n_kv as usize;
    let pbase = h * n_cells;
    let mut acc = 0.0f32;
    let mut c = c0;
    while c < c1 {
        let cc = unsafe { cells[c] } as usize;
        let p = unsafe { probs[pbase + c] };
        let bits = unsafe { kv_v[cc * nkv * HD + kv_off + tid] } as u32;
        let vf = cuda_device::convert::cvt_f32_f16x2_lo(bits);
        acc += p * vf;
        c += 1;
    }
    unsafe { partial[(chunk * n_head as usize + h) * HD + tid] = acc };
}

/// Decode selection attention, V accumulation phase (host-backed FP16/INT8).
#[kernel]
pub fn attend_select_v_host(
    host_kv: &[u8],
    ring_kv: &[u8],
    stage_kv: &[u8],
    stage_table: &[u32],
    cells: &[u32],
    probs: &[f32],
    partial: &mut [f32],
    state: &[u32],
    n_cells: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    ring_mask: u32,
    format: u32,
    chunks: u32,
) {
    const HD: usize = 256;
    const CHUNK: usize = 256;
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let h = (blk % n_head as usize) as usize;
    let chunk = blk / n_head as usize;
    if chunk >= chunks as usize {
        return;
    }
    let n_cells = n_cells as usize;
    let c0 = chunk * CHUNK;
    let c1 = (c0 + CHUNK).min(n_cells);
    if c0 >= c1 {
        return;
    }
    let elems = n_kv as usize * HD;
    let row_bytes = if format == 1 {
        elems * 2 + (elems / 64) * 4
    } else {
        elems * 4
    };
    if host_kv.len() / row_bytes < 1 {
        return;
    }
    let ring_start = state[DS_KV_RING_START];
    let ring_end = state[DS_KV_RING_END];
    let kvh = h / gqa_group as usize;
    let kv_off = kvh * HD;
    let elem = kv_off + tid;
    let q_off = elems + elem;
    let f16_off = elems * 2 + elem * 2;
    let pbase = h * n_cells;
    static mut ROWP: SharedArray<u64, CHUNK> = SharedArray::UNINIT;
    static mut SCL: SharedArray<f32, 1024> = SharedArray::UNINIT;
    if tid < CHUNK {
        let c = c0 + tid;
        if c < c1 {
            let cc = unsafe { cells[c] };
            let row = kv_row_ptr(
                host_kv,
                ring_kv,
                stage_kv,
                stage_table,
                row_bytes,
                ring_mask as usize,
                ring_start,
                ring_end,
                cc,
            );
            unsafe { ROWP[tid] = row as usize as u64 };
            if format == 1 {
                let sc_base = 2 * elems + (elems / 64) * 2;
                let g0 = kv_off / 64;
                let mut g = 0;
                while g < HD / 64 {
                    let bits = kv_read_u16(row, sc_base + (g0 + g) * 2) as u32;
                    unsafe {
                        SCL[tid * (HD / 64) + g] = cuda_device::convert::cvt_f32_f16x2_lo(bits);
                    }
                    g += 1;
                }
            }
        } else {
            unsafe { ROWP[tid] = 0 };
        }
    }
    thread::sync_threads();
    let sc_group = tid / 64;
    let mut acc = 0.0f32;
    let mut c = c0;
    while c < c1 {
        let ci = c - c0;
        let row = unsafe { ROWP[ci] } as usize as *const u8;
        let p = unsafe { probs[pbase + c] };
        let vf = if format == 1 {
            let q = unsafe { *row.add(q_off) } as i8 as f32;
            let sc = unsafe { SCL[ci * (HD / 64) + sc_group] };
            q * sc
        } else {
            let bits = kv_read_u16(row, f16_off) as u32;
            cuda_device::convert::cvt_f32_f16x2_lo(bits)
        };
        acc += p * vf;
        c += 1;
    }
    unsafe { partial[(chunk * n_head as usize + h) * HD + tid] = acc };
}

/// Decode selection attention, finalize: sum V chunk partials in ascending
/// chunk order, apply the per-dim sigmoid output gate.
#[kernel]
pub fn attend_select_finalize(
    partial: &[f32],
    qg: &[f32],
    out: &mut [f32],
    n_chunks: u32,
    n_head: u32,
) {
    const HD: usize = 256;
    let gid = thread::index_1d().get();
    let h = (gid / 256) as usize;
    let tid = gid % 256;
    if h >= n_head as usize {
        return;
    }
    let nh = n_head as usize;
    let mut acc = 0.0f32;
    let mut ch = 0;
    while ch < n_chunks as usize {
        acc += unsafe { partial[(ch * nh + h) * HD + tid] };
        ch += 1;
    }
    let gate = unsafe { qg[h * 2 * HD + HD + tid] };
    unsafe { out[h * HD + tid] = acc * (1.0 / (1.0 + (-gate).exp())) };
}

/// Batched host-backed attention (prefill chunks or multi-token verify).
#[kernel]
pub fn attend_batch_host(
    qg: &[f32],
    host_kv: &[u8],
    ring_kv: &[u8],
    stage_kv: &[u8],
    stage_table: &[u32],
    cells: &[u32],
    counts: &[u32],
    out: &mut [f32],
    state: &[u32],
    width: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    bt: u32,
    ring_mask: u32,
    ring_start: u32,
    ring_end: u32,
    format: u32,
) {
    const HD: usize = 256;
    let pos0 = state[DS_POS];
    const MAX_CELLS: usize = 2051;
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    let nh = n_head as usize;
    let t = blk / nh;
    let h = blk % nh;
    if t >= bt as usize {
        return;
    }
    let elems = n_kv as usize * HD;
    let row_bytes = if format == 1 {
        elems * 2 + (elems / 64) * 4
    } else {
        elems * 4
    };
    let use_cells = cells.len() > 0;
    let n_cells = if use_cells {
        (unsafe { counts[t] }) as usize
    } else {
        pos0 as usize + t + 1
    };
    if n_cells > MAX_CELLS
        || qg.len() < bt as usize * nh * 2 * HD
        || out.len() < bt as usize * nh * HD
    {
        return;
    }
    let kvh = (h / gqa_group as usize) as usize;
    let kv_off = kvh * HD;
    let kq_scale = 1.0 / (HD as f32).sqrt();
    let qbase = (t * nh + h) * 2 * HD;
    let obase = (t * nh + h) * HD;
    let cbase = t * width as usize;
    static mut SQ: SharedArray<f32, HD> = SharedArray::UNINIT;
    static mut SCORES: SharedArray<f32, MAX_CELLS> = SharedArray::UNINIT;
    unsafe { SQ[tid] = qg[qbase + tid] };
    thread::sync_threads();
    let warp = (tid / 32) as usize;
    let lane = tid % 32;
    let mut c = warp;
    while c < n_cells {
        let cc = if use_cells {
            unsafe { cells[cbase + c] }
        } else {
            c as u32
        };
        let row = kv_row_ptr(
            host_kv,
            ring_kv,
            stage_kv,
            stage_table,
            row_bytes,
            ring_mask as usize,
            ring_start,
            ring_end,
            cc,
        );
        let mut partial = 0.0f32;
        let mut j = 0;
        while j < 8 {
            let d = lane * 8 + j;
            let kf = kv_elem(row, elems, kv_off + d, format);
            partial += unsafe { SQ[d] } * kf;
            j += 1;
        }
        let dot = warp::reduce_sum_f32(partial);
        if lane == 0 {
            unsafe { SCORES[c] = dot * kq_scale };
        }
        c += 8;
    }
    thread::sync_threads();
    let mut m = f32::MIN;
    let mut i = tid;
    while i < n_cells {
        m = m.max(unsafe { SCORES[i] });
        i += 256;
    }
    let m = block_max_256(m);
    i = tid;
    while i < n_cells {
        unsafe { SCORES[i] = (unsafe { SCORES[i] } - m).exp() };
        i += 256;
    }
    thread::sync_threads();
    let mut sum = 0.0f32;
    i = tid;
    while i < n_cells {
        sum += unsafe { SCORES[i] };
        i += 256;
    }
    let sum = block_sum_256(sum);
    i = tid;
    while i < n_cells {
        unsafe { SCORES[i] = unsafe { SCORES[i] } / sum };
        i += 256;
    }
    thread::sync_threads();
    let mut acc = 0.0f32;
    let mut c = 0;
    while c < n_cells {
        let p = unsafe { SCORES[c] };
        let cc = if use_cells {
            unsafe { cells[cbase + c] }
        } else {
            c as u32
        };
        let row = kv_row_ptr(
            host_kv,
            ring_kv,
            stage_kv,
            stage_table,
            row_bytes,
            ring_mask as usize,
            ring_start,
            ring_end,
            cc,
        );
        let vf = kv_v_elem(row, elems, kv_off + tid, format);
        acc += p * vf;
        c += 1;
    }
    let gate = unsafe { qg[qbase + HD + tid] };
    unsafe { out[obase + tid] = acc * (1.0 / (1.0 + (-gate).exp())) };
}

/// Batched `rope`: thread per (token, head) row, pos = pos0 + token.
#[kernel]
pub fn rope_batch(
    x: &mut [f32],
    head_dim: u32,
    n_rot: u32,
    state: &[u32],
    heads_per_token: u32,
    theta_scale: f32,
    bt: u32,
) {
    let h = thread::index_1d().get();
    let pos0 = state[DS_POS];
    let hpt = heads_per_token as usize;
    if h < bt as usize * hpt {
        let t = h / hpt;
        let pos = pos0 + t as u32;
        let base = h * head_dim as usize;
        let half = (n_rot / 2) as usize;
        let mut theta = pos as f32;
        let mut p = 0;
        while p < half {
            let c = theta.cos();
            let s = theta.sin();
            let x0 = unsafe { x[base + p] };
            let x1 = unsafe { x[base + p + half] };
            unsafe {
                x[base + p] = x0 * c - x1 * s;
                x[base + p + half] = x0 * s + x1 * c;
            }
            theta *= theta_scale;
            p += 1;
        }
    }
}

/// Batched router top-k + renormalise (no doorbell/log publication): block per
/// token, body of `moe_router_topk`. `sel`/`weights` are `[bt][k]`.
#[kernel]
pub fn moe_router_topk_batch(
    logits: &[f32],
    sel: &mut [u32],
    weights: &mut [f32],
    n: u32,
    k: u32,
    bt: u32,
) {
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    if blk >= bt as usize {
        return;
    }
    let base = blk * n as usize;
    let sbase = blk * k as usize;
    let lane = warp::lane_id();
    let mut bv = f32::NEG_INFINITY;
    let mut bi: u32 = u32::MAX;
    if (tid as u32) < n {
        bv = unsafe { logits[base + tid] };
        bi = tid as u32;
    }
    static mut WV: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut WI: SharedArray<u32, 8> = SharedArray::UNINIT;
    static mut WIN: SharedArray<u32, 1> = SharedArray::UNINIT;
    let n_sel = k as usize;
    let mut s = 0;
    while s < n_sel {
        let mut rv = bv;
        let mut ri = bi;
        let mut delta = 16u32;
        while delta >= 1 {
            let ov = f32::from_bits(warp::shuffle_down_sync(u32::MAX, rv.to_bits(), delta));
            let oi = warp::shuffle_down_sync(u32::MAX, ri, delta);
            if lane + delta < 32 && beats(ov, oi, rv, ri) {
                rv = ov;
                ri = oi;
            }
            delta /= 2;
        }
        if lane == 0 {
            unsafe {
                WV[tid / 32] = rv;
                WI[tid / 32] = ri;
            }
        }
        thread::sync_threads();
        if tid == 0 {
            let mut wv = f32::NEG_INFINITY;
            let mut wi = u32::MAX;
            let mut w = 0;
            while w < 8 {
                let cv = unsafe { WV[w] };
                let ci = unsafe { WI[w] };
                if beats(cv, ci, wv, wi) {
                    wv = cv;
                    wi = ci;
                }
                w += 1;
            }
            unsafe {
                WIN[0] = wi;
                sel[sbase + s] = wi;
            }
        }
        thread::sync_threads();
        let win = unsafe { WIN[0] };
        if bi == win {
            bi = u32::MAX;
        }
        thread::sync_threads();
        s += 1;
    }
    if tid == 0 {
        let mut wsum = 0.0f32;
        let mut q = 0;
        while q < n_sel {
            let eid = unsafe { sel[sbase + q] } as usize;
            wsum += unsafe { logits[base + eid] };
            q += 1;
        }
        let denom = if wsum > 6.103515625e-5 {
            wsum
        } else {
            6.103515625e-5
        };
        q = 0;
        while q < n_sel {
            let eid = unsafe { sel[sbase + q] } as usize;
            unsafe { weights[sbase + q] = logits[base + eid] / denom };
            q += 1;
        }
    }
}

/// Batched router top-k with async-log publication. One block per token in
/// `bt`; writes `sel[blk*k..]`, `weights[blk*k..]`, `masks[blk]`, and the
/// token's log entry at `(entry_base + blk)` (base pointer of the whole log,
/// stride `BLOG_WORDS`). The stream-ordered `moe_publish_batch` kernel after
/// this publishes the head once all entries of the layer are written.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn moe_router_topk_batch_pub(
    logits: &[f32],
    sel: &mut [u32],
    weights: &mut [f32],
    doorbell: &[DeviceAtomicU32],
    masks: &mut [u32],
    log_out: &mut [u32],
    n: u32,
    k: u32,
    bt: u32,
    entry_base: u32,
    model_layer: u32,
) {
    const BLOG_WORDS: usize = 18;
    let gid = thread::index_1d().get();
    let blk = gid / 256;
    let tid = gid % 256;
    if blk >= bt as usize {
        return;
    }
    let base = blk * n as usize;
    let sbase = blk * k as usize;
    let lane = warp::lane_id();
    let mut bv = f32::NEG_INFINITY;
    let mut bi: u32 = u32::MAX;
    if (tid as u32) < n {
        bv = unsafe { logits[base + tid] };
        bi = tid as u32;
    }
    static mut WV: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut WI: SharedArray<u32, 8> = SharedArray::UNINIT;
    static mut WIN: SharedArray<u32, 1> = SharedArray::UNINIT;
    let n_sel = k as usize;
    let mut s = 0;
    while s < n_sel {
        let mut rv = bv;
        let mut ri = bi;
        let mut delta = 16u32;
        while delta >= 1 {
            let ov = f32::from_bits(warp::shuffle_down_sync(u32::MAX, rv.to_bits(), delta));
            let oi = warp::shuffle_down_sync(u32::MAX, ri, delta);
            if lane + delta < 32 && beats(ov, oi, rv, ri) {
                rv = ov;
                ri = oi;
            }
            delta /= 2;
        }
        if lane == 0 {
            unsafe {
                WV[tid / 32] = rv;
                WI[tid / 32] = ri;
            }
        }
        thread::sync_threads();
        if tid == 0 {
            let mut wv = f32::NEG_INFINITY;
            let mut wi = u32::MAX;
            let mut w = 0;
            while w < 8 {
                let cv = unsafe { WV[w] };
                let ci = unsafe { WI[w] };
                if beats(cv, ci, wv, wi) {
                    wv = cv;
                    wi = ci;
                }
                w += 1;
            }
            unsafe {
                WIN[0] = wi;
                sel[sbase + s] = wi;
            }
        }
        thread::sync_threads();
        let win = unsafe { WIN[0] };
        if bi == win {
            bi = u32::MAX;
        }
        thread::sync_threads();
        s += 1;
    }
    if tid == 0 {
        let mut wsum = 0.0f32;
        let mut q = 0;
        while q < n_sel {
            let eid = unsafe { sel[sbase + q] } as usize;
            wsum += unsafe { logits[base + eid] };
            q += 1;
        }
        let denom = if wsum > 6.103515625e-5 {
            wsum
        } else {
            6.103515625e-5
        };
        let mut mask = 0u32;
        let entry = (entry_base as usize + blk) * BLOG_WORDS;
        q = 0;
        while q < n_sel {
            let eid = unsafe { sel[sbase + q] };
            unsafe {
                weights[sbase + q] = logits[base + eid as usize] / denom;
            }
            unsafe {
                log_out[entry + 2 + q] = eid;
            }
            if doorbell[model_layer as usize * n as usize + eid as usize]
                .load(AtomicOrdering::Acquire)
                == 0
            {
                mask |= 1 << q;
            }
            q += 1;
        }
        unsafe {
            masks[blk] = mask;
            log_out[entry] = model_layer;
            log_out[entry + 1] = mask;
        }
    }
}

/// Publish a layer's batch of routing-log entries after the router kernel:
/// system fence then release-store `state[DS_HEAD_BASE] + offset` into the
/// host-visible head word.
#[kernel]
pub fn moe_publish_batch(head_out: &[SystemAtomicU32], state: &[u32], offset: u32) {
    if thread::index_1d().get() == 0 {
        threadfence_system();
        head_out[0].store(state[DS_HEAD_BASE] + offset, AtomicOrdering::Release);
    }
}

/// Wait for every expert selected by all `bt` tokens of one layer. Same
/// doorbell polling / fast path / stop semantics as `moe_wait`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn moe_wait_batch(
    doorbell: &[DeviceAtomicU32],
    masks: &[u32],
    sel: &[u32],
    stop: &[SystemAtomicU32],
    status: &mut [u32],
    layer: u32,
    n_expert: u32,
    bt: u32,
    k: u32,
    timeout_us: u32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let mut any = 0u32;
    let mut t = 0usize;
    while t < bt as usize {
        any |= masks[t];
        t += 1;
    }
    if any == 0 {
        status[layer as usize] = 1;
        return;
    }
    let start_ns = globaltimer();
    let timeout_ns = timeout_us as u64 * 1000;
    let mut spins = 0u32;
    loop {
        if (spins & 63) == 0 && stop[0].load(AtomicOrdering::Acquire) != 0 {
            status[layer as usize] = 2;
            return;
        }
        let mut missing = 0u32;
        t = 0;
        while t < bt as usize {
            let m = masks[t];
            let mut q = 0u32;
            while q < k {
                if ((m >> q) & 1) != 0 {
                    let eid = sel[t * k as usize + q as usize] as usize;
                    let didx = layer as usize * n_expert as usize + eid;
                    if doorbell[didx].load(AtomicOrdering::Acquire) == 0 {
                        missing += 1;
                    }
                }
                q += 1;
            }
            t += 1;
        }
        if missing == 0 {
            status[layer as usize] = 1;
            return;
        }
        spins = spins.wrapping_add(1);
        if globaltimer().wrapping_sub(start_ns) >= timeout_ns {
            status[layer as usize] = 0;
            return;
        }
        unsafe { nanosleep(200) };
    }
}

/// Build the per-layer grouped MoE tiles on device from `sel[0..n_entries]`
/// (`n_entries = bt * 8`). Entries are sorted by expert id (stable by entry
/// index) and packed into 4-entry tiles; unused tail slots are `u32::MAX`.
/// Single thread: `n_entries <= 72`.
#[kernel]
pub fn moe_make_tiles(sel: &[u32], tiles: &mut [u32], n_entries: u32, max_tiles: u32) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let e = (n_entries as usize).min(72);
    let mt = max_tiles as usize;
    let mut i = 0usize;
    while i < mt * 4 {
        unsafe { tiles[i] = u32::MAX };
        i += 1;
    }
    let mut order = [0u32; 72];
    i = 0;
    while i < e {
        order[i] = i as u32;
        i += 1;
    }
    // insertion sort by (expert id, entry index)
    let mut a = 1usize;
    while a < e {
        let key = order[a];
        let kv = sel[key as usize];
        let mut b = a;
        while b > 0 {
            let prev = order[b - 1];
            if sel[prev as usize] > kv {
                order[b] = prev;
                b -= 1;
            } else {
                break;
            }
        }
        order[b] = key;
        a += 1;
    }
    let mut idx = 0usize;
    let mut tile = 0usize;
    while idx < e && tile < mt {
        let ex = sel[order[idx] as usize];
        let mut end = idx + 1;
        while end < e && sel[order[end] as usize] == ex {
            end += 1;
        }
        let mut p = idx;
        while p < end && tile < mt {
            let base = tile * 4;
            let mut k = 0usize;
            while k < 4 && p + k < end {
                unsafe { tiles[base + k] = order[p + k] };
                k += 1;
            }
            tile += 1;
            p += 4;
        }
        idx = end;
    }
}

/// Persistent grouped gate+up+silu for async verify windows. Fixed grid
/// (`tile_stride` tiles concurrently) loops over all `n_tiles` tiles so empty
/// padded tiles cost no block scheduling; supports Q4_K/Q5_K/IQ4_XS.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn moe_gateup_grouped(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    x: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_stride: u32,
    dtype: u32,
) {
    const TT: usize = 4;
    const ROWS: usize = 512;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const NIN: usize = 2048;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let row = (blk % BPE) * RPB + tid / 32;
    let stride = (tile_stride.max(1)) as usize;
    let mut rel = blk / BPE;
    while rel < n_tiles as usize {
        let base = rel * TT;
        let t0 = tiles[base];
        if t0 != u32::MAX {
            let t1 = tiles[base + 1];
            let t2 = tiles[base + 2];
            let t3 = tiles[base + 3];
            let ok1 = t1 != u32::MAX;
            let ok2 = t2 != u32::MAX;
            let ok3 = t3 != u32::MAX;
            let e0 = t0 as usize;
            let e1 = if ok1 { t1 as usize } else { 0 };
            let e2 = if ok2 { t2 as usize } else { 0 };
            let e3 = if ok3 { t3 as usize } else { 0 };
            let eid = sel[e0] as usize;
            let tbase = (layer as usize * n_expert as usize + eid) * 3;
            if table[tbase] != 0 {
                let xp = x.as_ptr();
                let x0 = unsafe { core::slice::from_raw_parts(xp.add((e0 / 8) * NIN), NIN) };
                let x1 = unsafe { core::slice::from_raw_parts(xp.add((e1 / 8) * NIN), NIN) };
                let x2 = unsafe { core::slice::from_raw_parts(xp.add((e2 / 8) * NIN), NIN) };
                let x3 = unsafe { core::slice::from_raw_parts(xp.add((e3 / 8) * NIN), NIN) };
                let (r0, r1, r2, r3, s0, s1, s2, s3) = if dtype == 12 {
                    let w = unsafe {
                        core::slice::from_raw_parts(table[tbase] as *const u8, ROWS * 8 * 144)
                    };
                    let u = unsafe {
                        core::slice::from_raw_parts(table[tbase + 1] as *const u8, ROWS * 8 * 144)
                    };
                    let (g0, g1, g2, g3) =
                        q4k_row_dot_t4(w, row * 8 * 144, x0, x1, x2, x3, lane, 8);
                    let (u0, u1, u2, u3) =
                        q4k_row_dot_t4(u, row * 8 * 144, x0, x1, x2, x3, lane, 8);
                    (g0, g1, g2, g3, u0, u1, u2, u3)
                } else if dtype == 13 {
                    let w = unsafe {
                        core::slice::from_raw_parts(table[tbase] as *const u8, ROWS * 8 * 176)
                    };
                    let u = unsafe {
                        core::slice::from_raw_parts(table[tbase + 1] as *const u8, ROWS * 8 * 176)
                    };
                    let (g0, g1, g2, g3) =
                        q5k_row_dot_t4(w, row * 8 * 176, x0, x1, x2, x3, lane, 8);
                    let (u0, u1, u2, u3) =
                        q5k_row_dot_t4(u, row * 8 * 176, x0, x1, x2, x3, lane, 8);
                    (g0, g1, g2, g3, u0, u1, u2, u3)
                } else if dtype == 23 {
                    let w = unsafe {
                        core::slice::from_raw_parts(table[tbase] as *const u8, ROWS * 8 * 136)
                    };
                    let u = unsafe {
                        core::slice::from_raw_parts(table[tbase + 1] as *const u8, ROWS * 8 * 136)
                    };
                    let (g0, g1, g2, g3) =
                        iq4xs_row_dot_t4(w, row * 8 * 136, x0, x1, x2, x3, lane, 8);
                    let (u0, u1, u2, u3) =
                        iq4xs_row_dot_t4(u, row * 8 * 136, x0, x1, x2, x3, lane, 8);
                    (g0, g1, g2, g3, u0, u1, u2, u3)
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                };
                let rg0 = warp::reduce_sum_f32(r0);
                let rg1 = warp::reduce_sum_f32(r1);
                let rg2 = warp::reduce_sum_f32(r2);
                let rg3 = warp::reduce_sum_f32(r3);
                let ru0 = warp::reduce_sum_f32(s0);
                let ru1 = warp::reduce_sum_f32(s1);
                let ru2 = warp::reduce_sum_f32(s2);
                let ru3 = warp::reduce_sum_f32(s3);
                if lane == 0 && (dtype == 12 || dtype == 13 || dtype == 23) {
                    unsafe {
                        act[e0 * ROWS + row] = rg0 * (1.0 / (1.0 + (-rg0).exp())) * ru0;
                        if ok1 {
                            act[e1 * ROWS + row] = rg1 * (1.0 / (1.0 + (-rg1).exp())) * ru1;
                        }
                        if ok2 {
                            act[e2 * ROWS + row] = rg2 * (1.0 / (1.0 + (-rg2).exp())) * ru2;
                        }
                        if ok3 {
                            act[e3 * ROWS + row] = rg3 * (1.0 / (1.0 + (-rg3).exp())) * ru3;
                        }
                    }
                }
            }
        }
        rel += stride;
    }
}

/// Persistent grouped down projection for async verify windows (Q5_K/Q6_K).
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn moe_down_grouped(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    act: &[f32],
    contribs: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_stride: u32,
    dtype: u32,
) {
    const TT: usize = 4;
    const ROWS: usize = 2048;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const NIN: usize = 512;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let row = (blk % BPE) * RPB + tid / 32;
    let stride = (tile_stride.max(1)) as usize;
    let mut rel = blk / BPE;
    while rel < n_tiles as usize {
        let base = rel * TT;
        let t0 = tiles[base];
        if t0 != u32::MAX {
            let t1 = tiles[base + 1];
            let t2 = tiles[base + 2];
            let t3 = tiles[base + 3];
            let ok1 = t1 != u32::MAX;
            let ok2 = t2 != u32::MAX;
            let ok3 = t3 != u32::MAX;
            let e0 = t0 as usize;
            let e1 = if ok1 { t1 as usize } else { 0 };
            let e2 = if ok2 { t2 as usize } else { 0 };
            let e3 = if ok3 { t3 as usize } else { 0 };
            let eid = sel[e0] as usize;
            let tbase = (layer as usize * n_expert as usize + eid) * 3;
            if table[tbase + 2] != 0 {
                let ap = act.as_ptr();
                let x0 = unsafe { core::slice::from_raw_parts(ap.add(e0 * NIN), NIN) };
                let x1 = unsafe { core::slice::from_raw_parts(ap.add(e1 * NIN), NIN) };
                let x2 = unsafe { core::slice::from_raw_parts(ap.add(e2 * NIN), NIN) };
                let x3 = unsafe { core::slice::from_raw_parts(ap.add(e3 * NIN), NIN) };
                let (d0, d1, d2, d3) = if dtype == 13 {
                    let w = unsafe {
                        core::slice::from_raw_parts(table[tbase + 2] as *const u8, ROWS * 2 * 176)
                    };
                    q5k_row_dot_t4(w, row * 2 * 176, x0, x1, x2, x3, lane, 2)
                } else if dtype == 14 {
                    let w = unsafe {
                        core::slice::from_raw_parts(table[tbase + 2] as *const u8, ROWS * 2 * 210)
                    };
                    q6k_row_dot_t4(w, row * 2 * 210, x0, x1, x2, x3, lane, 2)
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                let rd0 = warp::reduce_sum_f32(d0);
                let rd1 = warp::reduce_sum_f32(d1);
                let rd2 = warp::reduce_sum_f32(d2);
                let rd3 = warp::reduce_sum_f32(d3);
                if lane == 0 && (dtype == 13 || dtype == 14) {
                    unsafe {
                        contribs[e0 * ROWS + row] = rd0;
                        if ok1 {
                            contribs[e1 * ROWS + row] = rd1;
                        }
                        if ok2 {
                            contribs[e2 * ROWS + row] = rd2;
                        }
                        if ok3 {
                            contribs[e3 * ROWS + row] = rd3;
                        }
                    }
                }
            }
        }
        rel += stride;
    }
}

/// Batched fused gate+up+silu (Q4_K): `tiles` holds 4-entry tiles (token*8+slot,
/// all valid entries of one tile share an expert), unused slots `u32::MAX`.
/// Same per-token arithmetic as `moe_gateup_silu_q4k`; output
/// `act[entry * 512 + row]`.
#[kernel]
pub fn moe_gateup_silu_q4k_batch(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    x: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const TT: usize = 4;
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 144;
    const NEXP: usize = 8;
    const NIN: usize = 2048;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let row = (blk % BPE) * RPB + tid / 32;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let t1 = tiles[base + 1];
    let t2 = tiles[base + 2];
    let t3 = tiles[base + 3];
    let ok1 = t1 != u32::MAX;
    let ok2 = t2 != u32::MAX;
    let ok3 = t3 != u32::MAX;
    let e0 = t0 as usize;
    let e1 = if ok1 { t1 as usize } else { 0 };
    let e2 = if ok2 { t2 as usize } else { 0 };
    let e3 = if ok3 { t3 as usize } else { 0 };
    let eid = unsafe { sel[e0] } as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };
    let xp = x.as_ptr();
    let x0 = unsafe { core::slice::from_raw_parts(xp.add((e0 / NEXP) * NIN), NIN) };
    let x1 = unsafe { core::slice::from_raw_parts(xp.add((e1 / NEXP) * NIN), NIN) };
    let x2 = unsafe { core::slice::from_raw_parts(xp.add((e2 / NEXP) * NIN), NIN) };
    let x3 = unsafe { core::slice::from_raw_parts(xp.add((e3 / NEXP) * NIN), NIN) };
    let ro = row * SB * 144;
    let (g0, g1, g2, g3) = q4k_row_dot_t4(w, ro, x0, x1, x2, x3, lane, SB);
    let (u0, u1, u2, u3) = q4k_row_dot_t4(u, ro, x0, x1, x2, x3, lane, SB);
    let r0 = warp::reduce_sum_f32(g0);
    let r1 = warp::reduce_sum_f32(g1);
    let r2 = warp::reduce_sum_f32(g2);
    let r3 = warp::reduce_sum_f32(g3);
    let s0 = warp::reduce_sum_f32(u0);
    let s1 = warp::reduce_sum_f32(u1);
    let s2 = warp::reduce_sum_f32(u2);
    let s3 = warp::reduce_sum_f32(u3);
    if lane == 0 {
        unsafe {
            act[e0 * ROWS + row] = r0 * (1.0 / (1.0 + (-r0).exp())) * s0;
            if ok1 {
                act[e1 * ROWS + row] = r1 * (1.0 / (1.0 + (-r1).exp())) * s1;
            }
            if ok2 {
                act[e2 * ROWS + row] = r2 * (1.0 / (1.0 + (-r2).exp())) * s2;
            }
            if ok3 {
                act[e3 * ROWS + row] = r3 * (1.0 / (1.0 + (-r3).exp())) * s3;
            }
        }
    }
}

/// Batched fused gate+up+silu (IQ4_XS), geometry as `moe_gateup_silu_q4k_batch`.
#[kernel]
pub fn moe_gateup_silu_iq4xs_batch(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    x: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const TT: usize = 4;
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 136;
    const NEXP: usize = 8;
    const NIN: usize = 2048;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let row = (blk % BPE) * RPB + tid / 32;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let t1 = tiles[base + 1];
    let t2 = tiles[base + 2];
    let t3 = tiles[base + 3];
    let ok1 = t1 != u32::MAX;
    let ok2 = t2 != u32::MAX;
    let ok3 = t3 != u32::MAX;
    let e0 = t0 as usize;
    let e1 = if ok1 { t1 as usize } else { 0 };
    let e2 = if ok2 { t2 as usize } else { 0 };
    let e3 = if ok3 { t3 as usize } else { 0 };
    let eid = unsafe { sel[e0] } as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };
    let xp = x.as_ptr();
    let x0 = unsafe { core::slice::from_raw_parts(xp.add((e0 / NEXP) * NIN), NIN) };
    let x1 = unsafe { core::slice::from_raw_parts(xp.add((e1 / NEXP) * NIN), NIN) };
    let x2 = unsafe { core::slice::from_raw_parts(xp.add((e2 / NEXP) * NIN), NIN) };
    let x3 = unsafe { core::slice::from_raw_parts(xp.add((e3 / NEXP) * NIN), NIN) };
    let ro = row * SB * 136;
    let (g0, g1, g2, g3) = iq4xs_row_dot_t4(w, ro, x0, x1, x2, x3, lane, SB);
    let (u0, u1, u2, u3) = iq4xs_row_dot_t4(u, ro, x0, x1, x2, x3, lane, SB);
    let r0 = warp::reduce_sum_f32(g0);
    let r1 = warp::reduce_sum_f32(g1);
    let r2 = warp::reduce_sum_f32(g2);
    let r3 = warp::reduce_sum_f32(g3);
    let s0 = warp::reduce_sum_f32(u0);
    let s1 = warp::reduce_sum_f32(u1);
    let s2 = warp::reduce_sum_f32(u2);
    let s3 = warp::reduce_sum_f32(u3);
    if lane == 0 {
        unsafe {
            act[e0 * ROWS + row] = r0 * (1.0 / (1.0 + (-r0).exp())) * s0;
            if ok1 {
                act[e1 * ROWS + row] = r1 * (1.0 / (1.0 + (-r1).exp())) * s1;
            }
            if ok2 {
                act[e2 * ROWS + row] = r2 * (1.0 / (1.0 + (-r2).exp())) * s2;
            }
            if ok3 {
                act[e3 * ROWS + row] = r3 * (1.0 / (1.0 + (-r3).exp())) * s3;
            }
        }
    }
}

/// Batched fused gate+up+silu (Q5_K), geometry as `moe_gateup_silu_q4k_batch`.
#[kernel]
pub fn moe_gateup_silu_q5k_batch(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    x: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const TT: usize = 4;
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 176;
    const NEXP: usize = 8;
    const NIN: usize = 2048;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let row = (blk % BPE) * RPB + tid / 32;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let t1 = tiles[base + 1];
    let t2 = tiles[base + 2];
    let t3 = tiles[base + 3];
    let ok1 = t1 != u32::MAX;
    let ok2 = t2 != u32::MAX;
    let ok3 = t3 != u32::MAX;
    let e0 = t0 as usize;
    let e1 = if ok1 { t1 as usize } else { 0 };
    let e2 = if ok2 { t2 as usize } else { 0 };
    let e3 = if ok3 { t3 as usize } else { 0 };
    let eid = unsafe { sel[e0] } as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };
    let xp = x.as_ptr();
    let x0 = unsafe { core::slice::from_raw_parts(xp.add((e0 / NEXP) * NIN), NIN) };
    let x1 = unsafe { core::slice::from_raw_parts(xp.add((e1 / NEXP) * NIN), NIN) };
    let x2 = unsafe { core::slice::from_raw_parts(xp.add((e2 / NEXP) * NIN), NIN) };
    let x3 = unsafe { core::slice::from_raw_parts(xp.add((e3 / NEXP) * NIN), NIN) };
    let ro = row * SB * 176;
    let (g0, g1, g2, g3) = q5k_row_dot_t4(w, ro, x0, x1, x2, x3, lane, SB);
    let (u0, u1, u2, u3) = q5k_row_dot_t4(u, ro, x0, x1, x2, x3, lane, SB);
    let r0 = warp::reduce_sum_f32(g0);
    let r1 = warp::reduce_sum_f32(g1);
    let r2 = warp::reduce_sum_f32(g2);
    let r3 = warp::reduce_sum_f32(g3);
    let s0 = warp::reduce_sum_f32(u0);
    let s1 = warp::reduce_sum_f32(u1);
    let s2 = warp::reduce_sum_f32(u2);
    let s3 = warp::reduce_sum_f32(u3);
    if lane == 0 {
        unsafe {
            act[e0 * ROWS + row] = r0 * (1.0 / (1.0 + (-r0).exp())) * s0;
            if ok1 {
                act[e1 * ROWS + row] = r1 * (1.0 / (1.0 + (-r1).exp())) * s1;
            }
            if ok2 {
                act[e2 * ROWS + row] = r2 * (1.0 / (1.0 + (-r2).exp())) * s2;
            }
            if ok3 {
                act[e3 * ROWS + row] = r3 * (1.0 / (1.0 + (-r3).exp())) * s3;
            }
        }
    }
}

/// Batched fused down-proj (Q5_K): `xa = act[entry*512..]`, output
/// `contribs[entry * 2048 + row]`.
#[kernel]
pub fn moe_down_q5k_batch(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    act: &[f32],
    contribs: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const TT: usize = 4;
    const SB: usize = 2;
    const ROWS: usize = 2048;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 176;
    const NIN: usize = SB * 256;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let row = (blk % BPE) * RPB + tid / 32;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let t1 = tiles[base + 1];
    let t2 = tiles[base + 2];
    let t3 = tiles[base + 3];
    let ok1 = t1 != u32::MAX;
    let ok2 = t2 != u32::MAX;
    let ok3 = t3 != u32::MAX;
    let e0 = t0 as usize;
    let e1 = if ok1 { t1 as usize } else { 0 };
    let e2 = if ok2 { t2 as usize } else { 0 };
    let e3 = if ok3 { t3 as usize } else { 0 };
    let eid = unsafe { sel[e0] } as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, BLOB) };
    let ap = act.as_ptr();
    let x0 = unsafe { core::slice::from_raw_parts(ap.add(e0 * NIN), NIN) };
    let x1 = unsafe { core::slice::from_raw_parts(ap.add(e1 * NIN), NIN) };
    let x2 = unsafe { core::slice::from_raw_parts(ap.add(e2 * NIN), NIN) };
    let x3 = unsafe { core::slice::from_raw_parts(ap.add(e3 * NIN), NIN) };
    let ro = row * SB * 176;
    let (d0, d1, d2, d3) = q5k_row_dot_t4(w, ro, x0, x1, x2, x3, lane, SB);
    let p0 = warp::reduce_sum_f32(d0);
    let p1 = warp::reduce_sum_f32(d1);
    let p2 = warp::reduce_sum_f32(d2);
    let p3 = warp::reduce_sum_f32(d3);
    if lane == 0 {
        unsafe {
            contribs[e0 * ROWS + row] = p0;
            if ok1 {
                contribs[e1 * ROWS + row] = p1;
            }
            if ok2 {
                contribs[e2 * ROWS + row] = p2;
            }
            if ok3 {
                contribs[e3 * ROWS + row] = p3;
            }
        }
    }
}

/// Batched fused down-proj (Q6_K), geometry as `moe_down_q5k_batch`.
#[kernel]
pub fn moe_down_q6k_batch(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    act: &[f32],
    contribs: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const TT: usize = 4;
    const SB: usize = 2;
    const ROWS: usize = 2048;
    const RPB: usize = 8;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 210;
    const NIN: usize = SB * 256;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let row = (blk % BPE) * RPB + tid / 32;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let t1 = tiles[base + 1];
    let t2 = tiles[base + 2];
    let t3 = tiles[base + 3];
    let ok1 = t1 != u32::MAX;
    let ok2 = t2 != u32::MAX;
    let ok3 = t3 != u32::MAX;
    let e0 = t0 as usize;
    let e1 = if ok1 { t1 as usize } else { 0 };
    let e2 = if ok2 { t2 as usize } else { 0 };
    let e3 = if ok3 { t3 as usize } else { 0 };
    let eid = unsafe { sel[e0] } as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, BLOB) };
    let ap = act.as_ptr();
    let x0 = unsafe { core::slice::from_raw_parts(ap.add(e0 * NIN), NIN) };
    let x1 = unsafe { core::slice::from_raw_parts(ap.add(e1 * NIN), NIN) };
    let x2 = unsafe { core::slice::from_raw_parts(ap.add(e2 * NIN), NIN) };
    let x3 = unsafe { core::slice::from_raw_parts(ap.add(e3 * NIN), NIN) };
    let ro = row * SB * 210;
    let (d0, d1, d2, d3) = q6k_row_dot_t4(w, ro, x0, x1, x2, x3, lane, SB);
    let p0 = warp::reduce_sum_f32(d0);
    let p1 = warp::reduce_sum_f32(d1);
    let p2 = warp::reduce_sum_f32(d2);
    let p3 = warp::reduce_sum_f32(d3);
    if lane == 0 {
        unsafe {
            contribs[e0 * ROWS + row] = p0;
            if ok1 {
                contribs[e1 * ROWS + row] = p1;
            }
            if ok2 {
                contribs[e2 * ROWS + row] = p2;
            }
            if ok3 {
                contribs[e3 * ROWS + row] = p3;
            }
        }
    }
}

// ---- P11-B4: int8 tensor-core grouped MoE prefill ----

const TC_TT: usize = 16;

/// Shared-memory word index with a row-dependent XOR swizzle. A warp reading
/// one K word across 8 rows hits 32 distinct banks.
#[device]
fn tc_sw(row: usize, kw: usize) -> usize {
    row * 8 + (kw ^ (row & 7))
}

/// Round to nearest (ties away from zero), clamp to signed int8 range.
const TC_MAGIC_I: i32 = 0x4B40_0000; // 1.5 * 2^23: integer dot + magic is exact float bits
const TC_MAGIC_F: f32 = 12582912.0;

/// Convert an MMA int32 dot accumulated on top of TC_MAGIC_I back to f32.
#[device]
fn tc_dotf(d: i32) -> f32 {
    f32::from_bits(d as u32) - TC_MAGIC_F
}

#[device]
fn tc_round_clamp(v: f32) -> i32 {
    let mut r = v as i32;
    let frac = v - r as f32;
    if frac >= 0.5 {
        r += 1;
    } else if frac <= -0.5 {
        r -= 1;
    }
    if r > 127 {
        127
    } else if r < -127 {
        -127
    } else {
        r
    }
}

/// Quantize one 32-value activation block to int8. Returns the packed u32
/// word (valid on lanes with `lane % 4 == 0`), the block scale, and the sum of
/// the int8 codes. All 32 lanes must call with the same `valid`.
#[device]
fn quant_act_word(x: &[f32], off: usize, kb: usize, lane: usize, valid: bool) -> (u32, f32, f32) {
    let v = if valid {
        let z = x[off + kb * 32 + lane];
        if z == z && z.abs() < 1.0e30 { z } else { 0.0 }
    } else {
        0.0
    };
    let av = if v < 0.0 { -v } else { v };
    let am = warp::reduce_max_f32(av);
    let inv = if am > 0.0 && am < 1.0e30 {
        127.0 / am
    } else {
        0.0
    };
    let c = if inv > 0.0 {
        tc_round_clamp(v * inv)
    } else {
        0
    };
    let cb = (c as u32) & 0xff;
    let c1 = warp::shuffle_xor_sync(u32::MAX, cb, 1);
    let c2 = warp::shuffle_xor_sync(u32::MAX, cb, 2);
    let c3 = warp::shuffle_xor_sync(u32::MAX, cb, 3);
    let word = cb | (c1 << 8) | (c2 << 16) | (c3 << 24);
    let sum = warp::reduce_sum_f32(c as f32);
    let scale = if am > 0.0 && am < 1.0e30 {
        am / 127.0
    } else {
        0.0
    };
    (word, scale, sum)
}

/// Decode 8 values of a Q4_K super-block sub-block into two packed u32 words.
/// Returns `(lo, hi, scale, min)`, with weight = scale * code - min.
#[device]
fn load_u32_even(w: &[u8], off: usize) -> u32 {
    // Unaligned-safe 4-byte load from a 2-byte aligned offset (Q6_K blocks).
    (load_u16(w, off) as u32) | ((load_u16(w, off + 2) as u32) << 16)
}

#[device]
fn tc_decode_q4k(w: &[u8], row_off: usize, kb: usize, qs: usize) -> (u32, u32, f32, f32) {
    let sb = kb / 8;
    let sub = kb % 8;
    let o = row_off + sb * 144;
    let d = f16_bits_to_f32(load_u16(w, o));
    let dmin = f16_bits_to_f32(load_u16(w, o + 2));
    let (sc, mn) = get_scale_min_k4(sub, w, o + 4);
    let ws = d * sc as f32;
    let wm = dmin * mn as f32;
    let bo = o + 16 + (sub >> 1) * 32 + qs * 8;
    let va = load_u32(w, bo);
    let vb = load_u32(w, bo + 4);
    let (lo, hi) = if (sub & 1) != 0 {
        ((va >> 4) & 0x0F0F_0F0F, (vb >> 4) & 0x0F0F_0F0F)
    } else {
        (va & 0x0F0F_0F0F, vb & 0x0F0F_0F0F)
    };
    (lo, hi, ws, wm)
}

/// Decode 8 values of a Q5_K super-block sub-block.
#[device]
fn tc_decode_q5k(w: &[u8], row_off: usize, kb: usize, qs: usize) -> (u32, u32, f32, f32) {
    let sb = kb / 8;
    let sub = kb % 8;
    let o = row_off + sb * 176;
    let d = f16_bits_to_f32(load_u16(w, o));
    let dmin = f16_bits_to_f32(load_u16(w, o + 2));
    let (sc, mn) = get_scale_min_k4(sub, w, o + 4);
    let ws = d * sc as f32;
    let wm = dmin * mn as f32;
    let bo = o + 48 + (sub >> 1) * 32 + qs * 8;
    let qh_off = o + 16 + qs * 8;
    let va = load_u32(w, bo);
    let vb = load_u32(w, bo + 4);
    let (nib0, nib1) = if (sub & 1) != 0 {
        ((va >> 4) & 0x0F0F_0F0F, (vb >> 4) & 0x0F0F_0F0F)
    } else {
        (va & 0x0F0F_0F0F, vb & 0x0F0F_0F0F)
    };
    let ha = load_u32(w, qh_off);
    let hb = load_u32(w, qh_off + 4);
    let lo = nib0 | (((ha >> sub) & 0x0101_0101) << 4);
    let hi = nib1 | (((hb >> sub) & 0x0101_0101) << 4);
    (lo, hi, ws, wm)
}

#[device]
fn iq4_pack(word: u32) -> u32 {
    let c0 = KVALUES_IQ4NL[(word & 0xf) as usize] as i8 as u8 as u32;
    let c1 = KVALUES_IQ4NL[((word >> 8) & 0xf) as usize] as i8 as u8 as u32;
    let c2 = KVALUES_IQ4NL[((word >> 16) & 0xf) as usize] as i8 as u8 as u32;
    let c3 = KVALUES_IQ4NL[((word >> 24) & 0xf) as usize] as i8 as u8 as u32;
    c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)
}

/// Decode 8 values of an IQ4_XS super-block sub-block into signed codebook
/// values. Returns `(lo, hi, scale, 0)`.
#[device]
fn tc_decode_iq4xs(w: &[u8], row_off: usize, kb: usize, qs: usize) -> (u32, u32, f32, f32) {
    let sb = kb / 8;
    let sub = kb % 8;
    let o = row_off + sb * 136;
    let d = f16_bits_to_f32(read_u16_le(w, o));
    let sh = read_u16_le(w, o + 2);
    let ls = (((w[o + 4 + (sub >> 1)] >> (4 * (sub & 1))) & 15) as i32)
        | ((((sh >> (2 * sub)) & 3) as i32) << 4);
    let ws = d * ((ls - 32) as f32);
    let p = qs * 8;
    let bo = o + 8 + 16 * sub + (p & 15);
    let va = load_u32(w, bo);
    let vb = load_u32(w, bo + 4);
    let (wa, wb) = if p >= 16 {
        ((va >> 4) & 0x0F0F_0F0F, (vb >> 4) & 0x0F0F_0F0F)
    } else {
        (va & 0x0F0F_0F0F, vb & 0x0F0F_0F0F)
    };
    (iq4_pack(wa), iq4_pack(wb), ws, 0.0)
}

#[device]
fn q6_signed(raw: u32) -> u32 {
    ((raw | 0x8080_8080).wrapping_sub(0x2020_2020)) ^ 0x8080_8080
}

/// Decode 8 values of a Q6_K super-block sub-block. Returns
/// `(lo, hi, scale_half0, scale_half1)` for the two 16-value scales.
#[device]
fn tc_decode_q6k(w: &[u8], row_off: usize, kb: usize, qs: usize) -> (u32, u32, f32, f32) {
    let sb = kb / 8;
    let sub = kb % 8;
    let o = row_off + sb * 210;
    let d = f16_bits_to_f32(read_u16_le(w, o + 208));
    let n = sub / 4;
    let m = sub % 4;
    let base = o + 192 + 8 * n + 2 * m;
    let ws0 = d * (w[base] as i8 as f32);
    let ws1 = d * (w[base + 1] as i8 as f32);
    let p = qs * 8;
    let ao = o + 64 * n + p;
    let co = ao + 32;
    let ho = o + 128 + 32 * n + p;
    let va0 = load_u32_even(w, ao);
    let va1 = load_u32_even(w, ao + 4);
    let vc0 = load_u32_even(w, co);
    let vc1 = load_u32_even(w, co + 4);
    let vh0 = load_u32_even(w, ho);
    let vh1 = load_u32_even(w, ho + 4);
    let raw0 = if m == 0 {
        (va0 & 0x0F0F_0F0F) | ((vh0 & 0x0303_0303) << 4)
    } else if m == 1 {
        (vc0 & 0x0F0F_0F0F) | (((vh0 >> 2) & 0x0303_0303) << 4)
    } else if m == 2 {
        ((va0 >> 4) & 0x0F0F_0F0F) | (((vh0 >> 4) & 0x0303_0303) << 4)
    } else {
        ((vc0 >> 4) & 0x0F0F_0F0F) | (((vh0 >> 6) & 0x0303_0303) << 4)
    };
    let raw1 = if m == 0 {
        (va1 & 0x0F0F_0F0F) | ((vh1 & 0x0303_0303) << 4)
    } else if m == 1 {
        (vc1 & 0x0F0F_0F0F) | (((vh1 >> 2) & 0x0303_0303) << 4)
    } else if m == 2 {
        ((va1 >> 4) & 0x0F0F_0F0F) | (((vh1 >> 4) & 0x0303_0303) << 4)
    } else {
        ((vc1 >> 4) & 0x0F0F_0F0F) | (((vh1 >> 6) & 0x0303_0303) << 4)
    };
    (q6_signed(raw0), q6_signed(raw1), ws0, ws1)
}

#[device]
fn tc_load_a(sw: *mut u32, r0: usize, r1: usize, tig: usize) -> [u32; 4] {
    unsafe {
        [
            *sw.add(tc_sw(r0, tig)),
            *sw.add(tc_sw(r1, tig)),
            *sw.add(tc_sw(r0, tig + 4)),
            *sw.add(tc_sw(r1, tig + 4)),
        ]
    }
}

#[device]
fn tc_load_b(sa: *mut u32, tr: usize, tig: usize) -> [u32; 2] {
    unsafe { [*sa.add(tc_sw(tr, tig)), *sa.add(tc_sw(tr, tig + 4))] }
}

/// Quantize contiguous f32 rows (`n_rows`, `nb` blocks of 32 values) into
/// packed int8 words, block scales, and int8 code sums. One warp per block.
#[kernel]
pub fn quant_act_rows(
    x: &[f32],
    q: &mut [u32],
    xs: &mut [f32],
    xsum: &mut [f32],
    n_rows: u32,
    nb: u32,
) {
    let gid = thread::index_1d().get();
    let w = (gid / 32) as usize;
    let lane = warp::lane_id() as usize;
    let nr = n_rows as usize;
    let nblk = nb as usize;
    let total = nr * nblk;
    if w >= total {
        return;
    }
    let row = w / nblk;
    let kb = w % nblk;
    let stride = nblk * 32;
    let (word, scale, sum) = quant_act_word(x, row * stride, kb, lane, true);
    if lane % 4 == 0 {
        let o = w * 8 + lane / 4;
        q[o] = word;
    }
    if lane == 0 {
        xs[w] = scale;
        xsum[w] = sum;
    }
}

/// Quantize the `act[e]` rows named by a wave's 16-entry tile list into the
/// entry-indexed quantized buffers. One block covers one tile's 16 rows x
/// 16 K32 blocks = 256 warps (32 blocks).
#[kernel]
pub fn quant_act_tiles(
    act: &[f32],
    q: &mut [u32],
    xs: &mut [f32],
    xsum: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
    tile_width: u32,
) {
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let tw = tile_width as usize;
    let bpt = tw * 2;
    let rel = blk / bpt;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let base = tile * tw;
    let w = (blk % bpt) * 8 + wid;
    let tok = w / 16;
    let kb = w % 16;
    let e = tiles[base + tok];
    if e == u32::MAX {
        return;
    }
    let eu = e as usize;
    let (word, scale, sum) = quant_act_word(act, eu * 512, kb, lane, true);
    if lane % 4 == 0 {
        let o = (eu * 16 + kb) * 8 + lane / 4;
        q[o] = word;
    }
    if lane == 0 {
        let o = eu * 16 + kb;
        xs[o] = scale;
        xsum[o] = sum;
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_gateup_silu_iq4xs_tc(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 64;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 136;
    static mut SWG: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWU: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWSG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWSU: SharedArray<f32, 64> = SharedArray::UNINIT;
    let swg_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWG) };
    let swu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWU) };
    let swsu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWSU) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TC_TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };
    let local_row = tid / 4;
    let qs = tid % 4;
    let row_g = row_base + local_row;
    let row_off = row_g * SB * 136;
    let wm = wid / 2;
    let wn = wid % 2;
    let eg = tiles[base + wn * 8 + group];
    let eg_ok = eg != u32::MAX;
    let qrow_g = if eg_ok { (eg as usize / 8) * 64 } else { 0 };
    let ec0 = tiles[base + wn * 8 + 2 * tig];
    let ec1 = tiles[base + wn * 8 + 2 * tig + 1];
    let ec0_ok = ec0 != u32::MAX;
    let ec1_ok = ec1 != u32::MAX;
    let qrow_c0 = if ec0_ok { (ec0 as usize / 8) * 64 } else { 0 };
    let qrow_c1 = if ec1_ok { (ec1 as usize / 8) * 64 } else { 0 };
    let mut ag0 = 0.0f32;
    let mut ag1 = 0.0f32;
    let mut ag2 = 0.0f32;
    let mut ag3 = 0.0f32;
    let mut au0 = 0.0f32;
    let mut au1 = 0.0f32;
    let mut au2 = 0.0f32;
    let mut au3 = 0.0f32;
    let mut kb = 0usize;
    while kb < 64 {
        let (glo, ghi, gws, _) = tc_decode_iq4xs(w, row_off, kb, qs);
        let (ulo, uhi, uws, _) = tc_decode_iq4xs(u, row_off, kb, qs);
        unsafe {
            SWG[tc_sw(local_row, 2 * qs)] = glo;
            SWG[tc_sw(local_row, 2 * qs + 1)] = ghi;
            SWU[tc_sw(local_row, 2 * qs)] = ulo;
            SWU[tc_sw(local_row, 2 * qs + 1)] = uhi;
            if qs == 0 {
                SWSG[local_row] = gws;
                SWSU[local_row] = uws;
            }
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let ag = tc_load_a(swg_p, r0, r1, tig);
        let au = tc_load_a(swu_p, r0, r1, tig);
        let b = if eg_ok {
            let qb = (qrow_g + kb) * 8;
            [q[qb + tig], q[qb + tig + 4]]
        } else {
            [0, 0]
        };
        let dg = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], ag, b) };
        let du = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], au, b) };
        let sw0 = unsafe { SWSG[r0] };
        let sw1 = unsafe { SWSG[r1] };
        let su0 = unsafe { SWSU[r0] };
        let su1 = unsafe { SWSU[r1] };
        let sx0 = if ec0_ok { qsc[qrow_c0 + kb] } else { 0.0 };
        let sx1 = if ec1_ok { qsc[qrow_c1 + kb] } else { 0.0 };
        ag0 += (dg[0] as f32) * sw0 * sx0;
        ag1 += (dg[1] as f32) * sw0 * sx1;
        ag2 += (dg[2] as f32) * sw1 * sx0;
        ag3 += (dg[3] as f32) * sw1 * sx1;
        au0 += (du[0] as f32) * su0 * sx0;
        au1 += (du[1] as f32) * su0 * sx1;
        au2 += (du[2] as f32) * su1 * sx0;
        au3 += (du[3] as f32) * su1 * sx1;
        thread::sync_threads();
        kb += 1;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    let e0 = ec0;
    let e1 = ec1;
    if e0 != u32::MAX {
        let h0 = ag0 * (1.0 / (1.0 + (-ag0).exp())) * au0;
        let h2 = ag2 * (1.0 / (1.0 + (-ag2).exp())) * au2;
        unsafe {
            act[e0 as usize * ROWS + r0g] = h0;
            act[e0 as usize * ROWS + r1g] = h2;
        }
    }
    if e1 != u32::MAX {
        let h1 = ag1 * (1.0 / (1.0 + (-ag1).exp())) * au1;
        let h3 = ag3 * (1.0 / (1.0 + (-ag3).exp())) * au3;
        unsafe {
            act[e1 as usize * ROWS + r0g] = h1;
            act[e1 as usize * ROWS + r1g] = h3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_gateup_silu_q4k_tc(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 64;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 144;
    static mut SWG: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWU: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWSG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWSU: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMU: SharedArray<f32, 64> = SharedArray::UNINIT;
    let swg_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWG) };
    let swu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWU) };
    let swsu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWSU) };
    let swmu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWMU) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TC_TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };
    let local_row = tid / 4;
    let qs = tid % 4;
    let row_g = row_base + local_row;
    let row_off = row_g * SB * 144;
    let wm = wid / 2;
    let wn = wid % 2;
    let eg = tiles[base + wn * 8 + group];
    let eg_ok = eg != u32::MAX;
    let qrow_g = if eg_ok { (eg as usize / 8) * 64 } else { 0 };
    let ec0 = tiles[base + wn * 8 + 2 * tig];
    let ec1 = tiles[base + wn * 8 + 2 * tig + 1];
    let ec0_ok = ec0 != u32::MAX;
    let ec1_ok = ec1 != u32::MAX;
    let qrow_c0 = if ec0_ok { (ec0 as usize / 8) * 64 } else { 0 };
    let qrow_c1 = if ec1_ok { (ec1 as usize / 8) * 64 } else { 0 };
    let mut ag0 = 0.0f32;
    let mut ag1 = 0.0f32;
    let mut ag2 = 0.0f32;
    let mut ag3 = 0.0f32;
    let mut au0 = 0.0f32;
    let mut au1 = 0.0f32;
    let mut au2 = 0.0f32;
    let mut au3 = 0.0f32;
    let mut kb = 0usize;
    while kb < 64 {
        let (glo, ghi, gws, gwm) = tc_decode_q4k(w, row_off, kb, qs);
        let (ulo, uhi, uws, uwm) = tc_decode_q4k(u, row_off, kb, qs);
        unsafe {
            SWG[tc_sw(local_row, 2 * qs)] = glo;
            SWG[tc_sw(local_row, 2 * qs + 1)] = ghi;
            SWU[tc_sw(local_row, 2 * qs)] = ulo;
            SWU[tc_sw(local_row, 2 * qs + 1)] = uhi;
            if qs == 0 {
                SWSG[local_row] = gws;
                SWSU[local_row] = uws;
                SWMG[local_row] = gwm;
                SWMU[local_row] = uwm;
            }
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let ag = tc_load_a(swg_p, r0, r1, tig);
        let au = tc_load_a(swu_p, r0, r1, tig);
        let b = if eg_ok {
            let qb = (qrow_g + kb) * 8;
            [q[qb + tig], q[qb + tig + 4]]
        } else {
            [0, 0]
        };
        let dg = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], ag, b) };
        let du = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], au, b) };
        let sw0 = unsafe { SWSG[r0] };
        let sw1 = unsafe { SWSG[r1] };
        let su0 = unsafe { SWSU[r0] };
        let su1 = unsafe { SWSU[r1] };
        let mg0 = unsafe { SWMG[r0] };
        let mg1 = unsafe { SWMG[r1] };
        let mu0 = unsafe { SWMU[r0] };
        let mu1 = unsafe { SWMU[r1] };
        let sx0 = if ec0_ok { qsc[qrow_c0 + kb] } else { 0.0 };
        let sx1 = if ec1_ok { qsc[qrow_c1 + kb] } else { 0.0 };
        let sm0 = if ec0_ok { qsum[qrow_c0 + kb] } else { 0.0 };
        let sm1 = if ec1_ok { qsum[qrow_c1 + kb] } else { 0.0 };
        ag0 += sx0 * (sw0 * dg[0] as f32 - mg0 * sm0);
        ag1 += sx1 * (sw0 * dg[1] as f32 - mg0 * sm1);
        ag2 += sx0 * (sw1 * dg[2] as f32 - mg1 * sm0);
        ag3 += sx1 * (sw1 * dg[3] as f32 - mg1 * sm1);
        au0 += sx0 * (su0 * du[0] as f32 - mu0 * sm0);
        au1 += sx1 * (su0 * du[1] as f32 - mu0 * sm1);
        au2 += sx0 * (su1 * du[2] as f32 - mu1 * sm0);
        au3 += sx1 * (su1 * du[3] as f32 - mu1 * sm1);
        thread::sync_threads();
        kb += 1;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    let e0 = ec0;
    let e1 = ec1;
    if e0 != u32::MAX {
        let h0 = ag0 * (1.0 / (1.0 + (-ag0).exp())) * au0;
        let h2 = ag2 * (1.0 / (1.0 + (-ag2).exp())) * au2;
        unsafe {
            act[e0 as usize * ROWS + r0g] = h0;
            act[e0 as usize * ROWS + r1g] = h2;
        }
    }
    if e1 != u32::MAX {
        let h1 = ag1 * (1.0 / (1.0 + (-ag1).exp())) * au1;
        let h3 = ag3 * (1.0 / (1.0 + (-ag3).exp())) * au3;
        unsafe {
            act[e1 as usize * ROWS + r0g] = h1;
            act[e1 as usize * ROWS + r1g] = h3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_gateup_silu_q5k_tc(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const SB: usize = 8;
    const ROWS: usize = 512;
    const RPB: usize = 64;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 176;
    static mut SWG: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWU: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWSG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWSU: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMU: SharedArray<f32, 64> = SharedArray::UNINIT;
    let swg_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWG) };
    let swu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWU) };
    let swsu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWSU) };
    let swmu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWMU) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TC_TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };
    let local_row = tid / 4;
    let qs = tid % 4;
    let row_g = row_base + local_row;
    let row_off = row_g * SB * 176;
    let wm = wid / 2;
    let wn = wid % 2;
    let eg = tiles[base + wn * 8 + group];
    let eg_ok = eg != u32::MAX;
    let qrow_g = if eg_ok { (eg as usize / 8) * 64 } else { 0 };
    let ec0 = tiles[base + wn * 8 + 2 * tig];
    let ec1 = tiles[base + wn * 8 + 2 * tig + 1];
    let ec0_ok = ec0 != u32::MAX;
    let ec1_ok = ec1 != u32::MAX;
    let qrow_c0 = if ec0_ok { (ec0 as usize / 8) * 64 } else { 0 };
    let qrow_c1 = if ec1_ok { (ec1 as usize / 8) * 64 } else { 0 };
    let mut ag0 = 0.0f32;
    let mut ag1 = 0.0f32;
    let mut ag2 = 0.0f32;
    let mut ag3 = 0.0f32;
    let mut au0 = 0.0f32;
    let mut au1 = 0.0f32;
    let mut au2 = 0.0f32;
    let mut au3 = 0.0f32;
    let mut kb = 0usize;
    while kb < 64 {
        let (glo, ghi, gws, gwm) = tc_decode_q5k(w, row_off, kb, qs);
        let (ulo, uhi, uws, uwm) = tc_decode_q5k(u, row_off, kb, qs);
        unsafe {
            SWG[tc_sw(local_row, 2 * qs)] = glo;
            SWG[tc_sw(local_row, 2 * qs + 1)] = ghi;
            SWU[tc_sw(local_row, 2 * qs)] = ulo;
            SWU[tc_sw(local_row, 2 * qs + 1)] = uhi;
            if qs == 0 {
                SWSG[local_row] = gws;
                SWSU[local_row] = uws;
                SWMG[local_row] = gwm;
                SWMU[local_row] = uwm;
            }
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let ag = tc_load_a(swg_p, r0, r1, tig);
        let au = tc_load_a(swu_p, r0, r1, tig);
        let b = if eg_ok {
            let qb = (qrow_g + kb) * 8;
            [q[qb + tig], q[qb + tig + 4]]
        } else {
            [0, 0]
        };
        let dg = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], ag, b) };
        let du = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], au, b) };
        let sw0 = unsafe { SWSG[r0] };
        let sw1 = unsafe { SWSG[r1] };
        let su0 = unsafe { SWSU[r0] };
        let su1 = unsafe { SWSU[r1] };
        let mg0 = unsafe { SWMG[r0] };
        let mg1 = unsafe { SWMG[r1] };
        let mu0 = unsafe { SWMU[r0] };
        let mu1 = unsafe { SWMU[r1] };
        let sx0 = if ec0_ok { qsc[qrow_c0 + kb] } else { 0.0 };
        let sx1 = if ec1_ok { qsc[qrow_c1 + kb] } else { 0.0 };
        let sm0 = if ec0_ok { qsum[qrow_c0 + kb] } else { 0.0 };
        let sm1 = if ec1_ok { qsum[qrow_c1 + kb] } else { 0.0 };
        ag0 += sx0 * (sw0 * dg[0] as f32 - mg0 * sm0);
        ag1 += sx1 * (sw0 * dg[1] as f32 - mg0 * sm1);
        ag2 += sx0 * (sw1 * dg[2] as f32 - mg1 * sm0);
        ag3 += sx1 * (sw1 * dg[3] as f32 - mg1 * sm1);
        au0 += sx0 * (su0 * du[0] as f32 - mu0 * sm0);
        au1 += sx1 * (su0 * du[1] as f32 - mu0 * sm1);
        au2 += sx0 * (su1 * du[2] as f32 - mu1 * sm0);
        au3 += sx1 * (su1 * du[3] as f32 - mu1 * sm1);
        thread::sync_threads();
        kb += 1;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    let e0 = ec0;
    let e1 = ec1;
    if e0 != u32::MAX {
        let h0 = ag0 * (1.0 / (1.0 + (-ag0).exp())) * au0;
        let h2 = ag2 * (1.0 / (1.0 + (-ag2).exp())) * au2;
        unsafe {
            act[e0 as usize * ROWS + r0g] = h0;
            act[e0 as usize * ROWS + r1g] = h2;
        }
    }
    if e1 != u32::MAX {
        let h1 = ag1 * (1.0 / (1.0 + (-ag1).exp())) * au1;
        let h3 = ag3 * (1.0 / (1.0 + (-ag3).exp())) * au3;
        unsafe {
            act[e1 as usize * ROWS + r0g] = h1;
            act[e1 as usize * ROWS + r1g] = h3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_down_q5k_tc(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    contribs: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const SB: usize = 2;
    const ROWS: usize = 2048;
    const RPB: usize = 64;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 176;
    static mut SWD: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWSD: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMD: SharedArray<f32, 64> = SharedArray::UNINIT;
    let swd_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWD) };
    let swmd_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWMD) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TC_TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, BLOB) };
    let local_row = tid / 4;
    let qs = tid % 4;
    let row_g = row_base + local_row;
    let row_off = row_g * SB * 176;
    let wm = wid / 2;
    let wn = wid % 2;
    let eg = tiles[base + wn * 8 + group];
    let eg_ok = eg != u32::MAX;
    let qrow_g = if eg_ok { eg as usize * 16 } else { 0 };
    let ec0 = tiles[base + wn * 8 + 2 * tig];
    let ec1 = tiles[base + wn * 8 + 2 * tig + 1];
    let ec0_ok = ec0 != u32::MAX;
    let ec1_ok = ec1 != u32::MAX;
    let qrow_c0 = if ec0_ok { ec0 as usize * 16 } else { 0 };
    let qrow_c1 = if ec1_ok { ec1 as usize * 16 } else { 0 };
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut kb = 0usize;
    while kb < 16 {
        let (lo, hi, ws, wm_v) = tc_decode_q5k(w, row_off, kb, qs);
        unsafe {
            SWD[tc_sw(local_row, 2 * qs)] = lo;
            SWD[tc_sw(local_row, 2 * qs + 1)] = hi;
            if qs == 0 {
                SWSD[local_row] = ws;
                SWMD[local_row] = wm_v;
            }
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let a = tc_load_a(swd_p, r0, r1, tig);
        let b = if eg_ok {
            let qb = (qrow_g + kb) * 8;
            [q[qb + tig], q[qb + tig + 4]]
        } else {
            [0, 0]
        };
        let d = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], a, b) };
        let sw0 = unsafe { SWSD[r0] };
        let sw1 = unsafe { SWSD[r1] };
        let mg0 = unsafe { SWMD[r0] };
        let mg1 = unsafe { SWMD[r1] };
        let sx0 = if ec0_ok { qsc[qrow_c0 + kb] } else { 0.0 };
        let sx1 = if ec1_ok { qsc[qrow_c1 + kb] } else { 0.0 };
        let sm0 = if ec0_ok { qsum[qrow_c0 + kb] } else { 0.0 };
        let sm1 = if ec1_ok { qsum[qrow_c1 + kb] } else { 0.0 };
        a0 += sx0 * (sw0 * d[0] as f32 - mg0 * sm0);
        a1 += sx1 * (sw0 * d[1] as f32 - mg0 * sm1);
        a2 += sx0 * (sw1 * d[2] as f32 - mg1 * sm0);
        a3 += sx1 * (sw1 * d[3] as f32 - mg1 * sm1);
        thread::sync_threads();
        kb += 1;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    let e0 = ec0;
    let e1 = ec1;
    if e0 != u32::MAX {
        unsafe {
            contribs[e0 as usize * ROWS + r0g] = a0;
            contribs[e0 as usize * ROWS + r1g] = a2;
        }
    }
    if e1 != u32::MAX {
        unsafe {
            contribs[e1 as usize * ROWS + r0g] = a1;
            contribs[e1 as usize * ROWS + r1g] = a3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_down_q6k_tc(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    contribs: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
) {
    const SB: usize = 2;
    const ROWS: usize = 2048;
    const RPB: usize = 64;
    const BPE: usize = ROWS / RPB;
    const BLOB: usize = ROWS * SB * 210;
    static mut SWD: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWS0: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWS1: SharedArray<f32, 64> = SharedArray::UNINIT;
    let sws1_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWS1) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TC_TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, BLOB) };
    let local_row = tid / 4;
    let qs = tid % 4;
    let row_g = row_base + local_row;
    let row_off = row_g * SB * 210;
    let wm = wid / 2;
    let wn = wid % 2;
    let eg = tiles[base + wn * 8 + group];
    let eg_ok = eg != u32::MAX;
    let qrow_g = if eg_ok { eg as usize * 16 } else { 0 };
    let ec0 = tiles[base + wn * 8 + 2 * tig];
    let ec1 = tiles[base + wn * 8 + 2 * tig + 1];
    let ec0_ok = ec0 != u32::MAX;
    let ec1_ok = ec1 != u32::MAX;
    let qrow_c0 = if ec0_ok { ec0 as usize * 16 } else { 0 };
    let qrow_c1 = if ec1_ok { ec1 as usize * 16 } else { 0 };
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut kb = 0usize;
    while kb < 16 {
        let (lo, hi, ws0, ws1) = tc_decode_q6k(w, row_off, kb, qs);
        unsafe {
            SWD[tc_sw(local_row, 2 * qs)] = lo;
            SWD[tc_sw(local_row, 2 * qs + 1)] = hi;
            if qs == 0 {
                SWS0[local_row] = ws0;
                SWS1[local_row] = ws1;
            }
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let a0h = unsafe { [SWD[tc_sw(r0, tig)], SWD[tc_sw(r1, tig)]] };
        let a1h = unsafe { [SWD[tc_sw(r0, tig + 4)], SWD[tc_sw(r1, tig + 4)]] };
        let b0 = if eg_ok { q[(qrow_g + kb) * 8 + tig] } else { 0 };
        let b1 = if eg_ok {
            q[(qrow_g + kb) * 8 + tig + 4]
        } else {
            0
        };
        let d0 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a0h, b0) };
        let d1 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a1h, b1) };
        let sw00 = unsafe { SWS0[r0] };
        let sw01 = unsafe { SWS1[r0] };
        let sw10 = unsafe { SWS0[r1] };
        let sw11 = unsafe { SWS1[r1] };
        let sx0 = if ec0_ok { qsc[qrow_c0 + kb] } else { 0.0 };
        let sx1 = if ec1_ok { qsc[qrow_c1 + kb] } else { 0.0 };
        a0 += ((d0[0] as f32) * sw00 + (d1[0] as f32) * sw01) * sx0;
        a1 += ((d0[1] as f32) * sw00 + (d1[1] as f32) * sw01) * sx1;
        a2 += ((d0[2] as f32) * sw10 + (d1[2] as f32) * sw11) * sx0;
        a3 += ((d0[3] as f32) * sw10 + (d1[3] as f32) * sw11) * sx1;
        thread::sync_threads();
        kb += 1;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    let e0 = ec0;
    let e1 = ec1;
    if e0 != u32::MAX {
        unsafe {
            contribs[e0 as usize * ROWS + r0g] = a0;
            contribs[e0 as usize * ROWS + r1g] = a2;
        }
    }
    if e1 != u32::MAX {
        unsafe {
            contribs[e1 as usize * ROWS + r0g] = a1;
            contribs[e1 as usize * ROWS + r1g] = a3;
        }
    }
}

// ---- tensor-core prompt attention -------------------------------------------
//
// One block per (token, kv_head). The block handles all 8 query heads of that
// GQA group together: QK^T is a BF16 MMA with M=16 cells, N=8 heads, K=16 dims
// (cell tile 128 = 8 warps x M16), and P*V is a BF16 MMA with M=16 heads
// (8 valid), N=8 output dims per subtile, K=16 cells. Softmax is online in
// f32 across 128-cell tiles. The KV row lookup supports the device fp16 buffers
// and the host-backed fp16/int8 ring+stage+mapped layout through `use_host`.
#[inline]
#[inline]
fn int8_lane(word: u32, lane: usize, scale: f32) -> f32 {
    (((word >> (8 * lane)) as u8) as i8) as f32 * scale
}

fn tc_k_pair(row: *const u8, elems: usize, elem: usize, format: u32) -> (f32, f32) {
    if format == 1 {
        let q0 = unsafe { *row.add(elem) } as i8 as f32;
        let q1 = unsafe { *row.add(elem + 1) } as i8 as f32;
        let sc_off = 2 * elems + (elem / 64) * 2;
        let bits = kv_read_u16(row, sc_off) as u32;
        let s = cuda_device::convert::cvt_f32_f16x2_lo(bits);
        (q0 * s, q1 * s)
    } else {
        let b0 = kv_read_u16(row, elem * 2) as u32;
        let b1 = kv_read_u16(row, (elem + 1) * 2) as u32;
        (
            cuda_device::convert::cvt_f32_f16x2_lo(b0),
            cuda_device::convert::cvt_f32_f16x2_lo(b1),
        )
    }
}

#[inline]
fn tc_attn_elem(
    dev: &[u16],
    host_kv: &[u8],
    ring_kv: &[u8],
    stage_kv: &[u8],
    stage_table: &[u32],
    row_bytes: usize,
    elems: usize,
    ring_mask: usize,
    ring_start: u32,
    ring_end: u32,
    format: u32,
    cell: u32,
    elem: usize,
    is_v: bool,
    n_kv: usize,
    kvh: usize,
    hd: usize,
    use_host: bool,
) -> f32 {
    if !use_host {
        let idx = cell as usize * n_kv * hd + kvh * hd + elem;
        if idx < dev.len() {
            return cuda_device::convert::cvt_f32_f16x2_lo(dev[idx] as u32);
        }
        return 0.0;
    }
    let row = kv_row_ptr(
        host_kv,
        ring_kv,
        stage_kv,
        stage_table,
        row_bytes,
        ring_mask,
        ring_start,
        ring_end,
        cell,
    );
    let e = kvh * hd + elem;
    if is_v {
        kv_v_elem(row, elems, e, format)
    } else {
        kv_elem(row, elems, e, format)
    }
}

#[kernel]
pub fn attend_batch_tc(
    qg: &[f32],
    dev_k: &[u16],
    dev_v: &[u16],
    host_kv: &[u8],
    ring_kv: &[u8],
    stage_kv: &[u8],
    stage_table: &[u32],
    cells: &[u32],
    counts: &[u32],
    out: &mut [f32],
    state: &[u32],
    width: u32,
    n_head: u32,
    n_kv: u32,
    gqa_group: u32,
    bt: u32,
    ring_mask: u32,
    ring_start: u32,
    ring_end: u32,
    format: u32,
    use_host: u32,
) {
    const HD: usize = 256;
    let pos0 = state[DS_POS];
    const TILE: usize = 128;
    const KVU: usize = 16; // 32 dims / 2 per u32
    const KST: usize = 20; // padded row stride (bank-conflict-free fragments)
    const VST: usize = 9; // HD rows * VST pairs
    const SST: usize = 9; // score rows * SST heads
    const SPT: usize = 9; // 16 head rows * SPT pairs
    const MAX_CELLS: usize = 2051;
    static mut SK: SharedArray<u32, 2560> = SharedArray::UNINIT; // TILE * KST
    static mut SQ: SharedArray<u32, 160> = SharedArray::UNINIT; // 8 heads * KST
    static mut SV: SharedArray<u32, 2304> = SharedArray::UNINIT; // HD * VST
    static mut SP: SharedArray<u32, 144> = SharedArray::UNINIT; // 16 head rows * SPT
    static mut SS: SharedArray<f32, 1152> = SharedArray::UNINIT; // TILE * SST
    static mut KR: SharedArray<u64, TILE> = SharedArray::UNINIT; // host row ptr / device cell id
    static mut PM: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut PL: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut PR: SharedArray<f32, 8> = SharedArray::UNINIT;

    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let nkv = n_kv as usize;
    let token = blk / nkv;
    let kvh = blk % nkv;
    if token >= bt as usize || n_head as usize != 16 || gqa_group != 8 || nkv != 2 {
        return;
    }
    let use_cells = cells.len() > 0;
    let n_cells = if use_cells {
        if token >= counts.len() {
            return;
        }
        counts[token] as usize
    } else {
        pos0 as usize + token + 1
    };
    if n_cells == 0 || n_cells > MAX_CELLS {
        return;
    }
    let warp = tid / 32;
    let lane = tid % 32;
    let group = lane / 4;
    let tig = lane % 4;
    let nh = n_head as usize;
    let elems = nkv * HD;
    let row_bytes = if format == 1 {
        elems * 2 + (elems / 64) * 4
    } else {
        elems * 4
    };
    let is_host = use_host != 0;
    let kq_scale = 1.0 / (HD as f32).sqrt();
    let kv_mask = ring_mask as usize;

    if tid < 8 {
        unsafe {
            PM[tid] = f32::MIN;
            PL[tid] = 0.0;
            PR[tid] = 1.0;
        }
    }
    thread::sync_threads();

    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    let mut acc2 = [0.0f32; 4];
    let mut acc3 = [0.0f32; 4];

    let mut c0 = 0usize;
    while c0 < n_cells {
        let tile_n = (n_cells - c0).min(TILE);
        if tid < TILE {
            if tid < tile_n {
                let cc = if use_cells {
                    cells[token * width as usize + c0 + tid]
                } else {
                    (c0 + tid) as u32
                };
                let row = if is_host {
                    let rp = kv_row_ptr(
                        host_kv,
                        ring_kv,
                        stage_kv,
                        stage_table,
                        row_bytes,
                        kv_mask,
                        ring_start,
                        ring_end,
                        cc,
                    );
                    rp as usize as u64
                } else {
                    cc as u64
                };
                unsafe { KR[tid] = row };
            } else {
                unsafe { KR[tid] = 0 };
            }
        }
        thread::sync_threads();
        // ---- QK^T: M=16 cells x N=8 heads per warp; K=256 dims in 32-dim chunks
        let mut sc = [0.0f32; 4];
        let mut kd0 = 0usize;
        while kd0 < HD {
            if !is_host {
                // Device f16 KV: 16-byte vector loads, four pairs per piece.
                let mut pid = tid;
                while pid < TILE * 4 {
                    let cell = pid / 4;
                    let pc = (pid % 4) * 4;
                    let dst = cell * KST + pc;
                    if cell < tile_n {
                        let row = unsafe { KR[cell] } as usize;
                        let idx = row * elems + kvh * HD + kd0 + pc * 2;
                        let v = unsafe { *(dev_k.as_ptr().add(idx) as *const U32x4) }.to_array();
                        unsafe {
                            SK[dst] = v[0];
                            SK[dst + 1] = v[1];
                            SK[dst + 2] = v[2];
                            SK[dst + 3] = v[3];
                        }
                    } else {
                        unsafe {
                            SK[dst] = 0;
                            SK[dst + 1] = 0;
                            SK[dst + 2] = 0;
                            SK[dst + 3] = 0;
                        }
                    }
                    pid += 256;
                }
            } else if format == 1 {
                // Host-backed int8 K: one scale per 32-dim chunk (aligned in a
                // 64-value group), 8 contiguous codes per piece, vector loads.
                let mut pid = tid;
                while pid < TILE * 4 {
                    let cell = pid / 4;
                    let pc = (pid % 4) * 4;
                    let dst = cell * KST + pc;
                    if cell < tile_n {
                        let row = unsafe { KR[cell] } as *const u8;
                        let e0 = kvh * HD + kd0;
                        let sc_off = 2 * elems + (e0 / 64) * 2;
                        let bits = kv_read_u16(row, sc_off) as u32;
                        let scale = cuda_device::convert::cvt_f32_f16x2_lo(bits);
                        let p = unsafe { row.add(e0 + pc * 2) };
                        let v0 = unsafe { *(p as *const u32) };
                        let v1 = unsafe { *(p.add(4) as *const u32) };
                        unsafe {
                            SK[dst] = cuda_device::convert::cvt_f16x2_f32(
                                int8_lane(v0, 0, scale),
                                int8_lane(v0, 1, scale),
                            );
                            SK[dst + 1] = cuda_device::convert::cvt_f16x2_f32(
                                int8_lane(v0, 2, scale),
                                int8_lane(v0, 3, scale),
                            );
                            SK[dst + 2] = cuda_device::convert::cvt_f16x2_f32(
                                int8_lane(v1, 0, scale),
                                int8_lane(v1, 1, scale),
                            );
                            SK[dst + 3] = cuda_device::convert::cvt_f16x2_f32(
                                int8_lane(v1, 2, scale),
                                int8_lane(v1, 3, scale),
                            );
                        }
                    } else {
                        unsafe {
                            SK[dst] = 0;
                            SK[dst + 1] = 0;
                            SK[dst + 2] = 0;
                            SK[dst + 3] = 0;
                        }
                    }
                    pid += 256;
                }
            } else {
                let mut idx = tid;
                while idx < TILE * KVU {
                    let cell = idx / KVU;
                    let pair = idx % KVU;
                    let val = if cell < tile_n {
                        let row = unsafe { KR[cell] };
                        let e = kvh * HD + kd0 + pair * 2;
                        let (k0, k1) = tc_k_pair(row as usize as *const u8, elems, e, format);
                        cuda_device::convert::cvt_f16x2_f32(k0, k1)
                    } else {
                        0
                    };
                    unsafe { SK[cell * KST + pair] = val };
                    idx += 256;
                }
            }
            if tid < 8 * KVU {
                let head = tid / KVU;
                let pair = tid % KVU;
                let gh = kvh * 8 + head;
                let d0 = kd0 + pair * 2;
                let qbase = (token * nh + gh) * 2 * HD;
                let q0 = qg[qbase + d0];
                let q1 = qg[qbase + d0 + 1];
                unsafe { SQ[head * KST + pair] = cuda_device::convert::cvt_f16x2_f32(q0, q1) };
            }
            thread::sync_threads();
            let r0 = warp * 16 + group;
            let r1 = r0 + 8;
            let mut kk = 0usize;
            while kk < 2 {
                let ap = kk * 8 + tig;
                let a = unsafe {
                    [
                        SK[r0 * KST + ap],
                        SK[r1 * KST + ap],
                        SK[r0 * KST + ap + 4],
                        SK[r1 * KST + ap + 4],
                    ]
                };
                let b = unsafe { [SQ[group * KST + ap], SQ[group * KST + ap + 4]] };
                sc = unsafe { wmma::mma_m16n8k16_f32_f16(sc, a, b) };
                kk += 1;
            }
            thread::sync_threads();
            kd0 += 32;
        }
        // Write the 16x8 score tile for this warp into SS[cell][head].
        let mut j = 0usize;
        while j < 4 {
            let row = warp * 16 + group + if j >= 2 { 8 } else { 0 };
            let col = tig * 2 + (j & 1);
            if row < tile_n {
                unsafe { SS[row * SST + col] = sc[j] * kq_scale };
            }
            j += 1;
        }
        thread::sync_threads();
        // ---- online softmax: warp h owns query head h
        let head = warp;
        let mut mx = f32::MIN;
        let mut c = lane;
        while c < tile_n {
            let v = unsafe { SS[c * SST + head] };
            if v > mx {
                mx = v;
            }
            c += 32;
        }
        let tmax = warp::reduce_max_f32(mx);
        let old_m = unsafe { PM[head] };
        let new_m = if old_m > tmax { old_m } else { tmax };
        let alpha = if old_m == f32::MIN {
            0.0f32
        } else {
            (old_m - new_m).exp()
        };
        let mut sum = 0.0f32;
        c = lane;
        while c < tile_n {
            let p = (unsafe { SS[c * SST + head] } - new_m).exp();
            unsafe { SS[c * SST + head] = p };
            sum += p;
            c += 32;
        }
        let tsum = warp::reduce_sum_f32(sum);
        if lane == 0 {
            unsafe {
                PM[head] = new_m;
                PL[head] = PL[head] * alpha + tsum;
                PR[head] = alpha;
            }
        }
        thread::sync_threads();
        let ralpha = unsafe { PR[group] };
        acc0[0] *= ralpha;
        acc0[1] *= ralpha;
        acc0[2] *= ralpha;
        acc0[3] *= ralpha;
        acc1[0] *= ralpha;
        acc1[1] *= ralpha;
        acc1[2] *= ralpha;
        acc1[3] *= ralpha;
        acc2[0] *= ralpha;
        acc2[1] *= ralpha;
        acc2[2] *= ralpha;
        acc2[3] *= ralpha;
        acc3[0] *= ralpha;
        acc3[1] *= ralpha;
        acc3[2] *= ralpha;
        acc3[3] *= ralpha;
        // ---- P*V in 16-cell chunks, output dims distributed across warps
        let mut ck = 0usize;
        while ck < tile_n {
            // SP: 16 head rows x 8 bf16 pairs of cells; rows 8..15 are zero
            if tid < 128 {
                let row = tid / 8;
                let pair = tid % 8;
                let val = if row < 8 {
                    let ca = ck + pair * 2;
                    let cb = ca + 1;
                    let p0 = if ca < tile_n {
                        unsafe { SS[ca * SST + row] }
                    } else {
                        0.0
                    };
                    let p1 = if cb < tile_n {
                        unsafe { SS[cb * SST + row] }
                    } else {
                        0.0
                    };
                    cuda_device::convert::cvt_f16x2_f32(p0, p1)
                } else {
                    0
                };
                unsafe { SP[row * SPT + pair] = val };
            }
            // SV: [dim 0..256][8 f16 pairs of cells], transposed during the gather
            if !is_host {
                // Device f16 V: vector load 8 dims for a pair of cells, transpose
                // two 16-byte words into eight cell-pair words.
                let pair = tid / 32;
                let dchunk = tid % 32;
                let ca = ck + pair * 2;
                let cb = ca + 1;
                let d0 = dchunk * 8;
                let ebase = kvh * HD + d0;
                let va = if ca < tile_n {
                    let row = unsafe { KR[ca] } as usize;
                    unsafe { *(dev_v.as_ptr().add(row * elems + ebase) as *const U32x4) }.to_array()
                } else {
                    [0u32; 4]
                };
                let vb = if cb < tile_n {
                    let row = unsafe { KR[cb] } as usize;
                    unsafe { *(dev_v.as_ptr().add(row * elems + ebase) as *const U32x4) }.to_array()
                } else {
                    [0u32; 4]
                };
                let mut k = 0usize;
                while k < 4 {
                    let aw = va[k];
                    let bw = vb[k];
                    let o0 = (aw & 0xffff) | (bw << 16);
                    let o1 = (aw >> 16) | (bw & 0xffff_0000);
                    unsafe {
                        SV[(d0 + 2 * k) * VST + pair] = o0;
                        SV[(d0 + 2 * k + 1) * VST + pair] = o1;
                    }
                    k += 1;
                }
            } else if format == 1 {
                // Host-backed int8 V: two 4-byte code words per cell for 8 dims,
                // one scale per 64-value group (8-dim chunks never cross it).
                let pair = tid / 32;
                let dchunk = tid % 32;
                let ca = ck + pair * 2;
                let cb = ca + 1;
                let d0 = dchunk * 8;
                let ebase = elems + kvh * HD + d0;
                let sc_base = 2 * elems + (elems / 64) * 2 + (kvh * HD + d0) / 64 * 2;
                let (a0, a1, sa) = if ca < tile_n {
                    let row = unsafe { KR[ca] } as *const u8;
                    let sc =
                        cuda_device::convert::cvt_f32_f16x2_lo(kv_read_u16(row, sc_base) as u32);
                    let p = unsafe { row.add(ebase) };
                    (
                        unsafe { *(p as *const u32) },
                        unsafe { *(p.add(4) as *const u32) },
                        sc,
                    )
                } else {
                    (0, 0, 0.0)
                };
                let (b0, b1, sb) = if cb < tile_n {
                    let row = unsafe { KR[cb] } as *const u8;
                    let sc =
                        cuda_device::convert::cvt_f32_f16x2_lo(kv_read_u16(row, sc_base) as u32);
                    let p = unsafe { row.add(ebase) };
                    (
                        unsafe { *(p as *const u32) },
                        unsafe { *(p.add(4) as *const u32) },
                        sc,
                    )
                } else {
                    (0, 0, 0.0)
                };
                let mut j = 0usize;
                while j < 8 {
                    let aw = if j < 4 { a0 } else { a1 };
                    let bw = if j < 4 { b0 } else { b1 };
                    let lane = j & 3;
                    let val = cuda_device::convert::cvt_f16x2_f32(
                        int8_lane(aw, lane, sa),
                        int8_lane(bw, lane, sb),
                    );
                    unsafe { SV[(d0 + j) * VST + pair] = val };
                    j += 1;
                }
            } else {
                let dim = tid;
                let mut pair = 0usize;
                while pair < 8 {
                    let ca = ck + pair * 2;
                    let cb = ca + 1;
                    let e = kvh * HD + dim;
                    let packed = if ca < tile_n {
                        let row = unsafe { KR[ck + pair * 2] } as usize;
                        let v0 = kv_v_elem(row as *const u8, elems, e, format);
                        let v1 = if cb < tile_n {
                            let row1 = unsafe { KR[ck + pair * 2 + 1] } as usize;
                            kv_v_elem(row1 as *const u8, elems, e, format)
                        } else {
                            0.0
                        };
                        cuda_device::convert::cvt_f16x2_f32(v0, v1)
                    } else {
                        0
                    };
                    unsafe { SV[dim * VST + pair] = packed };
                    pair += 1;
                }
            }
            thread::sync_threads();
            let ap = tig;
            let a = unsafe {
                [
                    SP[group * SPT + ap],
                    SP[(group + 8) * SPT + ap],
                    SP[group * SPT + ap + 4],
                    SP[(group + 8) * SPT + ap + 4],
                ]
            };
            let nbase = warp * 32;
            let b0 = unsafe {
                [
                    SV[(nbase + group) * VST + ap],
                    SV[(nbase + group) * VST + ap + 4],
                ]
            };
            acc0 = unsafe { wmma::mma_m16n8k16_f32_f16(acc0, a, b0) };
            let b1 = unsafe {
                [
                    SV[(nbase + 8 + group) * VST + ap],
                    SV[(nbase + 8 + group) * VST + ap + 4],
                ]
            };
            acc1 = unsafe { wmma::mma_m16n8k16_f32_f16(acc1, a, b1) };
            let b2 = unsafe {
                [
                    SV[(nbase + 16 + group) * VST + ap],
                    SV[(nbase + 16 + group) * VST + ap + 4],
                ]
            };
            acc2 = unsafe { wmma::mma_m16n8k16_f32_f16(acc2, a, b2) };
            let b3 = unsafe {
                [
                    SV[(nbase + 24 + group) * VST + ap],
                    SV[(nbase + 24 + group) * VST + ap + 4],
                ]
            };
            acc3 = unsafe { wmma::mma_m16n8k16_f32_f16(acc3, a, b3) };
            thread::sync_threads();
            ck += 16;
        }
        c0 += TILE;
    }

    // Normalize by the online softmax denominator and apply the attention gate.
    let local_head = group;
    let gh = kvh * 8 + local_head;
    let inv_l = unsafe {
        let l = PL[local_head];
        if l > 0.0 { 1.0 / l } else { 0.0 }
    };
    let obase = (token * nh + gh) * HD;
    let qbase = (token * nh + gh) * 2 * HD;
    let nbase = warp * 32;
    let mut ns = 0usize;
    while ns < 4 {
        let base_d = nbase + ns * 8 + tig * 2;
        let (v0, v1) = match ns {
            0 => (acc0[0], acc0[1]),
            1 => (acc1[0], acc1[1]),
            2 => (acc2[0], acc2[1]),
            _ => (acc3[0], acc3[1]),
        };
        if base_d + 1 < HD && obase + base_d + 1 < out.len() {
            let g0 = qg[qbase + HD + base_d];
            let g1 = qg[qbase + HD + base_d + 1];
            out[obase + base_d] = v0 * inv_l * (1.0 / (1.0 + (-g0).exp()));
            out[obase + base_d + 1] = v1 * inv_l * (1.0 / (1.0 + (-g1).exp()));
        }
        ns += 1;
    }
}

// ---- 32-token TC MoE tile kernels (P5) --------------------------------------
//
// Same math as the 16-token kernels, but each weight decode is reused for two
// 8-token N tiles per warp: four token groups per tile (32 rows), halving the
// weight-decode work per routed token. `dtype` selects the GGUF expert layout
// (12=Q4_K, 13=Q5_K, 23=IQ4_XS, 14=Q6_K) so one kernel per stage covers all.
#[kernel]
pub fn moe_gateup_silu_tc32(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
    dtype: u32,
) {
    const TT: usize = 32;
    const ROWS: usize = 512;
    const RPB: usize = 64;
    const BPE: usize = ROWS / RPB;
    static mut SWG: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWU: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWSG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWSU: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMU: SharedArray<f32, 64> = SharedArray::UNINIT;
    let swg_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWG) };
    let swu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWU) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let (blob, sb, block_bytes) = if dtype == 23 {
        (ROWS * 8 * 136, 8usize, 136usize)
    } else if dtype == 12 {
        (ROWS * 8 * 144, 8usize, 144usize)
    } else {
        (ROWS * 8 * 176, 8usize, 176usize)
    };
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, blob) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, blob) };
    let local_row = tid / 4;
    let qs = tid % 4;
    let row_g = row_base + local_row;
    let row_off = row_g * sb * block_bytes;
    let wm = wid / 2;
    let wn = wid % 2;
    let gA = wn * 2;
    let gB = wn * 2 + 1;
    let egA = tiles[base + gA * 8 + group];
    let egB = tiles[base + gB * 8 + group];
    let ec0A = tiles[base + gA * 8 + 2 * tig];
    let ec1A = tiles[base + gA * 8 + 2 * tig + 1];
    let ec0B = tiles[base + gB * 8 + 2 * tig];
    let ec1B = tiles[base + gB * 8 + 2 * tig + 1];
    let qrow_gA = if egA != u32::MAX {
        (egA as usize / 8) * 64
    } else {
        0
    };
    let qrow_gB = if egB != u32::MAX {
        (egB as usize / 8) * 64
    } else {
        0
    };
    let qrow_c0A = if ec0A != u32::MAX {
        (ec0A as usize / 8) * 64
    } else {
        0
    };
    let qrow_c1A = if ec1A != u32::MAX {
        (ec1A as usize / 8) * 64
    } else {
        0
    };
    let qrow_c0B = if ec0B != u32::MAX {
        (ec0B as usize / 8) * 64
    } else {
        0
    };
    let qrow_c1B = if ec1B != u32::MAX {
        (ec1B as usize / 8) * 64
    } else {
        0
    };
    let is_iq = dtype == 23;
    let mut agA = [0.0f32; 4];
    let mut auA = [0.0f32; 4];
    let mut agB = [0.0f32; 4];
    let mut auB = [0.0f32; 4];
    let mut kb = 0usize;
    while kb < 64 {
        let (glo, ghi, gws, gwm) = if dtype == 23 {
            tc_decode_iq4xs(w, row_off, kb, qs)
        } else if dtype == 12 {
            tc_decode_q4k(w, row_off, kb, qs)
        } else {
            tc_decode_q5k(w, row_off, kb, qs)
        };
        let (ulo, uhi, uws, uwm) = if dtype == 23 {
            tc_decode_iq4xs(u, row_off, kb, qs)
        } else if dtype == 12 {
            tc_decode_q4k(u, row_off, kb, qs)
        } else {
            tc_decode_q5k(u, row_off, kb, qs)
        };
        unsafe {
            SWG[tc_sw(local_row, 2 * qs)] = glo;
            SWG[tc_sw(local_row, 2 * qs + 1)] = ghi;
            SWU[tc_sw(local_row, 2 * qs)] = ulo;
            SWU[tc_sw(local_row, 2 * qs + 1)] = uhi;
            if qs == 0 {
                SWSG[local_row] = gws;
                SWSU[local_row] = uws;
                SWMG[local_row] = gwm;
                SWMU[local_row] = uwm;
            }
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let ag = tc_load_a(swg_p, r0, r1, tig);
        let au = tc_load_a(swu_p, r0, r1, tig);
        let sw0 = unsafe { SWSG[r0] };
        let sw1 = unsafe { SWSG[r1] };
        let su0 = unsafe { SWSU[r0] };
        let su1 = unsafe { SWSU[r1] };
        let mg0 = unsafe { SWMG[r0] };
        let mg1 = unsafe { SWMG[r1] };
        let mu0 = unsafe { SWMU[r0] };
        let mu1 = unsafe { SWMU[r1] };
        // group A
        {
            let b = if egA != u32::MAX {
                let qb = (qrow_gA + kb) * 8;
                [q[qb + tig], q[qb + tig + 4]]
            } else {
                [0, 0]
            };
            let dg = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], ag, b) };
            let du = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], au, b) };
            let sx0 = if ec0A != u32::MAX {
                qsc[qrow_c0A + kb]
            } else {
                0.0
            };
            let sx1 = if ec1A != u32::MAX {
                qsc[qrow_c1A + kb]
            } else {
                0.0
            };
            if is_iq {
                agA[0] += (dg[0] as f32) * sw0 * sx0;
                agA[1] += (dg[1] as f32) * sw0 * sx1;
                agA[2] += (dg[2] as f32) * sw1 * sx0;
                agA[3] += (dg[3] as f32) * sw1 * sx1;
                auA[0] += (du[0] as f32) * su0 * sx0;
                auA[1] += (du[1] as f32) * su0 * sx1;
                auA[2] += (du[2] as f32) * su1 * sx0;
                auA[3] += (du[3] as f32) * su1 * sx1;
            } else {
                let sm0 = if ec0A != u32::MAX {
                    qsum[qrow_c0A + kb]
                } else {
                    0.0
                };
                let sm1 = if ec1A != u32::MAX {
                    qsum[qrow_c1A + kb]
                } else {
                    0.0
                };
                agA[0] += sx0 * (sw0 * dg[0] as f32 - mg0 * sm0);
                agA[1] += sx1 * (sw0 * dg[1] as f32 - mg0 * sm1);
                agA[2] += sx0 * (sw1 * dg[2] as f32 - mg1 * sm0);
                agA[3] += sx1 * (sw1 * dg[3] as f32 - mg1 * sm1);
                auA[0] += sx0 * (su0 * du[0] as f32 - mu0 * sm0);
                auA[1] += sx1 * (su0 * du[1] as f32 - mu0 * sm1);
                auA[2] += sx0 * (su1 * du[2] as f32 - mu1 * sm0);
                auA[3] += sx1 * (su1 * du[3] as f32 - mu1 * sm1);
            }
        }
        // group B
        {
            let b = if egB != u32::MAX {
                let qb = (qrow_gB + kb) * 8;
                [q[qb + tig], q[qb + tig + 4]]
            } else {
                [0, 0]
            };
            let dg = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], ag, b) };
            let du = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], au, b) };
            let sx0 = if ec0B != u32::MAX {
                qsc[qrow_c0B + kb]
            } else {
                0.0
            };
            let sx1 = if ec1B != u32::MAX {
                qsc[qrow_c1B + kb]
            } else {
                0.0
            };
            if is_iq {
                agB[0] += (dg[0] as f32) * sw0 * sx0;
                agB[1] += (dg[1] as f32) * sw0 * sx1;
                agB[2] += (dg[2] as f32) * sw1 * sx0;
                agB[3] += (dg[3] as f32) * sw1 * sx1;
                auB[0] += (du[0] as f32) * su0 * sx0;
                auB[1] += (du[1] as f32) * su0 * sx1;
                auB[2] += (du[2] as f32) * su1 * sx0;
                auB[3] += (du[3] as f32) * su1 * sx1;
            } else {
                let sm0 = if ec0B != u32::MAX {
                    qsum[qrow_c0B + kb]
                } else {
                    0.0
                };
                let sm1 = if ec1B != u32::MAX {
                    qsum[qrow_c1B + kb]
                } else {
                    0.0
                };
                agB[0] += sx0 * (sw0 * dg[0] as f32 - mg0 * sm0);
                agB[1] += sx1 * (sw0 * dg[1] as f32 - mg0 * sm1);
                agB[2] += sx0 * (sw1 * dg[2] as f32 - mg1 * sm0);
                agB[3] += sx1 * (sw1 * dg[3] as f32 - mg1 * sm1);
                auB[0] += sx0 * (su0 * du[0] as f32 - mu0 * sm0);
                auB[1] += sx1 * (su0 * du[1] as f32 - mu0 * sm1);
                auB[2] += sx0 * (su1 * du[2] as f32 - mu1 * sm0);
                auB[3] += sx1 * (su1 * du[3] as f32 - mu1 * sm1);
            }
        }
        thread::sync_threads();
        kb += 1;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    if ec0A != u32::MAX {
        let e = ec0A as usize * ROWS + r0g;
        unsafe { act[e] = agA[0] * (1.0 / (1.0 + (-agA[0]).exp())) * auA[0] };
        let e2 = ec0A as usize * ROWS + r1g;
        unsafe { act[e2] = agA[2] * (1.0 / (1.0 + (-agA[2]).exp())) * auA[2] };
    }
    if ec1A != u32::MAX {
        let e = ec1A as usize * ROWS + r0g;
        unsafe { act[e] = agA[1] * (1.0 / (1.0 + (-agA[1]).exp())) * auA[1] };
        let e2 = ec1A as usize * ROWS + r1g;
        unsafe { act[e2] = agA[3] * (1.0 / (1.0 + (-agA[3]).exp())) * auA[3] };
    }
    if ec0B != u32::MAX {
        let e = ec0B as usize * ROWS + r0g;
        unsafe { act[e] = agB[0] * (1.0 / (1.0 + (-agB[0]).exp())) * auB[0] };
        let e2 = ec0B as usize * ROWS + r1g;
        unsafe { act[e2] = agB[2] * (1.0 / (1.0 + (-agB[2]).exp())) * auB[2] };
    }
    if ec1B != u32::MAX {
        let e = ec1B as usize * ROWS + r0g;
        unsafe { act[e] = agB[1] * (1.0 / (1.0 + (-agB[1]).exp())) * auB[1] };
        let e2 = ec1B as usize * ROWS + r1g;
        unsafe { act[e2] = agB[3] * (1.0 / (1.0 + (-agB[3]).exp())) * auB[3] };
    }
}

#[kernel]
pub fn moe_down_tc32(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    contribs: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
    dtype: u32,
) {
    const TT: usize = 32;
    const ROWS: usize = 2048;
    const RPB: usize = 64;
    const BPE: usize = ROWS / RPB;
    static mut SWD: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWS0: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWS1: SharedArray<f32, 64> = SharedArray::UNINIT;
    let swd_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWD) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    let is_q6 = dtype == 14;
    let blob = if is_q6 {
        ROWS * 2 * 210
    } else {
        ROWS * 2 * 176
    };
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, blob) };
    let local_row = tid / 4;
    let qs = tid % 4;
    let row_g = row_base + local_row;
    let row_off = if is_q6 {
        row_g * 2 * 210
    } else {
        row_g * 2 * 176
    };
    let wm = wid / 2;
    let wn = wid % 2;
    let gA = wn * 2;
    let gB = wn * 2 + 1;
    let egA = tiles[base + gA * 8 + group];
    let egB = tiles[base + gB * 8 + group];
    let ec0A = tiles[base + gA * 8 + 2 * tig];
    let ec1A = tiles[base + gA * 8 + 2 * tig + 1];
    let ec0B = tiles[base + gB * 8 + 2 * tig];
    let ec1B = tiles[base + gB * 8 + 2 * tig + 1];
    let qrow_gA = if egA != u32::MAX {
        egA as usize * 16
    } else {
        0
    };
    let qrow_gB = if egB != u32::MAX {
        egB as usize * 16
    } else {
        0
    };
    let qrow_c0A = if ec0A != u32::MAX {
        ec0A as usize * 16
    } else {
        0
    };
    let qrow_c1A = if ec1A != u32::MAX {
        ec1A as usize * 16
    } else {
        0
    };
    let qrow_c0B = if ec0B != u32::MAX {
        ec0B as usize * 16
    } else {
        0
    };
    let qrow_c1B = if ec1B != u32::MAX {
        ec1B as usize * 16
    } else {
        0
    };
    let mut aA = [0.0f32; 4];
    let mut aB = [0.0f32; 4];
    let mut kb = 0usize;
    while kb < 16 {
        if is_q6 {
            let (lo, hi, ws0, ws1) = tc_decode_q6k(w, row_off, kb, qs);
            unsafe {
                SWD[tc_sw(local_row, 2 * qs)] = lo;
                SWD[tc_sw(local_row, 2 * qs + 1)] = hi;
                if qs == 0 {
                    SWS0[local_row] = ws0;
                    SWS1[local_row] = ws1;
                }
            }
            thread::sync_threads();
            let r0 = wm * 16 + group;
            let r1 = r0 + 8;
            let a0h = unsafe { [SWD[tc_sw(r0, tig)], SWD[tc_sw(r1, tig)]] };
            let a1h = unsafe { [SWD[tc_sw(r0, tig + 4)], SWD[tc_sw(r1, tig + 4)]] };
            let sw00 = unsafe { SWS0[r0] };
            let sw01 = unsafe { SWS1[r0] };
            let sw10 = unsafe { SWS0[r1] };
            let sw11 = unsafe { SWS1[r1] };
            {
                let b = if egA != u32::MAX {
                    let qb = (qrow_gA + kb) * 8;
                    [q[qb + tig], q[qb + tig + 4]]
                } else {
                    [0, 0]
                };
                let d0 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a0h, b[0]) };
                let d1 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a1h, b[1]) };
                let sx0 = if ec0A != u32::MAX {
                    qsc[qrow_c0A + kb]
                } else {
                    0.0
                };
                let sx1 = if ec1A != u32::MAX {
                    qsc[qrow_c1A + kb]
                } else {
                    0.0
                };
                aA[0] += ((d0[0] as f32) * sw00 + (d1[0] as f32) * sw01) * sx0;
                aA[1] += ((d0[1] as f32) * sw00 + (d1[1] as f32) * sw01) * sx1;
                aA[2] += ((d0[2] as f32) * sw10 + (d1[2] as f32) * sw11) * sx0;
                aA[3] += ((d0[3] as f32) * sw10 + (d1[3] as f32) * sw11) * sx1;
            }
            {
                let b = if egB != u32::MAX {
                    let qb = (qrow_gB + kb) * 8;
                    [q[qb + tig], q[qb + tig + 4]]
                } else {
                    [0, 0]
                };
                let d0 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a0h, b[0]) };
                let d1 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a1h, b[1]) };
                let sx0 = if ec0B != u32::MAX {
                    qsc[qrow_c0B + kb]
                } else {
                    0.0
                };
                let sx1 = if ec1B != u32::MAX {
                    qsc[qrow_c1B + kb]
                } else {
                    0.0
                };
                aB[0] += ((d0[0] as f32) * sw00 + (d1[0] as f32) * sw01) * sx0;
                aB[1] += ((d0[1] as f32) * sw00 + (d1[1] as f32) * sw01) * sx1;
                aB[2] += ((d0[2] as f32) * sw10 + (d1[2] as f32) * sw11) * sx0;
                aB[3] += ((d0[3] as f32) * sw10 + (d1[3] as f32) * sw11) * sx1;
            }
            thread::sync_threads();
        } else {
            let (lo, hi, ws, wm_v) = tc_decode_q5k(w, row_off, kb, qs);
            unsafe {
                SWD[tc_sw(local_row, 2 * qs)] = lo;
                SWD[tc_sw(local_row, 2 * qs + 1)] = hi;
                if qs == 0 {
                    SWS0[local_row] = ws;
                    SWS1[local_row] = wm_v;
                }
            }
            thread::sync_threads();
            let r0 = wm * 16 + group;
            let r1 = r0 + 8;
            let a = tc_load_a(swd_p, r0, r1, tig);
            let sw0 = unsafe { SWS0[r0] };
            let sw1 = unsafe { SWS0[r1] };
            let mg0 = unsafe { SWS1[r0] };
            let mg1 = unsafe { SWS1[r1] };
            {
                let b = if egA != u32::MAX {
                    let qb = (qrow_gA + kb) * 8;
                    [q[qb + tig], q[qb + tig + 4]]
                } else {
                    [0, 0]
                };
                let d = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], a, b) };
                let sx0 = if ec0A != u32::MAX {
                    qsc[qrow_c0A + kb]
                } else {
                    0.0
                };
                let sx1 = if ec1A != u32::MAX {
                    qsc[qrow_c1A + kb]
                } else {
                    0.0
                };
                let sm0 = if ec0A != u32::MAX {
                    qsum[qrow_c0A + kb]
                } else {
                    0.0
                };
                let sm1 = if ec1A != u32::MAX {
                    qsum[qrow_c1A + kb]
                } else {
                    0.0
                };
                aA[0] += sx0 * (sw0 * d[0] as f32 - mg0 * sm0);
                aA[1] += sx1 * (sw0 * d[1] as f32 - mg0 * sm1);
                aA[2] += sx0 * (sw1 * d[2] as f32 - mg1 * sm0);
                aA[3] += sx1 * (sw1 * d[3] as f32 - mg1 * sm1);
            }
            {
                let b = if egB != u32::MAX {
                    let qb = (qrow_gB + kb) * 8;
                    [q[qb + tig], q[qb + tig + 4]]
                } else {
                    [0, 0]
                };
                let d = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], a, b) };
                let sx0 = if ec0B != u32::MAX {
                    qsc[qrow_c0B + kb]
                } else {
                    0.0
                };
                let sx1 = if ec1B != u32::MAX {
                    qsc[qrow_c1B + kb]
                } else {
                    0.0
                };
                let sm0 = if ec0B != u32::MAX {
                    qsum[qrow_c0B + kb]
                } else {
                    0.0
                };
                let sm1 = if ec1B != u32::MAX {
                    qsum[qrow_c1B + kb]
                } else {
                    0.0
                };
                aB[0] += sx0 * (sw0 * d[0] as f32 - mg0 * sm0);
                aB[1] += sx1 * (sw0 * d[1] as f32 - mg0 * sm1);
                aB[2] += sx0 * (sw1 * d[2] as f32 - mg1 * sm0);
                aB[3] += sx1 * (sw1 * d[3] as f32 - mg1 * sm1);
            }
            thread::sync_threads();
        }
        kb += 1;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    if ec0A != u32::MAX {
        unsafe {
            contribs[ec0A as usize * ROWS + r0g] = aA[0];
            contribs[ec0A as usize * ROWS + r1g] = aA[2];
        }
    }
    if ec1A != u32::MAX {
        unsafe {
            contribs[ec1A as usize * ROWS + r0g] = aA[1];
            contribs[ec1A as usize * ROWS + r1g] = aA[3];
        }
    }
    if ec0B != u32::MAX {
        unsafe {
            contribs[ec0B as usize * ROWS + r0g] = aB[0];
            contribs[ec0B as usize * ROWS + r1g] = aB[2];
        }
    }
    if ec1B != u32::MAX {
        unsafe {
            contribs[ec1B as usize * ROWS + r0g] = aB[1];
            contribs[ec1B as usize * ROWS + r1g] = aB[3];
        }
    }
}

// ---- P11 phase 2.2: device MoE planning + TT64/TT128 TC kernels ----

/// Shared-weight swizzle for the wider TC tiles: 32-word row stride with a
/// row-dependent XOR so one warp reading 8 rows x 4 K words hits 32 banks.
#[device]
fn sw32(row: usize, kw: usize) -> usize {
    row * 32 + (kw ^ ((row & 7) << 2))
}

#[device]
fn tc_load_a32(sw: *mut u32, r0: usize, r1: usize, kw: usize) -> [u32; 4] {
    unsafe {
        [
            *sw.add(sw32(r0, kw)),
            *sw.add(sw32(r1, kw)),
            *sw.add(sw32(r0, kw + 4)),
            *sw.add(sw32(r1, kw + 4)),
        ]
    }
}

/// Zero `counts[0..n_expert]` and histogram `sel[0..n_entries]` into it.
/// One block of 256 threads: 256 experts fit exactly and the shared-free
/// global atomics are cheap at prompt chunk sizes (<= 33k entries).
#[kernel]
pub fn moe_count_experts_256(
    sel: &[u32],
    counts: &[DeviceAtomicU32],
    n_entries: u32,
    n_expert: u32,
) {
    let tid = thread::index_1d().get() as usize;
    let ne = n_expert as usize;
    if tid < ne {
        counts[tid].store(0, AtomicOrdering::Relaxed);
    }
    thread::sync_threads();
    let mut i = tid;
    let n = n_entries as usize;
    while i < n {
        let e = sel[i] as usize;
        if e < ne {
            counts[e].fetch_add(1, AtomicOrdering::Relaxed);
        }
        i += 256;
    }
}

/// Exclusive prefix sum of `counts` into `offsets[0..=n_expert]` and copy of
/// the group start positions into `cursor` for `moe_scatter_order`.
#[kernel]
pub fn moe_prefix_experts_256(
    counts: &[u32],
    offsets: &mut [u32],
    cursor: &mut [u32],
    n_expert: u32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let ne = n_expert as usize;
    let mut sum = 0u32;
    let mut e = 0usize;
    while e < ne {
        offsets[e] = sum;
        cursor[e] = sum;
        sum += counts[e];
        e += 1;
    }
    offsets[ne] = sum;
}

/// Scatter entry indices into expert-sorted order using `cursor` as the
/// per-expert next position (atomic, order within a group is arbitrary).
#[kernel]
pub fn moe_scatter_order(
    sel: &[u32],
    cursor: &[DeviceAtomicU32],
    order: &mut [u32],
    n_entries: u32,
) {
    let gid = thread::index_1d().get() as usize;
    if gid >= n_entries as usize {
        return;
    }
    let e = sel[gid] as usize;
    let pos = cursor[e].fetch_add(1, AtomicOrdering::Relaxed) as usize;
    order[pos] = gid as u32;
}

/// Pack expert-sorted `order` entries into fixed-width `tile_width` tiles.
/// `offsets` is the entry prefix from `moe_prefix_experts_256`; blocks per
/// expert are written at tile prefix indices computed in shared memory. Unused
/// tail slots are `u32::MAX`; `meta[0]` receives the total tile count.
#[kernel]
pub fn moe_make_tiles_width(
    order: &[u32],
    offsets: &[u32],
    perm: &[u32],
    tiles: &mut [u32],
    meta: &mut [u32],
    n_expert: u32,
    tile_width: u32,
) {
    static mut TP: SharedArray<u32, 257> = SharedArray::UNINIT;
    let tid = thread::index_1d().get() as usize;
    let ne = n_expert as usize;
    let tw = tile_width as usize;
    if tid == 0 {
        let mut sum = 0u32;
        let mut p = 0usize;
        while p < ne {
            unsafe {
                TP[p] = sum;
            }
            let e = perm[p] as usize;
            let c = offsets[e + 1] - offsets[e];
            sum += (c + tile_width - 1) / tile_width;
            p += 1;
        }
        unsafe {
            TP[ne] = sum;
        }
        meta[0] = sum;
    }
    thread::sync_threads();
    if tid < ne {
        let e = perm[tid] as usize;
        let mut i = offsets[e] as usize;
        let end = offsets[e + 1] as usize;
        let mut tile = unsafe { TP[tid] } as usize;
        while i < end {
            let take = (end - i).min(tw);
            let base = tile * tw;
            let mut k = 0usize;
            while k < tw {
                let v = if k < take { order[i + k] } else { u32::MAX };
                unsafe {
                    tiles[base + k] = v;
                }
                k += 1;
            }
            tile += 1;
            i += take;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_gateup_silu_tc64(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
    dtype: u32,
) {
    const TT: usize = 64;
    const ROWS: usize = 512;
    const RPB: usize = 32;
    const BPE: usize = ROWS / RPB;
    const WN: usize = 4;
    const KB_STEP: usize = 2;
    const TPR: usize = 256 / RPB;
    static mut SWG: SharedArray<u32, 1024> = SharedArray::UNINIT;
    static mut SWU: SharedArray<u32, 1024> = SharedArray::UNINIT;
    static mut SWSG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWSU: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMU: SharedArray<f32, 64> = SharedArray::UNINIT;
    let swg_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWG) };
    let swu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWU) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let (blob, sb, block_bytes) = if dtype == 23 {
        (ROWS * 8 * 136, 8usize, 136usize)
    } else if dtype == 12 {
        (ROWS * 8 * 144, 8usize, 144usize)
    } else {
        (ROWS * 8 * 176, 8usize, 176usize)
    };
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, blob) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, blob) };
    let local_row = tid / TPR;
    let qs = tid % TPR;
    let sub = qs / 4;
    let q4 = qs & 3;
    let row_g = row_base + local_row;
    let row_off = row_g * sb * block_bytes;
    let wm = wid / WN;
    let wn = wid % WN;
    let gA = wn * 2;
    let gB = wn * 2 + 1;
    let egA = tiles[base + gA * 8 + group];
    let egB = tiles[base + gB * 8 + group];
    let ec0A = tiles[base + gA * 8 + 2 * tig];
    let ec1A = tiles[base + gA * 8 + 2 * tig + 1];
    let ec0B = tiles[base + gB * 8 + 2 * tig];
    let ec1B = tiles[base + gB * 8 + 2 * tig + 1];
    let qrow_gA = if egA != u32::MAX {
        (egA as usize / 8) * 64
    } else {
        0
    };
    let qrow_gB = if egB != u32::MAX {
        (egB as usize / 8) * 64
    } else {
        0
    };
    let qrow_c0A = if ec0A != u32::MAX {
        (ec0A as usize / 8) * 64
    } else {
        0
    };
    let qrow_c1A = if ec1A != u32::MAX {
        (ec1A as usize / 8) * 64
    } else {
        0
    };
    let qrow_c0B = if ec0B != u32::MAX {
        (ec0B as usize / 8) * 64
    } else {
        0
    };
    let qrow_c1B = if ec1B != u32::MAX {
        (ec1B as usize / 8) * 64
    } else {
        0
    };
    let is_iq = dtype == 23;
    let mut agA = [0.0f32; 4];
    let mut auA = [0.0f32; 4];
    let mut agB = [0.0f32; 4];
    let mut auB = [0.0f32; 4];
    let mut kb0 = 0usize;
    while kb0 < 64 {
        let kb_row = kb0 + sub;
        let (glo, ghi, gws, gwm) = if dtype == 23 {
            tc_decode_iq4xs(w, row_off, kb_row, q4)
        } else if dtype == 12 {
            tc_decode_q4k(w, row_off, kb_row, q4)
        } else {
            tc_decode_q5k(w, row_off, kb_row, q4)
        };
        let (ulo, uhi, uws, uwm) = if dtype == 23 {
            tc_decode_iq4xs(u, row_off, kb_row, q4)
        } else if dtype == 12 {
            tc_decode_q4k(u, row_off, kb_row, q4)
        } else {
            tc_decode_q5k(u, row_off, kb_row, q4)
        };
        let kw = sub * 8 + 2 * q4;
        unsafe {
            SWG[sw32(local_row, kw)] = glo;
            SWG[sw32(local_row, kw + 1)] = ghi;
            SWU[sw32(local_row, kw)] = ulo;
            SWU[sw32(local_row, kw + 1)] = uhi;
            if q4 == 0 {
                let si = sub * RPB + local_row;
                SWSG[si] = gws;
                SWSU[si] = uws;
                SWMG[si] = gwm;
                SWMU[si] = uwm;
            }
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let mut h = 0usize;
        while h < KB_STEP {
            let kwl = h * 8 + tig;
            let ag = tc_load_a32(swg_p, r0, r1, kwl);
            let au = tc_load_a32(swu_p, r0, r1, kwl);
            let si0 = h * RPB + r0;
            let si1 = h * RPB + r1;
            let sw0 = unsafe { SWSG[si0] };
            let sw1 = unsafe { SWSG[si1] };
            let su0 = unsafe { SWSU[si0] };
            let su1 = unsafe { SWSU[si1] };
            let mg0 = unsafe { SWMG[si0] };
            let mg1 = unsafe { SWMG[si1] };
            let mu0 = unsafe { SWMU[si0] };
            let mu1 = unsafe { SWMU[si1] };
            let kb = kb0 + h;
            {
                let b = if egA != u32::MAX {
                    let qb = (qrow_gA + kb) * 8;
                    [q[qb + tig], q[qb + tig + 4]]
                } else {
                    [0, 0]
                };
                let dg = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], ag, b) };
                let du = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], au, b) };
                let sx0 = if ec0A != u32::MAX {
                    qsc[qrow_c0A + kb]
                } else {
                    0.0
                };
                let sx1 = if ec1A != u32::MAX {
                    qsc[qrow_c1A + kb]
                } else {
                    0.0
                };
                if is_iq {
                    agA[0] += (dg[0] as f32) * sw0 * sx0;
                    agA[1] += (dg[1] as f32) * sw0 * sx1;
                    agA[2] += (dg[2] as f32) * sw1 * sx0;
                    agA[3] += (dg[3] as f32) * sw1 * sx1;
                    auA[0] += (du[0] as f32) * su0 * sx0;
                    auA[1] += (du[1] as f32) * su0 * sx1;
                    auA[2] += (du[2] as f32) * su1 * sx0;
                    auA[3] += (du[3] as f32) * su1 * sx1;
                } else {
                    let sm0 = if ec0A != u32::MAX {
                        qsum[qrow_c0A + kb]
                    } else {
                        0.0
                    };
                    let sm1 = if ec1A != u32::MAX {
                        qsum[qrow_c1A + kb]
                    } else {
                        0.0
                    };
                    agA[0] += sx0 * (sw0 * dg[0] as f32 - mg0 * sm0);
                    agA[1] += sx1 * (sw0 * dg[1] as f32 - mg0 * sm1);
                    agA[2] += sx0 * (sw1 * dg[2] as f32 - mg1 * sm0);
                    agA[3] += sx1 * (sw1 * dg[3] as f32 - mg1 * sm1);
                    auA[0] += sx0 * (su0 * du[0] as f32 - mu0 * sm0);
                    auA[1] += sx1 * (su0 * du[1] as f32 - mu0 * sm1);
                    auA[2] += sx0 * (su1 * du[2] as f32 - mu1 * sm0);
                    auA[3] += sx1 * (su1 * du[3] as f32 - mu1 * sm1);
                }
            }
            {
                let b = if egB != u32::MAX {
                    let qb = (qrow_gB + kb) * 8;
                    [q[qb + tig], q[qb + tig + 4]]
                } else {
                    [0, 0]
                };
                let dg = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], ag, b) };
                let du = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], au, b) };
                let sx0 = if ec0B != u32::MAX {
                    qsc[qrow_c0B + kb]
                } else {
                    0.0
                };
                let sx1 = if ec1B != u32::MAX {
                    qsc[qrow_c1B + kb]
                } else {
                    0.0
                };
                if is_iq {
                    agB[0] += (dg[0] as f32) * sw0 * sx0;
                    agB[1] += (dg[1] as f32) * sw0 * sx1;
                    agB[2] += (dg[2] as f32) * sw1 * sx0;
                    agB[3] += (dg[3] as f32) * sw1 * sx1;
                    auB[0] += (du[0] as f32) * su0 * sx0;
                    auB[1] += (du[1] as f32) * su0 * sx1;
                    auB[2] += (du[2] as f32) * su1 * sx0;
                    auB[3] += (du[3] as f32) * su1 * sx1;
                } else {
                    let sm0 = if ec0B != u32::MAX {
                        qsum[qrow_c0B + kb]
                    } else {
                        0.0
                    };
                    let sm1 = if ec1B != u32::MAX {
                        qsum[qrow_c1B + kb]
                    } else {
                        0.0
                    };
                    agB[0] += sx0 * (sw0 * dg[0] as f32 - mg0 * sm0);
                    agB[1] += sx1 * (sw0 * dg[1] as f32 - mg0 * sm1);
                    agB[2] += sx0 * (sw1 * dg[2] as f32 - mg1 * sm0);
                    agB[3] += sx1 * (sw1 * dg[3] as f32 - mg1 * sm1);
                    auB[0] += sx0 * (su0 * du[0] as f32 - mu0 * sm0);
                    auB[1] += sx1 * (su0 * du[1] as f32 - mu0 * sm1);
                    auB[2] += sx0 * (su1 * du[2] as f32 - mu1 * sm0);
                    auB[3] += sx1 * (su1 * du[3] as f32 - mu1 * sm1);
                }
            }
            h += 1;
        }
        thread::sync_threads();
        kb0 += KB_STEP;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    if ec0A != u32::MAX {
        let e = ec0A as usize * ROWS + r0g;
        unsafe { act[e] = agA[0] * (1.0 / (1.0 + (-agA[0]).exp())) * auA[0] };
        let e2 = ec0A as usize * ROWS + r1g;
        unsafe { act[e2] = agA[2] * (1.0 / (1.0 + (-agA[2]).exp())) * auA[2] };
    }
    if ec1A != u32::MAX {
        let e = ec1A as usize * ROWS + r0g;
        unsafe { act[e] = agA[1] * (1.0 / (1.0 + (-agA[1]).exp())) * auA[1] };
        let e2 = ec1A as usize * ROWS + r1g;
        unsafe { act[e2] = agA[3] * (1.0 / (1.0 + (-agA[3]).exp())) * auA[3] };
    }
    if ec0B != u32::MAX {
        let e = ec0B as usize * ROWS + r0g;
        unsafe { act[e] = agB[0] * (1.0 / (1.0 + (-agB[0]).exp())) * auB[0] };
        let e2 = ec0B as usize * ROWS + r1g;
        unsafe { act[e2] = agB[2] * (1.0 / (1.0 + (-agB[2]).exp())) * auB[2] };
    }
    if ec1B != u32::MAX {
        let e = ec1B as usize * ROWS + r0g;
        unsafe { act[e] = agB[1] * (1.0 / (1.0 + (-agB[1]).exp())) * auB[1] };
        let e2 = ec1B as usize * ROWS + r1g;
        unsafe { act[e2] = agB[3] * (1.0 / (1.0 + (-agB[3]).exp())) * auB[3] };
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_gateup_silu_tc128(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    act: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
    dtype: u32,
) {
    const TT: usize = 128;
    const ROWS: usize = 512;
    const RPB: usize = 16;
    const BPE: usize = ROWS / RPB;
    const WN: usize = 8;
    const KB_STEP: usize = 4;
    const TPR: usize = 256 / RPB;
    static mut SWG: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWU: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWSG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWSU: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWMU: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWB: SharedArray<u32, 4096> = SharedArray::UNINIT;
    static mut SX: SharedArray<f32, 512> = SharedArray::UNINIT;
    static mut SM: SharedArray<f32, 512> = SharedArray::UNINIT;
    let swg_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWG) };
    let swu_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWU) };
    let swb_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWB) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase] == 0 {
        return;
    }
    let (blob, sb, block_bytes) = if dtype == 23 {
        (ROWS * 8 * 136, 8usize, 136usize)
    } else if dtype == 12 {
        (ROWS * 8 * 144, 8usize, 144usize)
    } else {
        (ROWS * 8 * 176, 8usize, 176usize)
    };
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, blob) };
    let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, blob) };
    let local_row = tid / TPR;
    let qs = tid % TPR;
    let sub = qs / 4;
    let q4 = qs & 3;
    let row_g = row_base + local_row;
    let row_off = row_g * sb * block_bytes;
    let wm = wid / WN;
    let wn = wid % WN;
    let gA = wn * 2;
    let gB = wn * 2 + 1;
    let egA = tiles[base + gA * 8 + group];
    let egB = tiles[base + gB * 8 + group];
    let ec0A = tiles[base + gA * 8 + 2 * tig];
    let ec1A = tiles[base + gA * 8 + 2 * tig + 1];
    let ec0B = tiles[base + gB * 8 + 2 * tig];
    let ec1B = tiles[base + gB * 8 + 2 * tig + 1];
    let sGA = gA * 8 + group;
    let sGB = gB * 8 + group;
    let sC0A = gA * 8 + 2 * tig;
    let sC1A = sC0A + 1;
    let sC0B = gB * 8 + 2 * tig;
    let sC1B = sC0B + 1;
    let is_iq = dtype == 23;
    let mut agA = [0.0f32; 4];
    let mut auA = [0.0f32; 4];
    let mut agB = [0.0f32; 4];
    let mut auB = [0.0f32; 4];
    let mut kb0 = 0usize;
    while kb0 < 64 {
        let kb_row = kb0 + sub;
        let (glo, ghi, gws, gwm) = if dtype == 23 {
            tc_decode_iq4xs(w, row_off, kb_row, q4)
        } else if dtype == 12 {
            tc_decode_q4k(w, row_off, kb_row, q4)
        } else {
            tc_decode_q5k(w, row_off, kb_row, q4)
        };
        let (ulo, uhi, uws, uwm) = if dtype == 23 {
            tc_decode_iq4xs(u, row_off, kb_row, q4)
        } else if dtype == 12 {
            tc_decode_q4k(u, row_off, kb_row, q4)
        } else {
            tc_decode_q5k(u, row_off, kb_row, q4)
        };
        let kw = sub * 8 + 2 * q4;
        unsafe {
            let pg = sw32(local_row, kw);
            *(swg_p.add(pg) as *mut u64) = (glo as u64) | ((ghi as u64) << 32);
            *(swu_p.add(pg) as *mut u64) = (ulo as u64) | ((uhi as u64) << 32);
            if q4 == 0 {
                let si = sub * RPB + local_row;
                SWSG[si] = gws;
                SWSU[si] = uws;
                SWMG[si] = gwm;
                SWMU[si] = uwm;
            }
        }
        // Stage this K block's activation words and scales into shared memory
        // cooperatively, so the MMA loop only touches global-free shared loads.
        let pairs = TT * KB_STEP;
        let mut pp = tid;
        while pp < pairs {
            let slot = pp / KB_STEP;
            let hh = pp % KB_STEP;
            let e = tiles[base + slot];
            let out = slot * (KB_STEP * 8) + hh * 8;
            if e != u32::MAX {
                let eu = e as usize;
                let tok = eu / 8;
                let qrow = tok * 64 + kb0 + hh;
                let qb = qrow * 8;
                unsafe {
                    let src = q.as_ptr().add(qb) as *const U32x4;
                    let dst = swb_p.add(out) as *mut U32x4;
                    *dst = *src;
                    *dst.add(1) = *src.add(1);
                    let sx = qsc[qrow];
                    SX[slot * KB_STEP + hh] = sx;
                    SM[slot * KB_STEP + hh] = sx * qsum[qrow];
                }
            } else {
                unsafe {
                    let z = U32x4::splat(0);
                    let dst = swb_p.add(out) as *mut U32x4;
                    *dst = z;
                    *dst.add(1) = z;
                    SX[slot * KB_STEP + hh] = 0.0;
                    SM[slot * KB_STEP + hh] = 0.0;
                }
            }
            pp += 256;
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let mut h = 0usize;
        while h < KB_STEP {
            let kwl = h * 8 + tig;
            let ag = tc_load_a32(swg_p, r0, r1, kwl);
            let au = tc_load_a32(swu_p, r0, r1, kwl);
            let si0 = h * RPB + r0;
            let si1 = h * RPB + r1;
            let sw0 = unsafe { SWSG[si0] };
            let sw1 = unsafe { SWSG[si1] };
            let su0 = unsafe { SWSU[si0] };
            let su1 = unsafe { SWSU[si1] };
            let mg0 = unsafe { SWMG[si0] };
            let mg1 = unsafe { SWMG[si1] };
            let mu0 = unsafe { SWMU[si0] };
            let mu1 = unsafe { SWMU[si1] };
            // group A
            {
                let so = sGA * (KB_STEP * 8) + h * 8;
                let b = unsafe { [SWB[so + tig], SWB[so + tig + 4]] };
                let dg = unsafe { wmma::mma_m16n8k32_s32_s8([TC_MAGIC_I; 4], ag, b) };
                let du = unsafe { wmma::mma_m16n8k32_s32_s8([TC_MAGIC_I; 4], au, b) };
                let sx0 = unsafe { SX[sC0A * KB_STEP + h] };
                let sx1 = unsafe { SX[sC1A * KB_STEP + h] };
                let g00 = sw0 * sx0;
                let g01 = sw0 * sx1;
                let g10 = sw1 * sx0;
                let g11 = sw1 * sx1;
                let u00 = su0 * sx0;
                let u01 = su0 * sx1;
                let u10 = su1 * sx0;
                let u11 = su1 * sx1;
                agA[0] += g00 * tc_dotf(dg[0]);
                agA[1] += g01 * tc_dotf(dg[1]);
                agA[2] += g10 * tc_dotf(dg[2]);
                agA[3] += g11 * tc_dotf(dg[3]);
                auA[0] += u00 * tc_dotf(du[0]);
                auA[1] += u01 * tc_dotf(du[1]);
                auA[2] += u10 * tc_dotf(du[2]);
                auA[3] += u11 * tc_dotf(du[3]);
                if !is_iq {
                    let sm0 = unsafe { SM[sC0A * KB_STEP + h] };
                    let sm1 = unsafe { SM[sC1A * KB_STEP + h] };
                    agA[0] -= mg0 * sm0;
                    agA[1] -= mg0 * sm1;
                    agA[2] -= mg1 * sm0;
                    agA[3] -= mg1 * sm1;
                    auA[0] -= mu0 * sm0;
                    auA[1] -= mu0 * sm1;
                    auA[2] -= mu1 * sm0;
                    auA[3] -= mu1 * sm1;
                }
            }
            // group B
            {
                let so = sGB * (KB_STEP * 8) + h * 8;
                let b = unsafe { [SWB[so + tig], SWB[so + tig + 4]] };
                let dg = unsafe { wmma::mma_m16n8k32_s32_s8([TC_MAGIC_I; 4], ag, b) };
                let du = unsafe { wmma::mma_m16n8k32_s32_s8([TC_MAGIC_I; 4], au, b) };
                let sx0 = unsafe { SX[sC0B * KB_STEP + h] };
                let sx1 = unsafe { SX[sC1B * KB_STEP + h] };
                let g00 = sw0 * sx0;
                let g01 = sw0 * sx1;
                let g10 = sw1 * sx0;
                let g11 = sw1 * sx1;
                let u00 = su0 * sx0;
                let u01 = su0 * sx1;
                let u10 = su1 * sx0;
                let u11 = su1 * sx1;
                agB[0] += g00 * tc_dotf(dg[0]);
                agB[1] += g01 * tc_dotf(dg[1]);
                agB[2] += g10 * tc_dotf(dg[2]);
                agB[3] += g11 * tc_dotf(dg[3]);
                auB[0] += u00 * tc_dotf(du[0]);
                auB[1] += u01 * tc_dotf(du[1]);
                auB[2] += u10 * tc_dotf(du[2]);
                auB[3] += u11 * tc_dotf(du[3]);
                if !is_iq {
                    let sm0 = unsafe { SM[sC0B * KB_STEP + h] };
                    let sm1 = unsafe { SM[sC1B * KB_STEP + h] };
                    agB[0] -= mg0 * sm0;
                    agB[1] -= mg0 * sm1;
                    agB[2] -= mg1 * sm0;
                    agB[3] -= mg1 * sm1;
                    auB[0] -= mu0 * sm0;
                    auB[1] -= mu0 * sm1;
                    auB[2] -= mu1 * sm0;
                    auB[3] -= mu1 * sm1;
                }
            }
            h += 1;
        }
        thread::sync_threads();
        kb0 += KB_STEP;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    if ec0A != u32::MAX {
        let e = ec0A as usize * ROWS + r0g;
        unsafe { act[e] = agA[0] * (1.0 / (1.0 + (-agA[0]).exp())) * auA[0] };
        let e2 = ec0A as usize * ROWS + r1g;
        unsafe { act[e2] = agA[2] * (1.0 / (1.0 + (-agA[2]).exp())) * auA[2] };
    }
    if ec1A != u32::MAX {
        let e = ec1A as usize * ROWS + r0g;
        unsafe { act[e] = agA[1] * (1.0 / (1.0 + (-agA[1]).exp())) * auA[1] };
        let e2 = ec1A as usize * ROWS + r1g;
        unsafe { act[e2] = agA[3] * (1.0 / (1.0 + (-agA[3]).exp())) * auA[3] };
    }
    if ec0B != u32::MAX {
        let e = ec0B as usize * ROWS + r0g;
        unsafe { act[e] = agB[0] * (1.0 / (1.0 + (-agB[0]).exp())) * auB[0] };
        let e2 = ec0B as usize * ROWS + r1g;
        unsafe { act[e2] = agB[2] * (1.0 / (1.0 + (-agB[2]).exp())) * auB[2] };
    }
    if ec1B != u32::MAX {
        let e = ec1B as usize * ROWS + r0g;
        unsafe { act[e] = agB[1] * (1.0 / (1.0 + (-agB[1]).exp())) * auB[1] };
        let e2 = ec1B as usize * ROWS + r1g;
        unsafe { act[e2] = agB[3] * (1.0 / (1.0 + (-agB[3]).exp())) * auB[3] };
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_down_tc64(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    contribs: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
    dtype: u32,
) {
    const TT: usize = 64;
    const ROWS: usize = 2048;
    const RPB: usize = 32;
    const BPE: usize = ROWS / RPB;
    const WN: usize = 4;
    const KB_STEP: usize = 2;
    const TPR: usize = 256 / RPB;
    static mut SWD: SharedArray<u32, 1024> = SharedArray::UNINIT;
    static mut SWS0: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWS1: SharedArray<f32, 64> = SharedArray::UNINIT;
    let swd_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWD) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    let is_q6 = dtype == 14;
    let blob = if is_q6 {
        ROWS * 2 * 210
    } else {
        ROWS * 2 * 176
    };
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, blob) };
    let local_row = tid / TPR;
    let qs = tid % TPR;
    let sub = qs / 4;
    let q4 = qs & 3;
    let row_g = row_base + local_row;
    let row_off = if is_q6 {
        row_g * 2 * 210
    } else {
        row_g * 2 * 176
    };
    let wm = wid / WN;
    let wn = wid % WN;
    let gA = wn * 2;
    let gB = wn * 2 + 1;
    let egA = tiles[base + gA * 8 + group];
    let egB = tiles[base + gB * 8 + group];
    let ec0A = tiles[base + gA * 8 + 2 * tig];
    let ec1A = tiles[base + gA * 8 + 2 * tig + 1];
    let ec0B = tiles[base + gB * 8 + 2 * tig];
    let ec1B = tiles[base + gB * 8 + 2 * tig + 1];
    let qrow_gA = if egA != u32::MAX {
        egA as usize * 16
    } else {
        0
    };
    let qrow_gB = if egB != u32::MAX {
        egB as usize * 16
    } else {
        0
    };
    let qrow_c0A = if ec0A != u32::MAX {
        ec0A as usize * 16
    } else {
        0
    };
    let qrow_c1A = if ec1A != u32::MAX {
        ec1A as usize * 16
    } else {
        0
    };
    let qrow_c0B = if ec0B != u32::MAX {
        ec0B as usize * 16
    } else {
        0
    };
    let qrow_c1B = if ec1B != u32::MAX {
        ec1B as usize * 16
    } else {
        0
    };
    let mut aA = [0.0f32; 4];
    let mut aB = [0.0f32; 4];
    let mut kb0 = 0usize;
    while kb0 < 16 {
        let kb_row = kb0 + sub;
        if is_q6 {
            let (lo, hi, ws0, ws1) = tc_decode_q6k(w, row_off, kb_row, q4);
            let kw = sub * 8 + 2 * q4;
            unsafe {
                SWD[sw32(local_row, kw)] = lo;
                SWD[sw32(local_row, kw + 1)] = hi;
                if q4 == 0 {
                    let si = sub * RPB + local_row;
                    SWS0[si] = ws0;
                    SWS1[si] = ws1;
                }
            }
            thread::sync_threads();
            let r0 = wm * 16 + group;
            let r1 = r0 + 8;
            let mut h = 0usize;
            while h < KB_STEP {
                let kwl = h * 8 + tig;
                let a0h = unsafe { [SWD[sw32(r0, kwl)], SWD[sw32(r1, kwl)]] };
                let a1h = unsafe { [SWD[sw32(r0, kwl + 4)], SWD[sw32(r1, kwl + 4)]] };
                let si0 = h * RPB + r0;
                let si1 = h * RPB + r1;
                let sw00 = unsafe { SWS0[si0] };
                let sw01 = unsafe { SWS1[si0] };
                let sw10 = unsafe { SWS0[si1] };
                let sw11 = unsafe { SWS1[si1] };
                let kb = kb0 + h;
                {
                    let b = if egA != u32::MAX {
                        let qb = (qrow_gA + kb) * 8;
                        [q[qb + tig], q[qb + tig + 4]]
                    } else {
                        [0, 0]
                    };
                    let d0 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a0h, b[0]) };
                    let d1 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a1h, b[1]) };
                    let sx0 = if ec0A != u32::MAX {
                        qsc[qrow_c0A + kb]
                    } else {
                        0.0
                    };
                    let sx1 = if ec1A != u32::MAX {
                        qsc[qrow_c1A + kb]
                    } else {
                        0.0
                    };
                    aA[0] += ((d0[0] as f32) * sw00 + (d1[0] as f32) * sw01) * sx0;
                    aA[1] += ((d0[1] as f32) * sw00 + (d1[1] as f32) * sw01) * sx1;
                    aA[2] += ((d0[2] as f32) * sw10 + (d1[2] as f32) * sw11) * sx0;
                    aA[3] += ((d0[3] as f32) * sw10 + (d1[3] as f32) * sw11) * sx1;
                }
                {
                    let b = if egB != u32::MAX {
                        let qb = (qrow_gB + kb) * 8;
                        [q[qb + tig], q[qb + tig + 4]]
                    } else {
                        [0, 0]
                    };
                    let d0 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a0h, b[0]) };
                    let d1 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a1h, b[1]) };
                    let sx0 = if ec0B != u32::MAX {
                        qsc[qrow_c0B + kb]
                    } else {
                        0.0
                    };
                    let sx1 = if ec1B != u32::MAX {
                        qsc[qrow_c1B + kb]
                    } else {
                        0.0
                    };
                    aB[0] += ((d0[0] as f32) * sw00 + (d1[0] as f32) * sw01) * sx0;
                    aB[1] += ((d0[1] as f32) * sw00 + (d1[1] as f32) * sw01) * sx1;
                    aB[2] += ((d0[2] as f32) * sw10 + (d1[2] as f32) * sw11) * sx0;
                    aB[3] += ((d0[3] as f32) * sw10 + (d1[3] as f32) * sw11) * sx1;
                }
                h += 1;
            }
            thread::sync_threads();
        } else {
            let (lo, hi, ws, wm_v) = tc_decode_q5k(w, row_off, kb_row, q4);
            let kw = sub * 8 + 2 * q4;
            unsafe {
                SWD[sw32(local_row, kw)] = lo;
                SWD[sw32(local_row, kw + 1)] = hi;
                if q4 == 0 {
                    let si = sub * RPB + local_row;
                    SWS0[si] = ws;
                    SWS1[si] = wm_v;
                }
            }
            thread::sync_threads();
            let r0 = wm * 16 + group;
            let r1 = r0 + 8;
            let mut h = 0usize;
            while h < KB_STEP {
                let kwl = h * 8 + tig;
                let a = tc_load_a32(swd_p, r0, r1, kwl);
                let si0 = h * RPB + r0;
                let si1 = h * RPB + r1;
                let sw0 = unsafe { SWS0[si0] };
                let sw1 = unsafe { SWS0[si1] };
                let mg0 = unsafe { SWS1[si0] };
                let mg1 = unsafe { SWS1[si1] };
                let kb = kb0 + h;
                {
                    let b = if egA != u32::MAX {
                        let qb = (qrow_gA + kb) * 8;
                        [q[qb + tig], q[qb + tig + 4]]
                    } else {
                        [0, 0]
                    };
                    let d = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], a, b) };
                    let sx0 = if ec0A != u32::MAX {
                        qsc[qrow_c0A + kb]
                    } else {
                        0.0
                    };
                    let sx1 = if ec1A != u32::MAX {
                        qsc[qrow_c1A + kb]
                    } else {
                        0.0
                    };
                    let sm0 = if ec0A != u32::MAX {
                        qsum[qrow_c0A + kb]
                    } else {
                        0.0
                    };
                    let sm1 = if ec1A != u32::MAX {
                        qsum[qrow_c1A + kb]
                    } else {
                        0.0
                    };
                    aA[0] += sx0 * (sw0 * d[0] as f32 - mg0 * sm0);
                    aA[1] += sx1 * (sw0 * d[1] as f32 - mg0 * sm1);
                    aA[2] += sx0 * (sw1 * d[2] as f32 - mg1 * sm0);
                    aA[3] += sx1 * (sw1 * d[3] as f32 - mg1 * sm1);
                }
                {
                    let b = if egB != u32::MAX {
                        let qb = (qrow_gB + kb) * 8;
                        [q[qb + tig], q[qb + tig + 4]]
                    } else {
                        [0, 0]
                    };
                    let d = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], a, b) };
                    let sx0 = if ec0B != u32::MAX {
                        qsc[qrow_c0B + kb]
                    } else {
                        0.0
                    };
                    let sx1 = if ec1B != u32::MAX {
                        qsc[qrow_c1B + kb]
                    } else {
                        0.0
                    };
                    let sm0 = if ec0B != u32::MAX {
                        qsum[qrow_c0B + kb]
                    } else {
                        0.0
                    };
                    let sm1 = if ec1B != u32::MAX {
                        qsum[qrow_c1B + kb]
                    } else {
                        0.0
                    };
                    aB[0] += sx0 * (sw0 * d[0] as f32 - mg0 * sm0);
                    aB[1] += sx1 * (sw0 * d[1] as f32 - mg0 * sm1);
                    aB[2] += sx0 * (sw1 * d[2] as f32 - mg1 * sm0);
                    aB[3] += sx1 * (sw1 * d[3] as f32 - mg1 * sm1);
                }
                h += 1;
            }
            thread::sync_threads();
        }
        kb0 += KB_STEP;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    if ec0A != u32::MAX {
        unsafe {
            contribs[ec0A as usize * ROWS + r0g] = aA[0];
            contribs[ec0A as usize * ROWS + r1g] = aA[2];
        }
    }
    if ec1A != u32::MAX {
        unsafe {
            contribs[ec1A as usize * ROWS + r0g] = aA[1];
            contribs[ec1A as usize * ROWS + r1g] = aA[3];
        }
    }
    if ec0B != u32::MAX {
        unsafe {
            contribs[ec0B as usize * ROWS + r0g] = aB[0];
            contribs[ec0B as usize * ROWS + r1g] = aB[2];
        }
    }
    if ec1B != u32::MAX {
        unsafe {
            contribs[ec1B as usize * ROWS + r0g] = aB[1];
            contribs[ec1B as usize * ROWS + r1g] = aB[3];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn moe_down_tc128(
    table: &[u64],
    sel: &[u32],
    layer: u32,
    n_expert: u32,
    q: &[u32],
    qsc: &[f32],
    qsum: &[f32],
    contribs: &mut [f32],
    tiles: &[u32],
    n_tiles: u32,
    tile_offset: u32,
    dtype: u32,
) {
    const TT: usize = 128;
    const ROWS: usize = 2048;
    const RPB: usize = 16;
    const BPE: usize = ROWS / RPB;
    const WN: usize = 8;
    const KB_STEP: usize = 4;
    const TPR: usize = 256 / RPB;
    static mut SWD: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut SWS0: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWS1: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SWB: SharedArray<u32, 4096> = SharedArray::UNINIT;
    static mut SX: SharedArray<f32, 512> = SharedArray::UNINIT;
    static mut SM: SharedArray<f32, 512> = SharedArray::UNINIT;
    let swd_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWD) };
    let swb_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SWB) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rel = blk / BPE;
    if rel >= n_tiles as usize {
        return;
    }
    let tile = tile_offset as usize + rel;
    let fb = blk % BPE;
    let row_base = fb * RPB;
    let base = tile * TT;
    let t0 = tiles[base];
    if t0 == u32::MAX {
        return;
    }
    let eid = sel[t0 as usize] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    if table[tbase + 2] == 0 {
        return;
    }
    let is_q6 = dtype == 14;
    let blob = if is_q6 {
        ROWS * 2 * 210
    } else {
        ROWS * 2 * 176
    };
    let w = unsafe { core::slice::from_raw_parts(table[tbase + 2] as *const u8, blob) };
    let local_row = tid / TPR;
    let qs = tid % TPR;
    let sub = qs / 4;
    let q4 = qs & 3;
    let row_g = row_base + local_row;
    let row_off = if is_q6 {
        row_g * 2 * 210
    } else {
        row_g * 2 * 176
    };
    let wm = wid / WN;
    let wn = wid % WN;
    let gA = wn * 2;
    let gB = wn * 2 + 1;
    let egA = tiles[base + gA * 8 + group];
    let egB = tiles[base + gB * 8 + group];
    let ec0A = tiles[base + gA * 8 + 2 * tig];
    let ec1A = tiles[base + gA * 8 + 2 * tig + 1];
    let ec0B = tiles[base + gB * 8 + 2 * tig];
    let ec1B = tiles[base + gB * 8 + 2 * tig + 1];
    let sGA = gA * 8 + group;
    let sGB = gB * 8 + group;
    let sC0A = gA * 8 + 2 * tig;
    let sC1A = sC0A + 1;
    let sC0B = gB * 8 + 2 * tig;
    let sC1B = sC0B + 1;
    let mut aA = [0.0f32; 4];
    let mut aB = [0.0f32; 4];
    let mut kb0 = 0usize;
    while kb0 < 16 {
        let kb_row = kb0 + sub;
        if is_q6 {
            let (lo, hi, ws0, ws1) = tc_decode_q6k(w, row_off, kb_row, q4);
            let kw = sub * 8 + 2 * q4;
            unsafe {
                let pd = sw32(local_row, kw);
                *(swd_p.add(pd) as *mut u64) = (lo as u64) | ((hi as u64) << 32);
                if q4 == 0 {
                    let si = sub * RPB + local_row;
                    SWS0[si] = ws0;
                    SWS1[si] = ws1;
                }
            }
        } else {
            let (lo, hi, ws, wm_v) = tc_decode_q5k(w, row_off, kb_row, q4);
            let kw = sub * 8 + 2 * q4;
            unsafe {
                let pd = sw32(local_row, kw);
                *(swd_p.add(pd) as *mut u64) = (lo as u64) | ((hi as u64) << 32);
                if q4 == 0 {
                    let si = sub * RPB + local_row;
                    SWS0[si] = ws;
                    SWS1[si] = wm_v;
                }
            }
        }
        // Stage the tile's quantized down-input rows and scales into shared.
        let pairs = TT * KB_STEP;
        let mut pp = tid;
        while pp < pairs {
            let slot = pp / KB_STEP;
            let hh = pp % KB_STEP;
            let e = tiles[base + slot];
            let out = slot * (KB_STEP * 8) + hh * 8;
            if e != u32::MAX {
                let eu = e as usize;
                let qrow = eu * 16 + kb0 + hh;
                let qb = qrow * 8;
                unsafe {
                    let src = q.as_ptr().add(qb) as *const U32x4;
                    let dst = swb_p.add(out) as *mut U32x4;
                    *dst = *src;
                    *dst.add(1) = *src.add(1);
                    let sx = qsc[qrow];
                    SX[slot * KB_STEP + hh] = sx;
                    SM[slot * KB_STEP + hh] = sx * qsum[qrow];
                }
            } else {
                unsafe {
                    let z = U32x4::splat(0);
                    let dst = swb_p.add(out) as *mut U32x4;
                    *dst = z;
                    *dst.add(1) = z;
                    SX[slot * KB_STEP + hh] = 0.0;
                    SM[slot * KB_STEP + hh] = 0.0;
                }
            }
            pp += 256;
        }
        thread::sync_threads();
        let r0 = wm * 16 + group;
        let r1 = r0 + 8;
        let mut h = 0usize;
        while h < KB_STEP {
            let kwl = h * 8 + tig;
            let si0 = h * RPB + r0;
            let si1 = h * RPB + r1;
            if is_q6 {
                let a0h = unsafe { [SWD[sw32(r0, kwl)], SWD[sw32(r1, kwl)]] };
                let a1h = unsafe { [SWD[sw32(r0, kwl + 4)], SWD[sw32(r1, kwl + 4)]] };
                let sw00 = unsafe { SWS0[si0] };
                let sw01 = unsafe { SWS1[si0] };
                let sw10 = unsafe { SWS0[si1] };
                let sw11 = unsafe { SWS1[si1] };
                {
                    let so = sGA * (KB_STEP * 8) + h * 8;
                    let b = unsafe { [SWB[so + tig], SWB[so + tig + 4]] };
                    let d0 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a0h, b[0]) };
                    let d1 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a1h, b[1]) };
                    let sx0 = unsafe { SX[sC0A * KB_STEP + h] };
                    let sx1 = unsafe { SX[sC1A * KB_STEP + h] };
                    aA[0] += ((d0[0] as f32) * sw00 + (d1[0] as f32) * sw01) * sx0;
                    aA[1] += ((d0[1] as f32) * sw00 + (d1[1] as f32) * sw01) * sx1;
                    aA[2] += ((d0[2] as f32) * sw10 + (d1[2] as f32) * sw11) * sx0;
                    aA[3] += ((d0[3] as f32) * sw10 + (d1[3] as f32) * sw11) * sx1;
                }
                {
                    let so = sGB * (KB_STEP * 8) + h * 8;
                    let b = unsafe { [SWB[so + tig], SWB[so + tig + 4]] };
                    let d0 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a0h, b[0]) };
                    let d1 = unsafe { wmma::mma_m16n8k16_s32_s8([0; 4], a1h, b[1]) };
                    let sx0 = unsafe { SX[sC0B * KB_STEP + h] };
                    let sx1 = unsafe { SX[sC1B * KB_STEP + h] };
                    aB[0] += ((d0[0] as f32) * sw00 + (d1[0] as f32) * sw01) * sx0;
                    aB[1] += ((d0[1] as f32) * sw00 + (d1[1] as f32) * sw01) * sx1;
                    aB[2] += ((d0[2] as f32) * sw10 + (d1[2] as f32) * sw11) * sx0;
                    aB[3] += ((d0[3] as f32) * sw10 + (d1[3] as f32) * sw11) * sx1;
                }
            } else {
                let a = tc_load_a32(swd_p, r0, r1, kwl);
                let sw0 = unsafe { SWS0[si0] };
                let sw1 = unsafe { SWS0[si1] };
                let mg0 = unsafe { SWS1[si0] };
                let mg1 = unsafe { SWS1[si1] };
                {
                    let so = sGA * (KB_STEP * 8) + h * 8;
                    let b = unsafe { [SWB[so + tig], SWB[so + tig + 4]] };
                    let d = unsafe { wmma::mma_m16n8k32_s32_s8([TC_MAGIC_I; 4], a, b) };
                    let sx0 = unsafe { SX[sC0A * KB_STEP + h] };
                    let sx1 = unsafe { SX[sC1A * KB_STEP + h] };
                    let sm0 = unsafe { SM[sC0A * KB_STEP + h] };
                    let sm1 = unsafe { SM[sC1A * KB_STEP + h] };
                    aA[0] += (sw0 * sx0) * tc_dotf(d[0]) - mg0 * sm0;
                    aA[1] += (sw0 * sx1) * tc_dotf(d[1]) - mg0 * sm1;
                    aA[2] += (sw1 * sx0) * tc_dotf(d[2]) - mg1 * sm0;
                    aA[3] += (sw1 * sx1) * tc_dotf(d[3]) - mg1 * sm1;
                }
                {
                    let so = sGB * (KB_STEP * 8) + h * 8;
                    let b = unsafe { [SWB[so + tig], SWB[so + tig + 4]] };
                    let d = unsafe { wmma::mma_m16n8k32_s32_s8([TC_MAGIC_I; 4], a, b) };
                    let sx0 = unsafe { SX[sC0B * KB_STEP + h] };
                    let sx1 = unsafe { SX[sC1B * KB_STEP + h] };
                    let sm0 = unsafe { SM[sC0B * KB_STEP + h] };
                    let sm1 = unsafe { SM[sC1B * KB_STEP + h] };
                    aB[0] += (sw0 * sx0) * tc_dotf(d[0]) - mg0 * sm0;
                    aB[1] += (sw0 * sx1) * tc_dotf(d[1]) - mg0 * sm1;
                    aB[2] += (sw1 * sx0) * tc_dotf(d[2]) - mg1 * sm0;
                    aB[3] += (sw1 * sx1) * tc_dotf(d[3]) - mg1 * sm1;
                }
            }
            h += 1;
        }
        thread::sync_threads();
        kb0 += KB_STEP;
    }
    let r0g = row_base + wm * 16 + group;
    let r1g = r0g + 8;
    if ec0A != u32::MAX {
        unsafe {
            contribs[ec0A as usize * ROWS + r0g] = aA[0];
            contribs[ec0A as usize * ROWS + r1g] = aA[2];
        }
    }
    if ec1A != u32::MAX {
        unsafe {
            contribs[ec1A as usize * ROWS + r0g] = aA[1];
            contribs[ec1A as usize * ROWS + r1g] = aA[3];
        }
    }
    if ec0B != u32::MAX {
        unsafe {
            contribs[ec0B as usize * ROWS + r0g] = aB[0];
            contribs[ec0B as usize * ROWS + r1g] = aB[2];
        }
    }
    if ec1B != u32::MAX {
        unsafe {
            contribs[ec1B as usize * ROWS + r0g] = aB[1];
            contribs[ec1B as usize * ROWS + r1g] = aB[3];
        }
    }
}

// ---- P11 phase 3: packed S8 dense projections ----

/// Quantize activation rows to int8 using the same per-32 max-abs scheme as
/// the MoE quantizer. Writes `q[(row*nb + kb)*8 + word]` (u32 words of 4 int8)
/// and `xs[row*nb + kb] = max_abs / 127`.
#[kernel]
pub fn quant_act_s8(x: &[f32], q: &mut [u32], xs: &mut [f32], n_rows: u32, nb: u32) {
    let gid = thread::index_1d().get();
    let w = (gid / 32) as usize;
    let lane = warp::lane_id() as usize;
    let nr = n_rows as usize;
    let nblk = nb as usize;
    let total = nr * nblk;
    if w >= total {
        return;
    }
    let row = w / nblk;
    let kb = w % nblk;
    let stride = nblk * 32;
    let (word, scale, _) = quant_act_word(x, row * stride, kb, lane, true);
    if lane % 4 == 0 {
        let o = w * 8 + lane / 4;
        q[o] = word;
    }
    if lane == 0 {
        xs[w] = scale;
    }
}

/// Dequantize packed int8 dense weights (MMA-fragment layout, f16 scales per
/// 32 columns) into row-major BF16 pairs for the cuBLAS prefill path. One warp
/// handles one (16-row tile, K32 block); each lane reads its 16-byte fragment
/// and writes four 8-byte contiguous segments of the two rows it owns.
#[device]
fn pack4_bf16(word: u32, d: f32) -> [u32; 2] {
    let b0 = (word & 0xff) as u8 as i8 as f32;
    let b1 = ((word >> 8) & 0xff) as u8 as i8 as f32;
    let b2 = ((word >> 16) & 0xff) as u8 as i8 as f32;
    let b3 = (word >> 24) as u8 as i8 as f32;
    [
        cvt_bf16x2_f32(b0 * d, b1 * d),
        cvt_bf16x2_f32(b2 * d, b3 * d),
    ]
}

#[kernel]
pub fn packed_dequant_bf16(
    q: &[u8],
    ws: &[u16],
    out: &mut [u32],
    nb: u32,
    rows: u32,
    kpad: u32,
    row_off: u32,
) {
    let _ = kpad;
    let gid = thread::index_1d().get();
    let task = gid / 32;
    let lane = warp::lane_id() as usize;
    let nbu = nb as usize;
    let ru = rows as usize;
    let ro = row_off as usize;
    let row_tiles = ru.div_ceil(16);
    let n_tasks = row_tiles * nbu;
    if task >= n_tasks {
        return;
    }
    let tile = task / nbu;
    let kb = task % nbu;
    let frag_tile = ro / 16 + tile;
    let qoff = ((frag_tile * nbu + kb) * 32 + lane) * 16;
    let frag = unsafe { *(q.as_ptr().add(qoff) as *const U32x4) }.to_array();
    let group = lane / 4;
    let tig = lane % 4;
    let lr0 = tile * 16 + group;
    let lr1 = lr0 + 8;
    let gr0 = ro + lr0;
    let gr1 = ro + lr1;
    let d0 = if lr0 < ru {
        f16_bits_to_f32(ws[gr0 * nbu + kb])
    } else {
        0.0
    };
    let d1 = if lr1 < ru {
        f16_bits_to_f32(ws[gr1 * nbu + kb])
    } else {
        0.0
    };
    if lr0 < ru {
        let base = lr0 * nbu * 16 + kb * 16 + tig * 2;
        let lo = pack4_bf16(frag[0], d0);
        let hi = pack4_bf16(frag[2], d0);
        unsafe {
            out[base] = lo[0];
            out[base + 1] = lo[1];
            out[base + 8] = hi[0];
            out[base + 9] = hi[1];
        }
    }
    if lr1 < ru {
        let base = lr1 * nbu * 16 + kb * 16 + tig * 2;
        let lo = pack4_bf16(frag[1], d1);
        let hi = pack4_bf16(frag[3], d1);
        unsafe {
            out[base] = lo[0];
            out[base + 1] = lo[1];
            out[base + 8] = hi[0];
            out[base + 9] = hi[1];
        }
    }
}

/// Small-batch packed-int8 GEMM on int8 tensor cores:
/// `out[t][r] = sum_k dequant(q[r,k], ws[r,k/32]) * x[t,k]`.
/// `xq`/`xs` are the output of `quant_act_s8` for the same `bt` rows and `k`.
///
/// Block = 256 threads (8 warps, 128 weight rows per block); each warp owns 16
/// rows x 8 token columns via `mma.m16n8k32.s32.s8`. Weights use the packed
/// MMA-fragment layout, so each lane loads its four fragment words with one
/// contiguous 16-byte load (512 coalesced bytes per warp and K32 block).
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn s8_gemm_small(
    q: &[u8],
    ws: &[u16],
    xq: &[u32],
    xs: &[f32],
    out: &mut [f32],
    kpad: u32,
    nb: u32,
    rows: u32,
    bt: u32,
    seg: u32,
) {
    const RPB: usize = 128;
    let _ = kpad;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let group = lane / 4;
    let tig = lane % 4;
    let rows = rows as usize;
    let bt = bt as usize;
    let nb = nb as usize;
    let seg = seg.max(1) as usize;
    let rblocks = rows.div_ceil(RPB);
    let ntiles = bt.div_ceil(8);
    let seg_i = blk % seg;
    let rem = blk / seg;
    let n_tile = rem % ntiles;
    let rb = rem / ntiles;
    if rb >= rblocks {
        return;
    }
    let row_tiles = rows.div_ceil(16);
    let warp_tile = rb * 8 + wid;
    if warp_tile >= row_tiles {
        return;
    }
    let row_base = warp_tile * 16;
    let r0 = row_base + group;
    let r1 = r0 + 8;
    let ok_r0 = r0 < rows;
    let ok_r1 = r1 < rows;
    let c0 = n_tile * 8 + 2 * tig;
    let c1 = c0 + 1;
    let ok_c0 = c0 < bt;
    let ok_c1 = c1 < bt;
    let per = nb.div_ceil(seg);
    let lo = seg_i * per;
    let hi = (lo + per).min(nb);
    let mut acc = [0.0f32; 4];
    let mut kb = lo;
    while kb < hi {
        let qoff = ((warp_tile * nb + kb) * 32 + lane) * 16;
        let a = unsafe { *(q.as_ptr().add(qoff) as *const U32x4) }.to_array();
        let cg = n_tile * 8 + group;
        let b = if cg < bt {
            let qb = (cg * nb + kb) * 8;
            unsafe { [xq[qb + tig], xq[qb + tig + 4]] }
        } else {
            [0u32; 2]
        };
        let d = unsafe { wmma::mma_m16n8k32_s32_s8([TC_MAGIC_I; 4], a, b) };
        let sw0 = if ok_r0 {
            f16_bits_to_f32(ws[r0 * nb + kb])
        } else {
            0.0
        };
        let sw1 = if ok_r1 {
            f16_bits_to_f32(ws[r1 * nb + kb])
        } else {
            0.0
        };
        let sx0 = if ok_c0 { xs[c0 * nb + kb] } else { 0.0 };
        let sx1 = if ok_c1 { xs[c1 * nb + kb] } else { 0.0 };
        acc[0] += tc_dotf(d[0]) * sw0 * sx0;
        acc[1] += tc_dotf(d[1]) * sw0 * sx1;
        acc[2] += tc_dotf(d[2]) * sw1 * sx0;
        acc[3] += tc_dotf(d[3]) * sw1 * sx1;
        kb += 1;
    }
    if seg == 1 {
        if ok_r0 && ok_c0 {
            out[c0 * rows + r0] = acc[0];
        }
        if ok_r0 && ok_c1 {
            out[c1 * rows + r0] = acc[1];
        }
        if ok_r1 && ok_c0 {
            out[c0 * rows + r1] = acc[2];
        }
        if ok_r1 && ok_c1 {
            out[c1 * rows + r1] = acc[3];
        }
    } else {
        if ok_r0 && ok_c0 {
            out[(seg_i * bt + c0) * rows + r0] = acc[0];
        }
        if ok_r0 && ok_c1 {
            out[(seg_i * bt + c1) * rows + r0] = acc[1];
        }
        if ok_r1 && ok_c0 {
            out[(seg_i * bt + c0) * rows + r1] = acc[2];
        }
        if ok_r1 && ok_c1 {
            out[(seg_i * bt + c1) * rows + r1] = acc[3];
        }
    }
}

/// Deterministically sum `seg` split-K partials written by `s8_gemm_small`
/// into `out[t][r]`.
#[kernel]
pub fn s8_gemm_reduce(part: &[f32], out: &mut [f32], rows: u32, bt: u32, seg: u32) {
    let i = thread::index_1d().get();
    let rows = rows as usize;
    let bt = bt as usize;
    let seg = seg as usize;
    if i >= rows * bt {
        return;
    }
    let t = i / rows;
    let r = i % rows;
    let mut s = 0.0f32;
    let mut p = 0usize;
    while p < seg {
        s += part[(p * bt + t) * rows + r];
        p += 1;
    }
    out[i] = s;
}

/// Small verify-window tile builder for width-32 TC MoE: clears all
/// `max_tiles * 32` tile slots to empty, sorts `n_entries <= 72` entries by
/// expert id, and packs each expert's entries into width-32 tiles. `meta[0]`
/// receives the actual tile count (unused slots stay `u32::MAX`).
#[kernel]
pub fn moe_make_tiles32(
    sel: &[u32],
    tiles: &mut [u32],
    meta: &mut [u32],
    n_entries: u32,
    max_tiles: u32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let e = (n_entries as usize).min(72);
    let mt = max_tiles as usize;
    let mut i = 0usize;
    while i < mt * 32 {
        unsafe { tiles[i] = u32::MAX };
        i += 1;
    }
    let mut order = [0u32; 72];
    i = 0;
    while i < e {
        order[i] = i as u32;
        i += 1;
    }
    let mut a = 1usize;
    while a < e {
        let key = order[a];
        let kv = sel[key as usize];
        let mut b = a;
        while b > 0 {
            let prev = order[b - 1];
            if sel[prev as usize] > kv {
                order[b] = prev;
                b -= 1;
            } else {
                break;
            }
        }
        order[b] = key;
        a += 1;
    }
    let mut idx = 0usize;
    let mut tile = 0usize;
    while idx < e && tile < mt {
        let ex = sel[order[idx] as usize];
        let mut end = idx + 1;
        while end < e && sel[order[end] as usize] == ex {
            end += 1;
        }
        let mut p = idx;
        while p < end && tile < mt {
            let base = tile * 32;
            let mut k = 0usize;
            while k < 32 && p + k < end {
                unsafe { tiles[base + k] = order[p + k] };
                k += 1;
            }
            tile += 1;
            p += 32;
        }
        idx = end;
    }
    meta[0] = tile as u32;
}

/// Width-4 verify tile builder (same packing rules as `moe_make_tiles32`):
/// sorts up to 72 selection entries by expert and packs each expert group's
/// entries into 4-slot tiles. `meta[0]` receives the actual tile count.
#[kernel]
pub fn moe_make_tiles4(
    sel: &[u32],
    tiles: &mut [u32],
    meta: &mut [u32],
    n_entries: u32,
    max_tiles: u32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let e = (n_entries as usize).min(72);
    let mt = max_tiles as usize;
    let mut i = 0usize;
    while i < mt * 4 {
        unsafe { tiles[i] = u32::MAX };
        i += 1;
    }
    let mut order = [0u32; 72];
    i = 0;
    while i < e {
        order[i] = i as u32;
        i += 1;
    }
    let mut a = 1usize;
    while a < e {
        let key = order[a];
        let kv = sel[key as usize];
        let mut b = a;
        while b > 0 {
            let prev = order[b - 1];
            if sel[prev as usize] > kv {
                order[b] = prev;
                b -= 1;
            } else {
                break;
            }
        }
        order[b] = key;
        a += 1;
    }
    let mut idx = 0usize;
    let mut tile = 0usize;
    while idx < e && tile < mt {
        let ex = sel[order[idx] as usize];
        let mut end = idx + 1;
        while end < e && sel[order[end] as usize] == ex {
            end += 1;
        }
        let mut p = idx;
        while p < end && tile < mt {
            let base = tile * 4;
            let mut k = 0usize;
            while k < 4 && p + k < end {
                unsafe { tiles[base + k] = order[p + k] };
                k += 1;
            }
            tile += 1;
            p += 4;
        }
        idx = end;
    }
    meta[0] = tile as u32;
}

/// Single-token packed-int8 GEMV using dp4a over the MMA-fragment layout:
/// `out[r] = sum_k dequant(q[r,k], ws[r,k/32]) * x[k]`.
/// One block (256 threads, 8 warps) owns one 16-row tile; the 8 warps split
/// the K blocks, then reduce their partial rows through shared memory. This
/// keeps small-row matrices from running a single serial warp while still
/// filling all SMs on the large projections.
#[kernel]
pub fn s8_gemv(
    q: &[u8],
    ws: &[u16],
    xq: &[u32],
    xs: &[f32],
    out: &mut [f32],
    nb: u32,
    rows: u32,
) {
    static mut SW: SharedArray<f32, 128> = SharedArray::UNINIT;
    let sw_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SW) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let group = lane / 4;
    let tig = lane % 4;
    let nbu = nb as usize;
    let ru = rows as usize;
    let row_tiles = ru.div_ceil(16);
    if blk >= row_tiles {
        return;
    }
    let r0 = blk * 16 + group;
    let r1 = r0 + 8;
    let ok_r0 = r0 < ru;
    let ok_r1 = r1 < ru;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut kb = wid;
    while kb < nbu {
        let qoff = ((blk * nbu + kb) * 32 + lane) * 16;
        let a = unsafe { *(q.as_ptr().add(qoff) as *const U32x4) }.to_array();
        let xlo = xq[kb * 8 + tig];
        let xhi = xq[kb * 8 + tig + 4];
        let d0 = cuda_device::dotprod::dp4a_s32(a[0], xlo, 0)
            .wrapping_add(cuda_device::dotprod::dp4a_s32(a[2], xhi, 0));
        let d1 = cuda_device::dotprod::dp4a_s32(a[1], xlo, 0)
            .wrapping_add(cuda_device::dotprod::dp4a_s32(a[3], xhi, 0));
        let mut s0 = d0 as u32;
        let mut s1 = d1 as u32;
        s0 = s0.wrapping_add(warp::shuffle_xor(s0, 1));
        s1 = s1.wrapping_add(warp::shuffle_xor(s1, 1));
        s0 = s0.wrapping_add(warp::shuffle_xor(s0, 2));
        s1 = s1.wrapping_add(warp::shuffle_xor(s1, 2));
        let sx = xs[kb];
        let sw0 = if ok_r0 {
            f16_bits_to_f32(ws[r0 * nbu + kb])
        } else {
            0.0
        };
        let sw1 = if ok_r1 {
            f16_bits_to_f32(ws[r1 * nbu + kb])
        } else {
            0.0
        };
        acc0 += (s0 as i32 as f32) * sw0 * sx;
        acc1 += (s1 as i32 as f32) * sw1 * sx;
        kb += 8;
    }
    if tig == 0 {
        unsafe {
            *sw_p.add(wid * 16 + group) = acc0;
            *sw_p.add(wid * 16 + group + 8) = acc1;
        }
    }
    thread::sync_threads();
    if tid < 16 {
        let mut sum = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            sum += unsafe { *sw_p.add(w * 16 + tid) };
            w += 1;
        }
        let row = blk * 16 + tid;
        if row < ru {
            out[row] = sum;
        }
    }
}

/// Two-segment variant of `s8_gemm_small`: computes two row slices (which may
/// come from the same packed matrix or two matrices with the same K/nb) sharing
/// one quantized activation, then reduces the split-K partials into two output
/// buffers. Segment 1 owns rows `0..rows1`, segment 2 owns `rows1..rows1+rows2`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn s8_gemm_small2(
    q1: &[u8],
    ws1: &[u16],
    q2: &[u8],
    ws2: &[u16],
    xq: &[u32],
    xs: &[f32],
    out1: &mut [f32],
    out2: &mut [f32],
    nb: u32,
    rows1: u32,
    rows2: u32,
    bt: u32,
    seg: u32,
) {
    const RPB: usize = 128;
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let group = lane / 4;
    let tig = lane % 4;
    let r1u = rows1 as usize;
    let r2u = rows2 as usize;
    let btu = bt as usize;
    let nbu = nb as usize;
    let seg = seg.max(1) as usize;
    let rb1 = r1u.div_ceil(RPB);
    let rb2 = r2u.div_ceil(RPB);
    let ntiles = btu.div_ceil(8);
    let seg_i = blk % seg;
    let rem = blk / seg;
    let n_tile = rem % ntiles;
    let rbg = rem / ntiles;
    if rbg >= rb1 + rb2 {
        return;
    }
    let is_first = rbg < rb1;
    let (q, ws, rows, rb, base_row) = if is_first {
        (q1, ws1, r1u, rbg, 0usize)
    } else {
        (q2, ws2, r2u, rbg - rb1, r1u)
    };
    if rows == 0 {
        return;
    }
    let row_tiles = rows.div_ceil(16);
    let warp_tile = rb * 8 + wid;
    if warp_tile >= row_tiles {
        return;
    }
    let row_base = warp_tile * 16;
    let r0 = row_base + group;
    let r1 = r0 + 8;
    let ok_r0 = r0 < rows;
    let ok_r1 = r1 < rows;
    let c0 = n_tile * 8 + 2 * tig;
    let c1 = c0 + 1;
    let ok_c0 = c0 < btu;
    let ok_c1 = c1 < btu;
    let per = nbu.div_ceil(seg);
    let lo = seg_i * per;
    let hi = (lo + per).min(nbu);
    let mut acc = [0.0f32; 4];
    let mut kb = lo;
    while kb < hi {
        let qoff = ((warp_tile * nbu + kb) * 32 + lane) * 16;
        let a = unsafe { *(q.as_ptr().add(qoff) as *const U32x4) }.to_array();
        let cg = n_tile * 8 + group;
        let b = if cg < btu {
            let qb = (cg * nbu + kb) * 8;
            unsafe { [xq[qb + tig], xq[qb + tig + 4]] }
        } else {
            [0u32; 2]
        };
        let d = unsafe { wmma::mma_m16n8k32_s32_s8([TC_MAGIC_I; 4], a, b) };
        let sw0 = if ok_r0 {
            f16_bits_to_f32(ws[r0 * nbu + kb])
        } else {
            0.0
        };
        let sw1 = if ok_r1 {
            f16_bits_to_f32(ws[r1 * nbu + kb])
        } else {
            0.0
        };
        let sx0 = if ok_c0 { xs[c0 * nbu + kb] } else { 0.0 };
        let sx1 = if ok_c1 { xs[c1 * nbu + kb] } else { 0.0 };
        acc[0] += tc_dotf(d[0]) * sw0 * sx0;
        acc[1] += tc_dotf(d[1]) * sw0 * sx1;
        acc[2] += tc_dotf(d[2]) * sw1 * sx0;
        acc[3] += tc_dotf(d[3]) * sw1 * sx1;
        kb += 1;
    }
    if seg == 1 {
        if ok_r0 && ok_c0 {
            if is_first {
                out1[c0 * r1u + r0] = acc[0];
            } else {
                out2[c0 * r2u + r0] = acc[0];
            }
        }
        if ok_r0 && ok_c1 {
            if is_first {
                out1[c1 * r1u + r0] = acc[1];
            } else {
                out2[c1 * r2u + r0] = acc[1];
            }
        }
        if ok_r1 && ok_c0 {
            if is_first {
                out1[c0 * r1u + r1] = acc[2];
            } else {
                out2[c0 * r2u + r1] = acc[2];
            }
        }
        if ok_r1 && ok_c1 {
            if is_first {
                out1[c1 * r1u + r1] = acc[3];
            } else {
                out2[c1 * r2u + r1] = acc[3];
            }
        }
    } else {
        let rows_total = r1u + r2u;
        if ok_r0 && ok_c0 {
            out1[(seg_i * btu + c0) * rows_total + base_row + r0] = acc[0];
        }
        if ok_r0 && ok_c1 {
            out1[(seg_i * btu + c1) * rows_total + base_row + r0] = acc[1];
        }
        if ok_r1 && ok_c0 {
            out1[(seg_i * btu + c0) * rows_total + base_row + r1] = acc[2];
        }
        if ok_r1 && ok_c1 {
            out1[(seg_i * btu + c1) * rows_total + base_row + r1] = acc[3];
        }
    }
}

/// Deterministic split-K reduction for `s8_gemm_small2`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn s8_gemm_reduce2(
    part: &[f32],
    out1: &mut [f32],
    out2: &mut [f32],
    rows1: u32,
    rows2: u32,
    bt: u32,
    seg: u32,
) {
    let i = thread::index_1d().get();
    let r1u = rows1 as usize;
    let r2u = rows2 as usize;
    let rows_total = r1u + r2u;
    let btu = bt as usize;
    let seg = seg as usize;
    if i >= rows_total * btu {
        return;
    }
    let t = i / rows_total;
    let r = i % rows_total;
    let mut s = 0.0f32;
    let mut p = 0usize;
    while p < seg {
        s += part[(p * btu + t) * rows_total + r];
        p += 1;
    }
    if r < r1u {
        out1[t * r1u + r] = s;
    } else {
        out2[t * r2u + (r - r1u)] = s;
    }
}

/// Two-segment variant of `s8_gemv` for bt == 1: each block owns one 16-row
/// tile of either segment, with 8 warps splitting K and reducing through
/// shared memory. Outputs land in `out1` / `out2`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn s8_gemv2(
    q1: &[u8],
    ws1: &[u16],
    q2: &[u8],
    ws2: &[u16],
    xq: &[u32],
    xs: &[f32],
    out1: &mut [f32],
    out2: &mut [f32],
    nb: u32,
    rows1: u32,
    rows2: u32,
) {
    static mut SW: SharedArray<f32, 128> = SharedArray::UNINIT;
    let sw_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SW) };
    let gid = thread::index_1d().get();
    let blk = (gid / 256) as usize;
    let tid = (gid % 256) as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let group = lane / 4;
    let tig = lane % 4;
    let nbu = nb as usize;
    let r1u = rows1 as usize;
    let r2u = rows2 as usize;
    let rt1 = r1u.div_ceil(16);
    let rt2 = r2u.div_ceil(16);
    if blk >= rt1 + rt2 {
        return;
    }
    let is_first = blk < rt1;
    let (q, ws, rows, tile) = if is_first {
        (q1, ws1, r1u, blk)
    } else {
        (q2, ws2, r2u, blk - rt1)
    };
    if rows == 0 {
        return;
    }
    let r0 = tile * 16 + group;
    let r1 = r0 + 8;
    let ok_r0 = r0 < rows;
    let ok_r1 = r1 < rows;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut kb = wid;
    while kb < nbu {
        let qoff = ((tile * nbu + kb) * 32 + lane) * 16;
        let a = unsafe { *(q.as_ptr().add(qoff) as *const U32x4) }.to_array();
        let xlo = xq[kb * 8 + tig];
        let xhi = xq[kb * 8 + tig + 4];
        let d0 = cuda_device::dotprod::dp4a_s32(a[0], xlo, 0)
            .wrapping_add(cuda_device::dotprod::dp4a_s32(a[2], xhi, 0));
        let d1 = cuda_device::dotprod::dp4a_s32(a[1], xlo, 0)
            .wrapping_add(cuda_device::dotprod::dp4a_s32(a[3], xhi, 0));
        let mut s0 = d0 as u32;
        let mut s1 = d1 as u32;
        s0 = s0.wrapping_add(warp::shuffle_xor(s0, 1));
        s1 = s1.wrapping_add(warp::shuffle_xor(s1, 1));
        s0 = s0.wrapping_add(warp::shuffle_xor(s0, 2));
        s1 = s1.wrapping_add(warp::shuffle_xor(s1, 2));
        let sx = xs[kb];
        let sw0 = if ok_r0 {
            f16_bits_to_f32(ws[r0 * nbu + kb])
        } else {
            0.0
        };
        let sw1 = if ok_r1 {
            f16_bits_to_f32(ws[r1 * nbu + kb])
        } else {
            0.0
        };
        acc0 += (s0 as i32 as f32) * sw0 * sx;
        acc1 += (s1 as i32 as f32) * sw1 * sx;
        kb += 8;
    }
    if tig == 0 {
        unsafe {
            *sw_p.add(wid * 16 + group) = acc0;
            *sw_p.add(wid * 16 + group + 8) = acc1;
        }
    }
    thread::sync_threads();
    if tid < 16 {
        let mut sum = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            sum += unsafe { *sw_p.add(w * 16 + tid) };
            w += 1;
        }
        let row = tile * 16 + tid;
        if row < rows {
            if is_first {
                out1[row] = sum;
            } else {
                out2[row] = sum;
            }
        }
    }
}
