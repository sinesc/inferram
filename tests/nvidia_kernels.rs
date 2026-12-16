//! Differential test: nvidia q8_gemv kernel vs the CPU backend's
//! `kernels::matvec_q(dtype=8, ...)` on identical Q8_0 data. Requires the
//! `nvidia` feature, a CUDA GPU, and INFERRAM_NVIDIA_TEST=1.
//!
//!   cargo test --features nvidia --test nvidia_kernels -- --nocapture
//! Run with CUDA_VISIBLE_DEVICES set to a free GPU (e.g. =1).

#![cfg(feature = "nvidia")]

use inferram::backend::cpu::kernels::matvec_q;
use inferram::backend::nvidia::cuda::DeviceBuffer;
use inferram::backend::nvidia::device::Gpu;
use inferram::backend::nvidia::kernels::NvKernels;

#[test]
fn q8_gemv_matches_cpu() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }

    // synthetic Q8_0 weights, real projection shapes (one GDN proj row set)
    let n_out = 512usize;
    let n_in = 2048usize;
    let nb = n_in / 32;
    let d_bits: u16 = 0x2400; // f16 2^-6, exactly representable
    let mut w: Vec<u8> = Vec::with_capacity(n_out * nb * 34);
    for r in 0..n_out {
        for b in 0..nb {
            w.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..32 {
                let v = ((r as u32)
                    .wrapping_mul(1103515245)
                    .wrapping_add((b * 32 + j) as u32 * 12345)
                    % 251) as f32
                    / 125.0
                    - 1.0;
                let q = (v / 0.015625).round().clamp(-127.0, 127.0) as i8;
                w.push(q as u8);
            }
        }
    }
    let x: Vec<f32> = (0..n_in)
        .map(|i| ((i * 2654435761) % 1000) as f32 / 500.0 - 1.0)
        .collect();

    // CPU reference
    let mut y_cpu = vec![0.0f32; n_out];
    matvec_q(8, &w, &x, &mut y_cpu, n_in, n_out).expect("cpu matvec_q");

    // GPU
    let gpu = Gpu::new(0, 512).expect("gpu");
    eprintln!("device: {}", gpu.device_name);
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("h2d w");
    let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d x");
    let mut y_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, n_out).expect("alloc y");
    kernels
        .q8_gemv(&gpu, &w_dev, &x_dev, &mut y_dev, nb as u32)
        .expect("launch");
    let y_gpu = y_dev.to_host_vec(&gpu.stream).expect("d2h");

    // compare: FP add order differs (per-lane partials + butterfly), so a
    // small relative tolerance; the scales are powers of two so products are
    // exact and only the summation order diverges.
    let mut max_rel = 0.0f32;
    let mut worst = 0;
    for i in 0..n_out {
        let denom = y_cpu[i].abs().max(1e-3);
        let rel = (y_gpu[i] - y_cpu[i]).abs() / denom;
        if rel > max_rel {
            max_rel = rel;
            worst = i;
        }
    }
    eprintln!(
        "max rel err vs CPU matvec_q: {max_rel:.3e} (row {worst}: cpu {} gpu {})",
        y_cpu[worst], y_gpu[worst]
    );
    assert!(max_rel < 1e-4, "q8_gemv diverges from CPU at row {worst}");
    eprintln!("PASS q8_gemv_matches_cpu");
}
