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

/// Max relative error of `gpu` vs `cpu` over the compared range.
fn max_rel_err(cpu: &[f32], gpu: &[f32]) -> f32 {
    let mut max_rel = 0.0f32;
    for (i, (&g, &c)) in gpu.iter().zip(cpu).enumerate() {
        let denom = c.abs().max(1e-3);
        let rel = (g - c).abs() / denom;
        if rel > max_rel {
            max_rel = rel;
        }
        let _ = i;
    }
    max_rel
}

#[test]
fn elementwise_norm_rope_match_cpu() {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return;
    }
    use inferram::backend::cpu::kernels::{gdn_l2_norm, rms_norm_gamma, rope_text, silu};
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let rand = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let h = (i as u32).wrapping_mul(seed).wrapping_add(0x9e3779b9);
                ((h % 2000) as f32 / 1000.0) - 1.0
            })
            .collect()
    };

    // --- silu (elementwise)
    let n = 4096;
    let x = rand(n, 12345);
    let mut y_cpu = vec![0.0f32; n];
    for (o, &v) in y_cpu.iter_mut().zip(&x) {
        *o = silu(v);
    }
    let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d");
    let mut y_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, n).expect("alloc");
    kernels.silu(&gpu, &x_dev, &mut y_dev).expect("silu");
    let y_gpu = y_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel_err(&y_cpu, &y_gpu);
    eprintln!("silu max rel err: {e:.3e}");
    assert!(e < 1e-5, "silu diverges: {e}");

    // --- rms_norm (8 rows x 256, head-dim shaped)
    let (rows, hd) = (8, 256usize);
    let x = rand(rows * hd, 777);
    let gamma = rand(hd, 4242);
    let mut y_cpu = vec![0.0f32; rows * hd];
    for r in 0..rows {
        rms_norm_gamma(
            &x[r * hd..(r + 1) * hd],
            &gamma,
            1e-5,
            &mut y_cpu[r * hd..(r + 1) * hd],
        );
    }
    let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d");
    let g_dev = DeviceBuffer::from_host(&gpu.stream, &gamma).expect("h2d");
    let mut y_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows * hd).expect("alloc");
    kernels
        .rms_norm(&gpu, &x_dev, &g_dev, &mut y_dev, hd as u32, 1e-5)
        .expect("rms_norm");
    let y_gpu = y_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel_err(&y_cpu, &y_gpu);
    eprintln!("rms_norm max rel err: {e:.3e}");
    assert!(e < 1e-4, "rms_norm diverges: {e}");

    // --- gdn_l2_norm (30 rows x 128, ssm-state shaped)
    let (rows, d) = (30, 128usize);
    let x = rand(rows * d, 31337);
    let mut y_cpu = vec![0.0f32; rows * d];
    for r in 0..rows {
        gdn_l2_norm(&x[r * d..(r + 1) * d], 1e-5, &mut y_cpu[r * d..(r + 1) * d]);
    }
    let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d");
    let mut y_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows * d).expect("alloc");
    kernels
        .gdn_l2_norm(&gpu, &x_dev, &mut y_dev, d as u32, 1e-5)
        .expect("gdn_l2_norm");
    let y_gpu = y_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel_err(&y_cpu, &y_gpu);
    eprintln!("gdn_l2_norm max rel err: {e:.3e}");
    assert!(e < 1e-4, "gdn_l2_norm diverges: {e}");

    // --- rope (32 heads x 256, n_rot 64, three positions)
    use inferram::backend::cpu::kernels::rope_theta_scale;
    let (heads, hd, n_rot) = (32, 256usize, 64usize);
    let theta_scale = rope_theta_scale(1e7, n_rot);
    for pos in [0usize, 5, 2051] {
        let x = rand(heads * hd, 99 + pos as u32);
        let mut y_cpu = x.clone();
        for h in 0..heads {
            rope_text(&mut y_cpu[h * hd..(h + 1) * hd], pos, theta_scale, n_rot);
        }
        let mut x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d");
        kernels
            .rope(
                &gpu,
                &mut x_dev,
                hd as u32,
                n_rot as u32,
                pos as u32,
                theta_scale,
            )
            .expect("rope");
        let y_gpu = x_dev.to_host_vec(&gpu.stream).expect("d2h");
        let e = max_rel_err(&y_cpu, &y_gpu);
        eprintln!("rope pos {pos} max rel err: {e:.3e}");
        assert!(e < 1e-4, "rope diverges at pos {pos}: {e}");
    }

    eprintln!("PASS elementwise_norm_rope_match_cpu");
}
