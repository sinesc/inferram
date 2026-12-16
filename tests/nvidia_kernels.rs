//! Differential tests: nvidia device kernels vs the CPU backend's
//! `backend::cpu::kernels` on identical data. Requires the `nvidia` feature,
//! a CUDA GPU, and INFERRAM_NVIDIA_TEST=1.
//!
//!   cargo test --features nvidia --test nvidia_kernels -- --nocapture
//! Run with CUDA_VISIBLE_DEVICES set to a free GPU (e.g. =1).

#![cfg(feature = "nvidia")]

use inferram::backend::cpu::kernels::matvec_q;
use inferram::backend::nvidia::cuda::DeviceBuffer;
use inferram::backend::nvidia::device::Gpu;
use inferram::backend::nvidia::kernels::NvKernels;

fn skip_msg() -> bool {
    if std::env::var("INFERRAM_NVIDIA_TEST").ok().as_deref() != Some("1") {
        eprintln!("SKIP: set INFERRAM_NVIDIA_TEST=1 (needs a CUDA GPU)");
        return true;
    }
    false
}

/// Max relative error of `gpu` vs `cpu` (floor 1e-3 on the denominator so
/// near-zero references do not inflate it).
fn max_rel_err(cpu: &[f32], gpu: &[f32]) -> f32 {
    let mut max_rel = 0.0f32;
    for (&g, &c) in gpu.iter().zip(cpu) {
        let denom = c.abs().max(1e-3);
        max_rel = max_rel.max((g - c).abs() / denom);
    }
    max_rel
}

#[test]
fn q8_gemv_matches_cpu() {
    if skip_msg() {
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
    let e = max_rel_err(&y_cpu, &y_gpu);
    eprintln!("q8_gemv max rel err vs CPU matvec_q: {e:.3e}");
    assert!(e < 1e-4, "q8_gemv diverges: {e}");
    eprintln!("PASS q8_gemv_matches_cpu");
}

#[test]
fn elementwise_norm_rope_match_cpu() {
    if skip_msg() {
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

#[test]
fn quantized_gemvs_match_cpu() {
    if skip_msg() {
        return;
    }
    use inferram::backend::cpu::kernels::matvec_q;
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let n_out = 256usize;
    let n_in = 2048usize;
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    // scale bits kept below 0x3C00 => |d| < 2, no NaN/Inf exponents
    let scale_bits = |h: u32| -> u16 { (h % 0x3C00) as u16 };
    let x: Vec<f32> = (0..n_in)
        .map(|i| ((hash(i as u32, 3) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let nb = (n_in / 256) as u32;

    // f64 oracle: dequantize (shared dequantizer for block formats, exact
    // bit placement for bf16/f32) and dot in f64. Both the CPU matvec_q and
    // the GPU kernel are judged against THIS, not against each other: their
    // f32 summation orders differ independently, and on cancellation-heavy
    // random data each deviates from the truth by up to ~1e-4 on its own
    // (measured: CPU 9.0e-5, GPU 2.8e-5 for Q5_K on this data).
    let oracle = |dtype: u32, w: &[u8]| -> (Vec<f64>, Vec<f64>) {
        let mut y = vec![0.0f64; n_out];
        let mut l1 = vec![0.0f64; n_out];
        match dtype {
            13 | 23 => {
                let bsz = if dtype == 13 { 176 } else { 136 };
                let mut deq = vec![0.0f32; 256];
                for r in 0..n_out {
                    for b in 0..(n_in / 256) {
                        inferram::dequant::dequant_block(
                            dtype,
                            &w[(r * (n_in / 256) + b) * bsz..][..bsz],
                            &mut deq,
                        )
                        .expect("dequant_block");
                        for (i, &v) in deq.iter().enumerate() {
                            let t = v as f64 * x[b * 256 + i] as f64;
                            y[r] += t;
                            l1[r] += t.abs();
                        }
                    }
                }
            }
            30 => {
                for r in 0..n_out {
                    for i in 0..n_in {
                        let bits =
                            u16::from_le_bytes([w[(r * n_in + i) * 2], w[(r * n_in + i) * 2 + 1]]);
                        let t = f32::from_bits((bits as u32) << 16) as f64 * x[i] as f64;
                        y[r] += t;
                        l1[r] += t.abs();
                    }
                }
            }
            0 => {
                for r in 0..n_out {
                    for i in 0..n_in {
                        let v =
                            f32::from_le_bytes(w[(r * n_in + i) * 4..][..4].try_into().unwrap());
                        let t = v as f64 * x[i] as f64;
                        y[r] += t;
                        l1[r] += t.abs();
                    }
                }
            }
            _ => unreachable!(),
        }
        (y, l1)
    };

    // byte-buffer gemv selector (w uploaded as u8 in all cases)
    #[derive(PartialEq)]
    enum Kind {
        Q5K,
        IQ4XS,
        BF16,
        F32,
    }
    let case = |name: &str, dtype: u32, w_bytes: &[u8], kind: Kind| -> inferram::backend::R<()> {
        let (y_or, l1) = oracle(dtype, w_bytes);
        // Deviation is normalized by the row's L1 term sum, not |y|: an f32
        // dot's error scales with sum|terms| (cancellation-heavy rows have
        // small |y| but the same absolute error). Bug-level divergence is
        // O(1e-2) in this metric; FP noise is O(1e-6).
        let dev = |y: &[f32]| -> f64 {
            let mut d = 0.0f64;
            for r in 0..n_out {
                d = d.max((y[r] as f64 - y_or[r]).abs() / l1[r].max(1e-3));
            }
            d
        };
        // CPU sanity: within FP noise of the oracle
        let mut y_cpu = vec![0.0f32; n_out];
        matvec_q(dtype, w_bytes, &x, &mut y_cpu, n_in, n_out).expect("cpu matvec_q");
        let cpu_dev = dev(&y_cpu);
        assert!(
            cpu_dev < 1e-5,
            "{name}: CPU diverges from oracle: {cpu_dev:.3e}"
        );
        // GPU
        let w_dev_u8 = DeviceBuffer::from_host(&gpu.stream, w_bytes).expect("h2d w");
        let w_dev_f32 = if kind == Kind::F32 {
            Some(
                DeviceBuffer::from_host(
                    &gpu.stream,
                    &w_bytes
                        .chunks(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect::<Vec<f32>>(),
                )
                .expect("h2d w"),
            )
        } else {
            None
        };
        let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d x");
        let mut y_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, n_out).expect("alloc y");
        match kind {
            Kind::Q5K => kernels.q5k_gemv(&gpu, &w_dev_u8, &x_dev, &mut y_dev, nb)?,
            Kind::IQ4XS => kernels.iq4xs_gemv(&gpu, &w_dev_u8, &x_dev, &mut y_dev, nb)?,
            Kind::BF16 => kernels.bf16_gemv(&gpu, &w_dev_u8, &x_dev, &mut y_dev, n_in as u32)?,
            Kind::F32 => {
                kernels.f32_gemv(&gpu, &w_dev_f32.unwrap(), &x_dev, &mut y_dev, n_in as u32)?
            }
        }
        let y_gpu = y_dev.to_host_vec(&gpu.stream).expect("d2h");
        let gpu_dev = dev(&y_gpu);
        eprintln!(
            "{name} gemv vs f64 oracle (L1-normalized): cpu {:.3e} gpu {:.3e}",
            cpu_dev, gpu_dev
        );
        assert!(
            gpu_dev < 1e-5,
            "{name}: GPU diverges from oracle: {gpu_dev:.3e}"
        );
        Ok(())
    };

    // --- Q5_K (dtype 13): 176-byte super-blocks
    let mut w: Vec<u8> = Vec::with_capacity(n_out * nb as usize * 176);
    for r in 0..n_out {
        for b in 0..nb as usize {
            let seed = hash((r * 31 + b) as u32, 7);
            w.extend_from_slice(&scale_bits(seed).to_le_bytes()); // d
            w.extend_from_slice(&scale_bits(seed >> 8).to_le_bytes()); // dmin
            for k in 0..12 {
                w.push((hash((r * 131 + b * 17 + k) as u32, 11) % 256) as u8);
            }
            for k in 0..32 {
                w.push((hash((r * 137 + b * 19 + k) as u32, 13) % 256) as u8);
            }
            for k in 0..128 {
                w.push((hash((r * 139 + b * 23 + k) as u32, 37) % 256) as u8);
            }
        }
    }
    case("q5k", 13, &w, Kind::Q5K).expect("q5k case");

    // --- IQ4_XS (dtype 23): 136-byte blocks
    let mut w: Vec<u8> = Vec::with_capacity(n_out * nb as usize * 136);
    for r in 0..n_out {
        for b in 0..nb as usize {
            let seed = hash((r * 31 + b) as u32, 29);
            w.extend_from_slice(&scale_bits(seed).to_le_bytes()); // d
            w.extend_from_slice(&scale_bits(seed >> 8).to_le_bytes()); // scales_h
            for k in 0..4 {
                w.push((hash((r * 149 + b * 29 + k) as u32, 31) % 256) as u8);
            }
            for k in 0..128 {
                w.push((hash((r * 151 + b * 37 + k) as u32, 37) % 256) as u8);
            }
        }
    }
    case("iq4xs", 23, &w, Kind::IQ4XS).expect("iq4xs case");

    // --- BF16 (dtype 30): raw bf16 bit pairs (truncated f32)
    let mut w_bytes: Vec<u8> = Vec::with_capacity(n_out * n_in * 2);
    for i in 0..n_out * n_in {
        let v = ((hash(i as u32, 41) % 2000) as f32 / 1000.0) - 1.0;
        let bits = (v.to_bits() >> 16) as u16; // truncate, like f32_to_bf16
        w_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    case("bf16", 30, &w_bytes, Kind::BF16).expect("bf16 case");

    // --- F32 (dtype 0)
    let w_f32: Vec<f32> = (0..n_out * n_in)
        .map(|i| ((hash(i as u32, 43) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let w_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    case("f32", 0, &w_bytes, Kind::F32).expect("f32 case");

    eprintln!("PASS quantized_gemvs_match_cpu");
}
