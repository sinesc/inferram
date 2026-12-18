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

/// One GPU test at a time. Concurrent tests mean concurrent CUDA contexts on the
/// same device, and a cross-stream publication (`cuStreamWriteValue32` on the copy
/// stream) can then stall behind the other contexts long enough to exhaust a
/// spin-wait budget: the same tests pass deterministically when serialized. The
/// whole suite takes ~0.3 s, so serializing costs nothing.
fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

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

/// Scale-aware relative error: worst absolute deviation over the mean magnitude
/// of the reference. `max_rel_err` divides by `|ref|.max(1e-3)`, which is
/// meaningless for data spanning orders of magnitude with some outputs near
/// zero (exactly what silu(gate) * up produces).
fn norm_rel_err(cpu: &[f32], gpu: &[f32]) -> f32 {
    let scale = cpu.iter().map(|v| v.abs()).sum::<f32>() / cpu.len() as f32;
    let max_abs = cpu
        .iter()
        .zip(gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    max_abs / scale.max(1e-30)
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
    let _serial = gpu_test_lock();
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

    let _serial = gpu_test_lock();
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

    let _serial = gpu_test_lock();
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
            12 | 13 | 14 | 23 => {
                let bsz = match dtype {
                    12 => 144,
                    13 => 176,
                    14 => 210,
                    _ => 136,
                };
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
        Q4K,
        Q6K,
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
            Kind::Q4K => kernels.q4k_gemv(&gpu, &w_dev_u8, &x_dev, &mut y_dev, nb)?,
            Kind::Q6K => kernels.q6k_gemv(&gpu, &w_dev_u8, &x_dev, &mut y_dev, nb)?,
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

    // --- Q4_K (dtype 12): 144-byte super-blocks (d, dmin, scales[12], qs[128])
    let mut w: Vec<u8> = Vec::with_capacity(n_out * nb as usize * 144);
    for r in 0..n_out {
        for b in 0..nb as usize {
            let seed = hash((r * 31 + b) as u32, 43);
            w.extend_from_slice(&scale_bits(seed).to_le_bytes()); // d
            w.extend_from_slice(&scale_bits(seed >> 8).to_le_bytes()); // dmin
            for k in 0..12 {
                w.push((hash((r * 157 + b * 41 + k) as u32, 47) % 256) as u8);
            }
            for k in 0..128 {
                w.push((hash((r * 163 + b * 43 + k) as u32, 53) % 256) as u8);
            }
        }
    }
    case("q4k", 12, &w, Kind::Q4K).expect("q4k case");

    // --- Q6_K (dtype 14): 210-byte blocks (ql[128], qh[64], scales[16] i8, d)
    let mut w: Vec<u8> = Vec::with_capacity(n_out * nb as usize * 210);
    for r in 0..n_out {
        for b in 0..nb as usize {
            let seed = hash((r * 31 + b) as u32, 59);
            for k in 0..128 {
                w.push((hash((r * 167 + b * 47 + k) as u32, 61) % 256) as u8);
            }
            for k in 0..64 {
                w.push((hash((r * 173 + b * 53 + k) as u32, 67) % 256) as u8);
            }
            for k in 0..16 {
                w.push((hash((r * 179 + b * 59 + k) as u32, 71) % 256) as u8);
            }
            w.extend_from_slice(&scale_bits(seed).to_le_bytes()); // d @208
        }
    }
    case("q6k", 14, &w, Kind::Q6K).expect("q6k case");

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

#[test]
fn attention_dense_matches_cpu() {
    if skip_msg() {
        return;
    }
    use inferram::backend::cpu::kernels::{rms_norm_gamma, rope_text, rope_theta_scale, sigmoid};
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;
    use inferram::dequant::{fp16_to_fp32, fp32_to_fp16};

    // model attention geometry
    const HD: usize = 256;
    const NH: usize = 16;
    const NKV: usize = 2;
    const GROUP: usize = NH / NKV;
    const N_ROT: usize = 64;
    const CAP: usize = 64;
    const N_HIST: usize = 37; // pre-filled cache cells
    const POS: usize = N_HIST; // the token being appended
    const N_CELLS: usize = POS + 1;
    const EPS: f32 = 1e-5;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let rand = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((hash(i as u32, seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect()
    };

    let qg = rand(NH * 2 * HD, 101); // [q | gate] interleaved per head
    let kk = rand(NKV * HD, 202);
    let vv = rand(NKV * HD, 303);
    let q_norm = rand(HD, 404);
    let k_norm = rand(HD, 505);
    // pre-filled KV cache: random f16 values
    let mut kv_k: Vec<u16> = (0..CAP * NKV * HD)
        .map(|i| fp32_to_fp16(rand(1, 600 + (i % 7) as u32)[0] * ((i % 13) as f32 * 0.1 - 0.6)))
        .collect();
    let mut kv_v: Vec<u16> = (0..CAP * NKV * HD)
        .map(|i| fp32_to_fp16(rand(1, 700 + (i % 11) as u32)[0] * ((i % 9) as f32 * 0.1 - 0.4)))
        .collect();

    // ---- GPU path
    let mut qg_dev = DeviceBuffer::from_host(&gpu.stream, &qg).expect("h2d qg");
    let kk_dev = DeviceBuffer::from_host(&gpu.stream, &kk).expect("h2d kk");
    let vv_dev = DeviceBuffer::from_host(&gpu.stream, &vv).expect("h2d vv");
    let qn_dev = DeviceBuffer::from_host(&gpu.stream, &q_norm).expect("h2d qn");
    let kn_dev = DeviceBuffer::from_host(&gpu.stream, &k_norm).expect("h2d kn");
    let mut kn_out = DeviceBuffer::<f32>::zeroed(&gpu.stream, NKV * HD).expect("alloc kn");
    let mut kvk_dev = DeviceBuffer::from_host(&gpu.stream, &kv_k).expect("h2d kvk");
    let mut kvv_dev = DeviceBuffer::from_host(&gpu.stream, &kv_v).expect("h2d kvv");
    let mut out_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, NH * HD).expect("alloc out");

    let ts = rope_theta_scale(1e7, N_ROT);
    kernels
        .qk_prep(
            &gpu,
            &mut qg_dev,
            &kk_dev,
            &mut kn_out,
            &qn_dev,
            &kn_dev,
            POS as u32,
            ts,
            EPS,
            N_ROT as u32,
            NH as u32,
            NKV as u32,
        )
        .expect("qk_prep");
    kernels
        .kv_append(
            &gpu,
            &kn_out,
            &vv_dev,
            &mut kvk_dev,
            &mut kvv_dev,
            POS as u32,
            NKV as u32,
            HD as u32,
        )
        .expect("kv_append");
    let no_cells = DeviceBuffer::<u32>::zeroed(&gpu.stream, 0).expect("alloc empty");
    kernels
        .attend_dense(
            &gpu,
            &qg_dev,
            &kvk_dev,
            &kvv_dev,
            &no_cells,
            &mut out_dev,
            N_CELLS as u32,
            NH as u32,
            NKV as u32,
            GROUP as u32,
        )
        .expect("attend_dense");

    let qg_gpu = qg_dev.to_host_vec(&gpu.stream).expect("d2h qg");
    let kvk_gpu = kvk_dev.to_host_vec(&gpu.stream).expect("d2h kvk");
    let kvv_gpu = kvv_dev.to_host_vec(&gpu.stream).expect("d2h kvv");
    let out_gpu = out_dev.to_host_vec(&gpu.stream).expect("d2h out");

    // ---- CPU reference (mirrors attn_position + attn_attend_cells)
    // q: per-head norm + rope in place
    let mut q_cpu = qg.clone();
    let mut qt = vec![0.0f32; HD];
    let mut qh = vec![0.0f32; HD];
    for h in 0..NH {
        qt.copy_from_slice(&q_cpu[h * 2 * HD..h * 2 * HD + HD]);
        rms_norm_gamma(&qt, &q_norm, EPS, &mut qh);
        rope_text(&mut qh, POS, ts, N_ROT);
        q_cpu[h * 2 * HD..h * 2 * HD + HD].copy_from_slice(&qh);
    }
    // k: norm + rope, append f16
    let mut kn_cpu = vec![0.0f32; NKV * HD];
    for h in 0..NKV {
        rms_norm_gamma(
            &kk[h * HD..(h + 1) * HD],
            &k_norm,
            EPS,
            &mut kn_cpu[h * HD..(h + 1) * HD],
        );
        rope_text(&mut kn_cpu[h * HD..(h + 1) * HD], POS, ts, N_ROT);
    }
    let base = POS * NKV * HD;
    for h in 0..NKV {
        for i in 0..HD {
            kv_k[base + h * HD + i] = fp32_to_fp16(kn_cpu[h * HD + i]);
            kv_v[base + h * HD + i] = fp32_to_fp16(vv[h * HD + i]);
        }
    }
    // attend over cells 0..N_CELLS
    let kq_scale = 1.0 / (HD as f32).sqrt();
    let mut out_cpu = vec![0.0f32; NH * HD];
    let mut scores = vec![0.0f32; N_CELLS];
    for h in 0..NH {
        let kvh = h / GROUP;
        #[allow(clippy::needless_range_loop)] // c indexes both scores and the KV cache
        for c in 0..N_CELLS {
            let cb = c * NKV * HD + kvh * HD;
            let mut dot = 0.0f32;
            for i in 0..HD {
                dot += q_cpu[h * 2 * HD + i] * fp16_to_fp32(kv_k[cb + i]);
            }
            scores[c] = dot * kq_scale;
        }
        inferram::backend::cpu::kernels::softmax(&mut scores);
        for i in 0..HD {
            let mut acc = 0.0f32;
            #[allow(clippy::needless_range_loop)] // c indexes both scores and the KV cache
            for c in 0..N_CELLS {
                let cb = c * NKV * HD + kvh * HD;
                acc += scores[c] * fp16_to_fp32(kv_v[cb + i]);
            }
            let gate = q_cpu[h * 2 * HD + HD + i];
            out_cpu[h * HD + i] = acc * sigmoid(gate);
        }
    }

    // ---- compare
    // KV append must be bit-exact (both RNE f16)
    let kv_mismatch = (0..NKV * HD)
        .filter(|&i| kv_k[base + i] != kvk_gpu[base + i] || kv_v[base + i] != kvv_gpu[base + i])
        .count();
    assert_eq!(kv_mismatch, 0, "kv_append not bit-exact vs fp32_to_fp16");
    eprintln!(
        "kv_append: bit-exact vs fp32_to_fp16 ({nkvs} rows checked)",
        nkvs = NKV * HD
    );

    // qg after qk_prep: f32 pipeline, small tolerance (libdevice cos/sin/exp)
    let mut qg_dev_max = 0.0f32;
    for i in 0..qg.len() {
        let denom = q_cpu[i].abs().max(1e-3);
        qg_dev_max = qg_dev_max.max((qg_gpu[i] - q_cpu[i]).abs() / denom);
    }
    eprintln!("qk_prep qg max rel err: {qg_dev_max:.3e}");
    assert!(qg_dev_max < 1e-5, "qk_prep diverges: {qg_dev_max}");

    let mut out_max = 0.0f32;
    for i in 0..out_cpu.len() {
        let denom = out_cpu[i].abs().max(1e-3);
        out_max = out_max.max((out_gpu[i] - out_cpu[i]).abs() / denom);
    }
    eprintln!("attend_dense max rel err: {out_max:.3e}");
    assert!(out_max < 1e-4, "attend_dense diverges: {out_max}");

    // ---- selected-cell attention (the QSA path's indirection) --------------
    // (a) an identity list must reproduce the dense result bit for bit: the kernel
    // only changes which cache row a slot reads, never the arithmetic.
    let ident: Vec<u32> = (0..N_CELLS as u32).collect();
    let ident_dev = DeviceBuffer::<u32>::from_host(&gpu.stream, &ident).expect("upload ident");
    let mut out_ident = DeviceBuffer::<f32>::zeroed(&gpu.stream, NH * HD).expect("alloc");
    kernels
        .attend_dense(
            &gpu,
            &qg_dev,
            &kvk_dev,
            &kvv_dev,
            &ident_dev,
            &mut out_ident,
            N_CELLS as u32,
            NH as u32,
            NKV as u32,
            GROUP as u32,
        )
        .expect("attend ident");
    let out_ident = out_ident.to_host_vec(&gpu.stream).expect("d2h");
    let diffs = (0..out_gpu.len())
        .filter(|&i| out_ident[i].to_bits() != out_gpu[i].to_bits())
        .count();
    assert_eq!(diffs, 0, "identity cell list changed the dense output");
    eprintln!("attend_dense(identity cells): bit-identical to the dense run");

    // (b) a real subset (ascending, with holes, like cells_from_blocks returns)
    let sel: Vec<u32> = (0..N_CELLS as u32).filter(|&c| c % 3 != 1).collect();
    let sel_dev = DeviceBuffer::<u32>::from_host(&gpu.stream, &sel).expect("upload cells");
    let mut out_sel_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, NH * HD).expect("alloc");
    kernels
        .attend_dense(
            &gpu,
            &qg_dev,
            &kvk_dev,
            &kvv_dev,
            &sel_dev,
            &mut out_sel_dev,
            sel.len() as u32,
            NH as u32,
            NKV as u32,
            GROUP as u32,
        )
        .expect("attend sel");
    let out_sel_gpu = out_sel_dev.to_host_vec(&gpu.stream).expect("d2h");

    let mut scores_sel = vec![0.0f32; sel.len()];
    let mut out_sel_cpu = vec![0.0f32; NH * HD];
    for h in 0..NH {
        let kvh = h / GROUP;
        for (j, &cc) in sel.iter().enumerate() {
            let cb = cc as usize * NKV * HD + kvh * HD;
            let mut dot = 0.0f32;
            for i in 0..HD {
                dot += q_cpu[h * 2 * HD + i] * fp16_to_fp32(kv_k[cb + i]);
            }
            scores_sel[j] = dot * kq_scale;
        }
        inferram::backend::cpu::kernels::softmax(&mut scores_sel);
        for i in 0..HD {
            let mut acc = 0.0f32;
            for (j, &cc) in sel.iter().enumerate() {
                let cb = cc as usize * NKV * HD + kvh * HD;
                acc += scores_sel[j] * fp16_to_fp32(kv_v[cb + i]);
            }
            let gate = q_cpu[h * 2 * HD + HD + i];
            out_sel_cpu[h * HD + i] = acc * sigmoid(gate);
        }
    }
    let sel_max = max_rel_err(&out_sel_cpu, &out_sel_gpu);
    eprintln!("attend_dense(selected cells) max rel err: {sel_max:.3e}");
    assert!(
        sel_max < 1e-4,
        "selected-cell attention diverges: {sel_max}"
    );

    eprintln!("PASS attention_dense_matches_cpu");
}

#[test]
fn gdn_step_matches_cpu() {
    if skip_msg() {
        return;
    }
    use inferram::backend::cpu::kernels::softplus;
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    // model GDN geometry
    const ST: usize = 128;
    const KH: usize = 16;
    const VH: usize = 32;
    const CH: usize = 8192; // q 2048 | k 2048 | v 4096
    const KERN: usize = 4;
    const EPS: f32 = 1e-5;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let rand = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((hash(i as u32, seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect()
    };
    let max_rel = |cpu: &[f32], gpu: &[f32]| -> f32 {
        let mut m = 0.0f32;
        for (&g, &c) in gpu.iter().zip(cpu) {
            m = m.max((g - c).abs() / c.abs().max(1e-3));
        }
        m
    };

    // ---- 1. conv + silu
    let hist0: Vec<f32> = rand((KERN - 1) * CH, 11);
    let qkv = rand(CH, 22);
    let w = rand(KERN * CH, 33);
    let mut conv_cpu = vec![0.0f32; CH];
    for c in 0..CH {
        let mut acc = 0.0f32;
        for k in 0..KERN {
            let v = if k + 1 < KERN {
                hist0[k * CH + c]
            } else {
                qkv[c]
            };
            acc += w[k * CH + c] * v;
        }
        conv_cpu[c] = acc * (1.0 / (1.0 + (-acc).exp()));
    }
    let mut hist_dev = DeviceBuffer::from_host(&gpu.stream, &hist0).expect("h2d");
    let qkv_dev = DeviceBuffer::from_host(&gpu.stream, &qkv).expect("h2d");
    let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("h2d");
    let mut conv_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, CH).expect("alloc");
    kernels
        .gdn_conv(
            &gpu,
            &mut conv_dev,
            &mut hist_dev,
            &qkv_dev,
            &w_dev,
            CH as u32,
            KERN as u32,
        )
        .expect("gdn_conv");
    let conv_gpu = conv_dev.to_host_vec(&gpu.stream).expect("d2h");
    // conv output is O(1-4): judge by ABSOLUTE error (the |y|-relative metric
    // over-amplifies near-zero silu outputs; libdevice exp is ULP-level)
    let e_abs = conv_cpu
        .iter()
        .zip(&conv_gpu)
        .map(|(&c, &g)| (g - c).abs())
        .fold(0.0f32, f32::max);
    eprintln!("gdn_conv max abs err: {e_abs:.3e}");
    assert!(e_abs < 1e-5, "gdn_conv diverges: {e_abs}");

    // ---- 2. fused history shift must be an exact copy
    let hist_gpu = hist_dev.to_host_vec(&gpu.stream).expect("d2h");
    let mut hist_cpu = hist0.clone();
    hist_cpu.copy_within(CH..(KERN - 1) * CH, 0);
    hist_cpu[(KERN - 1) * CH - CH..(KERN - 1) * CH].copy_from_slice(&qkv);
    assert_eq!(hist_cpu, hist_gpu, "fused hist shift not exact");
    eprintln!("fused hist shift: exact");

    // ---- 3. beta / g
    let beta_raw = rand(VH, 44);
    let alpha_raw = rand(VH, 55);
    let dt_bias = rand(VH, 66);
    let ssm_a = rand(VH, 77);
    let mut beta_cpu = vec![0.0f32; VH];
    let mut g_cpu = vec![0.0f32; VH];
    for h in 0..VH {
        beta_cpu[h] = 1.0 / (1.0 + (-beta_raw[h]).exp());
        g_cpu[h] = softplus(alpha_raw[h] + dt_bias[h]) * ssm_a[h];
    }
    let br_dev = DeviceBuffer::from_host(&gpu.stream, &beta_raw).expect("h2d");
    let ar_dev = DeviceBuffer::from_host(&gpu.stream, &alpha_raw).expect("h2d");
    let db_dev = DeviceBuffer::from_host(&gpu.stream, &dt_bias).expect("h2d");
    let sa_dev = DeviceBuffer::from_host(&gpu.stream, &ssm_a).expect("h2d");
    let mut beta_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, VH).expect("alloc");
    let mut g_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, VH).expect("alloc");
    kernels
        .gdn_beta_g(
            &gpu,
            &br_dev,
            &ar_dev,
            &db_dev,
            &sa_dev,
            &mut beta_dev,
            &mut g_dev,
            VH as u32,
        )
        .expect("gdn_beta_g");
    let beta_gpu = beta_dev.to_host_vec(&gpu.stream).expect("d2h");
    let g_gpu = g_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&beta_cpu, &beta_gpu).max(max_rel(&g_cpu, &g_gpu));
    eprintln!("gdn_beta_g max rel err: {e:.3e}");
    assert!(e < 1e-6, "gdn_beta_g diverges: {e}");

    // ---- 4. recurrence (the core; same op order as the CPU, exp aside)
    let mut state_cpu: Vec<f32> = rand(VH * ST * ST, 88);
    let qn = rand(KH * ST, 99);
    let kn = rand(KH * ST, 111);
    let vv = rand(VH * ST, 122);
    let beta = beta_cpu.clone();
    let g = g_cpu.clone();
    let qscale = 1.0 / (ST as f32).sqrt();
    let mut out_cpu = vec![0.0f32; VH * ST];
    for h in 0..VH {
        let qh = &qn[(h % KH) * ST..(h % KH + 1) * ST];
        let kv_ = &kn[(h % KH) * ST..(h % KH + 1) * ST];
        let vh_ = &vv[h * ST..(h + 1) * ST];
        let s = &mut state_cpu[h * ST * ST..(h + 1) * ST * ST];
        let decay = g[h].exp();
        for v in s.iter_mut() {
            *v *= decay;
        }
        let mut d = [0.0f32; ST];
        for j in 0..ST {
            let row = &s[j * ST..(j + 1) * ST];
            let mut sk = 0.0f32;
            for i in 0..ST {
                sk += row[i] * kv_[i];
            }
            d[j] = (vh_[j] - sk) * beta[h];
        }
        for j in 0..ST {
            let row = &mut s[j * ST..(j + 1) * ST];
            for i in 0..ST {
                row[i] += kv_[i] * d[j];
            }
        }
        for j in 0..ST {
            let row = &s[j * ST..(j + 1) * ST];
            let mut o = 0.0f32;
            for i in 0..ST {
                o += row[i] * qh[i];
            }
            out_cpu[h * ST + j] = o * qscale;
        }
    }
    // NOTE: state_cpu was mutated by the reference loop above - upload a
    // pristine copy so the kernel applies exactly one step
    let state_init: Vec<f32> = rand(VH * ST * ST, 88);
    let mut state_dev = DeviceBuffer::from_host(&gpu.stream, &state_init).expect("h2d");
    let qn_dev = DeviceBuffer::from_host(&gpu.stream, &qn).expect("h2d");
    let kn_dev = DeviceBuffer::from_host(&gpu.stream, &kn).expect("h2d");
    let vv_dev = DeviceBuffer::from_host(&gpu.stream, &vv).expect("h2d");
    let beta_dev = DeviceBuffer::from_host(&gpu.stream, &beta).expect("h2d");
    let g_dev = DeviceBuffer::from_host(&gpu.stream, &g).expect("h2d");
    let mut out_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, VH * ST).expect("alloc");
    kernels
        .gdn_recurrence(
            &gpu,
            &mut state_dev,
            &qn_dev,
            &kn_dev,
            &vv_dev,
            &beta_dev,
            &g_dev,
            &mut out_dev,
            ST as u32,
            KH as u32,
            VH as u32,
        )
        .expect("gdn_recurrence");
    let out_gpu = out_dev.to_host_vec(&gpu.stream).expect("d2h");
    let state_gpu = state_dev.to_host_vec(&gpu.stream).expect("d2h");
    // absolute error: state/out magnitudes are O(10-50) and the only numeric
    // difference is exp(g) (libdevice vs glibc, ~1 ULP -> decay ~1e-7 rel);
    // the |y|-relative metric over-amplifies near-zero elements.
    let max_abs = |cpu: &[f32], gpu: &[f32]| -> f32 {
        cpu.iter()
            .zip(gpu)
            .map(|(&c, &g)| (g - c).abs())
            .fold(0.0f32, f32::max)
    };
    let e_out = max_abs(&out_cpu, &out_gpu);
    let e_state = max_abs(&state_cpu, &state_gpu);
    eprintln!("gdn_recurrence max abs err: out {e_out:.3e} state {e_state:.3e}");
    assert!(e_out < 1e-4 && e_state < 1e-4, "gdn_recurrence diverges");

    // ---- 5. sigmoid_mul (gated-norm tail)
    let x = rand(VH * ST, 133);
    let z = rand(VH * ST, 144);
    let mut x_cpu = x.clone();
    for (xi, &zi) in x_cpu.iter_mut().zip(&z) {
        *xi *= 1.0 / (1.0 + (-zi).exp());
    }
    let mut x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d");
    let z_dev = DeviceBuffer::from_host(&gpu.stream, &z).expect("h2d");
    kernels
        .sigmoid_mul(&gpu, &mut x_dev, &z_dev)
        .expect("sigmoid_mul");
    let x_gpu = x_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&x_cpu, &x_gpu);
    eprintln!("sigmoid_mul max rel err: {e:.3e}");
    assert!(e < 1e-6, "sigmoid_mul diverges: {e}");

    let _ = EPS;
    eprintln!("PASS gdn_step_matches_cpu");
}

#[test]
fn moe_step_matches_cpu() {
    if skip_msg() {
        return;
    }
    use inferram::backend::cpu::kernels::{softmax, topk_desc};
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    const N_EXP: usize = 256;
    const K: usize = 8;
    const N_EMBD: usize = 2048;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let rand = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((hash(i as u32, seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect()
    };

    // ---- 1. router softmax + top-k + renormalise
    let logits0 = rand(N_EXP, 11);
    let mut logits_cpu = logits0.clone();
    softmax(&mut logits_cpu);
    let sel_cpu = topk_desc(&logits_cpu, K);
    let wsum: f32 = sel_cpu.iter().map(|&i| logits_cpu[i]).sum();
    // clamp to the smallest representable f16 value, as the reference does
    #[allow(clippy::excessive_precision)]
    let denom = wsum.max(6.103515625e-5);
    let w_cpu: Vec<f32> = sel_cpu.iter().map(|&i| logits_cpu[i] / denom).collect();

    let mut logits_dev = DeviceBuffer::from_host(&gpu.stream, &logits0).expect("h2d");
    kernels
        .softmax_1d(&gpu, &mut logits_dev, N_EXP as u32)
        .expect("softmax");
    let logits_gpu = logits_dev.to_host_vec(&gpu.stream).expect("d2h");
    let mut sm_dev = 0.0f32;
    for i in 0..N_EXP {
        sm_dev = sm_dev.max((logits_gpu[i] - logits_cpu[i]).abs() / logits_cpu[i].abs().max(1e-6));
    }
    eprintln!("router softmax max rel err: {sm_dev:.3e}");
    assert!(sm_dev < 1e-5, "softmax diverges: {sm_dev}");

    let mut sel_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, K).expect("alloc");
    let mut w_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, K).expect("alloc");
    // P10d publication: the router reads the doorbell for each selected id, writes
    // the per-layer mask and the host-visible log entry, then releases the head.
    let doorbell = DeviceBuffer::<u32>::zeroed(&gpu.stream, N_EXP).expect("alloc doorbell");
    let mut mask = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).expect("alloc mask");
    let shared = inferram::backend::nvidia::device::MappedHost::zeroed(&gpu.ctx, 32)
        .expect("shared mapped host");
    kernels
        .moe_router_topk(
            &gpu,
            &logits_dev,
            &mut sel_dev,
            &mut w_dev,
            &doorbell,
            &mut mask,
            shared.dev_slice(16, 2 + K),
            shared.dev_slice(0, 1),
            0,
            1,
            N_EXP as u32,
            K as u32,
            N_EXP as u32,
        )
        .expect("topk");
    let sel_gpu = sel_dev.to_host_vec(&gpu.stream).expect("d2h");
    let w_gpu = w_dev.to_host_vec(&gpu.stream).expect("d2h");
    // nothing is resident, so every selected id must be reported missing, and the
    // host-visible log entry must be visible once the head word is (acquire load).
    // The host read is not stream-ordered, so wait for the kernel first.
    gpu.stream.synchronize().expect("sync");
    assert_eq!(
        shared.load(0),
        1,
        "router did not publish the log head to mapped host memory"
    );
    assert_eq!(shared.get(17), 0xFF, "expected every selected id missing");
    for (i, &id) in sel_gpu.iter().enumerate() {
        assert_eq!(
            shared.get(16 + 2 + i),
            id,
            "host log entry disagrees with sel at k={i}"
        );
    }
    assert_eq!(mask.to_host_vec(&gpu.stream).expect("d2h")[0], 0xFF);
    // now mark one selected expert resident: the router must clear its bit only
    {
        use inferram::backend::nvidia::cuda::sys as cb;
        let r = unsafe {
            cb::cuStreamWriteValue32_v2(
                gpu.copy_stream.cu_stream(),
                doorbell.cu_deviceptr() + sel_gpu[3] as u64 * 4,
                1,
                cb::CUstreamWriteValue_flags_enum_CU_STREAM_WRITE_VALUE_DEFAULT,
            )
        };
        assert_eq!(r, cb::cudaError_enum_CUDA_SUCCESS, "ring doorbell");
        let ev = gpu.copy_stream.record_event(None).expect("record");
        gpu.stream.wait(&ev).expect("wait");
    }
    kernels
        .moe_router_topk(
            &gpu,
            &logits_dev,
            &mut sel_dev,
            &mut w_dev,
            &doorbell,
            &mut mask,
            shared.dev_slice(16, 2 + K),
            shared.dev_slice(0, 1),
            0,
            2,
            N_EXP as u32,
            K as u32,
            N_EXP as u32,
        )
        .expect("topk again");
    gpu.stream.synchronize().expect("sync");
    assert_eq!(shared.load(0), 2, "second publication");
    assert_eq!(
        shared.get(17),
        0xFF & !(1 << 3),
        "the resident id must not be reported missing"
    );
    assert_eq!(
        sel_cpu.iter().map(|x| *x as u32).collect::<Vec<u32>>(),
        sel_gpu,
        "topk selection differs"
    );
    let mut w_dev_max = 0.0f32;
    for i in 0..K {
        w_dev_max = w_dev_max.max((w_gpu[i] - w_cpu[i]).abs() / w_cpu[i].abs().max(1e-6));
    }
    eprintln!("router topk sel exact, weights max rel err: {w_dev_max:.3e}");
    assert!(w_dev_max < 1e-5, "topk weights diverge: {w_dev_max}");

    // ---- 2. expert activation chain: silu(gate)*up
    let n_ff = 512;
    let gate = rand(n_ff, 22);
    let upv = rand(n_ff, 33);
    let mut act_cpu = gate.clone();
    for j in 0..n_ff {
        act_cpu[j] = act_cpu[j] * (1.0 / (1.0 + (-act_cpu[j]).exp())) * upv[j];
    }
    let mut gate_dev = DeviceBuffer::from_host(&gpu.stream, &gate).expect("h2d");
    let up_dev = DeviceBuffer::from_host(&gpu.stream, &upv).expect("h2d");
    kernels
        .silu_mul(&gpu, &mut gate_dev, &up_dev)
        .expect("silu_mul");
    let act_gpu = gate_dev.to_host_vec(&gpu.stream).expect("d2h");
    let mut e = 0.0f32;
    for j in 0..n_ff {
        e = e.max((act_gpu[j] - act_cpu[j]).abs() / act_cpu[j].abs().max(1e-3));
    }
    eprintln!("silu_mul max rel err: {e:.3e}");
    assert!(e < 1e-5, "silu_mul diverges: {e}");

    // ---- 3. weighted combine in top-k order (same op order as CPU => exact)
    let n_sel = 3;
    let contribs: Vec<f32> = rand(n_sel * N_EMBD, 44);
    let weights = vec![0.1f32, 0.3f32, 0.6f32];
    let mut out_cpu = vec![0.0f32; N_EMBD];
    for ei in 0..n_sel {
        for j in 0..N_EMBD {
            out_cpu[j] += contribs[ei * N_EMBD + j] * weights[ei];
        }
    }
    let c_dev = DeviceBuffer::from_host(&gpu.stream, &contribs).expect("h2d");
    let w2_dev = DeviceBuffer::from_host(&gpu.stream, &weights).expect("h2d");
    let mut o_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, N_EMBD).expect("alloc");
    kernels
        .weighted_add(
            &gpu,
            &mut o_dev,
            &c_dev,
            &w2_dev,
            n_sel as u32,
            N_EMBD as u32,
        )
        .expect("weighted_add");
    let o_gpu = o_dev.to_host_vec(&gpu.stream).expect("d2h");
    let mut e = 0.0f32;
    for j in 0..N_EMBD {
        e = e.max((o_gpu[j] - out_cpu[j]).abs() / out_cpu[j].abs().max(1e-3));
    }
    eprintln!("weighted_add max rel err: {e:.3e}");
    // not bit-exact: the device compiler contracts `acc += a*b` into FMA
    // (no intermediate product rounding) where host Rust does not - a
    // ~1-ULP-per-term difference, within the near-tie policy
    assert!(e < 1e-4, "weighted_add diverges: {e}");

    // ---- 4. shared-expert tail: dot -> sigmoid -> scaled add
    let mixed = rand(N_EMBD, 55);
    let shgate_raw = rand(N_EMBD, 66);
    let mut s_cpu = 0.0f32;
    for i in 0..N_EMBD {
        s_cpu += mixed[i] * shgate_raw[i];
    }
    let shgate_cpu = 1.0 / (1.0 + (-s_cpu).exp());
    let sh = rand(N_EMBD, 77);
    let mut out2_cpu = out_cpu.clone();
    for j in 0..N_EMBD {
        out2_cpu[j] += sh[j] * shgate_cpu;
    }
    let m_dev = DeviceBuffer::from_host(&gpu.stream, &mixed).expect("h2d");
    let sr_dev = DeviceBuffer::from_host(&gpu.stream, &shgate_raw).expect("h2d");
    let mut dot_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, 1).expect("alloc");
    kernels
        .vec_dot(&gpu, &m_dev, &sr_dev, &mut dot_dev, N_EMBD as u32)
        .expect("vec_dot");
    let dot_gpu = dot_dev.to_host_vec(&gpu.stream).expect("d2h")[0];
    let e = (dot_gpu - s_cpu).abs() / s_cpu.abs().max(1e-3);
    eprintln!("vec_dot max rel err: {e:.3e}");
    assert!(e < 1e-4, "vec_dot diverges: {e}");

    // feed the GPU dot through shared_add (sigmoid applied in-kernel)
    let sh_dev = DeviceBuffer::from_host(&gpu.stream, &sh).expect("h2d");
    kernels
        .shared_add(&gpu, &mut o_dev, &sh_dev, &dot_dev)
        .expect("shared_add");
    let out2_gpu = o_dev.to_host_vec(&gpu.stream).expect("d2h");
    // CPU: apply sigmoid to the GPU dot value for an apples-to-apples compare
    let shgate_gpu = 1.0 / (1.0 + (-dot_gpu).exp());
    let mut out2_ref = out_cpu.clone();
    for j in 0..N_EMBD {
        out2_ref[j] += sh[j] * shgate_gpu;
    }
    let mut e = 0.0f32;
    for j in 0..N_EMBD {
        e = e.max((out2_gpu[j] - out2_ref[j]).abs() / out2_ref[j].abs().max(1e-3));
    }
    eprintln!("shared_add max rel err: {e:.3e}");
    // FMA contraction on the device + the vec_dot delta propagating; within
    // the near-tie policy
    assert!(e < 1e-4, "shared_add diverges: {e}");

    eprintln!("PASS moe_step_matches_cpu");
}

#[test]
fn hc_step_matches_cpu() {
    if skip_msg() {
        return;
    }
    use inferram::backend::cpu::kernels::{matvec_q, rms_scale, sigmoid, silu};
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    const N: usize = 2048; // n_embd
    const HC: usize = 4; // hc_count
    const LR: usize = 256; // hc_low_rank
    const INV_HC: f32 = 0.25;
    const EPS: f32 = 1e-5;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let rand = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((hash(i as u32, seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect()
    };
    let max_rel = |cpu: &[f32], gpu: &[f32]| -> f32 {
        let mut m = 0.0f32;
        for (&g, &c) in gpu.iter().zip(cpu) {
            m = m.max((g - c).abs() / c.abs().max(1e-3));
        }
        m
    };

    // ---- 1. grouped norm (CPU sums squares in f64; kernel in f32)
    let res = rand(HC * N, 11);
    let gamma = rand(HC * N, 22);
    let mut xn_cpu = vec![0.0f32; HC * N];
    for c in 0..HC {
        let s = rms_scale(&res[c * N..(c + 1) * N], EPS);
        for e in 0..N {
            xn_cpu[c * N + e] = res[c * N + e] * s * gamma[c * N + e];
        }
    }
    let res_dev = DeviceBuffer::from_host(&gpu.stream, &res).expect("h2d");
    let gamma_dev = DeviceBuffer::from_host(&gpu.stream, &gamma).expect("h2d");
    let mut xn_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, HC * N).expect("alloc");
    kernels
        .hc_grouped_norm(
            &gpu,
            &res_dev,
            &gamma_dev,
            &mut xn_dev,
            N as u32,
            HC as u32,
            EPS,
        )
        .expect("hc_grouped_norm");
    let xn_gpu = xn_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&xn_cpu, &xn_gpu);
    eprintln!("hc_grouped_norm max rel err: {e:.3e}");
    assert!(e < 1e-5, "hc_grouped_norm diverges: {e}");

    // ---- 2. silu_scaled
    let x = rand(LR, 33);
    let mut x_cpu = x.clone();
    for v in x_cpu.iter_mut() {
        *v = silu(*v * INV_HC);
    }
    let mut x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d");
    kernels
        .silu_scaled(&gpu, &mut x_dev, INV_HC)
        .expect("silu_scaled");
    let x_gpu = x_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&x_cpu, &x_gpu);
    eprintln!("silu_scaled max rel err: {e:.3e}");
    assert!(e < 1e-6, "silu_scaled diverges: {e}");

    // ---- 3. q8_gemv_ptr on a column slice of a wider buffer
    //   synthetic hc_down_inject: 260 cols x 8192 elems, Q8_0 (34B blocks)
    let cols = 260usize;
    let col_elems = LR * 32; // 8192
    let nb = (col_elems / 32) as u32; // 256
    let col_bytes = col_elems / 32 * 34; // 8704
    let d_bits: u16 = 0x2400;
    let mut w: Vec<u8> = Vec::with_capacity(cols * col_bytes);
    for col in 0..cols {
        for b in 0..nb as usize {
            w.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..32 {
                let v = ((col as u32)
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
    let xn = rand(col_elems, 44);
    let mut y_cpu = vec![0.0f32; LR];
    matvec_q(8, &w[..LR * col_bytes], &xn, &mut y_cpu, col_elems, LR).expect("cpu down");
    let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("h2d");
    let xn_dev = DeviceBuffer::from_host(&gpu.stream, &xn).expect("h2d");
    // (a) down columns 0..256 via q8_gemv_ptr on the full buffer base
    let mut y_gpu = DeviceBuffer::<f32>::zeroed(&gpu.stream, LR).expect("alloc");
    kernels
        .q8_gemv_ptr(
            &gpu,
            w_dev.cu_deviceptr(),
            LR * col_bytes,
            &xn_dev,
            &mut y_gpu,
            nb,
        )
        .expect("q8_gemv_ptr down");
    let y_gpu_v = y_gpu.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&y_cpu, &y_gpu_v);
    eprintln!("q8_gemv_ptr down max rel err: {e:.3e}");
    assert!(e < 1e-4, "q8_gemv_ptr down diverges: {e}");

    // (b) inject columns 256..260 via an offset pointer (4 rows)
    let mut y_cpu_slice = vec![0.0f32; 4];
    matvec_q(
        8,
        &w[LR * col_bytes..(LR + 4) * col_bytes],
        &xn,
        &mut y_cpu_slice,
        col_elems,
        4,
    )
    .expect("cpu slice");
    let mut y_slice_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, 4).expect("alloc");
    kernels
        .q8_gemv_ptr(
            &gpu,
            w_dev.cu_deviceptr() + (LR as u64) * col_bytes as u64,
            (cols - LR) * col_bytes,
            &xn_dev,
            &mut y_slice_dev,
            nb,
        )
        .expect("q8_gemv_ptr slice");
    let y_slice_gpu = y_slice_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&y_cpu_slice, &y_slice_gpu);
    eprintln!("q8_gemv_ptr slice max rel err: {e:.3e}");
    assert!(e < 1e-4, "q8_gemv_ptr slice diverges: {e}");

    // ---- 4. hc_mix_mean
    let gate = rand(HC * N, 55);
    let mut mixed_cpu = vec![0.0f32; N];
    for e_i in 0..N {
        let mut s = 0.0f32;
        for c in 0..HC {
            s += xn[c * N + e_i] * sigmoid(gate[c * N + e_i]);
        }
        mixed_cpu[e_i] = s * INV_HC;
    }
    let xn2_dev = DeviceBuffer::from_host(&gpu.stream, &xn).expect("h2d");
    let gate_dev = DeviceBuffer::from_host(&gpu.stream, &gate).expect("h2d");
    let mut mixed_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, N).expect("alloc");
    kernels
        .hc_mix_mean(
            &gpu,
            &xn2_dev,
            &gate_dev,
            &mut mixed_dev,
            N as u32,
            HC as u32,
            INV_HC,
        )
        .expect("hc_mix_mean");
    let mixed_gpu = mixed_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&mixed_cpu, &mixed_gpu);
    eprintln!("hc_mix_mean max rel err: {e:.3e}");
    // libdevice sigmoid ULPs + possible FMA contraction of the mean's
    // mul-add; near-zero means amplify under the floor metric
    assert!(e < 1e-4, "hc_mix_mean diverges: {e}");

    // ---- 5. hc_combine (FMA contraction on device => small tolerance)
    let block_out = rand(N, 66);
    let inject = rand(HC, 77);
    let mut res2_cpu = res.clone();
    for c in 0..HC {
        let w_c = 2.0 * sigmoid(inject[c] * INV_HC);
        for e_i in 0..N {
            res2_cpu[c * N + e_i] += block_out[e_i] * w_c;
        }
    }
    let mut res2_dev = DeviceBuffer::from_host(&gpu.stream, &res).expect("h2d");
    let bo_dev = DeviceBuffer::from_host(&gpu.stream, &block_out).expect("h2d");
    let inj_dev = DeviceBuffer::from_host(&gpu.stream, &inject).expect("h2d");
    kernels
        .hc_combine(
            &gpu,
            &mut res2_dev,
            &bo_dev,
            &inj_dev,
            N as u32,
            HC as u32,
            INV_HC,
        )
        .expect("hc_combine");
    let res2_gpu = res2_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&res2_cpu, &res2_gpu);
    eprintln!("hc_combine max rel err: {e:.3e}");
    assert!(e < 1e-4, "hc_combine diverges: {e}");

    eprintln!("PASS hc_step_matches_cpu");
}

#[test]
fn embedding_ple_matches_cpu() {
    if skip_msg() {
        return;
    }
    use inferram::backend::cpu::kernels::{dequant_row, sigmoid};
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    const N: usize = 2048; // n_embd
    const HC: usize = 4; // hc_count
    const CH: usize = 8192; // hc_dim
    const HIST_ROWS: usize = 9; // (kern-1)*dil = 3*3
    const KERN: usize = 4;
    const DIL: usize = 3;
    const EPS: f32 = 1e-5;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let rand = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((hash(i as u32, seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect()
    };
    let max_rel = |cpu: &[f32], gpu: &[f32]| -> f32 {
        let mut m = 0.0f32;
        for (&g, &c) in gpu.iter().zip(cpu) {
            m = m.max((g - c).abs() / c.abs().max(1e-3));
        }
        m
    };

    // ---- 1. Q5_K row dequant (token embedding)
    let n_blocks = 8; // 2048 elements
    let mut w: Vec<u8> = Vec::with_capacity(n_blocks * 176);
    for b in 0..n_blocks {
        let seed = hash(b as u32, 7);
        // constrained scale bits: |d| < 2, no NaN/Inf
        w.extend_from_slice(&((seed % 0x3C00) as u16).to_le_bytes());
        w.extend_from_slice(&(((seed >> 8) % 0x3C00) as u16).to_le_bytes());
        for k in 0..12 {
            w.push((hash((b * 17 + k) as u32, 11) % 256) as u8);
        }
        for k in 0..32 {
            w.push((hash((b * 19 + k) as u32, 13) % 256) as u8);
        }
        for k in 0..128 {
            w.push((hash((b * 23 + k) as u32, 17) % 256) as u8);
        }
    }
    let mut y_cpu = vec![0.0f32; n_blocks * 256];
    dequant_row(13, &w, 0, &mut y_cpu).expect("cpu dequant_row");
    let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("h2d");
    let mut y_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, n_blocks * 256).expect("alloc");
    kernels
        .q5k_dequant_row(&gpu, &w_dev, &mut y_dev, 0, n_blocks as u32)
        .expect("q5k_dequant_row");
    let y_gpu = y_dev.to_host_vec(&gpu.stream).expect("d2h");
    // f16 conversions are exact on both sides -> expect bit-exact
    let mut e = 0.0f32;
    for i in 0..y_cpu.len() {
        e = e.max((y_gpu[i] - y_cpu[i]).abs());
    }
    eprintln!("q5k_dequant_row max abs err: {e:.3e}");
    assert!(e < 1e-6, "q5k_dequant_row diverges: {e}");

    // ---- 2. ple_gate
    let key = rand(HC * N, 22);
    let query = rand(HC * N, 33);
    let value = rand(N, 44);
    let inv_sqrt = 1.0 / (N as f32).sqrt();
    let mut gated_cpu = vec![0.0f32; HC * N];
    for c in 0..HC {
        let mut s = 0.0f32;
        for i in 0..N {
            s += key[c * N + i] * query[c * N + i];
        }
        s *= inv_sqrt;
        let mag = s.abs().max(1e-6).sqrt();
        let sgn = if s > 0.0 {
            1.0
        } else if s < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = sigmoid(sgn * mag);
        for i in 0..N {
            gated_cpu[c * N + i] = value[i] * gate;
        }
    }
    let k_dev = DeviceBuffer::from_host(&gpu.stream, &key).expect("h2d");
    let q_dev = DeviceBuffer::from_host(&gpu.stream, &query).expect("h2d");
    let v_dev = DeviceBuffer::from_host(&gpu.stream, &value).expect("h2d");
    let mut gated_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, HC * N).expect("alloc");
    kernels
        .ple_gate(
            &gpu,
            &k_dev,
            &q_dev,
            &v_dev,
            &mut gated_dev,
            N as u32,
            HC as u32,
            inv_sqrt,
        )
        .expect("ple_gate");
    let gated_gpu = gated_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e = max_rel(&gated_cpu, &gated_gpu);
    eprintln!("ple_gate max rel err: {e:.3e}");
    // sqrt/sigmoid ULPs (libdevice) + possible FMA in the dot
    assert!(e < 1e-4, "ple_gate diverges: {e}");

    // ---- 3. ple_conv (fused shift + inject)
    let gn = rand(CH, 55);
    let hist0 = rand(HIST_ROWS * CH, 66);
    let wconv = rand(KERN * CH, 77);
    let gated = rand(CH, 88);
    let res0 = rand(CH, 99);
    let mut conv_cpu = vec![0.0f32; CH];
    let mut res_cpu = res0.clone();
    for c in 0..CH {
        let mut acc = 0.0f32;
        for k in 0..KERN {
            let back = (KERN - 1 - k) * DIL;
            let v = if back == 0 {
                gn[c]
            } else {
                hist0[(HIST_ROWS - back) * CH + c]
            };
            acc += wconv[k * CH + c] * v;
        }
        conv_cpu[c] = acc * (1.0 / (1.0 + (-acc).exp()));
        res_cpu[c] += gated[c] + conv_cpu[c];
    }
    let mut hist_cpu = hist0.clone();
    hist_cpu.copy_within(CH..HIST_ROWS * CH, 0);
    hist_cpu[(HIST_ROWS - 1) * CH..HIST_ROWS * CH].copy_from_slice(&gn);

    let gn_dev = DeviceBuffer::from_host(&gpu.stream, &gn).expect("h2d");
    let mut hist_dev = DeviceBuffer::from_host(&gpu.stream, &hist0).expect("h2d");
    let wc_dev = DeviceBuffer::from_host(&gpu.stream, &wconv).expect("h2d");
    let mut co_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, CH).expect("alloc");
    let mut res_dev = DeviceBuffer::from_host(&gpu.stream, &res0).expect("h2d");
    let gd_dev = DeviceBuffer::from_host(&gpu.stream, &gated).expect("h2d");
    kernels
        .ple_conv(
            &gpu,
            &gn_dev,
            &mut hist_dev,
            &wc_dev,
            &mut co_dev,
            &mut res_dev,
            &gd_dev,
            CH as u32,
            HIST_ROWS as u32,
            DIL as u32,
            KERN as u32,
        )
        .expect("ple_conv");
    let co_gpu = co_dev.to_host_vec(&gpu.stream).expect("d2h");
    let res_gpu = res_dev.to_host_vec(&gpu.stream).expect("d2h");
    let hist_gpu = hist_dev.to_host_vec(&gpu.stream).expect("d2h");
    let e_co = max_rel(&conv_cpu, &co_gpu);
    let e_res = max_rel(&res_cpu, &res_gpu);
    eprintln!("ple_conv max rel err: conv {e_co:.3e} res {e_res:.3e}");
    assert!(e_co < 1e-4 && e_res < 1e-4, "ple_conv diverges");
    // history shift must be an exact copy
    let mut hist_mismatch = 0;
    for i in 0..hist_cpu.len() {
        if hist_cpu[i] != hist_gpu[i] {
            hist_mismatch += 1;
        }
    }
    assert_eq!(hist_mismatch, 0, "ple_conv history shift not exact");
    eprintln!("ple_conv history shift: exact");

    let _ = EPS;
    eprintln!("PASS embedding_ple_matches_cpu");
}

#[test]
fn moe_gateup_silu_q4k_matches_reference() {
    if skip_msg() {
        return;
    }
    // Fixed geometry for qwen4exp: n_embd = 2048 (8 Q4_K super-blocks per
    // row), n_ff_exp = 512 output rows per expert, 8 experts.
    const NEXP: usize = 8;
    const ROWS: usize = 512;
    const NIN: usize = 2048;
    const SB: usize = NIN / 256; // 8 super-blocks per row
    const BLOB: usize = ROWS * SB * 144;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");

    // splitmix-style hash for reproducible pseudo-random bytes / values
    let hash = |mut x: u64| -> u64 {
        x = x.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };

    // Random Q4_K blobs with distinct data per expert/slot. Force the f16
    // scale fields (d, dmin) to 1.0 so random bits cannot produce NaN/Inf.
    let mut gate_dev = Vec::new();
    let mut up_dev = Vec::new();
    for e in 0..NEXP {
        for which in [0u64, 1] {
            let seed = (e as u64) * 2 + which;
            let mut blob = vec![0u8; BLOB];
            for (i, b) in blob.iter_mut().enumerate() {
                *b = (hash((i as u64) ^ (seed << 40)) & 0xFF) as u8;
            }
            for sb in 0..(ROWS * SB) {
                let o = sb * 144;
                blob[o] = 0x00;
                blob[o + 1] = 0x3C; // d = f16 1.0 (LE)
                blob[o + 2] = 0x00;
                blob[o + 3] = 0x3C; // dmin = f16 1.0 (LE)
            }
            let dev = DeviceBuffer::from_host(&gpu.stream, &blob).expect("h2d blob");
            if which == 0 {
                gate_dev.push(dev);
            } else {
                up_dev.push(dev);
            }
        }
    }

    // Slot table for layer 0, indexed by expert id (down is unused by this
    // kernel). `sel` is a permutation of the ids, so a kernel that assumed
    // "selection position == expert id" would produce the wrong output: this is
    // the indirection the slab design depends on.
    let mut table_vals: Vec<u64> = Vec::with_capacity(NEXP * 3);
    for e in 0..NEXP {
        table_vals.push(gate_dev[e].cu_deviceptr());
        table_vals.push(up_dev[e].cu_deviceptr());
        table_vals.push(0);
    }
    let table = DeviceBuffer::from_host(&gpu.stream, &table_vals).expect("h2d table");
    let sel_ids: Vec<u32> = vec![5, 2, 7, 0, 4, 1, 6, 3];
    let sel = DeviceBuffer::from_host(&gpu.stream, &sel_ids).expect("h2d sel");

    let x: Vec<f32> = (0..NIN)
        .map(|i| (hash((i as u64) ^ 0x5151) % 2000) as f32 / 1000.0 - 1.0)
        .collect();
    let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d x");

    let mut act = DeviceBuffer::<f32>::zeroed(&gpu.stream, NEXP * ROWS).expect("alloc act");
    kernels
        .moe_gateup_silu_q4k(&gpu, &table, &sel, 0, NEXP as u32, &x_dev, &mut act)
        .expect("gateup");
    let act_gpu = act.to_host_vec(&gpu.stream).expect("d2h act");

    // Reference: per-expert q4k_gemv (exact same dequant), then host silu(g)*u.
    // The fused kernel writes `act[selection_position * ROWS + row]` for the expert
    // that `sel[selection_position]` names.
    let mut act_ref = vec![0.0f32; NEXP * ROWS];
    for p in 0..NEXP {
        let e = sel_ids[p] as usize;
        let mut g = DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS).expect("alloc g");
        let mut u = DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS).expect("alloc u");
        kernels
            .q4k_gemv(&gpu, &gate_dev[e], &x_dev, &mut g, SB as u32)
            .expect("ref gate");
        kernels
            .q4k_gemv(&gpu, &up_dev[e], &x_dev, &mut u, SB as u32)
            .expect("ref up");
        let g_ref = g.to_host_vec(&gpu.stream).expect("d2h g");
        let u_ref = u.to_host_vec(&gpu.stream).expect("d2h u");
        for r in 0..ROWS {
            let gv = g_ref[r];
            act_ref[p * ROWS + r] = gv * (1.0 / (1.0 + (-gv).exp())) * u_ref[r];
        }
    }

    let err = norm_rel_err(&act_ref, &act_gpu);
    eprintln!("moe_gateup_silu_q4k norm rel err vs q4k_gemv reference: {err:.3e}");
    assert!(err < 1e-4, "fused gateup+silu diverges: {err}");
    eprintln!("PASS moe_gateup_silu_q4k_matches_reference");
}

/// QSA indexer kernels vs the CPU reference: block pooling, block scoring, and the
/// cell selection that consumes them. The selection agreement is the point - a
/// different cell set changes the attention output and can change a sampled token -
/// so this compares `qsa_select::cells_from_blocks` on device-computed scores against
/// `cpu::model::qsa_score_and_select` on the same data.
#[test]
fn qsa_indexer_matches_cpu() {
    if skip_msg() {
        return;
    }
    use inferram::backend::cpu::kernels::{rms_norm_gamma, rope_text};
    use inferram::backend::cpu::model::{qsa_pool_block, qsa_score_and_select};
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;
    use inferram::backend::nvidia::session::n_blocks;
    use inferram::backend::qsa_select::cells_from_blocks;

    const DIM: usize = 128;
    const NH: usize = 4;
    const R: usize = 4;
    const N_ROT: usize = 64;
    // 16 full blocks plus a 3-cell tail, so both pooling paths are exercised
    const N_POS: usize = 67;
    const WIDTH: usize = 20;
    const EPS: f32 = 1e-6;
    const TS: f32 = 0.001f32;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let rand = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((hash(i as u32, seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect()
    };

    let keys = rand(N_POS * DIM, 4711);
    let k_norm = {
        let mut v = rand(DIM, 4712);
        for x in v.iter_mut() {
            *x = 0.5 + x.abs();
        }
        v
    };
    let q_raw = rand(NH * DIM, 4713);
    let q_norm = {
        let mut v = rand(DIM, 4714);
        for x in v.iter_mut() {
            *x = 0.5 + x.abs();
        }
        v
    };

    // ---- host reference: query prep + pooled blocks ------------------------
    let mut q_idx = vec![0.0f32; NH * DIM];
    for h in 0..NH {
        let mut t = vec![0.0f32; DIM];
        rms_norm_gamma(&q_raw[h * DIM..(h + 1) * DIM], &q_norm, EPS, &mut t);
        rope_text(&mut t, N_POS - 1, TS, N_ROT);
        q_idx[h * DIM..(h + 1) * DIM].copy_from_slice(&t);
    }
    let n_full = N_POS / R;
    let nb = n_blocks(N_POS, R);
    let mut blocks = vec![0.0f32; nb * DIM];
    for blk in 0..n_full {
        qsa_pool_block(
            &keys,
            blk * R,
            (blk + 1) * R,
            &k_norm,
            &mut blocks[blk * DIM..(blk + 1) * DIM],
            EPS,
            TS,
            N_ROT,
        );
    }
    // the tail block's own row (slot n_full), as the device path writes it
    qsa_pool_block(
        &keys,
        n_full * R,
        N_POS,
        &k_norm,
        &mut blocks[n_full * DIM..(n_full + 1) * DIM],
        EPS,
        TS,
        N_ROT,
    );

    // ---- device: pool every block into its row ----------------------------
    let keys_dev = DeviceBuffer::<f32>::from_host(&gpu.stream, &keys).expect("upload keys");
    let knorm_dev = DeviceBuffer::<f32>::from_host(&gpu.stream, &k_norm).expect("upload kn");
    let blocks_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, nb * DIM).expect("alloc blocks");
    for blk in 0..nb {
        let start = blk * R;
        let end = ((blk + 1) * R).min(N_POS);
        kernels
            .indexer_pool(
                &gpu,
                &keys_dev,
                &knorm_dev,
                blocks_dev.cu_deviceptr() + (blk * DIM * 4) as u64,
                DIM,
                start as u32,
                end as u32,
                DIM as u32,
                EPS,
                TS,
                N_ROT as u32,
                start as u32,
            )
            .expect("indexer_pool");
    }
    let blocks_gpu = blocks_dev.to_host_vec(&gpu.stream).expect("d2h blocks");
    let pool_err = max_rel_err(&blocks, &blocks_gpu);
    let pool_abs = blocks
        .iter()
        .zip(&blocks_gpu)
        .fold(0.0f32, |m, (&c, &g)| m.max((c - g).abs()));
    eprintln!("indexer_pool max rel err: {pool_err:.3e} | max abs err: {pool_abs:.3e}");
    // the pooled row is unit-scaled before rope, so absolute error is the honest
    // measure: relative error inflates where the rotation cancels
    assert!(pool_abs < 1e-5, "indexer_pool diverges (abs): {pool_abs}");
    assert!(pool_err < 1e-4, "indexer_pool diverges (rel): {pool_err}");

    // ---- device: score the blocks -----------------------------------------
    let q_dev = DeviceBuffer::<f32>::from_host(&gpu.stream, &q_idx).expect("upload q");
    let mut scores_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, nb).expect("alloc scores");
    kernels
        .indexer_score(
            &gpu,
            blocks_dev.cu_deviceptr(),
            blocks_dev.len(),
            &q_dev,
            &mut scores_dev,
            nb as u32,
            NH as u32,
            DIM as u32,
        )
        .expect("indexer_score");
    let scores_gpu = scores_dev.to_host_vec(&gpu.stream).expect("d2h scores");

    // host scores, the reference way: relu(dot) summed over heads, tail biased
    let score_of = |bk: &[f32]| -> f32 {
        let mut acc = 0.0f32;
        for h in 0..NH {
            let mut dot = 0.0f32;
            for i in 0..DIM {
                dot += q_idx[h * DIM + i] * bk[i];
            }
            acc += dot.max(0.0);
        }
        acc
    };
    let mut scores_host = vec![0.0f32; nb];
    for blk in 0..nb {
        scores_host[blk] = score_of(&blocks[blk * DIM..(blk + 1) * DIM]);
    }
    let score_err = max_rel_err(&scores_host, &scores_gpu);
    eprintln!("indexer_score max rel err: {score_err:.3e}");
    assert!(score_err < 1e-4, "indexer_score diverges: {score_err}");
    // the order scores are consumed in must survive the rounding differences
    let ord_host = order_desc(&scores_host);
    let ord_gpu = order_desc(&scores_gpu);
    assert_eq!(
        ord_host, ord_gpu,
        "score ranking changed between host and device"
    );

    // ---- selection agreement ----------------------------------------------
    // the CPU reference selects from raw keys + blocks + query, with its own tail
    // pooling and the +1e9 bias
    let sel_cpu = qsa_score_and_select(
        &keys, &blocks, &q_idx, &k_norm, NH, DIM, R, N_POS, WIDTH, EPS, TS, N_ROT,
    );
    let mut biased = scores_gpu.clone();
    if !N_POS.is_multiple_of(R) {
        biased[nb - 1] += 1e9f32;
    }
    let sel_from_device_scores = cells_from_blocks(&biased, R, N_POS, WIDTH);
    let sel_from_host_scores = cells_from_blocks(
        &{
            let mut b = scores_host.clone();
            if !N_POS.is_multiple_of(R) {
                b[nb - 1] += 1e9f32;
            }
            b
        },
        R,
        N_POS,
        WIDTH,
    );
    assert_eq!(
        sel_from_host_scores, sel_cpu,
        "cells_from_blocks disagrees with the CPU reference"
    );
    assert_eq!(
        sel_from_device_scores, sel_cpu,
        "device scores select a different cell set (tie? check margins)"
    );
    assert_eq!(sel_cpu.len(), WIDTH);
    assert!(sel_cpu.windows(2).all(|w| w[0] < w[1]));
    // the tail cells are always in (the +1e9 bias)
    for c in n_full * R..N_POS {
        assert!(sel_cpu.contains(&(c as u32)), "tail cell {c} missing");
    }
    eprintln!("qsa selection: {WIDTH} cells over {N_POS} positions match the CPU reference");
    eprintln!("PASS qsa_indexer_matches_cpu");
}

/// Indices sorted by (value desc, index asc): the order selection consumes.
fn order_desc(v: &[f32]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..v.len()).collect();
    o.sort_by(|&a, &b| {
        v[b].partial_cmp(&v[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .cmp(&a.cmp(&b))
    });
    o
}

// ---- P10b capability spikes ---------------------------------------------------
//
// These answer, before any of P10c..P10e is built, whether the mechanisms the plan
// depends on actually work here (dev/plans/expert-slot-graphs-plan.md). Codegen is
// already confirmed by reading the PTX: `spike_wait` lowers to
// `ld.acquire.gpu.b32` inside a loop with `nanosleep.u32` and both exits intact.
// What is left to prove is runtime behaviour: cross-stream visibility, the bounded
// escape, stream memops support, and graph replay fidelity.

/// Stream memops support, i.e. whether a copy-engine write-value can ring the
/// doorbell without the host waiting on an event. Queries enumerator 95
/// (`..._CAN_USE_STREAM_MEM_OPS_V2`, CUDA 12+): the bindings only carry the V1
/// enumerator 92, which is deprecated and reports 0 regardless of support.
fn stream_memops_attr() -> (i32, i32) {
    use inferram::backend::nvidia::cuda::sys as cb;
    let q = |n: u32| {
        let mut v = 0i32;
        unsafe {
            cb::cuDeviceGetAttribute(
                &mut v, n, // CUdevice_attribute is a u32 alias in these bindings
                0,
            )
        };
        v
    };
    (q(92), q(95))
}

fn q8_inputs(n_out: usize, n_in: usize) -> (Vec<u8>, Vec<f32>) {
    let nb = n_in / 32;
    let d_bits: u16 = 0x2400; // f16 2^-6
    let mut w = Vec::with_capacity(n_out * nb * 34);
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
                w.push(((v / 0.015625).round().clamp(-127.0, 127.0) as i8) as u8);
            }
        }
    }
    let x: Vec<f32> = (0..n_in)
        .map(|i| ((i * 2654435761) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    (w, x)
}

#[test]
fn spike_wait_observes_cross_stream_publication() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    eprintln!(
        "device {} | CAN_USE_STREAM_MEM_OPS (v1 deprecated, v2) = {:?}",
        gpu.device_name,
        stream_memops_attr()
    );
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let flag = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).expect("alloc flag");
    let mut status = DeviceBuffer::<u32>::zeroed(&gpu.stream, 8).expect("alloc status");

    // The compute stream is now blocked on a value that only another stream can
    // supply. Tests are serialized (one CUDA context at a time) so the publication
    // cannot stall behind another context's kernels; the expiry path has its own
    // test with a tiny budget.
    kernels
        .spike_wait(&gpu, &flag, &mut status, 1_000_000)
        .expect("launch wait");
    // Publish with a stream write-value rather than an async H2D: the doorbell needs
    // no host storage at all, and an async copy from a stack local would be a
    // dangling source the moment the block ends (which is exactly what this test
    // caught when the compute stream stopped being the legacy default one).
    use inferram::backend::nvidia::cuda::sys as cb;
    let r = unsafe {
        cb::cuStreamWriteValue32_v2(
            gpu.copy_stream.cu_stream(),
            flag.cu_deviceptr(),
            1,
            cb::CUstreamWriteValue_flags_enum_CU_STREAM_WRITE_VALUE_DEFAULT,
        )
    };
    assert_eq!(r, cb::cudaError_enum_CUDA_SUCCESS, "publish write-value");

    let s = status.to_host_vec(&gpu.stream).expect("d2h status");
    assert!(
        s.iter().all(|&x| x == 1),
        "waiter never observed the publication: {s:?}"
    );
    eprintln!("PASS spike_wait_observes_cross_stream_publication");
}

#[test]
fn spike_wait_budget_escapes_when_nothing_publishes() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;
    use std::time::Instant;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let flag = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).expect("alloc flag");
    let mut status = DeviceBuffer::<u32>::zeroed(&gpu.stream, 8).expect("alloc status");

    let t0 = Instant::now();
    kernels
        .spike_wait(&gpu, &flag, &mut status, 400)
        .expect("launch wait");
    let s = status.to_host_vec(&gpu.stream).expect("d2h status");
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!(
        s.iter().all(|&x| x == 0),
        "expected every waiter to take the escape path: {s:?}"
    );
    // 400 * 200 ns is 80 us of spinning; anything much larger means the backoff or
    // the bound is not doing what the PTX says it does
    assert!(
        ms < 500.0,
        "escape took {ms:.1} ms, expected well under a ms"
    );
    eprintln!("PASS spike_wait_budget_escapes ({ms:.2} ms)");
}

#[test]
fn stream_write_value_rings_a_doorbell_a_kernel_can_see() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::sys as cb;
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let flag = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).expect("alloc flag");
    let mut out = DeviceBuffer::<u32>::zeroed(&gpu.stream, 4).expect("alloc out");

    let r = unsafe {
        cb::cuStreamWriteValue32_v2(
            gpu.copy_stream.cu_stream(),
            flag.cu_deviceptr(),
            7,
            cb::CUstreamWriteValue_flags_enum_CU_STREAM_WRITE_VALUE_DEFAULT,
        )
    };
    if r != cb::cudaError_enum_CUDA_SUCCESS {
        eprintln!(
            "SKIP stream_write_value: driver returned {r} on {}",
            gpu.device_name
        );
        return;
    }
    // order the compute stream behind the copy stream's write, then read
    let ev = gpu.copy_stream.record_event(None).expect("record");
    gpu.stream.wait(&ev).expect("wait");
    kernels
        .spike_read(&gpu, &flag, &mut out)
        .expect("launch spike_read");
    let v = out.to_host_vec(&gpu.stream).expect("d2h");
    assert!(v.iter().all(|&x| x == 7), "write-value not visible: {v:?}");
    eprintln!("PASS stream_write_value_rings_a_doorbell_a_kernel_can_see");
}

/// P10d: mapped pinned host memory is shared state between the kernel and the
/// decode thread with matching atomics - the device publishes an entry with a
/// system release store and the host acquires it, and the host's word is visible
/// to a kernel without any copy or stream operation.
#[test]
fn mapped_host_memory_carries_publications_both_ways() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::{Gpu, MappedHost};
    use inferram::backend::nvidia::kernels::NvKernels;
    use std::time::Instant;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let sh = MappedHost::zeroed(&gpu.ctx, 16).expect("mapped host");
    kernels
        .spike_sys_write(&gpu, sh.dev_slice(8, 2), sh.dev_slice(4, 1), 42)
        .expect("launch sys write");
    // the host must observe the head with an acquire load and then see the payload
    let t0 = Instant::now();
    while sh.load(4) == 0 {
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "kernel publication never became visible to the host"
        );
        std::hint::spin_loop();
    }
    assert_eq!(sh.get(8), 42);
    assert_eq!(sh.get(9), 43);

    // host -> device: the word the host stores is what the kernel acquires
    sh.store(5, 7);
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    let mut out = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).expect("alloc out");
    kernels
        .spike_sys_read(&gpu, sh.dev_slice(5, 1), &mut out)
        .expect("launch sys read");
    assert_eq!(
        out.to_host_vec(&gpu.stream).expect("d2h")[0],
        7,
        "kernel did not see the host's word"
    );
    eprintln!("PASS mapped_host_memory_carries_publications_both_ways");
}

/// P10d: `moe_wait`'s four exits. The fast path (router says nothing missing)
/// returns without touching the doorbell; the slow path spins until every missing
/// doorbell is rung by a *copy-stream* write (the publication path), and escapes
/// both when the budget runs out and when the host raises the stop flag in mapped
/// memory.
#[test]
fn moe_wait_exits() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::{Gpu, MappedHost};
    use inferram::backend::nvidia::kernels::NvKernels;
    use std::time::Instant;

    const NEXP: usize = 16;
    const K: usize = 8;
    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let doorbell = DeviceBuffer::<u32>::zeroed(&gpu.stream, NEXP).expect("doorbell");
    let sel_ids: Vec<u32> = vec![5, 2, 7, 0, 4, 1, 6, 3];
    let sel = DeviceBuffer::from_host(&gpu.stream, &sel_ids).expect("sel");
    let sh = MappedHost::zeroed(&gpu.ctx, 8).expect("mapped host");
    let mut status = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).expect("status");
    let masks = [
        DeviceBuffer::from_host(&gpu.stream, &[0u32]).expect("mask"),
        DeviceBuffer::from_host(&gpu.stream, &[0b101u32]).expect("mask"),
        DeviceBuffer::from_host(&gpu.stream, &[0b1u32]).expect("mask"),
    ];

    // 1. fast path: the router saw everything resident
    sh.store(0, 0);
    kernels
        .moe_wait(
            &gpu,
            &doorbell,
            &masks[0],
            &sel,
            sh.dev_slice(0, 1),
            &mut status,
            0,
            NEXP as u32,
            K as u32,
            8_000_000,
        )
        .expect("launch moe_wait");
    assert_eq!(status.to_host_vec(&gpu.stream).expect("d2h")[0], 1);

    // 2. slow path, then publish from the copy stream while the kernel spins
    sh.store(0, 0);
    kernels
        .moe_wait(
            &gpu,
            &doorbell,
            &masks[1],
            &sel,
            sh.dev_slice(0, 1),
            &mut status,
            0,
            NEXP as u32,
            K as u32,
            8_000_000,
        )
        .expect("launch moe_wait");
    std::thread::sleep(std::time::Duration::from_millis(5));
    {
        use inferram::backend::nvidia::cuda::sys as cb;
        for &k in &[0usize, 2] {
            let r = unsafe {
                cb::cuStreamWriteValue32_v2(
                    gpu.copy_stream.cu_stream(),
                    doorbell.cu_deviceptr() + sel_ids[k] as u64 * 4,
                    1,
                    cb::CUstreamWriteValue_flags_enum_CU_STREAM_WRITE_VALUE_DEFAULT,
                )
            };
            assert_eq!(r, cb::cudaError_enum_CUDA_SUCCESS);
        }
    }
    let t0 = Instant::now();
    assert_eq!(
        status.to_host_vec(&gpu.stream).expect("d2h")[0],
        1,
        "moe_wait did not proceed after the doorbells were rung"
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0, "wake took too long");
    // reset the doorbell words for the remaining checks
    for &k in &[0usize, 2] {
        inferram::backend::nvidia::uploader::write_u32(
            &gpu.copy_stream,
            doorbell.cu_deviceptr() + sel_ids[k] as u64 * 4,
            0,
        )
        .expect("clear doorbell");
    }
    gpu.copy_stream.synchronize().expect("sync");

    // 3. budget escape: nothing publishes
    sh.store(0, 0);
    kernels
        .moe_wait(
            &gpu,
            &doorbell,
            &masks[2],
            &sel,
            sh.dev_slice(0, 1),
            &mut status,
            0,
            NEXP as u32,
            K as u32,
            400,
        )
        .expect("launch moe_wait");
    assert_eq!(status.to_host_vec(&gpu.stream).expect("d2h")[0], 0);

    // 4. cooperative stop: host writes the mapped stop word while the kernel spins
    sh.store(0, 0);
    kernels
        .moe_wait(
            &gpu,
            &doorbell,
            &masks[2],
            &sel,
            sh.dev_slice(0, 1),
            &mut status,
            0,
            NEXP as u32,
            K as u32,
            8_000_000,
        )
        .expect("launch moe_wait");
    std::thread::sleep(std::time::Duration::from_millis(5));
    sh.store(0, 1);
    assert_eq!(
        status.to_host_vec(&gpu.stream).expect("d2h")[0],
        2,
        "moe_wait did not observe the host's stop flag"
    );
    eprintln!("PASS moe_wait_exits");
}

#[test]
fn graph_capture_replays_bit_exact() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::sys as cb;
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let (n_out, n_in) = (64usize, 2048usize);
    let (w, x) = q8_inputs(n_out, n_in);
    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("h2d w");
    let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d x");
    let mut y_eager = DeviceBuffer::<f32>::zeroed(&gpu.stream, n_out).expect("alloc y1");
    let mut y_graph = DeviceBuffer::<f32>::zeroed(&gpu.stream, n_out).expect("alloc y2");

    kernels
        .q8_gemv(&gpu, &w_dev, &x_dev, &mut y_eager, (n_in / 32) as u32)
        .expect("eager launch");
    let eager = y_eager.to_host_vec(&gpu.stream).expect("d2h eager");

    // capture exactly the same launch the eager path performed
    let cs = gpu.stream.cu_stream();
    let r = unsafe {
        cb::cuStreamBeginCapture_v2(
            cs,
            cb::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    };
    assert_eq!(r, cb::cudaError_enum_CUDA_SUCCESS, "begin capture");
    let launched = kernels.q8_gemv(&gpu, &w_dev, &x_dev, &mut y_graph, (n_in / 32) as u32);
    let mut graph: cb::CUgraph = std::ptr::null_mut();
    let re = unsafe { cb::cuStreamEndCapture(cs, &mut graph) };
    assert_eq!(re, cb::cudaError_enum_CUDA_SUCCESS, "end capture");
    launched.expect("launch while capturing");

    let mut exec: cb::CUgraphExec = std::ptr::null_mut();
    let ri = unsafe { cb::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
    assert_eq!(ri, cb::cudaError_enum_CUDA_SUCCESS, "instantiate");
    let ru = unsafe { cb::cuGraphUpload(exec, cs) };
    assert_eq!(ru, cb::cudaError_enum_CUDA_SUCCESS, "upload");

    // wipe the destination so a passing result can only come from the replay
    y_graph
        .copy_from_host(&gpu.stream, &vec![0.0f32; n_out])
        .expect("clear");
    let rl = unsafe { cb::cuGraphLaunch(exec, cs) };
    assert_eq!(rl, cb::cudaError_enum_CUDA_SUCCESS, "graph launch");
    let after = y_graph.to_host_vec(&gpu.stream).expect("d2h graph");
    assert_eq!(
        eager, after,
        "graph replay diverged from the eager sequence"
    );

    unsafe {
        cb::cuGraphExecDestroy(exec);
        cb::cuGraphDestroy(graph);
    }
    eprintln!(
        "PASS graph_capture_replays_bit_exact ({} outputs, exact)",
        n_out
    );
}
