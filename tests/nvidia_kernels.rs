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

fn state_dev(gpu: &Gpu, tok: u32, pos: u32, head_base: u32) -> DeviceBuffer<u32> {
    DeviceBuffer::from_host(&gpu.stream, &[tok, pos, 0, head_base, 0, 0, 0, 0])
        .expect("decode state")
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
        let state = state_dev(&gpu, 0, pos as u32, 0);
        kernels
            .rope(
                &gpu,
                &mut x_dev,
                hd as u32,
                n_rot as u32,
                &state,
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
    let state = state_dev(&gpu, 0, POS as u32, 0);

    let ts = rope_theta_scale(1e7, N_ROT);
    kernels
        .qk_prep(
            &gpu,
            &mut qg_dev,
            &kk_dev,
            &mut kn_out,
            &qn_dev,
            &kn_dev,
            &state,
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
            &state,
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
            &state,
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
            &state,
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
            &state,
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
fn q8_gemv_fusions_match_separate() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let q8_weights = |rows: usize, nb: usize, seed: u32| -> Vec<u8> {
        let mut v = Vec::with_capacity(rows * nb * 34);
        for r in 0..rows {
            for b in 0..nb {
                v.extend_from_slice(&0x2400u16.to_le_bytes());
                for j in 0..32 {
                    let x = hash((r * nb + b) as u32 * 32 + j as u32, seed);
                    v.push((x & 0xff) as u8);
                }
            }
        }
        v
    };
    let rand_f32 = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((hash(i as u32, seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect()
    };
    let bits_equal =
        |a: &[f32], b: &[f32]| -> bool { a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) };

    // GDN-style seg=1 dual: two large row counts, contiguous weights.
    let nb = 64usize;
    let rows0 = 1024usize;
    let rows1 = 1024usize;
    let w0 = q8_weights(rows0, nb, 31);
    let w1 = q8_weights(rows1, nb, 41);
    let mut wcat = w0.clone();
    wcat.extend_from_slice(&w1);
    let x = rand_f32(nb * 32, 51);
    let w0d = DeviceBuffer::from_host(&gpu.stream, &w0).expect("w0");
    let w1d = DeviceBuffer::from_host(&gpu.stream, &w1).expect("w1");
    let wcatd = DeviceBuffer::from_host(&gpu.stream, &wcat).expect("wcat");
    let xd = DeviceBuffer::from_host(&gpu.stream, &x).expect("x");
    let mut r0 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows0).expect("r0");
    let mut r1 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows1).expect("r1");
    kernels
        .q8_gemv(&gpu, &w0d, &xd, &mut r0, nb as u32)
        .expect("ref0");
    kernels
        .q8_gemv(&gpu, &w1d, &xd, &mut r1, nb as u32)
        .expect("ref1");
    let mut d0 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows0).expect("d0");
    let mut d1 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows1).expect("d1");
    kernels
        .q8_gemv_dual_seg1_ptr(
            &gpu,
            wcatd.cu_deviceptr(),
            wcatd.len(),
            &xd,
            &mut d0,
            &mut d1,
            nb as u32,
        )
        .expect("dual_seg1");
    assert!(
        bits_equal(
            &r0.to_host_vec(&gpu.stream).expect("r0h"),
            &d0.to_host_vec(&gpu.stream).expect("d0h")
        ),
        "dual_seg1 out0 not bit-exact"
    );
    assert!(
        bits_equal(
            &r1.to_host_vec(&gpu.stream).expect("r1h"),
            &d1.to_host_vec(&gpu.stream).expect("d1h")
        ),
        "dual_seg1 out1 not bit-exact"
    );

    // HC-style dual: part0 seg=4 + silu*0.25, part1 seg=8, shared x.
    let nb = 256usize;
    let rows0 = 256usize;
    let rows1 = 4usize;
    let w0 = q8_weights(rows0, nb, 11);
    let w1 = q8_weights(rows1, nb, 22);
    let mut wcat = w0.clone();
    wcat.extend_from_slice(&w1);
    let x = rand_f32(nb * 32, 33);
    let w0d = DeviceBuffer::from_host(&gpu.stream, &w0).expect("w0");
    let w1d = DeviceBuffer::from_host(&gpu.stream, &w1).expect("w1");
    let wcatd = DeviceBuffer::from_host(&gpu.stream, &wcat).expect("wcat");
    let xd = DeviceBuffer::from_host(&gpu.stream, &x).expect("x");
    let mut r0 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows0).expect("r0");
    let mut r1 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows1).expect("r1");
    kernels
        .q8_gemv(&gpu, &w0d, &xd, &mut r0, nb as u32)
        .expect("ref0");
    kernels.silu_scaled(&gpu, &mut r0, 0.25).expect("silu");
    kernels
        .q8_gemv(&gpu, &w1d, &xd, &mut r1, nb as u32)
        .expect("ref1");
    let mut d0 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows0).expect("d0");
    let mut d1 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows1).expect("d1");
    kernels
        .q8_gemv_dual_ptr(
            &gpu,
            wcatd.cu_deviceptr(),
            wcatd.len(),
            &xd,
            &mut d0,
            &mut d1,
            nb as u32,
            true,
            0.25,
        )
        .expect("dual");
    let r0h = r0.to_host_vec(&gpu.stream).expect("d2h r0");
    let r1h = r1.to_host_vec(&gpu.stream).expect("d2h r1");
    let d0h = d0.to_host_vec(&gpu.stream).expect("d2h d0");
    let d1h = d1.to_host_vec(&gpu.stream).expect("d2h d1");
    assert!(bits_equal(&r0h, &d0h), "dual part0/silu not bit-exact");
    assert!(bits_equal(&r1h, &d1h), "dual part1 not bit-exact");

    // GDN-style dual: equal seg=8, two outputs.
    let nb = 64usize;
    let rows0 = 32usize;
    let rows1 = 32usize;
    let w0 = q8_weights(rows0, nb, 44);
    let w1 = q8_weights(rows1, nb, 55);
    let mut wcat = w0.clone();
    wcat.extend_from_slice(&w1);
    let x = rand_f32(nb * 32, 66);
    let w0d = DeviceBuffer::from_host(&gpu.stream, &w0).expect("w0");
    let w1d = DeviceBuffer::from_host(&gpu.stream, &w1).expect("w1");
    let wcatd = DeviceBuffer::from_host(&gpu.stream, &wcat).expect("wcat");
    let xd = DeviceBuffer::from_host(&gpu.stream, &x).expect("x");
    let mut r0 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows0).expect("r0");
    let mut r1 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows1).expect("r1");
    kernels
        .q8_gemv(&gpu, &w0d, &xd, &mut r0, nb as u32)
        .expect("ref0");
    kernels
        .q8_gemv(&gpu, &w1d, &xd, &mut r1, nb as u32)
        .expect("ref1");
    let mut d0 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows0).expect("d0");
    let mut d1 = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows1).expect("d1");
    kernels
        .q8_gemv_dual_ptr(
            &gpu,
            wcatd.cu_deviceptr(),
            wcatd.len(),
            &xd,
            &mut d0,
            &mut d1,
            nb as u32,
            false,
            0.0,
        )
        .expect("dual2");
    assert!(bits_equal(
        &r0.to_host_vec(&gpu.stream).expect("r0h"),
        &d0.to_host_vec(&gpu.stream).expect("d0h")
    ));
    assert!(bits_equal(
        &r1.to_host_vec(&gpu.stream).expect("r1h"),
        &d1.to_host_vec(&gpu.stream).expect("d1h")
    ));

    // HC up projection + hc_mix_mean.
    let n = 2048usize;
    let hc = 4usize;
    let nb = 8usize;
    let w = q8_weights(hc * n, nb, 77);
    let lo = rand_f32(nb * 32, 88);
    let xn = rand_f32(hc * n, 99);
    let wd = DeviceBuffer::from_host(&gpu.stream, &w).expect("w");
    let lod = DeviceBuffer::from_host(&gpu.stream, &lo).expect("lo");
    let xnd = DeviceBuffer::from_host(&gpu.stream, &xn).expect("xn");
    let mut gate = DeviceBuffer::<f32>::zeroed(&gpu.stream, hc * n).expect("gate");
    kernels
        .q8_gemv(&gpu, &wd, &lod, &mut gate, nb as u32)
        .expect("up");
    let mut ref_m = DeviceBuffer::<f32>::zeroed(&gpu.stream, n).expect("refm");
    kernels
        .hc_mix_mean(&gpu, &xnd, &gate, &mut ref_m, n as u32, hc as u32, 0.25)
        .expect("mix");
    let mut fused_m = DeviceBuffer::<f32>::zeroed(&gpu.stream, n).expect("fusedm");
    kernels
        .q8_gemv_up_mix(
            &gpu,
            &wd,
            &lod,
            &xnd,
            &mut fused_m,
            n as u32,
            hc as u32,
            nb as u32,
            0.25,
        )
        .expect("upmix");
    assert!(
        bits_equal(
            &ref_m.to_host_vec(&gpu.stream).expect("refmh"),
            &fused_m.to_host_vec(&gpu.stream).expect("fusedmh")
        ),
        "up_mix not bit-exact"
    );

    // Shared expert gate/up + silu multiply.
    let rows = 512usize;
    let nb = 64usize;
    let wg = q8_weights(rows, nb, 111);
    let wu = q8_weights(rows, nb, 122);
    let x = rand_f32(nb * 32, 133);
    let wgd = DeviceBuffer::from_host(&gpu.stream, &wg).expect("wg");
    let wud = DeviceBuffer::from_host(&gpu.stream, &wu).expect("wu");
    let xd = DeviceBuffer::from_host(&gpu.stream, &x).expect("x");
    let mut g = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows).expect("g");
    let mut u = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows).expect("u");
    kernels
        .q8_gemv(&gpu, &wgd, &xd, &mut g, nb as u32)
        .expect("gate");
    kernels
        .q8_gemv(&gpu, &wud, &xd, &mut u, nb as u32)
        .expect("up");
    kernels.silu_mul(&gpu, &mut g, &u).expect("silu_mul");
    let mut fused = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows).expect("fused");
    kernels
        .q8_gemv_gateup_silu(&gpu, &wgd, &wud, &xd, &mut fused, nb as u32)
        .expect("gateup");
    assert!(
        bits_equal(
            &g.to_host_vec(&gpu.stream).expect("gh"),
            &fused.to_host_vec(&gpu.stream).expect("fh")
        ),
        "gateup_silu not bit-exact"
    );
    eprintln!("PASS q8_gemv_fusions_match_separate");
}

#[test]
fn attention_select_chunks_match_dense() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;
    use inferram::dequant::fp32_to_fp16;

    const HD: usize = 256;
    const NH: usize = 16;
    const NKV: usize = 2;
    const GROUP: usize = NH / NKV;
    const CAP: usize = 2051;
    const N_CELLS: usize = 700;
    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let qg: Vec<f32> = (0..NH * 2 * HD)
        .map(|i| ((hash(i as u32, 77) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let kv_k: Vec<u16> = (0..CAP * NKV * HD)
        .map(|i| fp32_to_fp16(((hash(i as u32, 31) % 2000) as f32 / 1000.0) - 1.0))
        .collect();
    let kv_v: Vec<u16> = (0..CAP * NKV * HD)
        .map(|i| fp32_to_fp16(((hash(i as u32, 47) % 2000) as f32 / 1000.0) - 1.0))
        .collect();
    let cells: Vec<u32> = (0..CAP as u32)
        .filter(|c| c % 2 == 0)
        .take(N_CELLS)
        .collect();
    let qg_dev = DeviceBuffer::from_host(&gpu.stream, &qg).expect("qg");
    let kk_dev = DeviceBuffer::from_host(&gpu.stream, &kv_k).expect("kvk");
    let vv_dev = DeviceBuffer::from_host(&gpu.stream, &kv_v).expect("kvv");
    let cells_dev = DeviceBuffer::from_host(&gpu.stream, &cells).expect("cells");
    let state = state_dev(&gpu, 0, 0, 0);
    let mut old_out = DeviceBuffer::<f32>::zeroed(&gpu.stream, NH * HD).expect("old out");
    kernels
        .attend_dense(
            &gpu,
            &qg_dev,
            &kk_dev,
            &vv_dev,
            &cells_dev,
            &mut old_out,
            &state,
            N_CELLS as u32,
            NH as u32,
            NKV as u32,
            GROUP as u32,
        )
        .expect("attend_dense");
    let mut scores = DeviceBuffer::<f32>::zeroed(&gpu.stream, NH * N_CELLS).expect("scores");
    let v_chunks = N_CELLS.div_ceil(256) as u32;
    let mut partial =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, NH * v_chunks as usize * HD).expect("partial");
    let mut new_out = DeviceBuffer::<f32>::zeroed(&gpu.stream, NH * HD).expect("new out");
    kernels
        .attend_select_score_dev(
            &gpu,
            &qg_dev,
            &kk_dev,
            &cells_dev,
            &mut scores,
            N_CELLS as u32,
            NH as u32,
            NKV as u32,
            GROUP as u32,
            N_CELLS.div_ceil(128) as u32,
        )
        .expect("score");
    kernels
        .attend_select_softmax(&gpu, &mut scores, N_CELLS as u32, NH as u32)
        .expect("softmax");
    kernels
        .attend_select_v_dev(
            &gpu,
            &vv_dev,
            &cells_dev,
            &scores,
            &mut partial,
            N_CELLS as u32,
            NH as u32,
            NKV as u32,
            GROUP as u32,
            v_chunks,
        )
        .expect("v");
    kernels
        .attend_select_finalize(&gpu, &partial, &qg_dev, &mut new_out, v_chunks, NH as u32)
        .expect("finalize");
    let old = old_out.to_host_vec(&gpu.stream).expect("d2h old");
    let new = new_out.to_host_vec(&gpu.stream).expect("d2h new");
    let err = max_rel_err(&old, &new);
    eprintln!("attend_select chunks vs attend_dense max rel err: {err:.3e}");
    assert!(err < 1e-4, "select attention diverges: {err}");
    eprintln!("PASS attention_select_chunks_match_dense");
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
    let state1 = state_dev(&gpu, 0, 0, 0);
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
            &state1,
            0,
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
    let state2 = state_dev(&gpu, 0, 0, 1);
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
            &state2,
            0,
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
    let state = state_dev(&gpu, 0, 0, 0);
    kernels
        .q5k_dequant_row(&gpu, &w_dev, &mut y_dev, &state, n_blocks as u32)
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

/// Device QSA selection vs the CPU block selector: identity prefixes, the
/// partial-tail bias, ties, the small-nb fallback and fast-path rows, and the
/// maximum 4096-key shared sort all must produce the exact same cell lists.
#[test]
fn qsa_select_batch_matches_cpu() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::qsa_select::cells_from_blocks_into;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let rand = |i: usize, seed: u32| -> f32 {
        let h = (i as u32)
            .wrapping_mul(1103515245)
            .wrapping_add(seed.wrapping_mul(2654435761))
            .wrapping_add(0x9e3779b9);
        ((h >> 8) % 2000) as f32 / 1000.0 - 1.0
    };
    // (width, ratio, pos0, gn, stride)
    let cases = [
        (20usize, 4usize, 0usize, 40usize, 10usize),
        (2051, 4, 4096, 6, 1027),
        (2051, 4, 16380, 2, 4096),
    ];
    for &(width, ratio, pos0, gn, stride) in &cases {
        let mut scores = vec![0.0f32; gn * stride];
        for i in 0..gn {
            let n_cached = pos0 + i + 1;
            let nb = n_cached.div_ceil(ratio);
            for b in 0..nb {
                let v = rand(i * stride + b, 7);
                scores[i * stride + b] = if b % 7 == 3 { 0.25 } else { v };
            }
        }
        let scores_dev = DeviceBuffer::from_host(&gpu.stream, &scores).expect("scores");
        let mut cells_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, gn * width).expect("cells");
        let mut counts_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, gn).expect("counts");
        kernels
            .qsa_select_batch(
                &gpu,
                &scores_dev,
                &mut cells_dev,
                &mut counts_dev,
                pos0 as u32,
                0,
                gn as u32,
                ratio as u32,
                width as u32,
                stride as u32,
            )
            .expect("qsa_select_batch");
        let cells_gpu = cells_dev.to_host_vec(&gpu.stream).expect("cells d2h");
        let counts_gpu = counts_dev.to_host_vec(&gpu.stream).expect("counts d2h");
        for i in 0..gn {
            let n_cached = pos0 + i + 1;
            let (want_cells, want_count) = if n_cached <= width {
                ((0..n_cached as u32).collect::<Vec<u32>>(), n_cached as u32)
            } else {
                let nb = n_cached.div_ceil(ratio);
                let mut sc = scores[i * stride..i * stride + nb].to_vec();
                if n_cached > width && n_cached % ratio != 0 {
                    sc[nb - 1] += 1e9f32;
                }
                let mut sel = Vec::new();
                let mut order = Vec::new();
                cells_from_blocks_into(&sc, ratio, n_cached, width, &mut sel, &mut order);
                (sel, width as u32)
            };
            assert_eq!(
                counts_gpu[i], want_count,
                "case {width}/{ratio}/{pos0} token {i} count"
            );
            assert_eq!(
                &cells_gpu[i * width..i * width + want_count as usize],
                &want_cells[..],
                "case {width}/{ratio}/{pos0} token {i} cells"
            );
        }
    }
    eprintln!("PASS qsa_select_batch_matches_cpu");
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
/// both when the wall-clock timeout runs out and when the host raises the stop
/// flag in mapped memory.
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

    // 3. timeout escape: nothing publishes (200 ms wall clock via globaltimer)
    sh.store(0, 0);
    let tt = Instant::now();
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
            200_000,
        )
        .expect("launch moe_wait");
    assert_eq!(status.to_host_vec(&gpu.stream).expect("d2h")[0], 0);
    let dt = tt.elapsed().as_secs_f64();
    assert!(
        (0.05..1.0).contains(&dt),
        "moe_wait timeout was not wall-clock bounded: {dt:.3}s"
    );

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

#[test]
fn state_indexer_kernels_match_scalar() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    const DIM: usize = 128;
    const RATIO: usize = 4;
    const WIDTH: usize = 8;
    const POSITIONS: usize = 19;
    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let hash = |i: u32, seed: u32| -> u32 {
        (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
    };
    let keys_v: Vec<f32> = (0..RATIO * DIM)
        .map(|i| ((hash(i as u32, 91) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let knorm_v: Vec<f32> = (0..DIM)
        .map(|i| (hash(i as u32, 97) % 100) as f32 / 100.0)
        .collect();
    let mut keys = DeviceBuffer::from_host(&gpu.stream, &keys_v).expect("keys");
    let knorm = DeviceBuffer::from_host(&gpu.stream, &knorm_v).expect("knorm");
    let idx_k = DeviceBuffer::from_host(&gpu.stream, &vec![0.25f32; DIM]).expect("idx_k");
    let mut blocks =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, POSITIONS.div_ceil(RATIO) * DIM).expect("blocks");
    let scalar_out = DeviceBuffer::<f32>::zeroed(&gpu.stream, DIM).expect("scalar_out");
    let n_heads = 2usize;
    let q_v: Vec<f32> = (0..n_heads * DIM)
        .map(|i| ((hash(i as u32, 101) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let q_dev = DeviceBuffer::from_host(&gpu.stream, &q_v).expect("q_idx");
    let max_blocks = POSITIONS.div_ceil(RATIO);
    let mut scores_state =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, max_blocks).expect("scores state");
    let mut scores_scalar =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, max_blocks).expect("scores scalar");
    let eps = 1e-5f32;
    let ts = 0.9f32;
    let n_rot = 32u32;

    let mut prev_keys = keys_v.clone();
    for pos in 0..POSITIONS {
        let state = state_dev(&gpu, 0, pos as u32, 0);
        kernels
            .indexer_key_store_state(&gpu, &mut keys, &idx_k, &state, RATIO as u32, DIM as u32)
            .expect("key store");
        let got_keys = keys.to_host_vec(&gpu.stream).expect("d2h keys");
        let mut want_keys = prev_keys.clone();
        let slot = pos % RATIO;
        want_keys[slot * DIM..(slot + 1) * DIM].fill(0.25);
        assert_eq!(got_keys, want_keys, "key store at pos {pos}");
        prev_keys = want_keys;

        let n = pos + 1;
        let before = blocks.to_host_vec(&gpu.stream).expect("d2h blocks");
        kernels
            .indexer_pool_state(
                &gpu,
                &keys,
                &knorm,
                &mut blocks,
                &state,
                RATIO as u32,
                WIDTH as u32,
                0,
                DIM as u32,
                eps,
                ts,
                n_rot,
            )
            .expect("pool block");
        let after = blocks.to_host_vec(&gpu.stream).expect("d2h blocks");
        if n % RATIO == 0 {
            let blk = n / RATIO - 1;
            let start = blk * RATIO;
            kernels
                .indexer_pool(
                    &gpu,
                    &keys,
                    &knorm,
                    scalar_out.cu_deviceptr(),
                    DIM,
                    0,
                    RATIO as u32,
                    DIM as u32,
                    eps,
                    ts,
                    n_rot,
                    start as u32,
                )
                .expect("scalar pool");
            let want = scalar_out.to_host_vec(&gpu.stream).expect("d2h scalar");
            assert_eq!(
                &after[blk * DIM..(blk + 1) * DIM],
                &want[..],
                "block pool differs at pos {pos}"
            );
        } else {
            assert_eq!(after, before, "block pool was not a no-op at pos {pos}");
        }

        // tail mode: active only when n > WIDTH and n is not a multiple of RATIO
        let before_tail = blocks.to_host_vec(&gpu.stream).expect("d2h blocks");
        kernels
            .indexer_pool_state(
                &gpu,
                &keys,
                &knorm,
                &mut blocks,
                &state,
                RATIO as u32,
                WIDTH as u32,
                1,
                DIM as u32,
                eps,
                ts,
                n_rot,
            )
            .expect("pool tail");
        let after_tail = blocks.to_host_vec(&gpu.stream).expect("d2h blocks");
        if n > WIDTH && n % RATIO != 0 {
            let n_full = n / RATIO;
            let start = n_full * RATIO;
            let rows = (n - start) as u32;
            kernels
                .indexer_pool(
                    &gpu,
                    &keys,
                    &knorm,
                    scalar_out.cu_deviceptr(),
                    DIM,
                    0,
                    rows,
                    DIM as u32,
                    eps,
                    ts,
                    n_rot,
                    start as u32,
                )
                .expect("scalar tail");
            let want = scalar_out.to_host_vec(&gpu.stream).expect("d2h scalar");
            assert_eq!(
                &after_tail[n_full * DIM..(n_full + 1) * DIM],
                &want[..],
                "tail pool differs at pos {pos}"
            );
        } else {
            assert_eq!(
                after_tail, before_tail,
                "tail pool was not a no-op at pos {pos}"
            );
        }

        let nb = n.div_ceil(RATIO);
        kernels
            .indexer_score_state(
                &gpu,
                &blocks,
                &q_dev,
                &mut scores_state,
                &state,
                RATIO as u32,
                n_heads as u32,
                DIM as u32,
            )
            .expect("score state");
        kernels
            .indexer_score(
                &gpu,
                blocks.cu_deviceptr(),
                blocks.len(),
                &q_dev,
                &mut scores_scalar,
                nb as u32,
                n_heads as u32,
                DIM as u32,
            )
            .expect("score scalar");
        let got_s = scores_state.to_host_vec(&gpu.stream).expect("d2h scores");
        let want_s = scores_scalar.to_host_vec(&gpu.stream).expect("d2h scores");
        assert_eq!(
            &got_s[..nb],
            &want_s[..nb],
            "indexer_score_state differs at pos {pos}"
        );
    }
    eprintln!("PASS state_indexer_kernels_match_scalar");
}

// ---- batched prefill kernels: batched vs per-token equivalence -----------------

mod batched_prefill {
    use super::*;

    fn b_rand(n: usize, seed: u32) -> Vec<f32> {
        let hash = |i: u32, seed: u32| -> u32 {
            (i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)).wrapping_add(0x9e3779b9)
        };
        (0..n)
            .map(|i| ((hash(i as u32, seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect()
    }

    fn b_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let mut maxd = 0.0f32;
        let mut bit_eq = 0usize;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                g.is_finite() && w.is_finite(),
                "{what}[{i}]: non-finite {g} vs {w}"
            );
            let d = (g - w).abs();
            if d > maxd {
                maxd = d;
            }
            if g.to_bits() == w.to_bits() {
                bit_eq += 1;
            }
            assert!(
                d <= 1e-5 * w.abs().max(1.0),
                "{what}[{i}]: {g} vs {w} (d={d})"
            );
        }
        eprintln!(
            "{what}: max abs diff {maxd:.3e}, bit-equal {bit_eq}/{}",
            got.len()
        );
    }

    fn b_exact(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{what}[{i}]: {g} vs {w} not bit-equal"
            );
        }
    }

    fn h2d(gpu: &Gpu, v: &[f32]) -> DeviceBuffer<f32> {
        DeviceBuffer::from_host(&gpu.stream, v).expect("h2d f32")
    }

    fn zeros(gpu: &Gpu, n: usize) -> DeviceBuffer<f32> {
        DeviceBuffer::<f32>::zeroed(&gpu.stream, n).expect("alloc f32")
    }

    #[test]
    fn batched_gemm_matches_per_token_gemv() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");
        // q8 shapes covering seg = 1, 2, 4, 8 and a non-multiple-of-4 nb
        for &(rows, nb) in &[
            (64usize, 64usize),
            (4, 256),
            (256, 256),
            (512, 64),
            (33, 257),
        ] {
            let n_in = nb * 32;
            let (w, _) = q8_inputs(rows, n_in);
            let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("w");
            for &bt in &[1usize, 3, 8, 9, 16] {
                let mut x = Vec::with_capacity(bt * n_in);
                for t in 0..bt {
                    x.extend_from_slice(&b_rand(n_in, (rows * 131 + nb * 17 + t * 7) as u32));
                }
                let x_dev = h2d(&gpu, &x);
                let mut out_dev = zeros(&gpu, bt * rows);
                kernels
                    .q8_gemm(
                        &gpu,
                        &w_dev,
                        &x_dev,
                        &mut out_dev,
                        nb as u32,
                        rows as u32,
                        bt as u32,
                    )
                    .expect("q8_gemm");
                let out = out_dev.to_host_vec(&gpu.stream).expect("d2h");
                let mut want = Vec::with_capacity(bt * rows);
                for t in 0..bt {
                    let xt = h2d(&gpu, &x[t * n_in..(t + 1) * n_in]);
                    let mut yt = zeros(&gpu, rows);
                    kernels
                        .q8_gemv(&gpu, &w_dev, &xt, &mut yt, nb as u32)
                        .expect("q8_gemv");
                    want.extend_from_slice(&yt.to_host_vec(&gpu.stream).expect("d2h"));
                }
                b_close(&out, &want, &format!("q8_gemm rows={rows} nb={nb} bt={bt}"));
            }
        }
        // q8_gemm dispatch: small shapes stay on the bit-exact scalar path
        for &(rows, nb, bt) in &[(33usize, 8usize, 64usize), (64, 8, 16)] {
            let n_in = nb * 32;
            let (w, _) = q8_inputs(rows, n_in);
            let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("w");
            let mut x = Vec::with_capacity(bt * n_in);
            for t in 0..bt {
                x.extend_from_slice(&b_rand(n_in, (rows * 71 + t * 13) as u32));
            }
            let x_dev = h2d(&gpu, &x);
            let mut got = zeros(&gpu, bt * rows);
            let mut want = zeros(&gpu, bt * rows);
            kernels
                .q8_gemm(
                    &gpu,
                    &w_dev,
                    &x_dev,
                    &mut got,
                    nb as u32,
                    rows as u32,
                    bt as u32,
                )
                .expect("q8_gemm dispatch");
            kernels
                .q8_gemm_scalar(
                    &gpu,
                    &w_dev,
                    &x_dev,
                    &mut want,
                    nb as u32,
                    rows as u32,
                    bt as u32,
                )
                .expect("q8_gemm scalar");
            b_exact(
                &got.to_host_vec(&gpu.stream).expect("d2h"),
                &want.to_host_vec(&gpu.stream).expect("d2h"),
                &format!("q8_gemm scalar fallback rows={rows} nb={nb} bt={bt}"),
            );
        }
        // f32_gemm (router shape)
        {
            let (rows, n_in, bt) = (256usize, 2048usize, 5usize);
            let w = b_rand(rows * n_in, 99);
            let mut x = Vec::new();
            for t in 0..bt {
                x.extend_from_slice(&b_rand(n_in, 40 + t as u32));
            }
            let w_dev = h2d(&gpu, &w);
            let x_dev = h2d(&gpu, &x);
            let mut out_dev = zeros(&gpu, bt * rows);
            kernels
                .f32_gemm(
                    &gpu,
                    &w_dev,
                    &x_dev,
                    &mut out_dev,
                    n_in as u32,
                    rows as u32,
                    bt as u32,
                )
                .expect("f32_gemm");
            let out = out_dev.to_host_vec(&gpu.stream).expect("d2h");
            let mut want = Vec::new();
            for t in 0..bt {
                let xt = h2d(&gpu, &x[t * n_in..(t + 1) * n_in]);
                let mut yt = zeros(&gpu, rows);
                kernels
                    .f32_gemv(&gpu, &w_dev, &xt, &mut yt, n_in as u32)
                    .expect("f32_gemv");
                want.extend_from_slice(&yt.to_host_vec(&gpu.stream).expect("d2h"));
            }
            b_close(&out, &want, "f32_gemm");
        }
        // bf16_gemm
        {
            let (rows, n_in, bt) = (128usize, 2048usize, 3usize);
            let wf = b_rand(rows * n_in, 77);
            let mut w = Vec::with_capacity(rows * n_in * 2);
            for v in &wf {
                let bits = (v.to_bits() >> 16) as u16;
                w.extend_from_slice(&bits.to_le_bytes());
            }
            let mut x = Vec::new();
            for t in 0..bt {
                x.extend_from_slice(&b_rand(n_in, 60 + t as u32));
            }
            let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("w");
            let x_dev = h2d(&gpu, &x);
            let mut out_dev = zeros(&gpu, bt * rows);
            kernels
                .bf16_gemm(
                    &gpu,
                    &w_dev,
                    &x_dev,
                    &mut out_dev,
                    n_in as u32,
                    rows as u32,
                    bt as u32,
                )
                .expect("bf16_gemm");
            let out = out_dev.to_host_vec(&gpu.stream).expect("d2h");
            let mut want = Vec::new();
            for t in 0..bt {
                let xt = h2d(&gpu, &x[t * n_in..(t + 1) * n_in]);
                let mut yt = zeros(&gpu, rows);
                kernels
                    .bf16_gemv(&gpu, &w_dev, &xt, &mut yt, n_in as u32)
                    .expect("bf16_gemv");
                want.extend_from_slice(&yt.to_host_vec(&gpu.stream).expect("d2h"));
            }
            b_close(&out, &want, "bf16_gemm");
        }
    }

    #[test]
    fn q8_gemm_tc_matches_scalar() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");

        // Exact-integer layout test: f16 scale 1.0 and integer payloads and
        // activations, all exact in BF16 and the integer dot exact in F32.
        for &(rows, nb, bt) in &[(64usize, 1usize, 17usize), (64, 8, 32), (130, 8, 65)] {
            let n_in = nb * 32;
            let mut w = Vec::with_capacity(rows * nb * 34);
            for r in 0..rows {
                for b in 0..nb {
                    w.extend_from_slice(&0x3C00u16.to_le_bytes());
                    for j in 0..32 {
                        let v = (((r * 7 + b * 32 + j * 3) % 31) as i32 - 15) as i8;
                        w.push(v as u8);
                    }
                }
            }
            let mut x = Vec::with_capacity(bt * n_in);
            for t in 0..bt {
                for k in 0..n_in {
                    x.push((((t * 5 + k * 7) % 17) as f32) - 8.0);
                }
            }
            let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("w");
            let x_dev = h2d(&gpu, &x);
            let mut got = zeros(&gpu, bt * rows);
            let mut want = zeros(&gpu, bt * rows);
            kernels
                .q8_gemm_tc(
                    &gpu,
                    &w_dev,
                    &x_dev,
                    &mut got,
                    nb as u32,
                    rows as u32,
                    bt as u32,
                )
                .expect("q8_gemm_tc exact");
            kernels
                .q8_gemm_scalar(
                    &gpu,
                    &w_dev,
                    &x_dev,
                    &mut want,
                    nb as u32,
                    rows as u32,
                    bt as u32,
                )
                .expect("q8_gemm_scalar exact");
            b_exact(
                &got.to_host_vec(&gpu.stream).expect("d2h"),
                &want.to_host_vec(&gpu.stream).expect("d2h"),
                &format!("q8_gemm_tc exact rows={rows} nb={nb} bt={bt}"),
            );
        }

        // Random Q8_0 data: BF16 roundoff only; compare RMS relative error.
        for &(rows, nb, bt) in &[
            (64usize, 8usize, 17usize),
            (65, 8, 32),
            (64, 64, 64),
            (130, 8, 65),
            (65, 64, 130),
        ] {
            let n_in = nb * 32;
            let (w, _) = q8_inputs(rows, n_in);
            let w_dev = DeviceBuffer::from_host(&gpu.stream, &w).expect("w");
            let mut x = Vec::with_capacity(bt * n_in);
            for t in 0..bt {
                x.extend_from_slice(&b_rand(n_in, (rows * 97 + nb * 11 + t * 5) as u32));
            }
            let x_dev = h2d(&gpu, &x);
            let mut got = zeros(&gpu, bt * rows);
            let mut want = zeros(&gpu, bt * rows);
            kernels
                .q8_gemm_tc(
                    &gpu,
                    &w_dev,
                    &x_dev,
                    &mut got,
                    nb as u32,
                    rows as u32,
                    bt as u32,
                )
                .expect("q8_gemm_tc random");
            kernels
                .q8_gemm_scalar(
                    &gpu,
                    &w_dev,
                    &x_dev,
                    &mut want,
                    nb as u32,
                    rows as u32,
                    bt as u32,
                )
                .expect("q8_gemm_scalar random");
            let got = got.to_host_vec(&gpu.stream).expect("d2h");
            let want = want.to_host_vec(&gpu.stream).expect("d2h");
            let (mut d2, mut r2, mut maxd) = (0.0f64, 0.0f64, 0.0f32);
            for (&g, &w) in got.iter().zip(&want) {
                assert!(
                    g.is_finite() && w.is_finite(),
                    "non-finite q8_gemm_tc output"
                );
                let d = (g - w) as f64;
                d2 += d * d;
                r2 += (w as f64) * (w as f64);
                maxd = maxd.max((g - w).abs());
            }
            let rms_rel = (d2 / r2.max(1e-30)).sqrt();
            eprintln!(
                "q8_gemm_tc rows={rows} nb={nb} bt={bt}: rms_rel={rms_rel:.3e}, max|d|={maxd:.3e}"
            );
            assert!(
                rms_rel <= 5e-3,
                "q8_gemm_tc rows={rows} nb={nb} bt={bt}: rms_rel {rms_rel} > 5e-3"
            );
        }
    }

    /// Fill a blob with pseudo-random bytes, then plant finite f16 scales at
    /// `d_off` of every super-block (and dmin at +2 when `with_dmin`).
    fn b_blob(sb: usize, sbs: usize, d_off: usize, seed: u32, with_dmin: bool) -> Vec<u8> {
        let total = sb * sbs;
        let mut v: Vec<u8> = (0..total)
            .map(|i| {
                ((i as u32)
                    .wrapping_mul(1103515245)
                    .wrapping_add(seed.wrapping_mul(12345))
                    >> 7) as u8
            })
            .collect();
        for b in 0..sbs {
            let o = b * sb + d_off;
            v[o] = 0x00;
            v[o + 1] = 0x24; // f16 2^-6
            if with_dmin {
                v[o + 2] = 0x00;
                v[o + 3] = 0x24;
            }
        }
        v
    }

    fn b_tiles(sel: &[u32], reverse_chunks: bool) -> Vec<u32> {
        let mut order: Vec<u32> = (0..sel.len() as u32).collect();
        order.sort_by_key(|&e| sel[e as usize]);
        let mut tiles: Vec<u32> = Vec::new();
        let mut i = 0usize;
        while i < order.len() {
            let eid = sel[order[i] as usize];
            let start = i;
            while i < order.len() && sel[order[i] as usize] == eid {
                i += 1;
            }
            let mut j = start;
            while j < i {
                let take = (i - j).min(4);
                for k in 0..4 {
                    tiles.push(if k < take { order[j + k] } else { u32::MAX });
                }
                j += take;
            }
        }
        if reverse_chunks {
            let mut rev = Vec::with_capacity(tiles.len());
            for chunk in tiles.as_chunks::<4>().0.iter().rev() {
                rev.extend_from_slice(chunk);
            }
            tiles = rev;
        }
        tiles
    }

    #[test]
    fn batched_moe_kernels_match_single_token() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");
        const NEXP: usize = 256;
        const K: usize = 8;
        // (gate kind, down kind, gate sb bytes, gate blob bytes, down sb, down blob, d_off)
        let combos = [
            (
                "iq4xs",
                "q5k",
                136usize,
                512 * 8 * 136,
                176usize,
                2048 * 2 * 176,
                0usize,
            ),
            ("q4k", "q5k", 144, 512 * 8 * 144, 176, 2048 * 2 * 176, 0),
            ("q5k", "q6k", 176, 512 * 8 * 176, 210, 2048 * 2 * 210, 208),
        ];
        for (gk, dk, gsb, gbytes, dsb, dbytes, doff) in combos {
            let (bt, seed) = (8usize, 11u32);
            // Group sizes 1, 2, 3, 4, 5, 8 and 9, each twice (total bt*K = 64),
            // scrambled across entry positions so sorting is non-trivial.
            let counts = [1usize, 2, 3, 4, 5, 8, 9, 1, 2, 3, 4, 5, 8, 9];
            let mut sel = vec![0u32; bt * K];
            let mut pos = 0usize;
            for (eid, &c) in counts.iter().enumerate() {
                for _ in 0..c {
                    sel[(pos * 37) % (bt * K)] = eid as u32;
                    pos += 1;
                }
            }
            assert_eq!(pos, bt * K);
            let mut uniq: Vec<u32> = sel.clone();
            uniq.sort();
            uniq.dedup();
            let mut gate = Vec::with_capacity(uniq.len() * gbytes);
            let mut up = Vec::with_capacity(uniq.len() * gbytes);
            let mut down = Vec::with_capacity(uniq.len() * dbytes);
            for (i, _) in uniq.iter().enumerate() {
                gate.extend_from_slice(&b_blob(
                    gsb,
                    gbytes / gsb,
                    0,
                    seed + i as u32,
                    gk != "iq4xs",
                ));
                up.extend_from_slice(&b_blob(
                    gsb,
                    gbytes / gsb,
                    0,
                    seed + 100 + i as u32,
                    gk != "iq4xs",
                ));
                down.extend_from_slice(&b_blob(
                    dsb,
                    dbytes / dsb,
                    doff,
                    seed + 200 + i as u32,
                    dk == "q5k",
                ));
            }
            let gate_dev = DeviceBuffer::from_host(&gpu.stream, &gate).expect("gate");
            let up_dev = DeviceBuffer::from_host(&gpu.stream, &up).expect("up");
            let down_dev = DeviceBuffer::from_host(&gpu.stream, &down).expect("down");
            let mut table = vec![0u64; NEXP * 3];
            for (i, &e) in uniq.iter().enumerate() {
                table[e as usize * 3] = gate_dev.cu_deviceptr() + (i * gbytes) as u64;
                table[e as usize * 3 + 1] = up_dev.cu_deviceptr() + (i * gbytes) as u64;
                table[e as usize * 3 + 2] = down_dev.cu_deviceptr() + (i * dbytes) as u64;
            }
            let table_dev = DeviceBuffer::from_host(&gpu.stream, &table).expect("table");
            let x = b_rand(bt * 2048, seed + 7);
            let x_dev = h2d(&gpu, &x);
            let sel_dev = DeviceBuffer::from_host(&gpu.stream, &sel).expect("sel");
            let mut qx = DeviceBuffer::<u32>::zeroed(&gpu.stream, bt * 512).expect("qx");
            let mut qxs = zeros(&gpu, bt * 64);
            let mut qxsum = zeros(&gpu, bt * 64);
            kernels
                .quant_act_rows(&gpu, &x_dev, &mut qx, &mut qxs, &mut qxsum, bt as u32, 64)
                .unwrap();
            for (label, reverse_chunks, tile_offset) in [
                ("sorted", false, 0u32),
                ("reversed_tiles", true, 0),
                ("offset_sentinel", false, 1),
            ] {
                let mut tiles = b_tiles(&sel, reverse_chunks);
                let n_tiles = (tiles.len() / 4) as u32;
                if tile_offset != 0 {
                    let mut shifted = vec![u32::MAX; 4 * tile_offset as usize];
                    shifted.extend_from_slice(&tiles);
                    tiles = shifted;
                }
                let tiles_dev = DeviceBuffer::from_host(&gpu.stream, &tiles).expect("tiles");
                let mut act_d = zeros(&gpu, bt * K * 512);
                match gk {
                    "iq4xs" => kernels
                        .moe_gateup_silu_iq4xs_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &x_dev,
                            &mut act_d,
                            &tiles_dev,
                            n_tiles,
                            bt as u32,
                            tile_offset,
                        )
                        .unwrap(),
                    "q4k" => kernels
                        .moe_gateup_silu_q4k_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &x_dev,
                            &mut act_d,
                            &tiles_dev,
                            n_tiles,
                            bt as u32,
                            tile_offset,
                        )
                        .unwrap(),
                    _ => kernels
                        .moe_gateup_silu_q5k_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &x_dev,
                            &mut act_d,
                            &tiles_dev,
                            n_tiles,
                            bt as u32,
                            tile_offset,
                        )
                        .unwrap(),
                }
                let act = act_d.to_host_vec(&gpu.stream).unwrap();
                let mut contribs_d = zeros(&gpu, bt * K * 2048);
                match dk {
                    "q5k" => kernels
                        .moe_down_q5k_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &act_d,
                            &mut contribs_d,
                            &tiles_dev,
                            n_tiles,
                            bt as u32,
                            tile_offset,
                        )
                        .unwrap(),
                    _ => kernels
                        .moe_down_q6k_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &act_d,
                            &mut contribs_d,
                            &tiles_dev,
                            n_tiles,
                            bt as u32,
                            tile_offset,
                        )
                        .unwrap(),
                }
                let contribs = contribs_d.to_host_vec(&gpu.stream).unwrap();
                for t in 0..bt {
                    let sel_t = DeviceBuffer::from_host(&gpu.stream, &sel[t * K..(t + 1) * K])
                        .expect("sel_t");
                    let x_t = h2d(&gpu, &x[t * 2048..(t + 1) * 2048]);
                    let mut act_t = zeros(&gpu, K * 512);
                    match gk {
                        "iq4xs" => kernels
                            .moe_gateup_silu_iq4xs(
                                &gpu,
                                &table_dev,
                                &sel_t,
                                0,
                                NEXP as u32,
                                &x_t,
                                &mut act_t,
                            )
                            .unwrap(),
                        "q4k" => kernels
                            .moe_gateup_silu_q4k(
                                &gpu,
                                &table_dev,
                                &sel_t,
                                0,
                                NEXP as u32,
                                &x_t,
                                &mut act_t,
                            )
                            .unwrap(),
                        _ => kernels
                            .moe_gateup_silu_q5k(
                                &gpu,
                                &table_dev,
                                &sel_t,
                                0,
                                NEXP as u32,
                                &x_t,
                                &mut act_t,
                            )
                            .unwrap(),
                    }
                    let act_t_host = act_t.to_host_vec(&gpu.stream).unwrap();
                    for slot in 0..K {
                        let entry = t * K + slot;
                        b_exact(
                            &act[entry * 512..(entry + 1) * 512],
                            &act_t_host[slot * 512..(slot + 1) * 512],
                            &format!("gateup {gk} {label} t={t} slot={slot}"),
                        );
                    }
                    let mut contribs_t = zeros(&gpu, K * 2048);
                    match dk {
                        "q5k" => kernels
                            .moe_down_q5k(
                                &gpu,
                                &table_dev,
                                &sel_t,
                                0,
                                NEXP as u32,
                                &act_t,
                                &mut contribs_t,
                            )
                            .unwrap(),
                        _ => kernels
                            .moe_down_q6k(
                                &gpu,
                                &table_dev,
                                &sel_t,
                                0,
                                NEXP as u32,
                                &act_t,
                                &mut contribs_t,
                            )
                            .unwrap(),
                    }
                    let contribs_t_host = contribs_t.to_host_vec(&gpu.stream).unwrap();
                    for slot in 0..K {
                        let entry = t * K + slot;
                        b_exact(
                            &contribs[entry * 2048..(entry + 1) * 2048],
                            &contribs_t_host[slot * 2048..(slot + 1) * 2048],
                            &format!("down {dk} {label} t={t} slot={slot}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn batched_gdn_kernels_match_per_token() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");
        let (bt, vh, kh, st) = (5usize, 32usize, 16usize, 128usize);
        let eps = 1e-5f32;

        // beta / g
        {
            let br = b_rand(bt * vh, 1);
            let ar = b_rand(bt * vh, 2);
            let db = b_rand(vh, 3);
            let sa = b_rand(vh, 4);
            let (br_d, ar_d, db_d, sa_d) = (
                h2d(&gpu, &br),
                h2d(&gpu, &ar),
                h2d(&gpu, &db),
                h2d(&gpu, &sa),
            );
            let mut beta_d = zeros(&gpu, bt * vh);
            let mut g_d = zeros(&gpu, bt * vh);
            kernels
                .gdn_beta_g_batch(
                    &gpu,
                    &br_d,
                    &ar_d,
                    &db_d,
                    &sa_d,
                    &mut beta_d,
                    &mut g_d,
                    vh as u32,
                    bt as u32,
                )
                .unwrap();
            let beta = beta_d.to_host_vec(&gpu.stream).unwrap();
            let g = g_d.to_host_vec(&gpu.stream).unwrap();
            let mut beta_w = Vec::new();
            let mut g_w = Vec::new();
            for t in 0..bt {
                let brt = h2d(&gpu, &br[t * vh..(t + 1) * vh]);
                let art = h2d(&gpu, &ar[t * vh..(t + 1) * vh]);
                let mut bt_d = zeros(&gpu, vh);
                let mut gt_d = zeros(&gpu, vh);
                kernels
                    .gdn_beta_g(
                        &gpu, &brt, &art, &db_d, &sa_d, &mut bt_d, &mut gt_d, vh as u32,
                    )
                    .unwrap();
                beta_w.extend_from_slice(&bt_d.to_host_vec(&gpu.stream).unwrap());
                g_w.extend_from_slice(&gt_d.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&beta, &beta_w, "gdn_beta_g_batch beta");
            b_close(&g, &g_w, "gdn_beta_g_batch g");
        }
        // conv
        {
            let (ch, kern) = (8192usize, 4usize);
            let qkv = b_rand(bt * ch, 5);
            let w = b_rand(kern * ch, 6);
            let hist0 = b_rand((kern - 1) * ch, 7);
            let qkv_d = h2d(&gpu, &qkv);
            let w_d = h2d(&gpu, &w);
            let mut co_d = zeros(&gpu, bt * ch);
            let hist_d = h2d(&gpu, &hist0);
            let mut hist_d = hist_d;
            kernels
                .gdn_conv_batch(
                    &gpu,
                    &mut co_d,
                    &mut hist_d,
                    &qkv_d,
                    &w_d,
                    ch as u32,
                    kern as u32,
                    bt as u32,
                )
                .unwrap();
            let co = co_d.to_host_vec(&gpu.stream).unwrap();
            let hist = hist_d.to_host_vec(&gpu.stream).unwrap();
            let mut h = hist0.clone();
            let mut co_w = vec![0.0f32; bt * ch];
            for t in 0..bt {
                let qt = h2d(&gpu, &qkv[t * ch..(t + 1) * ch]);
                let mut ht_d = h2d(&gpu, &h);
                let mut cot = zeros(&gpu, ch);
                kernels
                    .gdn_conv(&gpu, &mut cot, &mut ht_d, &qt, &w_d, ch as u32, kern as u32)
                    .unwrap();
                co_w[t * ch..(t + 1) * ch].copy_from_slice(&cot.to_host_vec(&gpu.stream).unwrap());
                h = ht_d.to_host_vec(&gpu.stream).unwrap();
            }
            b_close(&co, &co_w, "gdn_conv_batch cov");
            b_close(&hist, &h, "gdn_conv_batch hist");
        }
        // l2 norms
        {
            let ch_stride = 8192usize;
            let q_elems = kh * st;
            let g_conv = b_rand(bt * ch_stride, 8);
            let g_d = h2d(&gpu, &g_conv);
            let mut qn_d = zeros(&gpu, bt * q_elems);
            let mut kn_d = zeros(&gpu, bt * q_elems);
            kernels
                .gdn_l2_norm_qk_batch(
                    &gpu,
                    &g_d,
                    &mut qn_d,
                    &mut kn_d,
                    ch_stride as u32,
                    q_elems as u32,
                    kh as u32,
                    st as u32,
                    eps,
                    bt as u32,
                )
                .unwrap();
            let qn = qn_d.to_host_vec(&gpu.stream).unwrap();
            let kn = kn_d.to_host_vec(&gpu.stream).unwrap();
            let mut qn_w = Vec::new();
            let mut kn_w = Vec::new();
            for t in 0..bt {
                let mut qt = zeros(&gpu, q_elems);
                let mut kt = zeros(&gpu, q_elems);
                kernels
                    .gdn_l2_norm_ptr(
                        &gpu,
                        g_d.cu_deviceptr() + (t * ch_stride * 4) as u64,
                        q_elems,
                        &mut qt,
                        st as u32,
                        eps,
                    )
                    .unwrap();
                kernels
                    .gdn_l2_norm_ptr(
                        &gpu,
                        g_d.cu_deviceptr() + ((t * ch_stride + q_elems) * 4) as u64,
                        q_elems,
                        &mut kt,
                        st as u32,
                        eps,
                    )
                    .unwrap();
                qn_w.extend_from_slice(&qt.to_host_vec(&gpu.stream).unwrap());
                kn_w.extend_from_slice(&kt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&qn, &qn_w, "gdn_l2_norm_qk_batch qn");
            b_close(&kn, &kn_w, "gdn_l2_norm_qk_batch kn");
        }
        // recurrence
        {
            let state0 = b_rand(vh * st * st, 9);
            let ch_stride = 8192usize;
            let v_off = 2 * kh * st;
            let qn = b_rand(bt * kh * st, 10);
            let kn = b_rand(bt * kh * st, 11);
            let g_conv = b_rand(bt * ch_stride, 12);
            let beta = b_rand(bt * vh, 13);
            let g = b_rand(bt * vh, 14);
            let state_d = h2d(&gpu, &state0);
            let mut state_d = state_d;
            let qn_d = h2d(&gpu, &qn);
            let kn_d = h2d(&gpu, &kn);
            let gc_d = h2d(&gpu, &g_conv);
            let beta_d = h2d(&gpu, &beta);
            let g_d = h2d(&gpu, &g);
            let mut out_d = zeros(&gpu, bt * vh * st);
            kernels
                .gdn_recurrence_batch(
                    &gpu,
                    &mut state_d,
                    &qn_d,
                    &kn_d,
                    &gc_d,
                    v_off as u32,
                    ch_stride as u32,
                    &beta_d,
                    &g_d,
                    &mut out_d,
                    st as u32,
                    kh as u32,
                    vh as u32,
                    bt as u32,
                )
                .unwrap();
            let out = out_d.to_host_vec(&gpu.stream).unwrap();
            let state = state_d.to_host_vec(&gpu.stream).unwrap();
            let mut st_cur = state0.clone();
            let mut out_w = vec![0.0f32; bt * vh * st];
            for t in 0..bt {
                let qt = h2d(&gpu, &qn[t * kh * st..(t + 1) * kh * st]);
                let kt = h2d(&gpu, &kn[t * kh * st..(t + 1) * kh * st]);
                let vt = h2d(
                    &gpu,
                    &g_conv[t * ch_stride + v_off..t * ch_stride + v_off + vh * st],
                );
                let bt_d = h2d(&gpu, &beta[t * vh..(t + 1) * vh]);
                let gt_d = h2d(&gpu, &g[t * vh..(t + 1) * vh]);
                let mut state_t = h2d(&gpu, &st_cur);
                let mut ot = zeros(&gpu, vh * st);
                kernels
                    .gdn_recurrence(
                        &gpu,
                        &mut state_t,
                        &qt,
                        &kt,
                        &vt,
                        &bt_d,
                        &gt_d,
                        &mut ot,
                        st as u32,
                        kh as u32,
                        vh as u32,
                    )
                    .unwrap();
                st_cur = state_t.to_host_vec(&gpu.stream).unwrap();
                out_w[t * vh * st..(t + 1) * vh * st]
                    .copy_from_slice(&ot.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&out, &out_w, "gdn_recurrence_batch out");
            b_close(&state, &st_cur, "gdn_recurrence_batch state");
        }
    }

    #[test]
    fn batched_gdn_wy_matches_recurrence() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");
        let (st, kh, vh) = (128usize, 2usize, 4usize);
        for &bt in &[32usize, 37, 64] {
            let ch_stride = 2 * kh * st + vh * st;
            let v_off = 2 * kh * st;
            let state0 = b_rand(vh * st * st, 9);
            let qscale_unit = 1.0 / (st as f32).sqrt();
            let qn: Vec<f32> = b_rand(bt * kh * st, 10)
                .into_iter()
                .map(|v| v * qscale_unit)
                .collect();
            let kn: Vec<f32> = b_rand(bt * kh * st, 11)
                .into_iter()
                .map(|v| v * qscale_unit)
                .collect();
            let g_conv = b_rand(bt * ch_stride, 12);
            let beta: Vec<f32> = b_rand(bt * vh, 13)
                .into_iter()
                .map(|v| 0.5 * (v + 1.0))
                .collect();
            let g: Vec<f32> = b_rand(bt * vh, 14)
                .into_iter()
                .map(|v| -0.05 * (v.abs() + 0.1))
                .collect();
            // recurrence reference
            let qn_d = h2d(&gpu, &qn);
            let kn_d = h2d(&gpu, &kn);
            let gc_d = h2d(&gpu, &g_conv);
            let beta_d = h2d(&gpu, &beta);
            let g_d = h2d(&gpu, &g);
            let state_ref_d = h2d(&gpu, &state0);
            let mut state_ref_d = state_ref_d;
            let mut out_ref_d = zeros(&gpu, bt * vh * st);
            kernels
                .gdn_recurrence_batch(
                    &gpu,
                    &mut state_ref_d,
                    &qn_d,
                    &kn_d,
                    &gc_d,
                    v_off as u32,
                    ch_stride as u32,
                    &beta_d,
                    &g_d,
                    &mut out_ref_d,
                    st as u32,
                    kh as u32,
                    vh as u32,
                    bt as u32,
                )
                .unwrap();
            let out_ref = out_ref_d.to_host_vec(&gpu.stream).unwrap();
            let state_ref = state_ref_d.to_host_vec(&gpu.stream).unwrap();
            // WY
            let n_sub = bt.div_ceil(32);
            let mut gamma_d = zeros(&gpu, n_sub * vh * 32);
            let mut t_d = zeros(&gpu, n_sub * vh * 32 * 32);
            let mut p_d = zeros(&gpu, n_sub * vh * 32 * 32);
            kernels
                .gdn_wy_prep_batch(
                    &gpu,
                    &qn_d,
                    &kn_d,
                    &beta_d,
                    &g_d,
                    &mut gamma_d,
                    &mut t_d,
                    &mut p_d,
                    bt as u32,
                    kh as u32,
                    vh as u32,
                )
                .unwrap();
            let mut state_wy_d = h2d(&gpu, &state0);
            let mut out_wy_d = zeros(&gpu, bt * vh * st);
            kernels
                .gdn_wy_scan_batch(
                    &gpu,
                    &mut state_wy_d,
                    &qn_d,
                    &kn_d,
                    &gc_d,
                    &beta_d,
                    &gamma_d,
                    &t_d,
                    &p_d,
                    &mut out_wy_d,
                    v_off as u32,
                    ch_stride as u32,
                    bt as u32,
                    kh as u32,
                    vh as u32,
                )
                .unwrap();
            let out_wy = out_wy_d.to_host_vec(&gpu.stream).unwrap();
            let state_wy = state_wy_d.to_host_vec(&gpu.stream).unwrap();
            let mut max_out = 0.0f32;
            let mut max_st = 0.0f32;
            for (&a, &b) in out_wy.iter().zip(&out_ref) {
                let d = (a - b).abs();
                if d > max_out {
                    max_out = d;
                }
            }
            for (&a, &b) in state_wy.iter().zip(&state_ref) {
                let d = (a - b).abs();
                if d > max_st {
                    max_st = d;
                }
            }
            eprintln!("bt={bt}: max_out={max_out:.3e} max_state={max_st:.3e}");
            assert!(max_out < 1e-3, "bt={bt} WY out mismatch {max_out}");
            assert!(max_st < 1e-3, "bt={bt} WY state mismatch {max_st}");
        }
    }

    fn finite_f16(seed: u32) -> u16 {
        let m = (seed % 1024) as u16;
        let e = 13 + ((seed / 1024) % 3) as u16;
        (e << 10) | m
    }

    #[test]
    fn batched_attention_kernels_match_per_token() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");
        let (bt, n_head, n_kv) = (3usize, 16usize, 2usize);
        let hd = 256usize;
        let eps = 1e-5f32;
        let theta = 0.5f32;
        let n_rot = 64u32;
        let pos0 = 5usize;
        let state_b = state_dev(&gpu, 0, pos0 as u32, 0);

        // qk_prep_batch
        {
            let nh_q = n_head * 2 * hd;
            let nh_k = n_kv * hd;
            let qg = b_rand(bt * nh_q, 21);
            let kk = b_rand(bt * nh_k, 22);
            let q_norm = b_rand(hd, 23);
            let k_norm = b_rand(hd, 24);
            let mut qg_d = h2d(&gpu, &qg);
            let kk_d = h2d(&gpu, &kk);
            let mut kn_d = zeros(&gpu, bt * nh_k);
            let qn_d = h2d(&gpu, &q_norm);
            let knorm_d = h2d(&gpu, &k_norm);
            kernels
                .qk_prep_batch(
                    &gpu,
                    &mut qg_d,
                    &kk_d,
                    &mut kn_d,
                    &qn_d,
                    &knorm_d,
                    pos0 as u32,
                    &state_b,
                    theta,
                    eps,
                    n_rot,
                    n_head as u32,
                    n_kv as u32,
                    bt as u32,
                )
                .unwrap();
            let qg_out = qg_d.to_host_vec(&gpu.stream).unwrap();
            let kn_out = kn_d.to_host_vec(&gpu.stream).unwrap();
            let mut qg_w = Vec::new();
            let mut kn_w = Vec::new();
            for t in 0..bt {
                let mut qgt = h2d(&gpu, &qg[t * nh_q..(t + 1) * nh_q]);
                let kkt = h2d(&gpu, &kk[t * nh_k..(t + 1) * nh_k]);
                let mut knt = zeros(&gpu, nh_k);
                let state = state_dev(&gpu, 0, (pos0 + t) as u32, 0);
                kernels
                    .qk_prep(
                        &gpu,
                        &mut qgt,
                        &kkt,
                        &mut knt,
                        &qn_d,
                        &knorm_d,
                        &state,
                        theta,
                        eps,
                        n_rot,
                        n_head as u32,
                        n_kv as u32,
                    )
                    .unwrap();
                qg_w.extend_from_slice(&qgt.to_host_vec(&gpu.stream).unwrap());
                kn_w.extend_from_slice(&knt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&qg_out, &qg_w, "qk_prep_batch qg");
            b_close(&kn_out, &kn_w, "qk_prep_batch kn");
        }

        // kv_append_batch
        {
            let per = n_kv * hd;
            let kn = b_rand(bt * per, 25);
            let vv = b_rand(bt * per, 26);
            let rows = (pos0 + bt) * per;
            let mut kk_d = DeviceBuffer::<u16>::zeroed(&gpu.stream, rows).unwrap();
            let mut kv_d = DeviceBuffer::<u16>::zeroed(&gpu.stream, rows).unwrap();
            let kn_d = h2d(&gpu, &kn);
            let vv_d = h2d(&gpu, &vv);
            kernels
                .kv_append_batch(
                    &gpu,
                    &kn_d,
                    &vv_d,
                    &mut kk_d,
                    &mut kv_d,
                    pos0 as u32,
                    &state_b,
                    0,
                    n_kv as u32,
                    hd as u32,
                    bt as u32,
                )
                .unwrap();
            let got_k = kk_d.to_host_vec(&gpu.stream).unwrap();
            let got_v = kv_d.to_host_vec(&gpu.stream).unwrap();
            let mut kk_w = vec![0u16; rows];
            let mut kv_w = vec![0u16; rows];
            for t in 0..bt {
                let mut kd = DeviceBuffer::from_host(&gpu.stream, &kk_w).unwrap();
                let mut vd = DeviceBuffer::from_host(&gpu.stream, &kv_w).unwrap();
                let knt = h2d(&gpu, &kn[t * per..(t + 1) * per]);
                let vvt = h2d(&gpu, &vv[t * per..(t + 1) * per]);
                let state = state_dev(&gpu, 0, (pos0 + t) as u32, 0);
                kernels
                    .kv_append(
                        &gpu,
                        &knt,
                        &vvt,
                        &mut kd,
                        &mut vd,
                        &state,
                        n_kv as u32,
                        hd as u32,
                    )
                    .unwrap();
                kk_w = kd.to_host_vec(&gpu.stream).unwrap();
                kv_w = vd.to_host_vec(&gpu.stream).unwrap();
            }
            assert_eq!(got_k, kk_w, "kv_append_batch k");
            assert_eq!(got_v, kv_w, "kv_append_batch v");
        }

        // rope_batch (indexer-query shape)
        {
            let (hdim, hpt) = (128usize, 4usize);
            let x = b_rand(bt * hpt * hdim, 27);
            let mut x_d = h2d(&gpu, &x);
            kernels
                .rope_batch(
                    &gpu,
                    &mut x_d,
                    hdim as u32,
                    n_rot,
                    pos0 as u32,
                    &state_b,
                    hpt as u32,
                    theta,
                    bt as u32,
                )
                .unwrap();
            let got = x_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let mut xt = h2d(&gpu, &x[t * hpt * hdim..(t + 1) * hpt * hdim]);
                let state = state_dev(&gpu, 0, (pos0 + t) as u32, 0);
                kernels
                    .rope(&gpu, &mut xt, hdim as u32, n_rot, &state, theta)
                    .unwrap();
                want.extend_from_slice(&xt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "rope_batch");
        }

        // attend_batch: dense and cells paths
        {
            let gqa = (n_head / n_kv) as u32;
            let rows = (pos0 + bt) * n_kv * hd;
            let kv_k: Vec<u16> = (0..rows).map(|i| finite_f16(i as u32 * 7 + 3)).collect();
            let kv_v: Vec<u16> = (0..rows).map(|i| finite_f16(i as u32 * 13 + 5)).collect();
            let kvk_d = DeviceBuffer::from_host(&gpu.stream, &kv_k).unwrap();
            let kvv_d = DeviceBuffer::from_host(&gpu.stream, &kv_v).unwrap();
            let qg = b_rand(bt * n_head * 2 * hd, 28);
            let qg_d = h2d(&gpu, &qg);
            let empty = DeviceBuffer::<u32>::zeroed(&gpu.stream, 0).unwrap();
            let mut out_d = zeros(&gpu, bt * n_head * hd);
            kernels
                .attend_batch(
                    &gpu,
                    &qg_d,
                    &kvk_d,
                    &kvv_d,
                    &empty,
                    &empty,
                    &mut out_d,
                    pos0 as u32,
                    &state_b,
                    0,
                    n_head as u32,
                    n_kv as u32,
                    gqa,
                    bt as u32,
                )
                .unwrap();
            let got = out_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let qgt = h2d(&gpu, &qg[t * n_head * 2 * hd..(t + 1) * n_head * 2 * hd]);
                let mut ot = zeros(&gpu, n_head * hd);
                let state = state_dev(&gpu, 0, (pos0 + t) as u32, 0);
                kernels
                    .attend_dense(
                        &gpu,
                        &qgt,
                        &kvk_d,
                        &kvv_d,
                        &empty,
                        &mut ot,
                        &state,
                        (pos0 + t + 1) as u32,
                        n_head as u32,
                        n_kv as u32,
                        gqa,
                    )
                    .unwrap();
                want.extend_from_slice(&ot.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "attend_batch dense");

            // cells path: per-token selected cells, varying counts
            let width = 4usize;
            let mut cells = vec![0u32; bt * width];
            let mut counts = vec![0u32; bt];
            for t in 0..bt {
                let n = pos0 + t + 1;
                let c = (t + 2).min(width).min(n);
                counts[t] = c as u32;
                for j in 0..c {
                    cells[t * width + j] = (j * 3 % n) as u32;
                }
                for j in 0..c {
                    cells[t * width + j] = ((j * n / c) as u32).min((n - 1) as u32);
                }
            }
            let cells_d = DeviceBuffer::from_host(&gpu.stream, &cells).unwrap();
            let counts_d = DeviceBuffer::from_host(&gpu.stream, &counts).unwrap();
            let mut out2_d = zeros(&gpu, bt * n_head * hd);
            kernels
                .attend_batch(
                    &gpu,
                    &qg_d,
                    &kvk_d,
                    &kvv_d,
                    &cells_d,
                    &counts_d,
                    &mut out2_d,
                    pos0 as u32,
                    &state_b,
                    width as u32,
                    n_head as u32,
                    n_kv as u32,
                    gqa,
                    bt as u32,
                )
                .unwrap();
            let got2 = out2_d.to_host_vec(&gpu.stream).unwrap();
            let mut want2 = Vec::new();
            for t in 0..bt {
                let qgt = h2d(&gpu, &qg[t * n_head * 2 * hd..(t + 1) * n_head * 2 * hd]);
                let ct = counts[t] as usize;
                let cells_t =
                    DeviceBuffer::from_host(&gpu.stream, &cells[t * width..t * width + ct])
                        .unwrap();
                let mut ot = zeros(&gpu, n_head * hd);
                let state = state_dev(&gpu, 0, (pos0 + t) as u32, 0);
                kernels
                    .attend_dense(
                        &gpu,
                        &qgt,
                        &kvk_d,
                        &kvv_d,
                        &cells_t,
                        &mut ot,
                        &state,
                        ct as u32,
                        n_head as u32,
                        n_kv as u32,
                        gqa,
                    )
                    .unwrap();
                want2.extend_from_slice(&ot.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got2, &want2, "attend_batch cells");
        }
    }

    #[test]
    fn batched_row_kernels_match_per_token() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");
        let bt = 3usize;

        // hc_bcast_batch
        {
            let (n, hc) = (2048usize, 4usize);
            let x = b_rand(bt * n, 31);
            let x_d = h2d(&gpu, &x);
            let mut res_d = zeros(&gpu, bt * hc * n);
            kernels
                .hc_bcast_batch(&gpu, &x_d, &mut res_d, n as u32, hc as u32, bt as u32)
                .unwrap();
            let got = res_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let xt = h2d(&gpu, &x[t * n..(t + 1) * n]);
                let mut rt = zeros(&gpu, hc * n);
                kernels
                    .hc_bcast(&gpu, &xt, &mut rt, n as u32, hc as u32)
                    .unwrap();
                want.extend_from_slice(&rt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "hc_bcast_batch");
        }
        // hc_grouped_norm_batch, hc_mix_mean_batch, hc_combine_batch
        {
            let (n, hc) = (2048usize, 4usize);
            let eps = 1e-5f32;
            let res = b_rand(bt * hc * n, 32);
            let gamma = b_rand(hc * n, 33);
            let res_d = h2d(&gpu, &res);
            let gamma_d = h2d(&gpu, &gamma);
            let mut xn_d = zeros(&gpu, bt * hc * n);
            kernels
                .hc_grouped_norm_batch(
                    &gpu, &res_d, &gamma_d, &mut xn_d, n as u32, hc as u32, eps, bt as u32,
                )
                .unwrap();
            let got = xn_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let rt = h2d(&gpu, &res[t * hc * n..(t + 1) * hc * n]);
                let mut xt = zeros(&gpu, hc * n);
                kernels
                    .hc_grouped_norm(&gpu, &rt, &gamma_d, &mut xt, n as u32, hc as u32, eps)
                    .unwrap();
                want.extend_from_slice(&xt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "hc_grouped_norm_batch");

            let gate = b_rand(bt * hc * n, 34);
            let gate_d = h2d(&gpu, &gate);
            let mut mixed_d = zeros(&gpu, bt * n);
            let inv = 1.0 / hc as f32;
            kernels
                .hc_mix_mean_batch(
                    &gpu,
                    &xn_d,
                    &gate_d,
                    &mut mixed_d,
                    n as u32,
                    hc as u32,
                    inv,
                    bt as u32,
                )
                .unwrap();
            let got = mixed_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let xnt = h2d(
                    &gpu,
                    &xn_d.to_host_vec(&gpu.stream).unwrap()[t * hc * n..(t + 1) * hc * n],
                );
                let gt = h2d(&gpu, &gate[t * hc * n..(t + 1) * hc * n]);
                let mut mt = zeros(&gpu, n);
                kernels
                    .hc_mix_mean(&gpu, &xnt, &gt, &mut mt, n as u32, hc as u32, inv)
                    .unwrap();
                want.extend_from_slice(&mt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "hc_mix_mean_batch");

            let block_out = b_rand(bt * n, 35);
            let inject = b_rand(bt * hc, 36);
            let bo_d = h2d(&gpu, &block_out);
            let inj_d = h2d(&gpu, &inject);
            let mut res2_d = h2d(&gpu, &res);
            kernels
                .hc_combine_batch(
                    &gpu,
                    &mut res2_d,
                    &bo_d,
                    &inj_d,
                    n as u32,
                    hc as u32,
                    inv,
                    bt as u32,
                )
                .unwrap();
            let got = res2_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let mut rt = h2d(&gpu, &res[t * hc * n..(t + 1) * hc * n]);
                let bot = h2d(&gpu, &block_out[t * n..(t + 1) * n]);
                let injt = h2d(&gpu, &inject[t * hc..(t + 1) * hc]);
                kernels
                    .hc_combine(&gpu, &mut rt, &bot, &injt, n as u32, hc as u32, inv)
                    .unwrap();
                want.extend_from_slice(&rt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "hc_combine_batch");
        }
        // weighted_add_batch, shared_add_batch
        {
            let (n, k) = (2048usize, 8usize);
            let contribs = b_rand(bt * k * n, 37);
            let weights = b_rand(bt * k, 38);
            let c_d = h2d(&gpu, &contribs);
            let w_d = h2d(&gpu, &weights);
            let mut out_d = zeros(&gpu, bt * n);
            kernels
                .weighted_add_batch(&gpu, &mut out_d, &c_d, &w_d, k as u32, n as u32, bt as u32)
                .unwrap();
            let got = out_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let ct = h2d(&gpu, &contribs[t * k * n..(t + 1) * k * n]);
                let wt = h2d(&gpu, &weights[t * k..(t + 1) * k]);
                let mut ot = zeros(&gpu, n);
                kernels
                    .weighted_add(&gpu, &mut ot, &ct, &wt, k as u32, n as u32)
                    .unwrap();
                want.extend_from_slice(&ot.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "weighted_add_batch");

            let sh = b_rand(bt * n, 39);
            let shgate = b_rand(bt, 40);
            let sh_d = h2d(&gpu, &sh);
            let sg_d = h2d(&gpu, &shgate);
            let mut out2_d = zeros(&gpu, bt * n);
            kernels
                .shared_add_batch(&gpu, &mut out2_d, &sh_d, &sg_d, n as u32, bt as u32)
                .unwrap();
            let got = out2_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let mut ot = zeros(&gpu, n);
                let sht = h2d(&gpu, &sh[t * n..(t + 1) * n]);
                let sgt = h2d(&gpu, &shgate[t..t + 1]);
                kernels.shared_add(&gpu, &mut ot, &sht, &sgt).unwrap();
                want.extend_from_slice(&ot.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "shared_add_batch");
        }
        // softmax_rows, rms_norm_rows, sigmoid_mul_rows, silu_mul_rows, silu_scaled_rows
        {
            let logits = b_rand(bt * 256, 41);
            let mut l_d = h2d(&gpu, &logits);
            kernels
                .softmax_rows(&gpu, &mut l_d, 256, bt as u32)
                .unwrap();
            let got = l_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let mut lt = h2d(&gpu, &logits[t * 256..(t + 1) * 256]);
                kernels.softmax_1d(&gpu, &mut lt, 256).unwrap();
                want.extend_from_slice(&lt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "softmax_rows");

            let (n, nrows) = (128usize, bt * 32usize);
            let x = b_rand(nrows * n, 42);
            let gm = b_rand(n, 43);
            let x_d = h2d(&gpu, &x);
            let gm_d = h2d(&gpu, &gm);
            let mut o_d = zeros(&gpu, nrows * n);
            kernels
                .rms_norm_rows(&gpu, &x_d, &gm_d, &mut o_d, n as u32, 1e-5, nrows as u32)
                .unwrap();
            let got = o_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for r in 0..nrows {
                let xt = h2d(&gpu, &x[r * n..(r + 1) * n]);
                let mut ot = zeros(&gpu, n);
                kernels
                    .rms_norm(&gpu, &xt, &gm_d, &mut ot, n as u32, 1e-5)
                    .unwrap();
                want.extend_from_slice(&ot.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "rms_norm_rows");

            let n2 = 4096usize;
            let x = b_rand(bt * n2, 44);
            let z = b_rand(bt * n2, 45);
            let mut x_d = h2d(&gpu, &x);
            let z_d = h2d(&gpu, &z);
            kernels
                .sigmoid_mul_rows(&gpu, &mut x_d, &z_d, n2 as u32, bt as u32)
                .unwrap();
            let got = x_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let mut xt = h2d(&gpu, &x[t * n2..(t + 1) * n2]);
                let zt = h2d(&gpu, &z[t * n2..(t + 1) * n2]);
                kernels.sigmoid_mul(&gpu, &mut xt, &zt).unwrap();
                want.extend_from_slice(&xt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "sigmoid_mul_rows");

            let x = b_rand(bt * 512, 46);
            let y = b_rand(bt * 512, 47);
            let mut x_d = h2d(&gpu, &x);
            let y_d = h2d(&gpu, &y);
            kernels
                .silu_mul_rows(&gpu, &mut x_d, &y_d, 512, bt as u32)
                .unwrap();
            let got = x_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let mut xt = h2d(&gpu, &x[t * 512..(t + 1) * 512]);
                let yt = h2d(&gpu, &y[t * 512..(t + 1) * 512]);
                kernels.silu_mul(&gpu, &mut xt, &yt).unwrap();
                want.extend_from_slice(&xt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "silu_mul_rows");

            let x = b_rand(bt * 256, 48);
            let mut x_d = h2d(&gpu, &x);
            kernels
                .silu_scaled_rows(&gpu, &mut x_d, 0.25, 256, bt as u32)
                .unwrap();
            let got = x_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let mut xt = h2d(&gpu, &x[t * 256..(t + 1) * 256]);
                kernels.silu_scaled(&gpu, &mut xt, 0.25).unwrap();
                want.extend_from_slice(&xt.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "silu_scaled_rows");
        }
        // vec_dot_batch
        {
            let (n, n2) = (2048usize, 2048usize);
            let a = b_rand(bt * n, 49);
            let b = b_rand(n2, 50);
            let a_d = h2d(&gpu, &a);
            let b_d = h2d(&gpu, &b);
            let mut o_d = zeros(&gpu, bt);
            kernels
                .vec_dot_batch(&gpu, &a_d, &b_d, &mut o_d, n as u32, bt as u32)
                .unwrap();
            let got = o_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for t in 0..bt {
                let at = h2d(&gpu, &a[t * n..(t + 1) * n]);
                let mut ot = zeros(&gpu, 1);
                kernels.vec_dot(&gpu, &at, &b_d, &mut ot, n as u32).unwrap();
                want.push(ot.to_host_vec(&gpu.stream).unwrap()[0]);
            }
            b_close(&got, &want, "vec_dot_batch");
        }
        // q5k_embed_batch
        {
            let nb = 8usize;
            let tokens = [3u32, 0, 1];
            let table_rows = 4usize;
            let mut w = Vec::new();
            for r in 0..table_rows {
                w.extend_from_slice(&b_blob(176, nb, 0, 300 + r as u32, true));
            }
            let w_d = DeviceBuffer::from_host(&gpu.stream, &w).unwrap();
            let rows_d = DeviceBuffer::from_host(&gpu.stream, &tokens).unwrap();
            let mut out_d = zeros(&gpu, bt * nb * 256);
            kernels
                .q5k_embed_batch(&gpu, &w_d, &mut out_d, &rows_d, nb as u32, bt as u32)
                .unwrap();
            let got = out_d.to_host_vec(&gpu.stream).unwrap();
            let mut want = Vec::new();
            for &tok in &tokens {
                let mut ot = zeros(&gpu, nb * 256);
                let state = state_dev(&gpu, tok, 0, 0);
                kernels
                    .q5k_dequant_row(&gpu, &w_d, &mut ot, &state, nb as u32)
                    .unwrap();
                want.extend_from_slice(&ot.to_host_vec(&gpu.stream).unwrap());
            }
            b_close(&got, &want, "q5k_embed_batch");
        }
        // moe_router_topk_batch
        {
            use inferram::backend::nvidia::device::MappedHost;
            const NEXP: usize = 256;
            const K: usize = 8;
            let logits = b_rand(bt * NEXP, 51);
            let mut l_d = h2d(&gpu, &logits);
            kernels
                .softmax_rows(&gpu, &mut l_d, NEXP as u32, bt as u32)
                .unwrap();
            let mut sel_d = DeviceBuffer::<u32>::zeroed(&gpu.stream, bt * K).unwrap();
            let mut w_d = zeros(&gpu, bt * K);
            kernels
                .moe_router_topk_batch(
                    &gpu,
                    &l_d,
                    &mut sel_d,
                    &mut w_d,
                    NEXP as u32,
                    K as u32,
                    bt as u32,
                )
                .unwrap();
            let sel = sel_d.to_host_vec(&gpu.stream).unwrap();
            let weights = w_d.to_host_vec(&gpu.stream).unwrap();
            let doorbell = DeviceBuffer::<u32>::zeroed(&gpu.stream, NEXP).unwrap();
            let shared = MappedHost::zeroed(&gpu.ctx, 32).unwrap();
            let mut sel_w = Vec::new();
            let mut weights_w = Vec::new();
            for t in 0..bt {
                let mut lt = h2d(&gpu, &logits[t * NEXP..(t + 1) * NEXP]);
                kernels.softmax_1d(&gpu, &mut lt, NEXP as u32).unwrap();
                let mut st_d = DeviceBuffer::<u32>::zeroed(&gpu.stream, K).unwrap();
                let mut wt_d = zeros(&gpu, K);
                let mut mask = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).unwrap();
                let state = state_dev(&gpu, 0, 0, t as u32);
                kernels
                    .moe_router_topk(
                        &gpu,
                        &lt,
                        &mut st_d,
                        &mut wt_d,
                        &doorbell,
                        &mut mask,
                        shared.dev_slice(16, 2 + K),
                        shared.dev_slice(0, 1),
                        &state,
                        0,
                        NEXP as u32,
                        K as u32,
                        NEXP as u32,
                    )
                    .unwrap();
                sel_w.extend_from_slice(&st_d.to_host_vec(&gpu.stream).unwrap());
                weights_w.extend_from_slice(&wt_d.to_host_vec(&gpu.stream).unwrap());
            }
            assert_eq!(sel, sel_w, "moe_router_topk_batch sel");
            b_close(&weights, &weights_w, "moe_router_topk_batch weights");
        }
    }

    fn b_tiles_w(sel: &[u32], tw: usize, reverse_chunks: bool) -> Vec<u32> {
        let mut order: Vec<u32> = (0..sel.len() as u32).collect();
        order.sort_by_key(|&e| sel[e as usize]);
        let mut tiles: Vec<u32> = Vec::new();
        let mut i = 0usize;
        while i < order.len() {
            let eid = sel[order[i] as usize];
            let start = i;
            while i < order.len() && sel[order[i] as usize] == eid {
                i += 1;
            }
            let mut j = start;
            while j < i {
                let take = (i - j).min(tw);
                for k in 0..tw {
                    tiles.push(if k < take { order[j + k] } else { u32::MAX });
                }
                j += take;
            }
        }
        if reverse_chunks {
            let mut rev = Vec::with_capacity(tiles.len());
            for chunk in tiles.chunks_exact(tw).rev() {
                rev.extend_from_slice(chunk);
            }
            tiles = rev;
        }
        tiles
    }

    fn b_rms_pair(got: &[f32], want: &[f32], valid: &[bool], what: &str) -> f64 {
        let (mut d2, mut r2) = (0.0f64, 0.0f64);
        for i in 0..valid.len() {
            if valid[i] {
                assert!(
                    got[i].is_finite() && want[i].is_finite(),
                    "{what}[{i}]: non-finite {} / {}",
                    got[i],
                    want[i]
                );
                let d = (got[i] - want[i]) as f64;
                d2 += d * d;
                r2 += (want[i] as f64) * (want[i] as f64);
            }
        }
        (d2 / r2.max(1e-30)).sqrt()
    }

    #[test]
    fn batched_moe_tc_kernels_match_scalar() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");
        const NEXP: usize = 256;
        const K: usize = 8;
        let combos = [
            (
                "iq4xs",
                "q5k",
                136usize,
                512 * 8 * 136,
                176usize,
                2048 * 2 * 176,
                0usize,
            ),
            ("q4k", "q5k", 144, 512 * 8 * 144, 176, 2048 * 2 * 176, 0),
            ("q5k", "q6k", 176, 512 * 8 * 176, 210, 2048 * 2 * 210, 208),
        ];
        for (gk, dk, gsb, gbytes, dsb, dbytes, doff) in combos {
            let (bt, seed) = (8usize, 19u32);
            // Counts include padded groups and one group spanning several 16-token tiles.
            let counts = [1usize, 2, 3, 4, 5, 8, 9, 16, 12, 4];
            assert_eq!(counts.iter().sum::<usize>(), bt * K);
            let mut sel = vec![0u32; bt * K];
            let mut pos = 0usize;
            for (eid, &c) in counts.iter().enumerate() {
                for _ in 0..c {
                    sel[(pos * 29) % (bt * K)] = eid as u32;
                    pos += 1;
                }
            }
            assert_eq!(pos, bt * K);
            let mut uniq: Vec<u32> = sel.clone();
            uniq.sort();
            uniq.dedup();
            let mut gate = Vec::new();
            let mut up = Vec::new();
            let mut down = Vec::new();
            for (i, _) in uniq.iter().enumerate() {
                gate.extend_from_slice(&b_blob(
                    gsb,
                    gbytes / gsb,
                    0,
                    seed + i as u32,
                    gk != "iq4xs",
                ));
                up.extend_from_slice(&b_blob(
                    gsb,
                    gbytes / gsb,
                    0,
                    seed + 100 + i as u32,
                    gk != "iq4xs",
                ));
                down.extend_from_slice(&b_blob(
                    dsb,
                    dbytes / dsb,
                    doff,
                    seed + 200 + i as u32,
                    dk == "q5k",
                ));
            }
            let gate_dev = DeviceBuffer::from_host(&gpu.stream, &gate).expect("gate");
            let up_dev = DeviceBuffer::from_host(&gpu.stream, &up).expect("up");
            let down_dev = DeviceBuffer::from_host(&gpu.stream, &down).expect("down");
            let mut table = vec![0u64; NEXP * 3];
            for (i, &e) in uniq.iter().enumerate() {
                table[e as usize * 3] = gate_dev.cu_deviceptr() + (i * gbytes) as u64;
                table[e as usize * 3 + 1] = up_dev.cu_deviceptr() + (i * gbytes) as u64;
                table[e as usize * 3 + 2] = down_dev.cu_deviceptr() + (i * dbytes) as u64;
            }
            let table_dev = DeviceBuffer::from_host(&gpu.stream, &table).expect("table");
            let x = b_rand(bt * 2048, seed + 7);
            let x_dev = h2d(&gpu, &x);
            let sel_dev = DeviceBuffer::from_host(&gpu.stream, &sel).expect("sel");
            let mut qx = DeviceBuffer::<u32>::zeroed(&gpu.stream, bt * 512).expect("qx");
            let mut qxs = zeros(&gpu, bt * 64);
            let mut qxsum = zeros(&gpu, bt * 64);
            kernels
                .quant_act_rows(&gpu, &x_dev, &mut qx, &mut qxs, &mut qxsum, bt as u32, 64)
                .unwrap();
            let mut valid_act = vec![false; bt * K * 512];
            let mut valid_down = vec![false; bt * K * 2048];
            for e in 0..bt * K {
                for r in 0..512 {
                    valid_act[e * 512 + r] = true;
                }
                for r in 0..2048 {
                    valid_down[e * 2048 + r] = true;
                }
            }
            for (label, reverse_chunks, tile_offset) in [
                ("sorted", false, 0u32),
                ("reversed_tiles", true, 0),
                ("offset_sentinel", false, 1),
            ] {
                // scalar reference tiles (4-entry)
                let tiles4 = b_tiles_w(&sel, 4, false);
                let n4 = (tiles4.len() / 4) as u32;
                let tiles4_dev = DeviceBuffer::from_host(&gpu.stream, &tiles4).expect("tiles4");
                let mut act_ref = zeros(&gpu, bt * K * 512);
                match gk {
                    "iq4xs" => kernels
                        .moe_gateup_silu_iq4xs_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &x_dev,
                            &mut act_ref,
                            &tiles4_dev,
                            n4,
                            bt as u32,
                            0,
                        )
                        .unwrap(),
                    "q4k" => kernels
                        .moe_gateup_silu_q4k_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &x_dev,
                            &mut act_ref,
                            &tiles4_dev,
                            n4,
                            bt as u32,
                            0,
                        )
                        .unwrap(),
                    _ => kernels
                        .moe_gateup_silu_q5k_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &x_dev,
                            &mut act_ref,
                            &tiles4_dev,
                            n4,
                            bt as u32,
                            0,
                        )
                        .unwrap(),
                }
                // TC tiles (32-entry), optionally reversed and offset
                let mut tiles32 = b_tiles_w(&sel, 32, reverse_chunks);
                let nt = (tiles32.len() / 32) as u32;
                if tile_offset != 0 {
                    let mut sh = vec![u32::MAX; 32 * tile_offset as usize];
                    sh.extend_from_slice(&tiles32);
                    tiles32 = sh;
                }
                let tiles32_dev = DeviceBuffer::from_host(&gpu.stream, &tiles32).expect("tiles32");
                let dtype = match gk {
                    "iq4xs" => 23u32,
                    "q4k" => 12,
                    _ => 13,
                };
                let mut act_tc = zeros(&gpu, bt * K * 512);
                kernels
                    .moe_gateup_silu_tc32(
                        &gpu,
                        &table_dev,
                        &sel_dev,
                        0,
                        NEXP as u32,
                        &qx,
                        &qxs,
                        &qxsum,
                        &mut act_tc,
                        &tiles32_dev,
                        nt,
                        bt as u32,
                        tile_offset,
                        dtype,
                    )
                    .unwrap();
                let act_ref_h = act_ref.to_host_vec(&gpu.stream).unwrap();
                let act_tc_h = act_tc.to_host_vec(&gpu.stream).unwrap();
                let rms = b_rms_pair(
                    &act_tc_h,
                    &act_ref_h,
                    &valid_act,
                    &format!("gateup {gk} {label}"),
                );
                eprintln!("gateup_tc {gk} {label}: rms_rel={rms:.3e}");
                assert!(rms <= 5e-2, "gateup_tc {gk} {label}: rms_rel {rms} > 5e-2");

                // down: use the TC gateup output as input for both scalar and TC down
                let mut contribs_ref = zeros(&gpu, bt * K * 2048);
                match dk {
                    "q5k" => kernels
                        .moe_down_q5k_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &act_tc,
                            &mut contribs_ref,
                            &tiles4_dev,
                            n4,
                            bt as u32,
                            0,
                        )
                        .unwrap(),
                    _ => kernels
                        .moe_down_q6k_batch(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &act_tc,
                            &mut contribs_ref,
                            &tiles4_dev,
                            n4,
                            bt as u32,
                            0,
                        )
                        .unwrap(),
                }
                let mut qa = DeviceBuffer::<u32>::zeroed(&gpu.stream, bt * K * 128).expect("qa");
                let mut qas = zeros(&gpu, bt * K * 16);
                let mut qasum = zeros(&gpu, bt * K * 16);
                kernels
                    .quant_act_tiles(
                        &gpu,
                        &act_tc,
                        &mut qa,
                        &mut qas,
                        &mut qasum,
                        &tiles32_dev,
                        nt,
                        tile_offset,
                    )
                    .unwrap();
                let mut contribs_tc = zeros(&gpu, bt * K * 2048);
                let ddtype = if dk == "q5k" { 13 } else { 14 };
                kernels
                    .moe_down_tc32(
                        &gpu,
                        &table_dev,
                        &sel_dev,
                        0,
                        NEXP as u32,
                        &qa,
                        &qas,
                        &qasum,
                        &mut contribs_tc,
                        &tiles32_dev,
                        nt,
                        bt as u32,
                        tile_offset,
                        ddtype,
                    )
                    .unwrap();
                let cr = contribs_ref.to_host_vec(&gpu.stream).unwrap();
                let ct = contribs_tc.to_host_vec(&gpu.stream).unwrap();
                let rms = b_rms_pair(&ct, &cr, &valid_down, &format!("down {dk} {label}"));
                eprintln!("down_tc {dk} {label}: rms_rel={rms:.3e}");
                assert!(rms <= 5e-2, "down_tc {dk} {label}: rms_rel {rms} > 5e-2");
            }
        }
        eprintln!("PASS batched_moe_tc_kernels_match_scalar");
    }

    #[test]
    fn moe_device_planner_and_wide_tc_match_scalar() {
        if skip_msg() {
            return;
        }
        let _serial = gpu_test_lock();
        let gpu = Gpu::new(0, 512).expect("gpu");
        let kernels = NvKernels::load(&gpu).expect("load kernels");
        const NEXP: usize = 256;
        const K: usize = 8;
        let bt = 32usize;
        let n_entries = bt * K;
        // Counts force multiple tiles per expert for tw 32/64/128.
        let mut sel = vec![0u32; n_entries];
        let mut want_counts = vec![0u32; NEXP];
        let mut pat = Vec::with_capacity(n_entries);
        pat.extend(std::iter::repeat_n(0u32, 200));
        pat.extend(std::iter::repeat_n(7u32, 30));
        pat.extend(std::iter::repeat_n(255u32, 26));
        for i in 0..n_entries {
            sel[i] = pat[(i * 37) % n_entries];
            want_counts[sel[i] as usize] += 1;
        }
        let sel_dev = DeviceBuffer::from_host(&gpu.stream, &sel).unwrap();
        let mut counts_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, NEXP).unwrap();
        kernels
            .moe_count_experts_256(
                &gpu,
                &sel_dev,
                &mut counts_dev,
                n_entries as u32,
                NEXP as u32,
            )
            .unwrap();
        assert_eq!(
            counts_dev.to_host_vec(&gpu.stream).unwrap(),
            want_counts,
            "planner counts"
        );
        let mut offsets_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, NEXP + 1).unwrap();
        let mut cursor_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, NEXP).unwrap();
        let mut order_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, n_entries).unwrap();
        kernels
            .moe_prefix_experts_256(
                &gpu,
                &counts_dev,
                &mut offsets_dev,
                &mut cursor_dev,
                NEXP as u32,
            )
            .unwrap();
        kernels
            .moe_scatter_order(
                &gpu,
                &sel_dev,
                &cursor_dev,
                &mut order_dev,
                n_entries as u32,
            )
            .unwrap();
        let _offsets = offsets_dev.to_host_vec(&gpu.stream).unwrap();
        let order = order_dev.to_host_vec(&gpu.stream).unwrap();
        let mut seen = vec![false; n_entries];
        for (i, &o) in order.iter().enumerate() {
            let o = o as usize;
            assert!(!seen[o], "duplicate entry {o}");
            seen[o] = true;
            if i > 0 {
                assert!(sel[order[i - 1] as usize] <= sel[o], "order not sorted");
            }
        }
        let mut meta_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, 4).unwrap();
        let perm: Vec<u32> = (0..NEXP as u32).collect();
        let perm_dev = DeviceBuffer::from_host(&gpu.stream, &perm).unwrap();

        let gbytes = 512 * 8 * 144usize;
        let dbytes = 2048 * 2 * 176usize;
        let gate = b_blob(144, gbytes / 144, 0, 41, true);
        let up = b_blob(144, gbytes / 144, 0, 42, true);
        let down = b_blob(176, dbytes / 176, 0, 43, true);
        let gate_dev = DeviceBuffer::from_host(&gpu.stream, &gate).unwrap();
        let up_dev = DeviceBuffer::from_host(&gpu.stream, &up).unwrap();
        let down_dev = DeviceBuffer::from_host(&gpu.stream, &down).unwrap();
        let mut table = vec![0u64; NEXP * 3];
        for e in [0usize, 7, 255] {
            table[e * 3] = gate_dev.cu_deviceptr();
            table[e * 3 + 1] = up_dev.cu_deviceptr();
            table[e * 3 + 2] = down_dev.cu_deviceptr();
        }
        let table_dev = DeviceBuffer::from_host(&gpu.stream, &table).unwrap();
        let x = b_rand(bt * 2048, 77);
        let x_dev = h2d(&gpu, &x);
        let mut qx = DeviceBuffer::<u32>::zeroed(&gpu.stream, bt * 512).unwrap();
        let mut qxs = zeros(&gpu, bt * 64);
        let mut qxsum = zeros(&gpu, bt * 64);
        kernels
            .quant_act_rows(&gpu, &x_dev, &mut qx, &mut qxs, &mut qxsum, bt as u32, 64)
            .unwrap();
        let tiles4 = b_tiles_w(&sel, 4, false);
        let n4 = (tiles4.len() / 4) as u32;
        let tiles4_dev = DeviceBuffer::from_host(&gpu.stream, &tiles4).unwrap();
        let mut act_ref = zeros(&gpu, n_entries * 512);
        kernels
            .moe_gateup_silu_q4k_batch(
                &gpu,
                &table_dev,
                &sel_dev,
                0,
                NEXP as u32,
                &x_dev,
                &mut act_ref,
                &tiles4_dev,
                n4,
                bt as u32,
                0,
            )
            .unwrap();
        let act_ref_h = act_ref.to_host_vec(&gpu.stream).unwrap();
        let valid_act = vec![true; n_entries * 512];
        let valid_down = vec![true; n_entries * 2048];
        let mut contribs_ref = zeros(&gpu, n_entries * 2048);
        kernels
            .moe_down_q5k_batch(
                &gpu,
                &table_dev,
                &sel_dev,
                0,
                NEXP as u32,
                &act_ref,
                &mut contribs_ref,
                &tiles4_dev,
                n4,
                bt as u32,
                0,
            )
            .unwrap();
        let contribs_ref_h = contribs_ref.to_host_vec(&gpu.stream).unwrap();

        for tw in [32usize, 64, 128] {
            let max_tiles = n_entries.min(NEXP + n_entries.div_ceil(tw));
            let mut tiles_dev = DeviceBuffer::<u32>::zeroed(&gpu.stream, max_tiles * tw).unwrap();
            kernels
                .moe_make_tiles_width(
                    &gpu,
                    &order_dev,
                    &offsets_dev,
                    &perm_dev,
                    &mut tiles_dev,
                    &mut meta_dev,
                    NEXP as u32,
                    tw as u32,
                )
                .unwrap();
            let meta = meta_dev.to_host_vec(&gpu.stream).unwrap();
            let want_tiles =
                (200usize.div_ceil(tw) + 30usize.div_ceil(tw) + 26usize.div_ceil(tw)) as u32;
            assert_eq!(meta[0], want_tiles, "tile count tw={tw}");
            let tiles_h = tiles_dev.to_host_vec(&gpu.stream).unwrap();
            let mut seen2 = vec![false; n_entries];
            for t in 0..meta[0] as usize {
                let mut ex = None;
                for k in 0..tw {
                    let v = tiles_h[t * tw + k];
                    if v == u32::MAX {
                        continue;
                    }
                    let e = sel[v as usize];
                    if let Some(prev) = ex {
                        assert_eq!(prev, e, "mixed experts in tile {t} tw={tw}");
                    } else {
                        ex = Some(e);
                    }
                    assert!(!seen2[v as usize], "duplicate planner entry");
                    seen2[v as usize] = true;
                }
            }
            assert!(seen2.iter().all(|&x| x), "planner dropped entries tw={tw}");
            if tw == 32 {
                continue;
            }
            // Run the device-produced tiles through the wide TC kernels.
            let tile_offset = 0u32;
            let n_tiles = meta[0];
            for off in [0u32, meta[0] / 2] {
                let nt = if off == 0 { n_tiles } else { n_tiles - off };
                let mut act_tc = zeros(&gpu, n_entries * 512);
                match tw {
                    64 => kernels
                        .moe_gateup_silu_tc64(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &qx,
                            &qxs,
                            &qxsum,
                            &mut act_tc,
                            &tiles_dev,
                            nt,
                            bt as u32,
                            off,
                            12,
                        )
                        .unwrap(),
                    _ => kernels
                        .moe_gateup_silu_tc128(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &qx,
                            &qxs,
                            &qxsum,
                            &mut act_tc,
                            &tiles_dev,
                            nt,
                            bt as u32,
                            off,
                            12,
                        )
                        .unwrap(),
                }
                let got = act_tc.to_host_vec(&gpu.stream).unwrap();
                let mut mask = valid_act.clone();
                if off != 0 {
                    // only tiles from `off` onward are computed
                    let mut valid_entries = vec![false; n_entries];
                    for t in off as usize..n_tiles as usize {
                        for k in 0..tw {
                            let v = tiles_h[t * tw + k];
                            if v != u32::MAX {
                                valid_entries[v as usize] = true;
                            }
                        }
                    }
                    for e in 0..n_entries {
                        if !valid_entries[e] {
                            for r in 0..512 {
                                mask[e * 512 + r] = false;
                            }
                        }
                    }
                }
                let rms = b_rms_pair(&got, &act_ref_h, &mask, &format!("gateup_tc{tw} off={off}"));
                eprintln!("gateup_tc{tw} off={off}: rms_rel={rms:.3e}");
                assert!(rms <= 5e-2, "gateup_tc{tw}: {rms}");

                let mut qa = DeviceBuffer::<u32>::zeroed(&gpu.stream, n_entries * 128).unwrap();
                let mut qas = zeros(&gpu, n_entries * 16);
                let mut qasum = zeros(&gpu, n_entries * 16);
                kernels
                    .quant_act_tiles_w(
                        &gpu, &act_tc, &mut qa, &mut qas, &mut qasum, &tiles_dev, nt, off,
                        tw as u32,
                    )
                    .unwrap();
                let mut contribs_tc = zeros(&gpu, n_entries * 2048);
                match tw {
                    64 => kernels
                        .moe_down_tc64(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &qa,
                            &qas,
                            &qasum,
                            &mut contribs_tc,
                            &tiles_dev,
                            nt,
                            bt as u32,
                            off,
                            13,
                        )
                        .unwrap(),
                    _ => kernels
                        .moe_down_tc128(
                            &gpu,
                            &table_dev,
                            &sel_dev,
                            0,
                            NEXP as u32,
                            &qa,
                            &qas,
                            &qasum,
                            &mut contribs_tc,
                            &tiles_dev,
                            nt,
                            bt as u32,
                            off,
                            13,
                        )
                        .unwrap(),
                }
                let ct = contribs_tc.to_host_vec(&gpu.stream).unwrap();
                let mut dmask = valid_down.clone();
                if off != 0 {
                    for e in 0..n_entries {
                        if !mask[e * 512] {
                            for r in 0..2048 {
                                dmask[e * 2048 + r] = false;
                            }
                        }
                    }
                }
                let rms = b_rms_pair(
                    &ct,
                    &contribs_ref_h,
                    &dmask,
                    &format!("down_tc{tw} off={off}"),
                );
                eprintln!("down_tc{tw} off={off}: rms_rel={rms:.3e}");
                assert!(rms <= 5e-2, "down_tc{tw}: {rms}");
                let _ = tile_offset;
            }
        }
        eprintln!("PASS moe_device_planner_and_wide_tc_match_scalar");
    }
}

#[test]
fn mtp_small_kernels_match_reference() {
    if skip_msg() {
        return;
    }
    use inferram::dequant::{fp16_to_fp32, fp32_to_fp16};
    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");

    // mtp_add_bcast
    let n = 64usize;
    let hc = 4usize;
    let h2: Vec<f32> = (0..hc * n).map(|i| (i as f32) * 0.03125 - 1.5).collect();
    let e2: Vec<f32> = (0..n).map(|i| (i as f32) * -0.0625 + 0.5).collect();
    let h2_d = DeviceBuffer::from_host(&gpu.stream, &h2).unwrap();
    let e2_d = DeviceBuffer::from_host(&gpu.stream, &e2).unwrap();
    let mut res_d = DeviceBuffer::<f32>::zeroed(&gpu.stream, hc * n).unwrap();
    kernels
        .mtp_add_bcast(&gpu, &h2_d, &e2_d, &mut res_d, n as u32, hc as u32)
        .unwrap();
    let got = res_d.to_host_vec(&gpu.stream).unwrap();
    let mut want = vec![0.0f32; hc * n];
    for c in 0..hc {
        for i in 0..n {
            want[c * n + i] = h2[c * n + i] + e2[i];
        }
    }
    assert_eq!(got, want, "mtp_add_bcast differs");

    // mtp_attend_window over a wrapped 8-cell ring
    let window = 8usize;
    let mask = window - 1;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let pos = 11usize;
    let first = 5usize;
    let mut qg = vec![0.0f32; nh * 2 * hd];
    for (i, v) in qg.iter_mut().enumerate() {
        *v = (((i as u32).wrapping_mul(1103515245).wrapping_add(12345) >> 8) as f32 / 8388608.0)
            - 1.0;
    }
    let mut kk_f = vec![0.0f32; window * nkv * hd];
    let mut vv_f = vec![0.0f32; window * nkv * hd];
    for i in 0..kk_f.len() {
        kk_f[i] = (((i as u32).wrapping_mul(2654435761) >> 9) as f32 / 4194304.0) - 1.0;
        vv_f[i] = (((i as u32).wrapping_mul(40503) >> 7) as f32 / 16777216.0) - 1.0;
    }
    let kk_h: Vec<u16> = kk_f.iter().map(|&v| fp32_to_fp16(v)).collect();
    let vv_h: Vec<u16> = vv_f.iter().map(|&v| fp32_to_fp16(v)).collect();
    let kk_d = DeviceBuffer::from_host(&gpu.stream, &kk_h).unwrap();
    let vv_d = DeviceBuffer::from_host(&gpu.stream, &vv_h).unwrap();
    let qg_d = DeviceBuffer::from_host(&gpu.stream, &qg).unwrap();
    let mut out_d = DeviceBuffer::<f32>::zeroed(&gpu.stream, nh * hd).unwrap();
    kernels
        .mtp_attend_window(
            &gpu,
            &qg_d,
            &kk_d,
            &vv_d,
            &mut out_d,
            pos as u32,
            nh as u32,
            nkv as u32,
            (nh / nkv) as u32,
            mask as u32,
            first as u32,
        )
        .unwrap();
    let got = out_d.to_host_vec(&gpu.stream).unwrap();
    let mut want = vec![0.0f32; nh * hd];
    let scale = 1.0f32 / (hd as f32).sqrt();
    for h in 0..nh {
        let kvh = h / (nh / nkv);
        let mut scores = Vec::new();
        for abs in first..=pos {
            let slot = abs & mask;
            let mut dot = 0.0f32;
            for d in 0..hd {
                let kf = fp16_to_fp32(kk_h[slot * nkv * hd + kvh * hd + d]);
                dot += qg[h * 2 * hd + d] * kf;
            }
            scores.push(dot * scale);
        }
        let m = scores.iter().copied().fold(f32::MIN, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for d in 0..hd {
            let mut acc = 0.0f32;
            for (ci, abs) in (first..=pos).enumerate() {
                let slot = abs & mask;
                let vf = fp16_to_fp32(vv_h[slot * nkv * hd + kvh * hd + d]);
                acc += exps[ci] / sum * vf;
            }
            let gate = qg[h * 2 * hd + hd + d];
            want[h * hd + d] = acc * (1.0 / (1.0 + (-gate).exp()));
        }
    }
    let e = max_rel_err(&want, &got);
    eprintln!("mtp_attend_window max rel err: {e:.3e}");
    assert!(e < 1e-4, "mtp_attend_window diverges: {e}");
    eprintln!("PASS mtp_small_kernels_match_reference");
}

#[test]
fn q8_gemv_multi_is_bit_exact_with_single_token() {
    if skip_msg() {
        return;
    }
    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let rows = 512usize;
    let nb = 64usize;
    let bt = 3usize;
    let mut w = vec![0u8; rows * nb * 34];
    for i in (0..w.len()).step_by(2) {
        let v = ((i as u32).wrapping_mul(2654435761) % 1000) as u16;
        let h = fp32_to_f16_test((v as f32 / 500.0) - 1.0);
        w[i] = (h & 0xff) as u8;
        w[i + 1] = (h >> 8) as u8;
    }
    for i in 0..rows * nb {
        for j in 0..32 {
            let q = ((((i * 17 + j * 31) % 251) as i32) - 125) as i8;
            w[i * 34 + 2 + j] = q as u8;
        }
    }
    let x: Vec<f32> = (0..bt * nb * 32)
        .map(|i| (((i as u32).wrapping_mul(1103515245) >> 8) as f32 / 8388608.0) - 1.0)
        .collect();
    let x_d = DeviceBuffer::from_host(&gpu.stream, &x).unwrap();
    let w_d = DeviceBuffer::from_host(&gpu.stream, &w).unwrap();
    let mut out_multi = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * rows).unwrap();
    kernels
        .q8_gemv_multi_ptr(
            &gpu,
            w_d.cu_deviceptr() as usize,
            w.len(),
            &x_d,
            &mut out_multi,
            nb as u32,
            rows as u32,
            bt as u32,
        )
        .unwrap();
    let got = out_multi.to_host_vec(&gpu.stream).unwrap();
    for t in 0..bt {
        let mut x_t = vec![0.0f32; nb * 32];
        x_t.copy_from_slice(&x[t * nb * 32..(t + 1) * nb * 32]);
        let x_t_d = DeviceBuffer::from_host(&gpu.stream, &x_t).unwrap();
        let mut out_t = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows).unwrap();
        kernels
            .q8_gemv(&gpu, &w_d, &x_t_d, &mut out_t, nb as u32)
            .unwrap();
        let want = out_t.to_host_vec(&gpu.stream).unwrap();
        assert_eq!(
            &got[t * rows..(t + 1) * rows],
            &want[..],
            "q8_gemv_multi token {t} differs from q8_gemv"
        );
    }
    // The two-rows-per-warp <=4-token kernel must also be bit-identical.
    let mut out_multi2 = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * rows).unwrap();
    kernels
        .q8_gemv_multi2_ptr(
            &gpu,
            w_d.cu_deviceptr() as usize,
            w.len(),
            &x_d,
            &mut out_multi2,
            nb as u32,
            rows as u32,
            bt as u32,
        )
        .unwrap();
    let got2 = out_multi2.to_host_vec(&gpu.stream).unwrap();
    for i in 0..bt * rows {
        assert_eq!(
            got2[i].to_bits(),
            got[i].to_bits(),
            "q8_gemv_multi2 differs at token {} row {}",
            i / rows,
            i % rows
        );
    }
    eprintln!("PASS q8_gemv_multi_is_bit_exact_with_single_token");
}

fn fp32_to_f16_test(v: f32) -> u16 {
    inferram::dequant::fp32_to_fp16(v)
}

#[test]
fn attend_batch_host_tc_launches() {
    if skip_msg() {
        return;
    }
    let _guard = gpu_test_lock();
    use inferram::backend::nvidia::device::MappedBytes;
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let bt = 32usize;
    let (n_head, n_kv, hd) = (16usize, 2usize, 256usize);
    let elems = n_kv * hd;
    let format = 1u32; // host int8 KV
    let row_bytes = elems * 2 + (elems / 64) * 4;
    let host_kv = MappedBytes::alloc(&gpu.ctx, bt * row_bytes).expect("host kv");
    unsafe { std::ptr::write_bytes(host_kv.host_ptr(), 0, host_kv.len()) };
    let ring = DeviceBuffer::<u8>::zeroed(&gpu.stream, row_bytes).expect("ring");
    let stage = DeviceBuffer::<u8>::zeroed(&gpu.stream, 0).expect("stage");
    let stage_table = DeviceBuffer::<u32>::zeroed(&gpu.stream, 0).expect("stage table");
    let cells = DeviceBuffer::<u32>::zeroed(&gpu.stream, 0).expect("cells");
    let counts = DeviceBuffer::<u32>::zeroed(&gpu.stream, 0).expect("counts");
    let qg = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * n_head * 2 * hd).expect("qg");
    let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * n_head * hd).expect("out");
    let state = state_dev(&gpu, 0, 0, 0);
    kernels
        .attend_batch_host_tc(
            &gpu,
            &qg,
            &host_kv,
            &ring,
            &stage,
            &stage_table,
            &cells,
            &counts,
            &mut out,
            0,
            &state,
            0,
            n_head as u32,
            n_kv as u32,
            (n_head / n_kv) as u32,
            bt as u32,
            0,
            0,
            0,
            format,
        )
        .expect("attend_batch_host_tc launch");
    gpu.stream.synchronize().expect("sync");
    let got = out.to_host_vec(&gpu.stream).expect("d2h");
    assert!(
        got.iter().all(|v| *v == 0.0),
        "zero KV must give zero output"
    );
    eprintln!("PASS attend_batch_host_tc_launches");
}

#[test]
fn s8_gemm_small_matches_f32_reference() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    // Exact power-of-two f16 weight scale so dequantized weights are exact.
    let ws_bits: u16 = 0x2400; // 2^-6
    let scale = 2f32.powi(-6);
    for &(rows, k, bt) in &[(64usize, 2048usize, 1usize), (512, 2048, 4), (1024, 512, 9)] {
        let nb = k / 32;
        let kpad = k;
        let mut raw = vec![0u8; rows * kpad];
        let mut ws = vec![ws_bits; rows * nb];
        for r in 0..rows {
            for b in 0..nb {
                for j in 0..32 {
                    let v = ((r * 131 + b * 17 + j * 7) % 251) as i32 - 125;
                    raw[r * kpad + b * 32 + j] = (v as i8) as u8;
                }
                ws[r * nb + b] = ws_bits;
            }
        }
        let row_groups = rows.div_ceil(16);
        let mut q = vec![0u8; row_groups * nb * 512];
        for r in 0..rows {
            let tile = r / 16;
            let local = r % 16;
            let group = local % 8;
            let high_row = if local >= 8 { 1usize } else { 0 };
            for b in 0..nb {
                let src = &raw[r * kpad + b * 32..r * kpad + b * 32 + 32];
                for tig in 0..4 {
                    let lane = group * 4 + tig;
                    let base = ((tile * nb + b) * 32 + lane) * 16;
                    q[base + high_row * 4..base + high_row * 4 + 4]
                        .copy_from_slice(&src[tig * 4..tig * 4 + 4]);
                    let hi = (2 + high_row) * 4;
                    q[base + hi..base + hi + 4]
                        .copy_from_slice(&src[16 + tig * 4..16 + tig * 4 + 4]);
                }
            }
        }
        let mut x = vec![0.0f32; bt * k];
        for t in 0..bt {
            for i in 0..k {
                let v = ((t * 97 + i * 53 + 11) % 1000) as f32 / 500.0 - 1.0;
                x[t * k + i] = v;
            }
        }
        // CPU reference using dequantized weights and original f32 activations
        // (quantization error is well under 1% for smooth data).
        let mut reference = vec![0.0f32; bt * rows];
        for t in 0..bt {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for i in 0..k {
                    let w = (raw[r * kpad + i] as i8 as f32) * scale;
                    acc += w * x[t * k + i];
                }
                reference[t * rows + r] = acc;
            }
        }
        let q_d = DeviceBuffer::from_host(&gpu.stream, &q).expect("h2d q");
        let ws_d = DeviceBuffer::from_host(&gpu.stream, &ws).expect("h2d ws");
        let x_d = DeviceBuffer::from_host(&gpu.stream, &x).expect("h2d x");
        let mut xq = DeviceBuffer::<u32>::zeroed(&gpu.stream, bt * nb * 8).expect("xq");
        let mut xs = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * nb).expect("xs");
        kernels
            .quant_act_s8(&gpu, &x_d, &mut xq, &mut xs, bt as u32, nb as u32)
            .expect("quant");
        let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * rows).expect("out");
        let seg = NvKernels::s8_seg(rows, nb) as usize;
        let mut part = DeviceBuffer::<f32>::zeroed(&gpu.stream, seg * bt * rows).expect("part");
        kernels
            .s8_gemm_small(
                &gpu,
                &q_d,
                &ws_d,
                0,
                &xq,
                &xs,
                &mut out,
                &mut part,
                kpad as u32,
                nb as u32,
                rows as u32,
                bt as u32,
            )
            .expect("s8 gemm");
        let got = out.to_host_vec(&gpu.stream).expect("d2h");
        let err = norm_rel_err(&reference, &got);
        let xq_h = xq.to_host_vec(&gpu.stream).expect("xq d2h");
        let xs_h = xs.to_host_vec(&gpu.stream).expect("xs d2h");
        let mut ref_q = vec![0.0f32; bt * rows];
        for t in 0..bt {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for i in 0..k {
                    let kb = i / 32;
                    let j = i % 32;
                    let word = xq_h[(t * nb + kb) * 8 + j / 4];
                    let xb = ((word >> (8 * (j % 4))) & 0xff) as u8 as i8 as f32;
                    let w = (raw[r * kpad + i] as i8 as f32) * scale;
                    acc += w * xb * xs_h[t * nb + kb];
                }
                ref_q[t * rows + r] = acc;
            }
        }
        let err_q = norm_rel_err(&ref_q, &got);
        eprintln!("s8_gemm_small rows={rows} k={k} bt={bt} seg={seg} norm_rel={err:.4e} quant_ref_err={err_q:.4e}");
        assert!(
            err_q < 2e-3,
            "s8_gemm_small diverges from quantized reference: {err_q}"
        );
        assert!(
            err < 0.05,
            "s8_gemm_small quantization error too large: {err}"
        );
    }
    eprintln!("PASS s8_gemm_small_matches_f32_reference");
}

#[test]
fn packed_dequant_bf16_matches_reference() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let ws_bits: u16 = 0x2400; // 2^-6
    let scale = 2f32.powi(-6);
    let rows_all = 260usize;
    let k = 256usize;
    let nb = k / 32;
    let kpad = k;
    let mut raw = vec![0u8; rows_all * kpad];
    let mut ws = vec![ws_bits; rows_all * nb];
    for r in 0..rows_all {
        for b in 0..nb {
            for j in 0..32 {
                let v = ((r * 131 + b * 17 + j * 7) % 251) as i32 - 125;
                raw[r * kpad + b * 32 + j] = (v as i8) as u8;
            }
            ws[r * nb + b] = ws_bits;
        }
    }
    let row_groups = rows_all.div_ceil(16);
    let mut q = vec![0u8; row_groups * nb * 512];
    for r in 0..rows_all {
        let tile = r / 16;
        let local = r % 16;
        let group = local % 8;
        let high_row = if local >= 8 { 1usize } else { 0 };
        for b in 0..nb {
            let src = &raw[r * kpad + b * 32..r * kpad + b * 32 + 32];
            for tig in 0..4 {
                let lane = group * 4 + tig;
                let base = ((tile * nb + b) * 32 + lane) * 16;
                q[base + high_row * 4..base + high_row * 4 + 4]
                    .copy_from_slice(&src[tig * 4..tig * 4 + 4]);
                let hi = (2 + high_row) * 4;
                q[base + hi..base + hi + 4].copy_from_slice(&src[16 + tig * 4..16 + tig * 4 + 4]);
            }
        }
    }
    let q_d = DeviceBuffer::from_host(&gpu.stream, &q).expect("h2d q");
    let ws_d = DeviceBuffer::from_host(&gpu.stream, &ws).expect("h2d ws");
    for &(row_off, rows) in &[(0usize, 256usize), (256, 4)] {
        let out = DeviceBuffer::<u32>::zeroed(&gpu.stream, rows * nb * 16).expect("out");
        kernels
            .packed_dequant_bf16_raw(
                &gpu,
                &q_d,
                &ws_d,
                out.cu_deviceptr(),
                out.len(),
                nb as u32,
                rows as u32,
                kpad as u32,
                row_off as u32,
            )
            .expect("dequant");
        let got = out.to_host_vec(&gpu.stream).expect("d2h");
        let mut bad = 0usize;
        for lr in 0..rows {
            let r = row_off + lr;
            for b in 0..nb {
                for pair in 0..16 {
                    let c0 = b * 32 + pair * 2;
                    let a = (raw[r * kpad + c0] as i8 as f32) * scale;
                    let bv = (raw[r * kpad + c0 + 1] as i8 as f32) * scale;
                    let expect =
                        ((a.to_bits() >> 16) & 0xffff) | (((bv.to_bits() >> 16) & 0xffff) << 16);
                    let idx = lr * nb * 16 + b * 16 + pair;
                    if got[idx] != expect {
                        if bad < 5 {
                            eprintln!("mismatch row_off={row_off} lr={lr} b={b} pair={pair}: got {:08x} expect {:08x}", got[idx], expect);
                        }
                        bad += 1;
                    }
                }
            }
        }
        eprintln!("packed_dequant row_off={row_off} rows={rows} bad={bad}");
        assert_eq!(bad, 0);
    }
}

#[test]
fn s8_gemv_matches_small_gemm() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    for &(k, row_off, rows, rows_all) in &[
        (2048usize, 0usize, 4usize, 4usize),
        (2048, 0, 260, 260),
        (2048, 0, 512, 512),
        (2048, 0, 4096, 4096),
        (2048, 256, 4, 260),
        (2048, 16, 256, 272),
        (2048, 2048, 1024, 3072),
        (512, 0, 2048, 2048),
        (512, 256, 1792, 2048),
        (1024, 0, 1024, 1024),
        (8192, 0, 1024, 1024),
    ] {
        let nb = k / 32;
        let row_groups = rows_all.div_ceil(16);
        let mut q = vec![0u8; row_groups * nb * 512];
        for (i, v) in q.iter_mut().enumerate() {
            *v = ((i * 37 + 11) % 251) as u8;
        }
        let mut ws = vec![0u16; rows_all * nb];
        for r in 0..rows_all {
            for b in 0..nb {
                ws[r * nb + b] = 0x2400 | ((((r + b) % 8) as u16) << 7);
            }
        }
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 53 + 7) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let q_d = DeviceBuffer::from_host(&gpu.stream, &q).expect("q");
        let ws_d = DeviceBuffer::from_host(&gpu.stream, &ws).expect("ws");
        let x_d = DeviceBuffer::from_host(&gpu.stream, &x).expect("x");
        let mut xq = DeviceBuffer::<u32>::zeroed(&gpu.stream, nb * 8).expect("xq");
        let mut xs = DeviceBuffer::<f32>::zeroed(&gpu.stream, nb).expect("xs");
        kernels
            .quant_act_s8(&gpu, &x_d, &mut xq, &mut xs, 1, nb as u32)
            .expect("quant");
        let mut out_gemv = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows).expect("out");
        kernels
            .s8_gemv(
                &gpu,
                &q_d,
                &ws_d,
                row_off,
                &xq,
                &xs,
                &mut out_gemv,
                nb as u32,
                rows as u32,
            )
            .expect("gemv");
        let mut out_small = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows).expect("out");
        let mut part = DeviceBuffer::<f32>::zeroed(&gpu.stream, 524288).expect("part");
        kernels
            .s8_gemm_small(
                &gpu,
                &q_d,
                &ws_d,
                row_off,
                &xq,
                &xs,
                &mut out_small,
                &mut part,
                k as u32,
                nb as u32,
                rows as u32,
                1,
            )
            .expect("small");
        let a = out_gemv.to_host_vec(&gpu.stream).expect("a");
        let b = out_small.to_host_vec(&gpu.stream).expect("b");
        let mut maxd = 0.0f32;
        for i in 0..rows {
            maxd = maxd.max((a[i] - b[i]).abs());
            assert!(
                (a[i] - b[i]).abs() <= 1e-3 * b[i].abs().max(1.0),
                "k={k} row_off={row_off} rows={rows} i={i} {} vs {}",
                a[i],
                b[i]
            );
        }
        eprintln!("s8_gemv k={k} row_off={row_off} rows={rows} maxdiff={maxd:.3e}");
    }
}

#[test]
fn fused_s8_gemm2_matches_separate() {
    if skip_msg() {
        return;
    }
    use inferram::backend::nvidia::cuda::DeviceBuffer;
    use inferram::backend::nvidia::device::Gpu;
    use inferram::backend::nvidia::kernels::NvKernels;

    let _serial = gpu_test_lock();
    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    let k = 2048usize;
    let nb = k / 32;
    let fill_q = |row_groups: usize, seed: usize| -> Vec<u8> {
        (0..row_groups * nb * 512)
            .map(|i| ((i * 37 + seed * 11) % 251) as u8)
            .collect()
    };
    let fill_ws = |rows: usize, seed: usize| -> Vec<u16> {
        (0..rows * nb)
            .map(|i| 0x2400 | ((((i + seed) % 8) as u16) << 7))
            .collect()
    };
    // (rows1, rows2, same_matrix, bt)
    for &(r1, r2, same, bt) in &[
        (8192usize, 4096usize, true, 1usize),
        (8192, 4096, true, 4),
        (256, 4, true, 1),
        (512, 512, false, 1),
        (2048, 1024, false, 1),
    ] {
        let total = r1 + r2;
        let q1v = fill_q(r1.div_ceil(16), 3);
        let ws1v = fill_ws(r1, 5);
        let (q1d, ws1d) = (
            DeviceBuffer::from_host(&gpu.stream, &q1v).expect("q1"),
            DeviceBuffer::from_host(&gpu.stream, &ws1v).expect("ws1"),
        );
        let (q2d, ws2d) = if same {
            let rgrp = total.div_ceil(16);
            let qv = fill_q(rgrp, 3);
            let wsv = fill_ws(total, 5);
            (
                DeviceBuffer::from_host(&gpu.stream, &qv).expect("q2"),
                DeviceBuffer::from_host(&gpu.stream, &wsv).expect("ws2"),
            )
        } else {
            let qv = fill_q(r2.div_ceil(16), 17);
            let wsv = fill_ws(r2, 23);
            (
                DeviceBuffer::from_host(&gpu.stream, &qv).expect("q2"),
                DeviceBuffer::from_host(&gpu.stream, &wsv).expect("ws2"),
            )
        };
        let x: Vec<f32> = (0..bt * k)
            .map(|i| ((i * 53 + 7) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let x_d = DeviceBuffer::from_host(&gpu.stream, &x).expect("x");
        let mut xq = DeviceBuffer::<u32>::zeroed(&gpu.stream, bt * nb * 8).expect("xq");
        let mut xs = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * nb).expect("xs");
        kernels
            .quant_act_s8(&gpu, &x_d, &mut xq, &mut xs, bt as u32, nb as u32)
            .expect("quant");
        let mut out1 = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * r1).expect("out1");
        let mut out2 = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * r2).expect("out2");
        let mut part = DeviceBuffer::<f32>::zeroed(&gpu.stream, 524288).expect("part");
        let (ro1, ro2) = if same { (0usize, r1) } else { (0usize, 0usize) };
        if bt == 1 && r1 >= 1024 && r2 >= 1024 {
            kernels
                .s8_gemv2(
                    &gpu, &q1d, &ws1d, ro1, &q2d, &ws2d, ro2, &xq, &xs, &mut out1, r1 as u32,
                    &mut out2, r2 as u32, nb as u32,
                )
                .expect("gemv2");
        } else {
            kernels
                .s8_gemm_small2(
                    &gpu, &q1d, &ws1d, ro1, &q2d, &ws2d, ro2, &xq, &xs, &mut out1, r1 as u32,
                    &mut out2, r2 as u32, &mut part, nb as u32, bt as u32,
                )
                .expect("small2");
        }
        let mut ref1 = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * r1).expect("ref1");
        let mut ref2 = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * r2).expect("ref2");
        kernels
            .s8_gemm_small(
                &gpu, &q1d, &ws1d, ro1, &xq, &xs, &mut ref1, &mut part, k as u32, nb as u32,
                r1 as u32, bt as u32,
            )
            .expect("ref1");
        kernels
            .s8_gemm_small(
                &gpu, &q2d, &ws2d, ro2, &xq, &xs, &mut ref2, &mut part, k as u32, nb as u32,
                r2 as u32, bt as u32,
            )
            .expect("ref2");
        let a = out1.to_host_vec(&gpu.stream).expect("a1");
        let b = ref1.to_host_vec(&gpu.stream).expect("b1");
        let c = out2.to_host_vec(&gpu.stream).expect("a2");
        let d = ref2.to_host_vec(&gpu.stream).expect("b2");
        let mut maxd = 0.0f32;
        for i in 0..a.len() {
            maxd = maxd.max((a[i] - b[i]).abs());
            assert!(
                (a[i] - b[i]).abs() <= 1e-3 * b[i].abs().max(1.0),
                "seg1 r1={r1} r2={r2} same={same} bt={bt} i={i} {} vs {}",
                a[i],
                b[i]
            );
        }
        for i in 0..c.len() {
            maxd = maxd.max((c[i] - d[i]).abs());
            assert!(
                (c[i] - d[i]).abs() <= 1e-3 * d[i].abs().max(1.0),
                "seg2 r1={r1} r2={r2} same={same} bt={bt} i={i} {} vs {}",
                c[i],
                d[i]
            );
        }
        eprintln!("fused_s8_gemm2 r1={r1} r2={r2} same={same} bt={bt} maxdiff={maxd:.3e}");
    }
}
