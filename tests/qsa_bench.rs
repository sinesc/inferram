//! Synthetic perf probes for the QSA decode path (no model weights).
//! Run: cargo test --release --test qsa_bench -- --nocapture

use inferram::backend::cpu::model::{qsa_pool_block, qsa_score_and_select};

fn fill_blocks(
    keys: &[f32],
    n_full: usize,
    dim: usize,
    r: usize,
    kn: &[f32],
    n_rot: usize,
) -> Vec<f32> {
    let mut blocks = vec![0.0f32; n_full * dim];
    for blk in 0..n_full {
        qsa_pool_block(
            keys,
            blk * r,
            (blk + 1) * r,
            kn,
            &mut blocks[blk * dim..(blk + 1) * dim],
            1e-6,
            1.0,
            n_rot,
        );
    }
    blocks
}

#[test]
fn qsa_selection_cost() {
    // mimic one QSA layer's selection at various context lengths
    let dim = 128;
    let n_idx_h = 4;
    let r = 4;
    let eps = 1e-6;
    let theta = 1.0f32;
    let n_rot = 64;
    let n_max = 16384;
    let mut keys = vec![0.0f32; n_max * dim];
    for (i, k) in keys.iter_mut().enumerate() {
        *k = ((i as f32 * 0.37).sin() * 1.7) / 3.0;
    }
    let q: Vec<f32> = (0..n_idx_h * dim)
        .map(|i| (i as f32 * 0.11).cos())
        .collect();
    let knorm = vec![1.0f32; dim];
    let blocks_all = fill_blocks(&keys, n_max / r, dim, r, &knorm, n_rot);

    for &n in &[2100usize, 4096, 8192, 16384] {
        let width = n.min(2048 + r - 1);
        let blocks = &blocks_all[..(n / r) * dim];
        for _ in 0..3 {
            let _ = qsa_score_and_select(
                &keys, blocks, &q, &knorm, n_idx_h, dim, r, n, width, eps, theta, n_rot,
            );
        }
        let reps = 20;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            let _ = qsa_score_and_select(
                &keys, blocks, &q, &knorm, n_idx_h, dim, r, n, width, eps, theta, n_rot,
            );
        }
        let per = t.elapsed().as_secs_f64() / reps as f64;
        eprintln!(
            "n={n:6} width={width:5} selection: {:.3} ms/layer",
            per * 1e3
        );
    }
}

#[test]
fn attention_loop_production_shape() {
    // mirrors the production attn_step loops: cell-outer/head-inner,
    // f16->f32 conversion shared across the GQA group via simd::fp16_to_fp32_slice
    let (nh, nkv, hd) = (16usize, 4usize, 128usize);
    let n = 2051usize;
    let mut kvk = vec![0u16; n * nkv * hd];
    let mut kvv = vec![0u16; n * nkv * hd];
    for (i, x) in kvk.iter_mut().enumerate() {
        *x = 0x3c00u16 ^ (i as u16).wrapping_mul(7);
    }
    for (i, x) in kvv.iter_mut().enumerate() {
        *x = 0x3a83u16 ^ (i as u16).wrapping_mul(11);
    }
    let selected: Vec<u32> = (0..n as u32).collect();
    let qg = vec![0.1f32; 2 * hd * nh];
    let group = nh / nkv;
    let kq_scale = 1.0 / (hd as f32).sqrt();

    let reps = 20;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        let mut attn_out = vec![0.0f32; hd * nh];
        let mut scores = vec![0.0f32; nh * n];
        let mut kbuf = vec![0.0f32; nkv * hd];
        let mut vbuf = vec![0.0f32; nkv * hd];
        for (ci, &s) in selected.iter().enumerate() {
            let base = s as usize * nkv * hd;
            for kvh in 0..nkv {
                inferram::backend::cpu::simd::fp16_to_fp32_slice(
                    &kvk[base + kvh * hd..base + (kvh + 1) * hd],
                    &mut kbuf[kvh * hd..(kvh + 1) * hd],
                );
                for g in 0..group {
                    let h = kvh * group + g;
                    let q = &qg[h * 2 * hd..h * 2 * hd + hd];
                    let dot = inferram::backend::cpu::simd::dot(q, &kbuf[kvh * hd..(kvh + 1) * hd]);
                    scores[h * n + ci] = dot * kq_scale;
                }
            }
        }
        for h in 0..nh {
            inferram::backend::cpu::kernels::softmax(&mut scores[h * n..(h + 1) * n]);
        }
        for (ci, &s) in selected.iter().enumerate() {
            let base = s as usize * nkv * hd;
            for kvh in 0..nkv {
                inferram::backend::cpu::simd::fp16_to_fp32_slice(
                    &kvv[base + kvh * hd..base + (kvh + 1) * hd],
                    &mut vbuf[kvh * hd..(kvh + 1) * hd],
                );
                for g in 0..group {
                    let h = kvh * group + g;
                    let p = scores[h * n + ci];
                    for i in 0..hd {
                        attn_out[h * hd + i] += p * vbuf[kvh * hd + i];
                    }
                }
            }
        }
        std::hint::black_box(&attn_out);
    }
    eprintln!(
        "attn production shape: {:.3} ms/layer",
        t.elapsed().as_secs_f64() / reps as f64 * 1e3
    );
}

#[test]
fn fp16_conversion_cost() {
    let src = vec![0x3c00u16; 4 * 128];
    let mut out = vec![0.0f32; 4 * 128];
    let reps = 2000;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        inferram::backend::cpu::simd::fp16_to_fp32_slice(&src, &mut out);
    }
    eprintln!(
        "fp16->f32 512 elems: {:.1} us",
        t.elapsed().as_secs_f64() / reps as f64 * 1e6
    );
}
