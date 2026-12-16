//! Phase 2 prototype: row-parallel AXPY for the batched *quantised* matmul.
//!
//! Production measurement (INFERRAM_MOE_PHASES, 2488-token prompt, commit after
//! Phase 1) says MoE = 39.1 s of prefill:
//!   moe_experts 25.7 s WALL (of which moe_matmul = 175 s CPU / 8 workers
//!   = 21.9 s, so the sweep is ~85% parallel-efficient), moe_tail 11.1 s
//!   (shared expert + combine), router+topk+bucket 1.9 s.
//!   Workload counters: 36112 expert calls, mean m = 22.0, 90.3 non-empty
//!   experts per chunk-layer - NOT 256 experts at m=8 as assumed.
//! The batched quantised kernel is `column_dot_rows`: per output column it
//! dequantises a block, then runs b independent `simd::dot` calls, each ending
//! in a horizontal reduction. This prototype instead
//!   1. transposes x once to [n_in, b_pad] (same trick as the Phase 1
//!      elementwise fix),
//!   2. dequantises a whole output column into an 8 KB scratch (L1-resident),
//!   3. accumulates 16 rows at a time with vector FMAs, one accumulator lane per
//!      row - so there is NO horizontal reduction at all.
//!
//! NOT bit-identical: per-row summation becomes strictly i-ascending, while
//! `simd::dot` combines 4 strided-lane accumulators. The gate for adopting this
//! is (a) a solid speed win at production shapes and (b) goldens still matching.
//!
//! Run: cargo test --release --test moe_axpy -- --ignored --nocapture

use std::time::Instant;

/// Row-parallel AXPY over 16 rows at a time. `wcol` is the dequantised output
/// column (length n_in), `xt` is [n_in, b_pad] row-major.
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy16(wcol: &[f32], xt: &[f32], b_pad: usize, g: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    for (i, &wv) in wcol.iter().enumerate() {
        let wv = _mm256_set1_ps(wv);
        let p = xt.as_ptr().add(i * b_pad + g);
        a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p), a0);
        a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p.add(8)), a1);
    }
    let q = out.as_mut_ptr().add(g);
    _mm256_storeu_ps(q, a0);
    _mm256_storeu_ps(q.add(8), a1);
}

fn axpy_scalar(wcol: &[f32], xt: &[f32], b_pad: usize, g: usize, out: &mut [f32]) {
    for (i, &wv) in wcol.iter().enumerate() {
        let p = &xt[i * b_pad + g..i * b_pad + g + 16];
        for (k, o) in out[g..g + 16].iter_mut().enumerate() {
            *o += wv * p[k];
        }
    }
}

/// y layout matches kernels::matmul_q: y[r * n_out + o].
fn matmul_axpy(
    dtype: u32,
    w: &[u8],
    x: &[f32],
    y: &mut [f32],
    b: usize,
    n_in: usize,
    n_out: usize,
) {
    let (elems, bytes) = inferram::gguf::block_geometry(dtype).unwrap();
    let (elems, bytes) = (elems as usize, bytes as usize);
    let nb = n_in / elems;
    let col_bytes = nb * bytes;
    let b_pad = b.next_multiple_of(16);

    // transpose x [b, n_in] -> xt [n_in, b_pad] (zero padding is harmless:
    // those lanes multiply real weights but their results are discarded)
    let mut xt = vec![0.0f32; n_in * b_pad];
    for r in 0..b {
        let src = &x[r * n_in..(r + 1) * n_in];
        for (i, &v) in src.iter().enumerate() {
            xt[i * b_pad + r] = v;
        }
    }

    let mut wcol = vec![0.0f32; n_in];
    let mut acc = vec![0.0f32; b_pad];
    let avx = inferram::backend::cpu::simd::have_avx2();
    for o in 0..n_out {
        let col = &w[o * col_bytes..(o + 1) * col_bytes];
        for blk in 0..nb {
            let src = &col[blk * bytes..(blk + 1) * bytes];
            let dst = &mut wcol[blk * elems..(blk + 1) * elems];
            if !inferram::backend::cpu::simd::dequant_block_fast(dtype, src, dst) {
                inferram::dequant::dequant_block(dtype, src, dst).unwrap();
            }
        }
        acc.iter_mut().for_each(|v| *v = 0.0);
        let mut g = 0usize;
        while g < b_pad {
            if avx {
                unsafe { axpy16(&wcol, &xt, b_pad, g, &mut acc) };
            } else {
                axpy_scalar(&wcol, &xt, b_pad, g, &mut acc);
            }
            g += 16;
        }
        for r in 0..b {
            y[r * n_out + o] = acc[r];
        }
    }
}

/// (name, dtype, n_in, n_out, b, window stride bytes, window count, weight bytes)
type Case<'a> = (&'a str, u32, usize, usize, usize, usize, usize, &'a [u8]);

#[test]
#[ignore]
fn axpy_vs_current() {
    let path = std::env::var("WEIGHTS").unwrap_or_else(|_| {
        "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_string()
    });
    let Ok(gg) = inferram::gguf::GgufFile::open(std::path::Path::new(&path)) else {
        eprintln!("skip: cannot open {path}");
        return;
    };
    let n_embd = 2048usize;
    let n_ff = 512usize;

    // real weight slices, several experts so the sweep is not L3-resident
    let gate = gg.tensor("blk.0.ffn_gate_exps.weight").unwrap();
    let down = gg.tensor("blk.0.ffn_down_exps.weight").unwrap();
    let g_all = gg.tensor_data(gate).unwrap();
    let d_all = gg.tensor_data(down).unwrap();
    let gu_bytes = n_embd * n_ff / 256 * 136;
    let dn_bytes = n_ff * n_embd / 256 * 176;

    // Q8_0 shared-expert-like slice (always b = 256 in production)
    let q8t = gg.tensor("blk.0.attn_qkv_gate.weight").unwrap();
    let q8_all = gg.tensor_data(q8t).unwrap();

    // (name, dtype, n_in, n_out, b, window stride = n_out cols, #windows)
    let q8_col = n_embd / 32 * 34;
    let cases: [Case; 4] = [
        (
            "IQ4_XS gate m=22",
            23,
            n_embd,
            n_ff,
            22,
            gu_bytes,
            200,
            g_all,
        ),
        (
            "Q5_K  down  m=22",
            13,
            n_ff,
            n_embd,
            22,
            dn_bytes,
            200,
            d_all,
        ),
        (
            "IQ4_XS gate m=64",
            23,
            n_embd,
            n_ff,
            64,
            gu_bytes,
            200,
            g_all,
        ),
        (
            "Q8_0  512col b=256",
            8,
            n_embd,
            512,
            256,
            512 * q8_col,
            24,
            q8_all,
        ),
    ];

    for (name, dtype, n_in, n_out, b, cbytes, nwin, all) in cases {
        let x: Vec<f32> = (0..b * n_in)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();
        let mut y1 = vec![0.0f32; b * n_out];
        let mut y2 = vec![0.0f32; b * n_out];
        // time 3 full-expert sweeps so the weights are NOT L3-hot (7800X3D has
        // 96 MB L3; one expert is only ~0.55 MB)
        let ns = nwin.min(6);
        let mut t_cur = f64::MAX;
        let mut t_axp = f64::MAX;
        let mut maxrel = 0.0f64;
        for rep in 0..3 {
            let t = Instant::now();
            for s in 0..ns {
                let ws =
                    &all[((rep * ns + s) % nwin) * cbytes..(((rep * ns + s) % nwin) + 1) * cbytes];
                inferram::backend::cpu::kernels::matmul_q(dtype, ws, &x, &mut y1, b, n_in, n_out)
                    .unwrap();
            }
            t_cur = t_cur.min(t.elapsed().as_secs_f64() / ns as f64);
            let t = Instant::now();
            for s in 0..ns {
                let ws =
                    &all[((rep * ns + s) % nwin) * cbytes..(((rep * ns + s) % nwin) + 1) * cbytes];
                matmul_axpy(dtype, ws, &x, &mut y2, b, n_in, n_out);
            }
            t_axp = t_axp.min(t.elapsed().as_secs_f64() / ns as f64);
            for i in 0..b * n_out {
                let d = (y2[i] - y1[i]).abs();
                let r = (d / y1[i].abs().max(1e-6)) as f64;
                if r > maxrel && y1[i].abs() > 1e-3 {
                    maxrel = r;
                }
            }
        }
        let fl = 2.0 * b as f64 * n_in as f64 * n_out as f64;
        eprintln!(
            "{:<20} cur {:7.3} ms ({:6.1} GF/s) | axpy {:7.3} ms ({:6.1} GF/s) | {:5.2}x | maxrel {:.1e}",
            name,
            t_cur * 1e3,
            fl / t_cur / 1e9,
            t_axp * 1e3,
            fl / t_axp / 1e9,
            t_cur / t_axp,
            maxrel
        );
    }
}
