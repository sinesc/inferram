//! Microbenchmark for the hot dequant matvec kernels (informational only -
//! no assertions). Run with:
//!   cargo test --release --test kernels_bench -- --nocapture
//! Numbers move with CPU frequency/thermal state; use dev/scripts/bench.sh for
//! end-to-end decode throughput.

use std::time::Instant;

#[test]
fn matvec_q_throughput() {
    let n_in = 2048usize;

    // Q8_0 [2048 x 4096]: 2048*4096*34/32 = 8.9 MB of weights
    let n_out = 4096usize;
    let col_bytes = n_in / 32 * 34;
    let mut w = vec![0u8; n_out * col_bytes];
    for (i, b) in w.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(31).wrapping_add(7);
    }
    let x = vec![0.01f32; n_in];
    let mut y = vec![0.0f32; n_out];

    inferram::backend::cpu::kernels::matvec_q(8, &w, &x, &mut y, n_in, n_out).unwrap();
    let reps = 20;
    let t = Instant::now();
    for _ in 0..reps {
        inferram::backend::cpu::kernels::matvec_q(8, &w, &x, &mut y, n_in, n_out).unwrap();
    }
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    let bytes = (n_out * col_bytes) as f64;
    eprintln!(
        "Q8_0   2048x4096: {:8.3} ms  {:6.2} GB/s of weights",
        dt * 1e3,
        bytes / dt / 1e9
    );

    // IQ4_XS [2048 x 512] (one expert gate/up): 2048*512*136/256 = 557 KB
    let n_out2 = 512usize;
    let col2 = n_in / 256 * 136;
    let mut w2 = vec![0u8; n_out2 * col2];
    for (i, b) in w2.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(13).wrapping_add(3);
    }
    let mut y2 = vec![0.0f32; n_out2];
    inferram::backend::cpu::kernels::matvec_q(23, &w2, &x, &mut y2, n_in, n_out2).unwrap();
    let reps = 200;
    let t = Instant::now();
    for _ in 0..reps {
        inferram::backend::cpu::kernels::matvec_q(23, &w2, &x, &mut y2, n_in, n_out2).unwrap();
    }
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    let bytes = (n_out2 * col2) as f64;
    eprintln!(
        "IQ4_XS 2048x512 : {:8.3} ms  {:6.2} GB/s of weights",
        dt * 1e3,
        bytes / dt / 1e9
    );

    // Q5_K [2048 x 512] (one expert down): 2048*512*176/256 = 704 KB
    let mut w3 = vec![0u8; n_out2 * (n_in / 256 * 176)];
    for (i, b) in w3.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(17).wrapping_add(11);
    }
    let mut y3 = vec![0.0f32; n_out2];
    inferram::backend::cpu::kernels::matvec_q(13, &w3, &x, &mut y3, n_in, n_out2).unwrap();
    let t = Instant::now();
    for _ in 0..reps {
        inferram::backend::cpu::kernels::matvec_q(13, &w3, &x, &mut y3, n_in, n_out2).unwrap();
    }
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    let bytes = (n_out2 * (n_in / 256 * 176)) as f64;
    eprintln!(
        "Q5_K  2048x512 : {:8.3} ms  {:6.2} GB/s of weights",
        dt * 1e3,
        bytes / dt / 1e9
    );
}

// ---- production attention projections at their REAL dtypes -------------------
//
// UD-Q4_K_M is a dynamic mix: attention q/k/v/output are Q8_0 (dtype 8, fused
// q8_block_dot path) and the indexer projections are BF16 (dtype 30,
// matmul_elem). The earlier Q4_K bench measured a kernel attention does not
// use. Scales are pinned to 1.0 to avoid denormal/NaN artifacts.

#[test]
#[ignore]
fn proj_real_dtypes() {
    let b = 256usize;
    let n_in = 2048usize;

    // Q8_0 weight buffer: 34-byte blocks (f16 scale=1.0 + 32 i8).
    let q8_w = |n_out: usize, n_in: usize| -> Vec<u8> {
        let nb = n_in / 32;
        let mut w = vec![0u8; n_out * nb * 34];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        // pin each block's f16 scale (bytes 0..2) to 1.0 (0x3C00 LE)
        for blk in 0..w.len() / 34 {
            w[blk * 34] = 0x00;
            w[blk * 34 + 1] = 0x3C;
        }
        w
    };
    // BF16 weight buffer: 2 bytes/weight, value pinned to ~[1,2) (normal).
    let bf16_w = |n_out: usize, n_in: usize| -> Vec<u8> {
        let mut w = vec![0u8; n_out * n_in * 2];
        for i in 0..n_out * n_in {
            w[i * 2] = (i as u8).wrapping_mul(37) | 0x80;
            w[i * 2 + 1] = 0x3F;
        }
        w
    };
    let x = vec![0.01f32; b * n_in];

    let bench = |name: &str, dtype: u32, w: &[u8], n_out: usize, n_in: usize| {
        let mut y = vec![0.0f32; b * n_out];
        inferram::backend::cpu::kernels::matmul_q(dtype, w, &x, &mut y, b, n_in, n_out).unwrap();
        let reps = if n_out >= 4096 { 5 } else { 20 };
        let t = Instant::now();
        for _ in 0..reps {
            inferram::backend::cpu::kernels::matmul_q(dtype, w, &x, &mut y, b, n_in, n_out)
                .unwrap();
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        let gfl = 2.0 * b as f64 * n_in as f64 * n_out as f64 / dt / 1e9;
        eprintln!(
            "  {:8} dtype={:2} n_out={:5}: {:7.2} ms  {:6.1} GFLOP/s",
            name,
            dtype,
            n_out,
            dt * 1e3,
            gfl
        );
        dt
    };

    let mut pin = 0.0;
    // proj_in: q/k/v are Q8_0, indexer k/q are BF16
    pin += bench("q(Q8)", 8, &q8_w(8192, n_in), 8192, n_in);
    pin += bench("k(Q8)", 8, &q8_w(512, n_in), 512, n_in);
    pin += bench("v(Q8)", 8, &q8_w(512, n_in), 512, n_in);
    pin += bench("idxk(BF)", 30, &bf16_w(128, n_in), 128, n_in);
    pin += bench("idxq(BF)", 30, &bf16_w(512, n_in), 512, n_in);
    eprintln!(
        "proj_in total (real dtypes): {:.2} ms   [production: 258.7 ms]",
        pin * 1e3
    );
    // proj_out: output projection Q8_0, n_in=4096, n_out=2048
    let x2 = vec![0.01f32; b * 4096];
    let mut y = vec![0.0f32; b * 2048];
    let w = q8_w(2048, 4096);
    inferram::backend::cpu::kernels::matmul_q(8, &w, &x2, &mut y, b, 4096, 2048).unwrap();
    let t = Instant::now();
    for _ in 0..5 {
        inferram::backend::cpu::kernels::matmul_q(8, &w, &x2, &mut y, b, 4096, 2048).unwrap();
    }
    eprintln!(
        "proj_out Q8 4096x2048: {:.2} ms   [production: 48.8 ms]",
        t.elapsed().as_secs_f64() / 5.0 * 1e3
    );
}

// ---- Phase 2: MoE expert shapes (IQ4_XS gate/up, Q5_K down) -----------------
//
// Geometry read from the GGUF: 256 experts, 8 used per token, n_embd=2048,
// n_ff_exp=512. Per expert: gate/up IQ4_XS [2048x512] = 557,056 B, down Q5_K
// [512x2048] = 720,896 B -> 1.79 MB per expert, ~17.9 GB of expert weights.
//
// IMPORTANT: moe_step_batch calls matmul_q *inside* pool::parallel_for over the
// expert range, and nested parallel_for runs sequentially (DEPTH guard,
// src/pool.rs) - so the production per-call rate is the SINGLE-THREAD rate.
// Run with INFERRAM_THREADS=1 for the production-matched number, and with the
// default pool for the headroom a restructure could recover:
//   INFERRAM_THREADS=1 cargo test --release --test kernels_bench -- --ignored --nocapture moe_expert

#[test]
#[ignore]
fn moe_expert_shapes() {
    let path = std::env::var("WEIGHTS").unwrap_or_else(|_| {
        "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_string()
    });
    let Ok(gg) = inferram::gguf::GgufFile::open(std::path::Path::new(&path)) else {
        eprintln!("skip: cannot open {path}");
        return;
    };
    let n_embd = 2048usize;
    let n_ff = 512usize;
    let gate = match gg.tensor("blk.0.ffn_gate_exps.weight") {
        Some(t) => t,
        None => {
            eprintln!("skip: no ffn_gate_exps");
            return;
        }
    };
    let up = gg.tensor("blk.0.ffn_up_exps.weight").unwrap();
    let down = gg.tensor("blk.0.ffn_down_exps.weight").unwrap();
    // one expert's payload slice (real weights, real scales)
    let gu_bytes = n_embd * n_ff / 256 * 136; // IQ4_XS: 256 elems / 136 B
    let dn_bytes = n_ff * n_embd / 256 * 176; // Q5_K:  256 elems / 176 B
    let expert = 7usize;
    let gw = gg
        .tensor_data_range(gate, (expert * gu_bytes) as u64, gu_bytes as u64)
        .unwrap();
    let uw = gg
        .tensor_data_range(up, (expert * gu_bytes) as u64, gu_bytes as u64)
        .unwrap();
    let dw = gg
        .tensor_data_range(down, (expert * dn_bytes) as u64, dn_bytes as u64)
        .unwrap();
    eprintln!(
        "threads={} per-expert bytes: gate/up {} KB, down {} KB",
        inferram::pool::thread_count(),
        gu_bytes / 1024,
        dn_bytes / 1024
    );
    eprintln!(
        "  {:>4}  {:>9} {:>9}  {:>9} {:>9}   {:>9}",
        "m", "gate ms", "GFLOP/s", "down ms", "GFLOP/s", "GB/s(sum)"
    );

    let mut t_gu8 = 0.0f64;
    let mut t_dn8 = 0.0f64;
    for m in [1usize, 2, 4, 8, 16, 32, 64, 256] {
        let xg = vec![0.01f32; m * n_embd];
        let mut yg = vec![0.0f32; m * n_ff];
        let xd = vec![0.01f32; m * n_ff];
        let mut yd = vec![0.0f32; m * n_embd];
        let reps = if m <= 16 { 20 } else { 5 };

        // gate (and up is identical geometry) on real IQ4_XS bytes
        inferram::backend::cpu::kernels::matmul_q(23, gw, &xg, &mut yg, m, n_embd, n_ff).unwrap();
        inferram::backend::cpu::kernels::matmul_q(23, uw, &xg, &mut yg, m, n_embd, n_ff).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            inferram::backend::cpu::kernels::matmul_q(23, gw, &xg, &mut yg, m, n_embd, n_ff)
                .unwrap();
            inferram::backend::cpu::kernels::matmul_q(23, uw, &xg, &mut yg, m, n_embd, n_ff)
                .unwrap();
        }
        let dt_gu = t0.elapsed().as_secs_f64() / reps as f64 / 2.0;

        // down on real Q5_K bytes
        inferram::backend::cpu::kernels::matmul_q(13, dw, &xd, &mut yd, m, n_ff, n_embd).unwrap();
        let t1 = Instant::now();
        for _ in 0..reps {
            inferram::backend::cpu::kernels::matmul_q(13, dw, &xd, &mut yd, m, n_ff, n_embd)
                .unwrap();
        }
        let dt_dn = t1.elapsed().as_secs_f64() / reps as f64;

        let fl = 2.0 * m as f64 * n_embd as f64 * n_ff as f64;
        let gbs = (2 * gu_bytes + dn_bytes) as f64 / (dt_gu * 2.0 + dt_dn) / 1e9;
        eprintln!(
            "  {:>4}  {:>9.3} {:>9.1}  {:>9.3} {:>9.1}   {:>9.1}",
            m,
            dt_gu * 1e3,
            fl / dt_gu / 1e9,
            dt_dn * 1e3,
            fl / dt_dn / 1e9,
            gbs
        );
        if m == 8 {
            t_gu8 = dt_gu;
            t_dn8 = dt_dn;
        }
    }

    // Predicted production MoE time, from the kernel alone.
    // 2488 tokens / batch 256 = 10 chunks; per chunk-layer each expert gets
    // m = 256*8/256 = 8 rows on average; 40 trunk layers; 8 pool workers.
    let chunks = 10usize;
    let layers = 40usize;
    let workers = inferram::pool::thread_count().max(1);
    let per_layer_chunk = 256.0 * (2.0 * t_gu8 + t_dn8) / workers as f64;
    let pred = per_layer_chunk * layers as f64 * chunks as f64;
    eprintln!(
        "predicted pure-kernel MoE for 2488 tok: {:.1} s   [production phase 'moe': 54.6 s]",
        pred
    );
    eprintln!(
        "  -> kernel accounts for {:.0}% of measured MoE time",
        pred / 54.6 * 100.0
    );
}

// ---- Phase 2: the production unit of MoE work, cache-realistic -------------
//
// moe_expert_shapes above reuses ONE expert, so its 1.79 MB stays hot in the
// 7800X3D's 96 MB L3 and the rate is far better than production. Production
// streams every expert of a layer per chunk: 256 experts x 1.79 MB = 458 MB,
// which blows the L3 completely. This test times exactly that sweep.
//
// Compare against `INFERRAM_PHASES=1` production (moe = 54.6 s for a 2488-token
// prompt = 10 chunks x 40 layers). Run single-threaded to match the nested
// (sequential) per-expert calls moe_step_batch makes:
//   INFERRAM_THREADS=1 cargo test --release --test kernels_bench -- --ignored --nocapture moe_layer_chunk

#[test]
#[ignore]
fn moe_layer_chunk_repro() {
    let path = std::env::var("WEIGHTS").unwrap_or_else(|_| {
        "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_string()
    });
    let Ok(gg) = inferram::gguf::GgufFile::open(std::path::Path::new(&path)) else {
        eprintln!("skip: cannot open {path}");
        return;
    };
    let (gate, up, down) = (
        match gg.tensor("blk.0.ffn_gate_exps.weight") {
            Some(t) => t,
            None => {
                eprintln!("skip: no ffn_gate_exps");
                return;
            }
        },
        gg.tensor("blk.0.ffn_up_exps.weight").unwrap(),
        gg.tensor("blk.0.ffn_down_exps.weight").unwrap(),
    );
    let n_embd = 2048usize;
    let n_ff = 512usize;
    let n_expert = 256usize;
    let gu_bytes = n_embd * n_ff / 256 * 136;
    let dn_bytes = n_ff * n_embd / 256 * 176;
    let g_all = gg.tensor_data(gate).unwrap();
    let u_all = gg.tensor_data(up).unwrap();
    let d_all = gg.tensor_data(down).unwrap();
    let thr = inferram::pool::thread_count();

    for m in [8usize, 16] {
        let xg = vec![0.01f32; m * n_embd];
        let mut yg = vec![0.0f32; m * n_ff];
        let xd = vec![0.01f32; m * n_ff];
        let mut yd = vec![0.0f32; m * n_embd];
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            for e in 0..n_expert {
                let gs = &g_all[e * gu_bytes..(e + 1) * gu_bytes];
                let us = &u_all[e * gu_bytes..(e + 1) * gu_bytes];
                let ds = &d_all[e * dn_bytes..(e + 1) * dn_bytes];
                inferram::backend::cpu::kernels::matmul_q(23, gs, &xg, &mut yg, m, n_embd, n_ff)
                    .unwrap();
                inferram::backend::cpu::kernels::matmul_q(23, us, &xg, &mut yg, m, n_embd, n_ff)
                    .unwrap();
                inferram::backend::cpu::kernels::matmul_q(13, ds, &xd, &mut yd, m, n_ff, n_embd)
                    .unwrap();
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        let traffic = (n_expert * (2 * gu_bytes + dn_bytes)) as f64;
        eprintln!(
            "m={m:3} threads={thr}: one full layer-chunk (256 experts, gate+up+down) = {:7.1} ms   {:6.2} GB/s",
            best * 1e3,
            traffic / best / 1e9
        );
        // production: 10 chunks x 40 layers; the expert range is split over the
        // pool, so a single-threaded sweep time divides by the worker count.
        let pred = best * 40.0 * 10.0 / thr.max(1) as f64;
        eprintln!(
            "  predicted MoE kernel time for 2488 tok = {:.1} s  [production 'moe' = 54.6 s -> {:.0}% of it]",
            pred,
            pred / 54.6 * 100.0
        );
    }
}
