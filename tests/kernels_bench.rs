//! Microbenchmark for the hot dequant matvec kernels (informational only -
//! no assertions). Run with:
//!   cargo test --release --test kernels_bench -- --nocapture
//! Numbers move with CPU frequency/thermal state; use scripts/bench.sh for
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

    inferram::kernels::matvec_q(8, &w, &x, &mut y, n_in, n_out).unwrap();
    let reps = 20;
    let t = Instant::now();
    for _ in 0..reps {
        inferram::kernels::matvec_q(8, &w, &x, &mut y, n_in, n_out).unwrap();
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
    inferram::kernels::matvec_q(23, &w2, &x, &mut y2, n_in, n_out2).unwrap();
    let reps = 200;
    let t = Instant::now();
    for _ in 0..reps {
        inferram::kernels::matvec_q(23, &w2, &x, &mut y2, n_in, n_out2).unwrap();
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
    inferram::kernels::matvec_q(13, &w3, &x, &mut y3, n_in, n_out2).unwrap();
    let t = Instant::now();
    for _ in 0..reps {
        inferram::kernels::matvec_q(13, &w3, &x, &mut y3, n_in, n_out2).unwrap();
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
        inferram::kernels::matmul_q(dtype, w, &x, &mut y, b, n_in, n_out).unwrap();
        let reps = if n_out >= 4096 { 5 } else { 20 };
        let t = Instant::now();
        for _ in 0..reps {
            inferram::kernels::matmul_q(dtype, w, &x, &mut y, b, n_in, n_out).unwrap();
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
    inferram::kernels::matmul_q(8, &w, &x2, &mut y, b, 4096, 2048).unwrap();
    let t = Instant::now();
    for _ in 0..5 {
        inferram::kernels::matmul_q(8, &w, &x2, &mut y, b, 4096, 2048).unwrap();
    }
    eprintln!(
        "proj_out Q8 4096x2048: {:.2} ms   [production: 48.8 ms]",
        t.elapsed().as_secs_f64() / 5.0 * 1e3
    );
}
