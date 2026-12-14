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
