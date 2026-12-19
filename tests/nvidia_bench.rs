//! Per-kernel microbenchmarks for the nvidia backend (P12 kernel-efficiency pass).
//!
//! Times one kernel shape in isolation with CUDA events and reports achieved
//! weight bandwidth, so a kernel change can be judged without a full model load
//! or an nsys capture. Not part of the correctness gate; run explicitly:
//!
//!   CUDA_VISIBLE_DEVICES=1 INFERRAM_NVIDIA_TEST=1 \
//!     cargo test --release --features nvidia --test nvidia_bench -- --nocapture

#[cfg(feature = "nvidia")]
fn bench_env() -> bool {
    std::env::var("INFERRAM_NVIDIA_TEST").is_ok()
}

#[cfg(feature = "nvidia")]
#[test]
fn kernel_microbench() {
    if !bench_env() {
        eprintln!("skipped: set INFERRAM_NVIDIA_TEST=1 (and CUDA_VISIBLE_DEVICES)");
        return;
    }
    use inferram::backend::nvidia::cuda::{sys as cb, DeviceBuffer};
    use inferram::backend::nvidia::device::{Gpu, MappedHost};
    use inferram::backend::nvidia::kernels::NvKernels;

    let gpu = Gpu::new(0, 512).expect("gpu");
    let kernels = NvKernels::load(&gpu).expect("load kernels");
    eprintln!("device: {}", gpu.device_name);
    let ev = |gpu: &Gpu| {
        gpu.ctx
            .new_event_with_flags(Some(cb::CUevent_flags_enum_CU_EVENT_DEFAULT))
            .expect("event")
    };
    let report = |name: &str, us: f64, bytes: f64| {
        let gbs = if us > 0.0 { bytes / (us * 1e3) } else { 0.0 };
        eprintln!(
            "{name:44} {us:9.2} us  {gbs:8.1} GB/s  ({:.2} MB)",
            bytes / 1e6
        );
    };

    // ---- q8_gemv shapes (rows, nb, label)
    {
        let shapes = [
            (8192usize, 8u32, "q8 hc_up 8192x256"),
            (8192, 64, "q8 attn_q 8192x2048"),
            (4096, 64, "q8 gdn_z 4096x2048"),
            (2048, 128, "q8 attn_out/ssm_out 2048x4096"),
            (256, 256, "q8 hc_down 256x8192"),
            (2048, 16, "q8 shexp_down 2048x512"),
            (512, 64, "q8 k/v 512x2048"),
            (65536, 64, "q8 large 65536x2048"),
            (248320, 64, "q8 lm_head 248320x2048"),
        ];
        for (rows, nb, label) in shapes {
            let wbytes = rows * nb as usize * 34;
            let w = DeviceBuffer::<u8>::zeroed(&gpu.stream, wbytes).expect("w");
            let x = DeviceBuffer::<f32>::zeroed(&gpu.stream, nb as usize * 32).expect("x");
            let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, rows).expect("out");
            for _ in 0..3 {
                kernels.q8_gemv(&gpu, &w, &x, &mut out, nb).expect("q8");
            }
            let iters = if rows > 100_000 {
                10
            } else if rows > 10_000 {
                30
            } else {
                50
            };
            let e0 = ev(&gpu);
            let e1 = ev(&gpu);
            e0.record(&gpu.stream).expect("rec");
            for _ in 0..iters {
                kernels.q8_gemv(&gpu, &w, &x, &mut out, nb).expect("q8");
            }
            e1.record(&gpu.stream).expect("rec");
            let ms = e0.elapsed_ms(&e1).expect("elapsed");
            report(
                &format!("{label} (grid {})", (rows * 32).div_ceil(256)),
                ms as f64 * 1000.0 / iters as f64,
                wbytes as f64,
            );
        }
    }

    // ---- batched q8_gemm: same shapes at bt tokens vs q8_gemv per token
    {
        let shapes = [
            (8192usize, 8u32, "q8_gemm hc_up 8192x256"),
            (8192, 64, "q8_gemm attn_q 8192x2048"),
            (4096, 64, "q8_gemm gdn_z 4096x2048"),
            (2048, 128, "q8_gemm attn_out/ssm_out 2048x4096"),
            (256, 256, "q8_gemm hc_down 256x8192"),
            (2048, 16, "q8_gemm shexp_down 2048x512"),
            (512, 64, "q8_gemm k/v 512x2048"),
        ];
        for bt in [1usize, 8, 16] {
            for (rows, nb, label) in shapes {
                let wbytes = rows * nb as usize * 34;
                let w = DeviceBuffer::<u8>::zeroed(&gpu.stream, wbytes).expect("w");
                let x = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * nb as usize * 32).expect("x");
                let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * rows).expect("out");
                for _ in 0..3 {
                    kernels
                        .q8_gemm(&gpu, &w, &x, &mut out, nb, rows as u32, bt as u32)
                        .expect("q8_gemm");
                }
                let iters = 30;
                let e0 = ev(&gpu);
                let e1 = ev(&gpu);
                e0.record(&gpu.stream).expect("rec");
                for _ in 0..iters {
                    kernels
                        .q8_gemm(&gpu, &w, &x, &mut out, nb, rows as u32, bt as u32)
                        .expect("q8_gemm");
                }
                e1.record(&gpu.stream).expect("rec");
                let ms = e0.elapsed_ms(&e1).expect("elapsed");
                let us = ms as f64 * 1000.0 / iters as f64;
                eprintln!(
                    "{label:44} bt={bt:2} {us:9.2} us  w {:.1} GB/s  per-tok {:.2} us",
                    wbytes as f64 / (us * 1e3),
                    us / bt as f64
                );
            }
        }
    }

    // ---- tensor-core q8_gemm vs scalar q8_gemm at prefill batch sizes
    {
        let shapes = [
            (8192usize, 8u32, "tc q8 hc_up 8192x256"),
            (8192, 64, "tc q8 attn_q 8192x2048"),
            (4096, 64, "tc q8 gdn_z 4096x2048"),
            (2048, 128, "tc q8 attn_out/ssm_out 2048x4096"),
            (256, 256, "tc q8 hc_down 256x8192"),
            (2048, 16, "tc q8 shexp_down 2048x512"),
            (512, 64, "tc q8 k/v 512x2048"),
        ];
        for bt in [32usize, 64, 128, 256] {
            for (rows, nb, label) in shapes {
                let wbytes = rows * nb as usize * 34;
                let flops = 2.0 * rows as f64 * bt as f64 * nb as f64 * 32.0;
                let w = DeviceBuffer::<u8>::zeroed(&gpu.stream, wbytes).expect("w");
                let x = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * nb as usize * 32).expect("x");
                let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, bt * rows).expect("out");
                let time = |tc: bool, out: &mut DeviceBuffer<f32>| -> f64 {
                    for _ in 0..2 {
                        if tc {
                            kernels
                                .q8_gemm_tc(&gpu, &w, &x, out, nb, rows as u32, bt as u32)
                                .expect("q8_gemm_tc");
                        } else {
                            kernels
                                .q8_gemm_scalar(&gpu, &w, &x, out, nb, rows as u32, bt as u32)
                                .expect("q8_gemm_scalar");
                        }
                    }
                    let iters = if rows * bt > 1_000_000 { 10 } else { 20 };
                    let e0 = ev(&gpu);
                    let e1 = ev(&gpu);
                    e0.record(&gpu.stream).expect("rec");
                    for _ in 0..iters {
                        if tc {
                            kernels
                                .q8_gemm_tc(&gpu, &w, &x, out, nb, rows as u32, bt as u32)
                                .expect("q8_gemm_tc");
                        } else {
                            kernels
                                .q8_gemm_scalar(&gpu, &w, &x, out, nb, rows as u32, bt as u32)
                                .expect("q8_gemm_scalar");
                        }
                    }
                    e1.record(&gpu.stream).expect("rec");
                    let ms = e0.elapsed_ms(&e1).expect("elapsed");
                    ms as f64 * 1000.0 / iters as f64
                };
                let us_s = time(false, &mut out);
                let us_t = time(true, &mut out);
                eprintln!(
                    "{label:40} bt={bt:3} scalar {us_s:8.1} us  tc {us_t:8.1} us  ratio {:.2}x  {:.2} TF/s  {:.0} GB/s",
                    us_s / us_t,
                    flops / (us_t * 1e6),
                    wbytes as f64 / (us_t * 1e3)
                );
            }
        }
    }

    // ---- batched MoE kernels: tiled grouped prefill, bt=16/128/256
    {
        const NEXP: usize = 64;
        const K: usize = 8;
        let (gsb, dsb) = (144usize, 176usize);
        let gbytes = 512 * 8 * gsb;
        let dbytes = 2048 * 2 * dsb;
        let mut keep: Vec<DeviceBuffer<u8>> = Vec::new();
        let mut table_vals = vec![0u64; NEXP * 3];
        for e in 0..NEXP {
            let gate = DeviceBuffer::<u8>::zeroed(&gpu.stream, gbytes).expect("g");
            let up = DeviceBuffer::<u8>::zeroed(&gpu.stream, gbytes).expect("u");
            let down = DeviceBuffer::<u8>::zeroed(&gpu.stream, dbytes).expect("d");
            table_vals[e * 3] = gate.cu_deviceptr();
            table_vals[e * 3 + 1] = up.cu_deviceptr();
            table_vals[e * 3 + 2] = down.cu_deviceptr();
            keep.push(gate);
            keep.push(up);
            keep.push(down);
        }
        let table = DeviceBuffer::from_host(&gpu.stream, &table_vals).expect("table");
        let max_bt = 256usize;
        let sel_ids: Vec<u32> = (0..max_bt * K).map(|i| ((i * 37) % NEXP) as u32).collect();
        let x = DeviceBuffer::<f32>::zeroed(&gpu.stream, max_bt * 2048).expect("x");
        let qx = DeviceBuffer::<u32>::zeroed(&gpu.stream, max_bt * 512).expect("qx");
        let qxs = DeviceBuffer::<f32>::zeroed(&gpu.stream, max_bt * 64).expect("qxs");
        let qxsum = DeviceBuffer::<f32>::zeroed(&gpu.stream, max_bt * 64).expect("qxsum");
        let qa = DeviceBuffer::<u32>::zeroed(&gpu.stream, max_bt * K * 128).expect("qa");
        let qas = DeviceBuffer::<f32>::zeroed(&gpu.stream, max_bt * K * 16).expect("qas");
        let qasum = DeviceBuffer::<f32>::zeroed(&gpu.stream, max_bt * K * 16).expect("qasum");
        let mut act = DeviceBuffer::<f32>::zeroed(&gpu.stream, max_bt * K * 512).expect("act");
        let mut contribs =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, max_bt * K * 2048).expect("contribs");
        let time = |launch: &dyn Fn(&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
                    act: &mut DeviceBuffer<f32>,
                    contribs: &mut DeviceBuffer<f32>|
         -> f64 {
            for _ in 0..3 {
                launch(act, contribs);
            }
            let e0 = ev(&gpu);
            let e1 = ev(&gpu);
            e0.record(&gpu.stream).expect("rec");
            for _ in 0..20 {
                launch(act, contribs);
            }
            e1.record(&gpu.stream).expect("rec");
            let ms = e0.elapsed_ms(&e1).expect("elapsed");
            ms as f64 * 1000.0 / 20.0
        };
        let pack_tiles = |sel_vec: &[u32], tw: usize| -> (Vec<u32>, u32) {
            let mut order: Vec<u32> = (0..sel_vec.len() as u32).collect();
            order.sort_by_key(|&e| sel_vec[e as usize]);
            let mut tiles: Vec<u32> = Vec::new();
            let mut i = 0usize;
            while i < order.len() {
                let eid = sel_vec[order[i] as usize];
                let start = i;
                while i < order.len() && sel_vec[order[i] as usize] == eid {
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
            let n_tiles = (tiles.len() / tw) as u32;
            (tiles, n_tiles)
        };
        for bt in [16usize, 128, 256] {
            let sel_vec = &sel_ids[..bt * K];
            let sel = DeviceBuffer::from_host(&gpu.stream, sel_vec).expect("sel");
            for (use_tc, tag, tw) in [(false, "scalar", 4usize), (true, "tc", 16usize)] {
                let (tiles, n_tiles) = pack_tiles(sel_vec, tw);
                let tiles_d = DeviceBuffer::from_host(&gpu.stream, &tiles).expect("tiles");
                if use_tc {
                    let us = time(
                        &|act, _contribs| {
                            kernels
                                .moe_gateup_silu_q4k_tc(
                                    &gpu,
                                    &table,
                                    &sel,
                                    0,
                                    NEXP as u32,
                                    &qx,
                                    &qxs,
                                    &qxsum,
                                    act,
                                    &tiles_d,
                                    n_tiles,
                                    bt as u32,
                                    0,
                                )
                                .expect("gateup tc");
                        },
                        &mut act,
                        &mut contribs,
                    );
                    eprintln!(
                        "moe_gateup_silu_q4k_{tag} (bt={bt}, tiled, {n_tiles} tiles) {us:9.2} us  ({:.1} us/token)",
                        us / bt as f64
                    );
                    let us = time(
                        &|_act, contribs| {
                            kernels
                                .moe_down_q5k_tc(
                                    &gpu,
                                    &table,
                                    &sel,
                                    0,
                                    NEXP as u32,
                                    &qa,
                                    &qas,
                                    &qasum,
                                    contribs,
                                    &tiles_d,
                                    n_tiles,
                                    bt as u32,
                                    0,
                                )
                                .expect("down tc");
                        },
                        &mut act,
                        &mut contribs,
                    );
                    eprintln!(
                        "moe_down_q5k_{tag}  (bt={bt}, tiled, {n_tiles} tiles) {us:9.2} us  ({:.1} us/token)",
                        us / bt as f64
                    );
                } else {
                    let us = time(
                        &|act, _contribs| {
                            kernels
                                .moe_gateup_silu_q4k_batch(
                                    &gpu,
                                    &table,
                                    &sel,
                                    0,
                                    NEXP as u32,
                                    &x,
                                    act,
                                    &tiles_d,
                                    n_tiles,
                                    bt as u32,
                                    0,
                                )
                                .expect("gateup batch");
                        },
                        &mut act,
                        &mut contribs,
                    );
                    eprintln!(
                        "moe_gateup_silu_q4k_{tag} (bt={bt}, tiled, {n_tiles} tiles) {us:9.2} us  ({:.1} us/token)",
                        us / bt as f64
                    );
                    let us = time(
                        &|act, contribs| {
                            kernels
                                .moe_down_q5k_batch(
                                    &gpu,
                                    &table,
                                    &sel,
                                    0,
                                    NEXP as u32,
                                    act,
                                    contribs,
                                    &tiles_d,
                                    n_tiles,
                                    bt as u32,
                                    0,
                                )
                                .expect("down batch");
                        },
                        &mut act,
                        &mut contribs,
                    );
                    eprintln!(
                        "moe_down_q5k_{tag}  (bt={bt}, tiled, {n_tiles} tiles) {us:9.2} us  ({:.1} us/token)",
                        us / bt as f64
                    );
                }
            }
        }
    }

    // ---- fused MoE kernels: 8 experts, real geometry
    {
        const NEXP: usize = 8;
        let n_expert = NEXP as u32;
        let sel_ids: Vec<u32> = (0..NEXP as u32).collect();
        let sel = DeviceBuffer::from_host(&gpu.stream, &sel_ids).expect("sel");
        let x = DeviceBuffer::<f32>::zeroed(&gpu.stream, 2048).expect("x");
        let mut act = DeviceBuffer::<f32>::zeroed(&gpu.stream, NEXP * 512).expect("act");
        let mut contribs = DeviceBuffer::<f32>::zeroed(&gpu.stream, NEXP * 2048).expect("contribs");

        // gate/up pair per expert: (blob bytes, name)
        for (sb_bytes, name) in [
            (144usize, "moe_gateup_silu_q4k"),
            (176, "moe_gateup_silu_q5k"),
        ] {
            let mut keep: Vec<DeviceBuffer<u8>> = Vec::new();
            let mut table_vals: Vec<u64> = Vec::with_capacity(NEXP * 3);
            for _ in 0..NEXP {
                let gate =
                    DeviceBuffer::<u8>::zeroed(&gpu.stream, 512 * 8 * sb_bytes).expect("blob");
                let up = DeviceBuffer::<u8>::zeroed(&gpu.stream, 512 * 8 * sb_bytes).expect("blob");
                table_vals.push(gate.cu_deviceptr());
                table_vals.push(up.cu_deviceptr());
                table_vals.push(0);
                keep.push(gate);
                keep.push(up);
            }
            let table = DeviceBuffer::from_host(&gpu.stream, &table_vals).expect("table");
            // same work, but every expert reads expert 0's blob: separates DRAM
            // streaming from issue/latency limits
            let mut shared_vals = table_vals.clone();
            for e in 0..NEXP {
                shared_vals[e * 3] = table_vals[0];
                shared_vals[e * 3 + 1] = table_vals[1];
            }
            let table_shared =
                DeviceBuffer::from_host(&gpu.stream, &shared_vals).expect("table shared");
            let bytes = (NEXP * 2 * 512 * 8 * sb_bytes) as f64;
            let launch_on =
                |kernels: &NvKernels, table: &DeviceBuffer<u64>, act: &mut DeviceBuffer<f32>| {
                    if sb_bytes == 144 {
                        kernels
                            .moe_gateup_silu_q4k(&gpu, table, &sel, 0, n_expert, &x, act)
                            .expect("gateup");
                    } else {
                        kernels
                            .moe_gateup_silu_q5k(&gpu, table, &sel, 0, n_expert, &x, act)
                            .expect("gateup");
                    }
                };
            let launch = |kernels: &NvKernels, act: &mut DeviceBuffer<f32>| {
                if sb_bytes == 144 {
                    kernels
                        .moe_gateup_silu_q4k(&gpu, &table, &sel, 0, n_expert, &x, act)
                        .expect("gateup");
                } else {
                    kernels
                        .moe_gateup_silu_q5k(&gpu, &table, &sel, 0, n_expert, &x, act)
                        .expect("gateup");
                }
            };
            for _ in 0..3 {
                launch(&kernels, &mut act);
            }
            let iters = 30;
            let e0 = ev(&gpu);
            let e1 = ev(&gpu);
            e0.record(&gpu.stream).expect("rec");
            for _ in 0..iters {
                launch(&kernels, &mut act);
            }
            e1.record(&gpu.stream).expect("rec");
            let ms = e0.elapsed_ms(&e1).expect("elapsed");
            report(name, ms as f64 * 1000.0 / iters as f64, bytes);
            // same grid, one shared blob (L2-resident working set)
            for _ in 0..3 {
                launch_on(&kernels, &table_shared, &mut act);
            }
            let e0 = ev(&gpu);
            let e1 = ev(&gpu);
            e0.record(&gpu.stream).expect("rec");
            for _ in 0..iters {
                launch_on(&kernels, &table_shared, &mut act);
            }
            e1.record(&gpu.stream).expect("rec");
            let ms = e0.elapsed_ms(&e1).expect("elapsed");
            report(
                &format!("{name} [1 blob]"),
                ms as f64 * 1000.0 / iters as f64,
                bytes,
            );
        }

        // down projection: 8 experts x 2048 rows x 2 super-blocks of {144,176}
        for (sb_bytes, name) in [(176usize, "moe_down_q5k"), (210, "moe_down_q6k")] {
            let mut keep: Vec<DeviceBuffer<u8>> = Vec::new();
            let mut table_vals: Vec<u64> = Vec::with_capacity(NEXP * 3);
            for _ in 0..NEXP {
                let down =
                    DeviceBuffer::<u8>::zeroed(&gpu.stream, 2048 * 2 * sb_bytes).expect("blob");
                table_vals.push(0);
                table_vals.push(0);
                table_vals.push(down.cu_deviceptr());
                keep.push(down);
            }
            let table = DeviceBuffer::from_host(&gpu.stream, &table_vals).expect("table");
            let bytes = (NEXP * 2048 * 2 * sb_bytes) as f64;
            let launch = |kernels: &NvKernels, contribs: &mut DeviceBuffer<f32>| {
                if sb_bytes == 176 {
                    kernels
                        .moe_down_q5k(&gpu, &table, &sel, 0, n_expert, &act, contribs)
                        .expect("down");
                } else {
                    kernels
                        .moe_down_q6k(&gpu, &table, &sel, 0, n_expert, &act, contribs)
                        .expect("down");
                }
            };
            for _ in 0..3 {
                launch(&kernels, &mut contribs);
            }
            let iters = 30;
            let e0 = ev(&gpu);
            let e1 = ev(&gpu);
            e0.record(&gpu.stream).expect("rec");
            for _ in 0..iters {
                launch(&kernels, &mut contribs);
            }
            e1.record(&gpu.stream).expect("rec");
            let ms = e0.elapsed_ms(&e1).expect("elapsed");
            report(name, ms as f64 * 1000.0 / iters as f64, bytes);
        }
    }

    // ---- gdn_recurrence
    {
        let (st, kh, vh) = (128usize, 16usize, 32usize);
        let mut state = DeviceBuffer::<f32>::zeroed(&gpu.stream, vh * st * st).expect("state");
        let qn = DeviceBuffer::<f32>::from_host(&gpu.stream, &vec![0.01f32; kh * st]).expect("qn");
        let kn = DeviceBuffer::<f32>::from_host(&gpu.stream, &vec![0.01f32; kh * st]).expect("kn");
        let vv = DeviceBuffer::<f32>::from_host(&gpu.stream, &vec![0.01f32; vh * st]).expect("vv");
        let beta = DeviceBuffer::<f32>::from_host(&gpu.stream, &vec![0.5f32; vh]).expect("beta");
        let g = DeviceBuffer::<f32>::from_host(&gpu.stream, &vec![-0.01f32; vh]).expect("g");
        let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, vh * st).expect("out");
        for _ in 0..3 {
            kernels
                .gdn_recurrence(
                    &gpu, &mut state, &qn, &kn, &vv, &beta, &g, &mut out, st as u32, kh as u32,
                    vh as u32,
                )
                .expect("gdn");
        }
        let iters = 30;
        let e0 = ev(&gpu);
        let e1 = ev(&gpu);
        e0.record(&gpu.stream).expect("rec");
        for _ in 0..iters {
            kernels
                .gdn_recurrence(
                    &gpu, &mut state, &qn, &kn, &vv, &beta, &g, &mut out, st as u32, kh as u32,
                    vh as u32,
                )
                .expect("gdn");
        }
        e1.record(&gpu.stream).expect("rec");
        let ms = e0.elapsed_ms(&e1).expect("elapsed");
        // state read + write once: 2 * 32 * 128 * 128 * 4 bytes
        report(
            "gdn_recurrence (state rw)",
            ms as f64 * 1000.0 / iters as f64,
            (2 * vh * st * st * 4) as f64,
        );
    }

    // ---- moe_router_topk
    {
        const NEXP: usize = 256;
        const K: usize = 8;
        let logits = DeviceBuffer::<f32>::from_host(&gpu.stream, &vec![0.5f32; NEXP]).expect("l");
        let mut sel = DeviceBuffer::<u32>::zeroed(&gpu.stream, K).expect("sel");
        let mut wts = DeviceBuffer::<f32>::zeroed(&gpu.stream, K).expect("wts");
        let doorbell = DeviceBuffer::<u32>::zeroed(&gpu.stream, NEXP).expect("bell");
        let mut mask = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).expect("mask");
        let shared = MappedHost::zeroed(&gpu.ctx, 32).expect("shared");
        let state = DeviceBuffer::<u32>::from_host(&gpu.stream, &[0u32, 0, 0, 0, 0, 0, 0, 0])
            .expect("state");
        for _ in 0..3 {
            kernels
                .moe_router_topk(
                    &gpu,
                    &logits,
                    &mut sel,
                    &mut wts,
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
                .expect("router");
        }
        let iters = 50;
        let e0 = ev(&gpu);
        let e1 = ev(&gpu);
        e0.record(&gpu.stream).expect("rec");
        for _ in 0..iters {
            kernels
                .moe_router_topk(
                    &gpu,
                    &logits,
                    &mut sel,
                    &mut wts,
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
                .expect("router");
        }
        e1.record(&gpu.stream).expect("rec");
        let ms = e0.elapsed_ms(&e1).expect("elapsed");
        report(
            "moe_router_topk (256 logits, host log)",
            ms as f64 * 1000.0 / iters as f64,
            0.0,
        );
    }
}
