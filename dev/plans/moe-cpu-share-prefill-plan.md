# Prefill CPU share for non-resident small MoE experts (P11-B5)

## Problem and baseline

After P11-B4 (`9573fb1`), the 601-token probe measures about **1040 tok/s on
GPU0** and **213 tok/s on GPU1** (default B=512, int8 tensor-core MoE). GPU1
remains transfer-bound: its 2-lane PCIe link streams missing experts while the
CPU cores sit idle. Strata's prompt path offloads low-routed experts to a CPU
worker pool concurrently with the GPU; this plan does the same for Inferram's
prefill path.

Target: reduce GPU1's 601-token wall time materially by computing non-resident
experts with few routed tokens on the CPU and skipping their PCIe upload and
GPU kernels, while leaving GPU0 unchanged when a fast link makes CPU offload a
net loss. Keep `bt < 32` bit-identical.

## Design

### Link-aware auto enable

`Gpu::new` measures pinned host-to-device bandwidth once at startup using a
16 MiB buffer copied 8 times on the compute stream and stores `h2d_gbs`.
`cpu_share_enabled` enables the CPU share only when:

- `INFERRAM_MOE_CPU_SHARE` is not `0|off|false` (auto is the default, `1|on`
  forces it for tests/tuning);
- measured `h2d_gbs` is below 15 GB/s in auto mode (GPU1's x2 link is ~3 GB/s,
  GPU0's x16 link is well above 15 GB/s);
- `bt >= MOE_CPU_SHARE_MIN_BT` (32), so batch 16/7 scalar tests stay bit-exact.

Tunables (read once via `OnceLock`):
`INFERRAM_MOE_CPU_SHARE_TOKENS` (default 6 routed tokens) and
`INFERRAM_MOE_CPU_SHARE_EXPERTS` (default 128 per layer).

### Expert selection

Groups are already built sorted by expert id after the router's D2H wait. A
group is a CPU candidate when it is **not resident** in the VRAM cache and has
at most `max_tokens` routed entries. Upload bytes saved per expert are constant,
so candidates are sorted by `(group_size, expert_id)` and the first
`max_experts` are assigned to the host. Resident experts stay on the GPU.

### Host compute and overlap

`NvWeights::host_expert_slices` returns mmap slices of the three stacked expert
tensors for one expert using precomputed file offsets (new
`GgufFile::file_range`). `compute_cpu_expert` gathers the entries' token rows,
runs the existing CPU `matmul_q` kernels for gate/up, applies SwiGLU, runs the
down projection, and writes unweighted down outputs to the pinned host buffer:

```rust
let mut xg = vec![0.0f32; m * NEMBD];
for (i, &e) in entries.iter().enumerate() {
    let t = e as usize / 8;
    xg[i * NEMBD..(i + 1) * NEMBD]
        .copy_from_slice(&mixed[t * NEMBD..(t + 1) * NEMBD]);
}
let mut g = vec![0.0f32; m * NFF];
matmul_q(gd, gate, &xg, &mut g, m, NEMBD, NFF).map_err(ModelError)?;
let mut u = vec![0.0f32; m * NFF];
matmul_q(ud, up, &xg, &mut u, m, NEMBD, NFF).map_err(ModelError)?;
for j in 0..m * NFF {
    g[j] = silu(g[j]) * u[j];
}
let mut d = vec![0.0f32; m * NEMBD];
matmul_q(dd, down, &g, &mut d, m, NFF, NEMBD).map_err(ModelError)?;
for (i, &e) in entries.iter().enumerate() {
    let o = e as usize * NEMBD;
    out[o..o + NEMBD].copy_from_slice(&d[i * NEMBD..(i + 1) * NEMBD]);
}
```

`PrefillScratch` owns a `CpuShareScratch` with pinned `mixed` (`bt * n_embd`
f32), pinned `contrib` (`bt * n_used * n_embd` f32), a completion event, and a
pending flag. In `moe_step_batch`:

1. When CPU share is active, enqueue a D2H of `ps.mixed` before the router
   event record; the existing `wait_event(&ps.sel_event)` covers it.
2. Select CPU groups and build their weight slices.
3. Wait on the previous layer's CPU contribution event if pending.
4. Run the CPU experts on a scoped thread while the main thread runs the
   existing GPU wave loop (resident-first, sub-wave uploads, launches) on only
   the non-CPU groups. The CPU thread's `matmul_q` calls use the existing
   physical-core pool (nested-pool depth guard serializes each call's columns
   inside the expert work, while the pool parallelizes the columns).
5. After joining the CPU thread, issue one async H2D per CPU entry (8 KiB) to
   its `ps.contribs[entry * 2048..]` slot on the compute stream, record the CPU
   event, and leave `weighted_add_batch` to multiply by the router weight as
   usual. The pinned source buffer is not overwritten until the next CPU layer
   waits on that event.

`INFERRAM_MOE_CPU_DEBUG=1` prints per-layer CPU expert/entry counts and CPU
time to stderr.

### Precision boundary

- `bt < 32`: scalar T4 GPU path, bit-identical to per-token decode.
- `bt >= 32` without CPU share: unchanged int8 TC prefill behavior.
- `bt >= 32` with CPU share: CPU `matmul_q` uses f32 dequant/dot arithmetic
  instead of the GPU int8 TC path, so logits shift only at the existing
  batched-prefill tolerance. Existing gates (`rms_rel <= 2e-1`, equal argmax)
  still apply; short parity goldens are below the 32-token threshold.

## Files touched

- `src/gguf.rs`: `file_range` absolute mmap slice.
- `src/backend/nvidia/device.rs`: startup `h2d_gbs` probe and field.
- `src/backend/nvidia/weights.rs`: `host_expert_slices`.
- `src/backend/nvidia/prefill.rs`: `CpuShareScratch`, config/auto gate,
  `compute_cpu_expert`, selection and scoped-thread/upload integration.

## Results

### 601-token probe A/B (`9573fb1` base vs new, 3 pairs per GPU)

Default B=512; base has no CPU share, new auto-enables it on the slow link:

| | base (3 runs, median) | new (3 runs, median) | delta |
|---|---:|---:|---:|
| GPU0 tok/s | 1045.70 / 1041.61 / 1040.40 (1041.61) | 1057.22 / 1051.65 / 1045.28 (1051.65) | **+1.0%** (auto off; noise) |
| GPU1 tok/s | 213.73 / 213.61 / 212.25 (213.61) | 284.01 / 282.95 / 285.33 (284.01) | **+33.0%** |

GPU1 CPU share debugging on the 601 probe (B=512 chunk): ~14-34 CPU experts
and 25-93 entries per layer in the 512-token chunk, ~15-29 ms CPU time per
layer, hidden under the GPU upload window; chunk 89 offloads fewer entries
(1-10 ms per layer). `INFERRAM_MOE_CPU_SHARE_EXPERTS=128` and
`TOKENS=6` measured best (`TOKENS=8` 281.7, `5` 283.0, `7` 283.6 tok/s).

GPU1 chunk sweep with CPU share: B=256 261.2, B=512 286.1, B=1024 301.5 tok/s.
B=512 stays the default because B=1024 still fails the 4096-context session
preflight on the 16 GiB cards.

GPU0 forced-on tuning (`INFERRAM_MOE_CPU_SHARE=1`, tokens=8): max experts 2/4
1014/1012, 8 993, 16 748 tok/s vs auto-off ~1043; hence the 15 GB/s link
threshold keeps GPU0 on the GPU path.

### Validation

- `cargo fmt`; clippy `-D warnings` clean default + `--features nvidia`.
- `cargo test --release --lib`: 105 passed / 1 ignored.
- `nvidia_kernels` 24, `nvidia_load` 2, `nvidia_forward` 4, `nvidia_prefill`
  short on both GPUs; batch 16/7 bit-equal, batch 64/tiny-wave gates pass.
- GPU0 forced CPU share (`INFERRAM_MOE_CPU_SHARE=1`) prefill short test: batch
  16/7 bit-equal, batch 64 prompt/decode-after RMS 7.56e-2 / 1.154e-1, tiny-wave
  8.04e-2, equal argmax.
- GPU1 auto CPU share prefill short test: batch 16/7 bit-equal, batch 64 prompt
  /decode-after RMS 8.22e-2 / 9.92e-2, tiny-wave 8.25e-2, equal argmax.
- Opt-in 2100-token test (GPU0, auto off): passed, rms_rel 1.472e-1.
- `BACKEND=nvidia scripts/parity.sh`: all short goldens token-exact on GPU0
  and GPU1.
