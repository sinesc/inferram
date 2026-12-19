# Int8 tensor-core grouped MoE prefill (P11-B4)

## Problem and baseline

After P11-B3.3 (`63fb253`) the 601-token probe measures **792.5 tok/s on
GPU0** and **193.9 tok/s on GPU1**. Profiling shows the five grouped MoE
kernels still take about half of GPU0 kernel time, and GPU1 is bounded by
streaming missing experts over its 2-lane PCIe link.

The current grouped MoE path tiles four tokens (`MOE_PREFILL_TILE = 4`) and
computes each output with SIMT f32 dot products. Widening the scalar tile to
T=8 failed in P11-B3.3 because per-thread accumulators raised register pressure
and cut occupancy.

Strata gets its Qwen4 prompt MoE throughput from a different route: grouped
experts on int8 tensor cores, with weights decoded from the GGUF blocks into
shared memory, int8-quantized activations, wide routed-token tiles, and fused
epilogues. This plan adds that route to Inferram, reusing the existing expert
grouping, expert upload overlap, and wave/tile plumbing.

Target: replace the SIMT grouped kernels with int8 tensor-core kernels for
prefill chunks of at least 32 tokens, at least 3x faster on the MoE kernels at
batch 256, and improve the 601-token probe substantially on both cards. Keep
the scalar path for small chunks and parity cases. Record actual measurements
in Results.

## Numerics and correctness boundary

The tensor-core path uses per-32 int8 quantization of activations and int8
weight codes with per-block f32 scales, matching the format semantics already
used by the scalar kernels:

- Q4_K/Q5_K: `w = (d * sc) * q - dmin * m`, `q` in `0..15` / `0..31`.
- IQ4_XS: `w = dl * KVALUES_IQ4NL[n]`, codes are the signed codebook values.
- Q6_K: `w = d * sc16 * (q - 32)`, with one signed scale per 16 values.

Activations are quantized per 32 values to signed int8 `[-127, 127]` with one
f32 scale (amax/127) and, for the min formats, the int8 code sum per block.
MMA accumulates int32 per 32-value K block (per 16 values for Q6_K), then
each lane converts and multiplies by the weight and activation scales into f32
accumulators. This is not bit-identical to the scalar path.

Boundary:

- `bt < 32`: scalar T4 grouped kernels, still bit-identical to per-token
  kernels.
- `bt >= 32`: int8 tensor-core grouped kernels. Prompt logits are expected to
  differ slightly; gates:
  1. Kernel differential test vs scalar T4 on synthetic blobs for all five
     dtypes: relative RMS <= 5e-2 and finite outputs.
  2. `tests/nvidia_prefill.rs`: batch 16/7 stay bit-equal; batch 64 and the
     tiny-wave case keep the existing `assert_tc_close` gate (relative RMS
     <= 2e-1 and equal argmax). Opt-in 2100-token test keeps the same gate.
  3. `scripts/parity.sh` short goldens remain token-exact on GPU0 and GPU1.
  4. Decode kernels are unchanged.
- The scalar T4 path and all direct scalar kernel tests remain in place.

## Kernel design (`nv-kernels/src/lib.rs`)

Seven new kernels parallel the existing batch kernels:

- `moe_gateup_silu_iq4xs_tc`
- `moe_gateup_silu_q4k_tc`
- `moe_gateup_silu_q5k_tc`
- `moe_down_q5k_tc`
- `moe_down_q6k_tc`
- `quant_act_rows` (contiguous row pre-quantization)
- `quant_act_tiles` (entry-selected pre-quantization for a wave's tiles)

The five MoE kernels take pre-quantized activation buffers `(q, qsc, qsum)`
instead of f32 `x`/`act`, plus `tiles` holding 16-entry tiles and
`tile_offset` counting 16-entry tiles. `const TC_TT: usize = 16`.

### Tile geometry

- Block = 256 threads = 8 warps, tile outputs **64 weight rows x 16 tokens**.
- Gate/up: grid `n_tiles * 8` blocks (512 gate rows and 512 up rows each).
- Down: grid `n_tiles * 32` blocks (2048 rows).
- Warp mapping (`wid = tid / 32`, `lane = tid % 32`, `group = lane / 4`,
  `tig = lane % 4`):
  - `wm = wid / 2` (0..3) selects 16 weight rows inside the block's 64 rows.
  - `wn = wid % 2` (0..1) selects 8 token slots inside the 16-token tile.
  - One `mma_m16n8k32_s32_s8` produces a 16-row x 8-token C tile per warp.
- Gate/up keeps two accumulator sets (gate and up) and writes the SwiGLU
  result directly into `act[entry * 512 + row]`; down writes
  `contribs[entry * 2048 + row]`.

### Shared memory and bank layout

Per K32 block, shared memory holds the decoded weights:

- `SW_G` and `SW_U` (or `SW_D` for down): `[64 rows][8 u32]` int8 codes.
- `SWS_*` and `SWM_*`: per-row f32 scale and min values (Q6_K uses two scale
  arrays for the two 16-value halves).

Activations are not staged per output block. Before the layer's gate/up
launches, `quant_act_rows` quantizes all `bt` token rows of `ps.mixed` once
into `ps.qx` (words `[row][64 blocks][8 u32]`, scales `[row][64]`, code sums
`[row][64]`). Before each batch's down launch, `quant_act_tiles` quantizes only
the entries named by that batch's tile range from `ps.act` into `ps.qa`
(`[entry][16 blocks][8 u32]`). This removes the 8x (gate/up blocks per tile)
and 32x (down blocks per tile) repeated activation quantization that an
in-kernel version would pay, and removes activation shared memory plus its
copy step.

Words in a weight row are XOR-swizzled to avoid shared-memory bank conflicts
when a warp reads a fragment:

```rust
#[device]
fn tc_sw(row: usize, kw: usize) -> usize {
    row * 8 + (kw ^ (row & 7))
}
```

A lane reads A (weight row `r`, K32 half `tig` / `tig+4`):

```rust
let r0 = wm * 16 + group;
let r1 = r0 + 8;
let a = [
    SW[tc_sw(r0, tig)],
    SW[tc_sw(r1, tig)],
    SW[tc_sw(r0, tig + 4)],
    SW[tc_sw(r1, tig + 4)],
];
```

B (token slot `wn * 8 + group`, look up entry `e`, quantized row
`e / 8` for gate/up or `e` for down, block `kb`):

```rust
let qb = (qrow + kb) * 8;
let b = if valid { [q[qb + tig], q[qb + tig + 4]] } else { [0, 0] };
let d = unsafe { wmma::mma_m16n8k32_s32_s8([0; 4], a, b) };
```

### Decode and activation quantization

Thread `tid` decodes weight row `tid / 4` and quarter `qs = tid % 4` (8
values -> two u32 words) for both gate and up, or for down. Quarter 0 writes
the row scales. Device helpers return `(lo, hi, scale, min)` for Q4_K/Q5_K,
`(lo, hi, scale, 0)` for IQ4_XS, and `(lo, hi, scale0, scale1)` for Q6_K.

Activation quantization uses one warp per 32-value block, with 32 lanes for
the 32 values. `quant_act_rows` launches `ceil(n_rows * nb / 8)` blocks (8
warps/block) for contiguous rows; `quant_act_tiles` launches `n_tiles * 32`
blocks, each block covering one tile's 16 rows x 16 K32 blocks, and writes to
the entry-indexed buffers:

```rust
#[device]
fn quant_act_word(
    x: &[f32],
    off: usize,
    kb: usize,
    lane: usize,
    valid: bool,
) -> (u32, f32, f32) {
    let v = if valid {
        let z = x[off + kb * 32 + lane];
        if z.is_finite() { z } else { 0.0 }
    } else {
        0.0
    };
    let am = warp::reduce_max_f32(if v < 0.0 { -v } else { v });
    let inv = if am > 0.0 && am.is_finite() { 127.0 / am } else { 0.0 };
    // round to nearest, clamp to [-127, 127]
    let c = if inv > 0.0 { tc_round_clamp(v * inv) } else { 0 };
    let cb = c as u32 & 0xff;
    let c1 = warp::shuffle_xor_sync(u32::MAX, cb, 1);
    let c2 = warp::shuffle_xor_sync(u32::MAX, cb, 2);
    let c3 = warp::shuffle_xor_sync(u32::MAX, cb, 3);
    let word = cb | (c1 << 8) | (c2 << 16) | (c3 << 24);
    let sum = warp::reduce_sum_f32(c as f32);
    let scale = if am > 0.0 && am.is_finite() { am / 127.0 } else { 0.0 };
    (word, scale, sum)
}
```

The word is stored from lanes with `lane % 4 == 0` and the scale/sum from lane
0. Invalid tile slots (`u32::MAX`) are skipped by `quant_act_tiles` and read as
zeros by the MoE kernels. Gate/up reads the token vector
`x[(entry / 8) * 2048..]`; down reads `act[entry * 512..]`.

### Scale application

For Q4_K/Q5_K with codes `d` and activation scale `sx`, code sum `sum`:

`contribution = sx * (ws * dot - wm * sum)`.

IQ4_XS uses `sx * ws * dot`. Q6_K splits K32 into two K16 halves via
`mma_m16n8k16_s32_s8`, applying the per-16 weight scale to each half before
multiplying by the per-32 activation scale. Output fragment coordinates are
the documented m16n8 layout: lane `(group, tig)` owns rows `group` and
`group+8`, token columns `2*tig` and `2*tig+1`.

## Host dispatch and tile staging (`src/backend/nvidia/prefill.rs`)

- Add `MOE_PREFILL_TILE_TC = 16` and `MOE_PREFILL_TC_MIN_BT = 32`.
- `pack_moe_tiles` takes the tile width and packs groups into 16-entry tiles
  on the TC path, 4-entry tiles on the scalar path.
- `launch_moe_batch` chooses the `*_tc` launchers when `use_tc`, otherwise the
  existing `*_batch` launchers. In the TC branch it launches `quant_act_tiles`
  on the batch's tile range after gate/up and before down, so down reads the
  just-produced quantized activations on the same stream.
- `moe_step_batch` launches `quant_act_rows` on `ps.mixed` once per layer
  before the wave loop when `use_tc`.
- `PrefillScratch` allocates `qx/qx_scale/qx_sum` (`bt * 512` u32,
  `bt * 64` f32 each) and `qa/qa_scale/qa_sum` (`bt * 8 * 128` u32,
  `bt * 8 * 16` f32 each), and `batch_scratch_bytes` accounts for them plus
  the worst-case tile slots (`bt * n_expert_used * 16` u32).
- `tiles_pinned`, wave sub-wave offsets, resident-first launches, and upload
  overlap are unchanged except for offsets counted in the active tile width.

## Launchers and PTX (`src/backend/nvidia/kernels.rs`, `scripts/build-nv-kernels.sh`)

Add seven `Function` fields/resolvers and public launchers. The five MoE
launchers take the pre-quantized buffers (18 marshalled parameters), with grid
blocks `n_tiles * 8` (gate/up) and `n_tiles * 32` (down). The two quant
launchers take 10 and 12 parameters, with grids `ceil(n_rows * nb / 8)` and
`n_tiles * 32`. Rebuild `nv-kernels/artifact/qwen4_sm89.ptx` with
`scripts/build-nv-kernels.sh sm_89`.

## Tests and validation

- Add direct TC kernel vs scalar T4 differential tests in
  `tests/nvidia_kernels.rs` for all five dtypes/combos, including scrambled
  group sizes, invalid padding slots, and `tile_offset` sentinels. Gate:
  relative RMS <= 5e-2.
- Add TC kernel timing to `tests/nvidia_bench.rs` if practical, or measure via
  a temporary bench and record results.
- `tests/nvidia_prefill.rs`: existing batch 16/7 bit-equal and batch 64 /
  tiny-wave / opt-in 2100 gates.
- `scripts/parity.sh` on GPU0 and GPU1.
- 601-token probe A/B on GPU0 and GPU1; report per-kernel and end-to-end
  numbers.
- Try `MAX_PREFILL_BATCH` 512/1024 with the 601 probe and keep the measured
  best default that still passes the 4096-ctx session preflight.

## Results

### Kernel microbench (`tests/nvidia_bench.rs`, GPU1 zeroed data, 64 experts)

Scalar T4 vs int8 TC, us/token (and ratio):

| kernel | bt=128 scalar | bt=128 TC | ratio | bt=256 scalar | bt=256 TC | ratio |
|---|---:|---:|---:|---:|---:|---:|
| q4k gateup | 17.6 | 6.9 | 2.55x | 17.0 | 6.2 | 2.74x |
| q5k down | 11.4 | 3.4 | 3.35x | 11.8 | 3.1 | 3.81x |

GPU0: gateup 17.0 -> 6.2 us/tok (2.67x), down 11.8 -> 3.1 us/tok (4.06x)
at bt=256. Combined gateup+down ratio is ~3.1x. At bt=16 the TC kernel is
slower than scalar on gateup (53.7 vs 36.3 us/token), so the 32-token dispatch
floor is important.

Direct differential test (`batched_moe_tc_kernels_match_scalar`): relative RMS
vs scalar T4 for iq4xs/q4k/q5k gateup and q5k/q6k down was 1.7e-3 to 7.7e-3
across sorted, reversed-tile, and `tile_offset` sentinel cases, with zero PTX
local-memory spills in all new kernels.

### 601-token probe A/B (`63fb253` base vs new, 3 pairs per GPU)

Default shipped config: base B=256 scalar MoE; new B=512 int8 TC MoE.
Recorded from `forward` on the same session with warm `/tmp/prof.bin`:

| | base (3 runs, median) | new (3 runs, median) | delta |
|---|---:|---:|---:|
| GPU0 tok/s | 790.05 / 791.34 / 787.84 (790.05) | 1041.56 / 1039.27 / 1037.07 (1039.27) | **+31.5%** |
| GPU1 tok/s | 193.97 / 194.30 / 194.19 (194.19) | 212.84 / 212.58 / 213.04 (212.84) | **+9.6%** |

Chunk sweep on the new TC path (2 runs per point, tok/s): GPU0 B=256
966/967, B=512 1050/1042, B=1024 1108/1094; GPU1 B=256 209/209, B=512
213/213, B=1024 215/215. Kept B=512 as default (B=1024's extra scratch
pushes a 4096-ctx session over the free-VRAM preflight on the 16 GiB cards
after load); `MAX_PREFILL_BATCH` raised to 1024.

### Validation

- `cargo fmt`; clippy `-D warnings` clean default and `--features nvidia`.
- `cargo test --release --lib`: passed.
- `nvidia_kernels`: 24 passed on GPU0 and GPU1 (new `batched_moe_tc_kernels_match_scalar`
  plus all prior scalar bit-exact tests).
- `nvidia_load`: 2 passed both GPUs; `nvidia_forward`: 4 passed both GPUs.
- `nvidia_prefill` short: batch 16/7 bit-equal 248320/248320 on both GPUs;
  batch 64 and tiny-wave pass rms_rel <= 2e-1 with equal argmax (GPU1 batch64
  prompt 8.6e-2, GPU0 batch64 prompt 7.7e-2 / decode-after 1.62e-1).
- Opt-in `INFERRAM_LONG_PREFILL=1` 2100-token test (GPU0, default B=512):
  passed, rms_rel 1.472e-1, equal argmax.
- `BACKEND=nvidia scripts/parity.sh`: all short goldens token-exact on GPU0
  and GPU1.
- PTX rebuilt `sm_89`; new kernels have 0 local spills.

## Files touched

- `nv-kernels/src/lib.rs`, `nv-kernels/artifact/qwen4_sm89.ptx`
- `src/backend/nvidia/kernels.rs`, `src/backend/nvidia/prefill.rs`,
  `src/backend/nvidia/mod.rs`
- `tests/nvidia_kernels.rs`, `tests/nvidia_bench.rs`
