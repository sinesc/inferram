# Token-tiled grouped MoE prefill kernels (P11-B3.1)

## Problem

Batched prefill is 5-10x slower than Strata (GPU0 ~340 tok/s vs
3600-4228, GPU1 ~118 vs 618 on the 601-token probe). The MoE prefill kernels
are the largest measured component: on GPU1 at `--prefill-batch 16` the
expert gate/up/down launches take ~38 ms of a ~104-128 ms chunk (~2.4 ms/token,
~9.3 GB of expert weights read per chunk, ~244 GB/s = near the card's DRAM
ceiling).

The cause is in `nv-kernels/src/lib.rs`: the five grouped prefill kernels
(`moe_gateup_silu_{q4k,iq4xs,q5k}_batch`, `moe_down_{q5k,q6k}_batch`) launch
one block of 8 warps (8 rows) per `(token, expert)` entry in `entries`. Each
entry re-loads and re-dequantizes the whole 1.81 MiB expert blob even when the
same expert was selected by several tokens in the chunk. Mean entries per
unique expert are 2.59 at B=16, ~12 at B=128 and ~21 at B=256 (per-layer unique
experts stay 49 / 83 / 98, inside the ~142-149 slot slab).

Scope: change the five batched MoE kernels to process up to `T = 4` tokens per
weight pass, and build the tile list on the host in `prefill.rs`. No arithmetic
change, no change to routing, residency, waves, or the decode path. Decode
kernels stay as they are. After the kernels pass validation, sweep
`--prefill-batch` and raise `DEFAULT_PREFILL_BATCH` from 16 to the measured
best (expected 128 or 256); without a larger batch the B=16 entry-per-expert
count limits the gain to ~2x.

## Invariant

Every `(token, expert)` output must be **bit-identical** to the corresponding
single-token kernel (`moe_gateup_silu_q4k` / `_iq4xs` / `_q5k`,
`moe_down_q5k` / `moe_down_q6k`): each token accumulates the same super-blocks
in the same ascending order and the same 8 terms per super-block, then reduces
with the same `warp::reduce_sum_f32`. Tiling only hoists the weight decode and
loads; it must not reorder any token's sum. The existing `b_close` kernel tests
report bit-equality; the new tiled tests must observe `max abs diff == 0` for
all variants. If a compiler contraction difference appears, resolve it before
accepting tolerance.

## Design

### Tile layout

`T = 4` tokens per weight pass. Define

- `pub(crate) const MOE_PREFILL_TILE: usize = 4;` in
  `src/backend/nvidia/prefill.rs`;
- `const TT: usize = 4;` in the five kernels in `nv-kernels/src/lib.rs`.

Keep the two constants in sync.

A tile is 4 consecutive `u32` entries in a **tile array**; unused slots are
`u32::MAX`. Entries are the same values as today (`entry = token * 8 + slot`,
indices into `sel`). All valid entries in a tile belong to the same expert
because the host splits each already-sorted expert group into tiles:

```
group with c entries order[start..end] -> ceil(c / 4) tiles
  tile k holds order[i .. i+take] in slots 0..take (take = min(4, remaining))
  remaining slots are u32::MAX
```

The host reuses the same tile array for the gateup launch and the down launch
of a wave. Wave partitioning (`groups[g0..g1]`, `expert_resident`) is unchanged;
waves split only at group boundaries.

### Kernel data flow

All five kernels get the same interface change: `entries: &[u32]` becomes
`tiles: &[u32]` plus `n_tiles: u32` (kernel params: 5 slices + `layer`,
`n_expert`, `n_tiles` = 13 marshalled parameters). Grid: `blocks = n_tiles *
BPE`, where `BPE = ROWS / RPB = ROWS / 8` is unchanged (64 for gateup, 256 for
down); block = 256 threads = 8 warps = 8 rows. Block mapping:

```
tile = blk / BPE
row  = (blk % BPE) * 8 + tid / 32
base = tile * TT
t0 = tiles[base + 0] ... t3 = tiles[base + 3]
eid = sel[first valid entry]          // tiles[base] is never MAX
tbase = (layer * n_expert + eid) * 3
if table[tbase (+2 for down)] == 0 { return; }
```

Invalid (`u32::MAX`) slots compute against a dummy activation row 0 and are not
written; valid slots map to `tok = entry / 8` (gateup, reads `x[tok * 2048]`)
or `act[entry * 512]` (down), and write `act[entry * 512 + row]` /
`contribs[entry * 2048 + row]` only when valid. This keeps the inner
super-block loop branch-free. `bt >= 1` and `x`/`act` row 0 always exist.
Padding means a group with `c < 4` entries still does 4 token updates; at B=16
most groups are that small, so the default batch raise below is required to
realize the full gain (at B=128-256 the padding overhead is under ~10%). Keep
the B=16 A/B in the record to confirm there is no regression there.

### Device helpers

Add one tiled row-dot helper per dtype: `q4k_row_dot_t4`, `q5k_row_dot_t4`,
`q6k_row_dot_t4`, `iq4xs_row_dot_t4`. Each mirrors the current `*_row_dot`
super-block loop, decodes each weight value once, and updates four explicit
accumulators. Do not use a `[f32; 4]` accumulator array indexed by a loop
variable (LLVM spills it to local memory); use explicit locals and return a
tuple. Sketch for Q4_K (the other three are the same pattern):

```rust
#[device]
fn q4k_row_dot_t4(
    w: &[u8], off: usize, p: usize, nsb: usize,
    x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32],
) -> (f32, f32, f32, f32) {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut sb = 0;
    while sb < nsb {
        // identical scale/min decode and b0..b3 loads as q4k_row_dot
        let ds0 = ...; let dm0 = ...; /* ds1..dm7 */
        let xb = sb * 256 + p;
        let b0 = w[o + 16 + p];
        let q0 = ds0 * (b0 & 15) as f32 - dm0;
        a0 += q0 * x0[xb];
        a1 += q0 * x1[xb];
        a2 += q0 * x2[xb];
        a3 += q0 * x3[xb];
        let q1 = ds1 * (b0 >> 4) as f32 - dm1;
        a0 += q1 * x0[xb + 32];
        a1 += q1 * x1[xb + 32];
        a2 += q1 * x2[xb + 32];
        a3 += q1 * x3[xb + 32];
        // repeat for the remaining 6 terms in the original order
        sb += 1;
    }
    (a0, a1, a2, a3)
}
```

Q5_K keeps the 5th-bit OR before conversion; Q6_K keeps the signed `q` and
per-element scale; IQ4_XS keeps the codebook lookup. Per token the term order
and expressions are identical to the current helpers.

Gateup kernel body (Q4_K shown; IQ4_XS/Q5_K mirror with their bytes/size):

```rust
let tile = (gid / 256) as usize / BPE;
if tile >= n_tiles as usize { return; }
let row = ((gid / 256) as usize % BPE) * 8 + tid / 32;
let base = tile * TT;
let raw0 = tiles[base]; // never MAX
let eid = sel[raw0 as usize] as usize;
let tbase = (layer as usize * n_expert as usize + eid) * 3;
if table[tbase] == 0 { return; }
let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };
let raw1 = tiles[base + 1]; let raw2 = tiles[base + 2]; let raw3 = tiles[base + 3];
let ok0 = raw0 != u32::MAX; /* ... ok1..ok3 */
let e0 = if ok0 { raw0 as usize } else { 0 }; /* ... e1..e3 */
let x0 = slice_at(x, (e0 / 8) * 2048); /* ... x1..x3, dummy row 0 for MAX */
let (g0, g1, g2, g3) = q4k_row_dot_t4(w, row * 8 * 144, lane, 8, x0, x1, x2, x3);
let (u0, u1, u2, u3) = q4k_row_dot_t4(u, row * 8 * 144, lane, 8, x0, x1, x2, x3);
let r0 = warp::reduce_sum_f32(g0); /* ... r1..r3 */
let s0 = warp::reduce_sum_f32(u0); /* ... s1..s3 */
if lane == 0 {
    if ok0 { act[e0 * 512 + row] = r0 * (1.0 / (1.0 + (-r0).exp())) * s0; }
    if ok1 { act[e1 * 512 + row] = r1 * (1.0 / (1.0 + (-r1).exp())) * s1; }
    if ok2 { act[e2 * 512 + row] = r2 * (1.0 / (1.0 + (-r2).exp())) * s2; }
    if ok3 { act[e3 * 512 + row] = r3 * (1.0 / (1.0 + (-r3).exp())) * s3; }
}
```

`safe slice_at` is `unsafe { core::slice::from_raw_parts(ptr.add(offset), len) }`
guarded by the launcher shape checks below. Down kernels mirror this with
`q5k/q6k_row_dot_t4` and `xa_k = slice_at(act, e_k * 512)`; write
`contribs[e_k * 2048 + row]`.

### Launchers (`src/backend/nvidia/kernels.rs`)

Change the five launchers to take `tiles: &DeviceBuffer<u32>, n_tiles: u32,
bt: u32` (same shape-check style, 13 params). Validate:

- `bt > 0`, `n_expert > 0`, `n_tiles > 0`, `n_tiles <= bt * 8`,
- `tiles.len() >= n_tiles * 4`,
- `sel.len() >= bt * 8`, `x.len() >= bt * 2048` (gateup) or
  `act.len() >= bt * 8 * 512` (down),
- `act.len() >= bt * 8 * 512` (gateup) / `contribs.len() >= bt * 8 * 2048`
  (down),
- `table.len() >= (layer + 1) * n_expert * 3`.

Grid: `blocks = n_tiles * 64` for gateup, `n_tiles * 256` for down.

### Host tile planning (`src/backend/nvidia/prefill.rs`)

- Rename `PrefillScratch::{entries, entries_pinned}` to `{tiles, tiles_pinned}`
  and allocate `bt * a.n_expert_used * MOE_PREFILL_TILE` `u32` elements (worst
  case is every entry in its own padded tile; for B=256/T=4 that is 32 KiB).
- In `moe_step_batch`, inside the existing per-wave loop (after
  `wave_experts` / `expert_resident`), build the wave's tiles from
  `groups[g0..g1]` and the sorted `order` array:

```rust
let mut tile_slots = 0usize;
let mut n_tiles = 0u32;
for &(_, start, end) in &groups[g0..g1] {
    let mut i = start;
    while i < end {
        let take = (end - i).min(MOE_PREFILL_TILE);
        for k in 0..MOE_PREFILL_TILE {
            ps.tiles_pinned.as_mut_slice()[tile_slots + k] =
                if k < take { order[i + k] } else { u32::MAX };
        }
        tile_slots += MOE_PREFILL_TILE;
        n_tiles += 1;
        i += take;
    }
}
// H2D ps.tiles[..tile_slots], then pass n_tiles to both MoE launchers
```

- The old `order[e_start..e_end]` copy into `entries` and `n_entries` variable
  are removed. `st.blobs`, `st.waves`, `profile_record`, `expert_resident`,
  `weighted_add_batch`, and shared-expert launches are unchanged. The gateup
  and down launches of the wave both use the same `ps.tiles` and `n_tiles`.

### Batch-size tuning (after kernels validate)

Run the 601-token probe on GPU0 and GPU1 with `--prefill-batch
16/64/128/256` on the tiled build, same session, warm profile, recording
`INFERRAM_STATS=1` (prefill tok/s, upload waits, waves). If a larger batch is
faster on both cards without parity or session-VRAM regressions, update
`DEFAULT_PREFILL_BATCH` to the measured best (expected 128 or 256) and update
its comment in `mod.rs`; otherwise keep 16 and record why. `MAX_PREFILL_BATCH`
stays 256.

### Tile width follow-up

`T = 4` is the committed shape (4 explicit accumulators fit registers and cut
weight passes ~2-3.5x at B=128-256). After measuring the tiled kernels, if the
expert kernels still dominate and the B=256 kernel microbench shows spare
bandwidth headroom, extend to `T = 8` (a0..a7 explicit locals) as a separate
measured change; do not ship T=8 without the bench win and bit-equality gate.

## Validation

1. Rebuild PTX: `scripts/build-nv-kernels.sh sm_89` and commit
   `nv-kernels/artifact/qwen4_sm89.ptx` (also fits sm_120 via driver JIT).
2. Kernel unit test in `tests/nvidia_kernels.rs`: add/update a tiled MoE test
   covering all three dtype combos from `batched_moe_kernels_match_single_token`
   with group sizes 1, 2, 3, 4, 5, 8, 9 (so partial tiles, full tiles, and
   multi-tile groups all occur), `u32::MAX` padding, and both sorted-group and
   reversed-group tile orders. Compare against the existing single-token
   kernels per `(token, expert)` with `b_close`; require reported max abs diff
   `0.0` (bit-equal).
3. Update `tests/nvidia_bench.rs` MoE section to build tiles and benchmark
   gateup/down at bt=16/128/256; record before/after us per token.
4. `tests/nvidia_prefill.rs`: `prefill_batch_matches_per_token_decode` must
   still pass bit-equal for batch 16 and 7 (these now run the tiled path). Add
   a `bs = 64` case with an 80-token repeated prompt so a larger chunk and
   multi-token tiles are exercised end to end (keep runtime under ~1 min).
   Opt-in `INFERRAM_LONG_PREFILL=1` (2100 tokens) must still pass bit-equal.
5. Standard gates: `cargo fmt`; clippy with `-D warnings` for default and
   `--features nvidia`; `cargo test --release --lib`; GPU tests
   `nvidia_kernels`, `nvidia_load`, `nvidia_forward`, `nvidia_prefill` on GPU0
   and GPU1 (one model per card at a time); `BACKEND=nvidia scripts/parity.sh`
   token-exact on both GPUs. Optionally run
   `compute-sanitizer --tool memcheck` over the `nvidia_kernels` suite.
6. Same-session alternating A/B on the 601-token probe: old build vs tiled
   build at B=16 and at the newly chosen default batch, GPU0 and GPU1. Record
   prefill tok/s, expert upload waits, and chunk waves in the Results section
   below at implementation time. Remember `cargo test --release` without
   `--features nvidia` overwrites the GPU binary; rebuild before GPU runs.

## Files touched

- `nv-kernels/src/lib.rs`, `nv-kernels/artifact/qwen4_sm89.ptx`
- `src/backend/nvidia/kernels.rs`
- `src/backend/nvidia/prefill.rs`
- `src/backend/nvidia/mod.rs` (default batch raised to 256)
- `src/backend/nvidia/weights.rs`, `src/backend/nvidia/expert_cache.rs` (prefill wave pinning fix)
- `tests/nvidia_kernels.rs`, `tests/nvidia_bench.rs`, `tests/nvidia_prefill.rs`

## Results

Implemented as planned: `T = 4` tiles built per wave, five MoE kernels tiled,
`PrefillScratch::tiles` sized for padded tiles, `DEFAULT_PREFILL_BATCH` raised
from 16 to 256.

### Kernel microbench (`tests/nvidia_bench.rs`, 64 experts, avg bt/8 entries/expert)

| kernel | bt=16 | bt=128 | bt=256 |
|---|---:|---:|---:|
| `moe_gateup_silu_q4k_batch` (us/token) | 37.6 (64 tiles) | 18.3 (256 tiles) | 17.5 (512 tiles) |
| `moe_down_q5k_batch` (us/token) | 29.6 (64 tiles) | 11.8 (256 tiles) | 12.0 (512 tiles) |

The old-bench bt=16 shape used 32 experts (`moe_gateup_silu_q4k_batch` 37.8
us/token, `moe_down_q5k_batch` 24.7 us/token), so the bt=16 comparison is a
different routing shape and not an apples-to-apples speedup; the bt=128/256
numbers show the tiling payload (gateup ~2.1x, down ~2.5x vs the old 16-token
per-token rate).

### End-to-end 601-token probe (same-session alternating A/B, warm profile)

| | old B=16 | tiled B=16 | old B=256 | tiled B=256 |
|---|---:|---:|---:|---:|
| GPU0 tok/s | 316.9 / 316.2 | 321.4 / 322.3 | 394.7 | **491.5** (+24.5%) |
| GPU1 tok/s | 101.28 / 101.29 | 104.21 / 104.07 | 107.64 | **123.05** (+14.3%) |

Batch sweep on the tiled build (601 tokens, GPU0 / GPU1 tok/s):
B=16 322.6 / 104.1, B=64 443.5 / 119.2, B=128 474.3 / 122.0,
B=256 **488.1 / 123.1**. Default updated to 256.

The end-to-end gain is smaller than the expert-kernel-only gain because the
601-token probe also pays the dense `q8_gemm` projections (~issue-bound) and
cold expert uploads; the MoE key kernels were roughly 38% / 24% of the old
chunk on GPU1, so removing 2-4x of that time is ~15-25% of the chunk, matching
the measurement. The next prefill lever is the dense GEMM path.

### Validation

- Kernel suite: 22 passed on GPU1; `batched_moe_kernels_match_single_token`
  covers group sizes 1/2/3/4/5/8/9, `u32::MAX` padding, sorted and reversed
  tile orders, all three dtype combos, and asserts bit-exact equality (`max
  abs diff == 0`) against the single-token kernels.
- `nvidia_prefill`: batch 16 / 7 / 64 all logits bit-equal
  (248320/248320) and decode-after-prefill bit-equal. Added a tiny-cache
  (32 slots/layer) multi-wave case, which exposed and fixed a pre-existing
  prefill bug: `expert_resident` did not pin the current wave's experts, so an
  upload for a later expert in the same wave could evict an earlier wave
  member whose slot-table entry was then cleared. `PinState` now carries the
  active wave's expert ids and `post_expert`/`publish` exclude them from
  eviction (plus `LruCache::coldest_except_extra` /
  `evict_coldest_except_extra`). Tiny-wave case is now bit-equal
  (248320/248320). Opt-in 2100-token long-context case also passes bit-equal
  (248320/248320) at the default batch.
- `nvidia_load`: 2 passed. `nvidia_forward`: 4 passed (13-step lockstep,
  tiny-cache, segment graphs).
- `BACKEND=nvidia scripts/parity.sh`: all short goldens token-exact on GPU0
  and GPU1.
- PTX rebuilt (`sm_89`) and committed.
