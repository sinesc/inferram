# MoE prefill: T=8 tiles and overlapped expert uploads (P11-B3.3)

## Problem (measured at `af34253`)

The 601-token prefill probe after the tensor-core dense change is:

| metric | GPU0 (5070 Ti) | GPU1 (4060 Ti) |
|---|---:|---:|
| probe wall / rate | 0.95 s / ~629 tok/s | 3.53 s / ~170 tok/s |
| GPU kernel sum (nsys) | ~0.64 s | ~1.27 s |
| grouped MoE kernels (5 `*_batch` entries) | 373 ms (58% of kernels) | 779 ms (61% of kernels) |
| expert upload waits (`INFERRAM_STATS`) | 286.7 ms (30% of wall) | 1867 ms (53% of wall) |
| first-touch expert bytes / jobs | 6687 MiB / 3539 | 6687 MiB / 3539 |

GPU0 MoE kernel split: q4k gateup 130 ms, q5k down 111 ms, iq4xs gateup
52 ms, q5k gateup 46 ms, q6k down 34 ms. GPU1: 264 / 244 / 111 / 92 / 69 ms.

Two causes dominate:

1. **Repeated weight passes.** The grouped prefill kernels use `T = 4` tokens
   per weight pass. At `--prefill-batch 256` the 2048 `(token, expert)`
   entries collapse to ~98 unique experts per layer, about 21 entries per
   expert, i.e. 6 four-token tiles per expert. Every tile re-reads the same
   1.1-1.8 MiB gate/up/down blob, so each blob is loaded 6 times. `T = 8`
   gives 3 tiles for a 21-entry group with the same padded slot count
   (`ceil(21/4)*4 = ceil(21/8)*8 = 24`) and halves the weight traffic.
2. **Uploads are serialized ahead of all MoE compute.** In `moe_step_batch`,
   `expert_resident` pins the wave, posts every miss, then waits for every
   expert before launching the first gateup kernel. The uploader's urgent
   queue is LIFO (`push_front`), so posting experts in ascending order and
   waiting them in ascending order actually waits for the whole reverse-posted
   wave. The GPU is idle after the shared-expert kernels while the copy link
   streams the wave. On GPU1 the 2-lane link moves ~3.2 GB/s, so 6.7 GiB of
   first-touch experts alone is ~1.9 s; on GPU0 the exposed wait is 287 ms.
   Uploads must overlap with MoE compute instead of preceding it.

Scope: two independently gated changes: (1) evaluate `T = 8` grouped MoE
tiles, keeping it only if it beats `T = 4` by >=1.4x at bt=128/256; (2) pipeline
expert residency with sub-wave MoE launches. Decode, dense GEMM, router,
shared expert, cache policy, and eviction order are unchanged. The T=8 gate
failed in implementation (Results), so T=4 is retained and only the
`tile_offset` kernel parameter from Phase 1 ships, for Phase 2.

Targets on the 601-token probe (same-session alternating A/B): the transfer
pipeline alone should improve GPU1 by >=10% and GPU0 by >=15%; with T=8
shipped the combined target was +20% / +35%.

## Invariants

- **`T = 8` is bit-exact.** For every valid token slot, the super-block loop,
  term order, and `warp::reduce_sum_f32` reduction are identical to the
  single-token kernel and to the current `T = 4` path. Invalid `u32::MAX`
  slots compute against dummy row 0 and are never written. Kernel tests must
  report `max abs diff == 0` for all dtype combinations and tile patterns.
- **Upload pipelining does not change arithmetic or residency outcomes.** It
  changes only when kernels wait for uploads and how waves are split into
  launch batches. The active wave's expert set is still pinned, waves still
  split only at group boundaries, and the public `expert_resident` result is
  unchanged. Logits must stay bit-equal on the scalar-dense path
  (`bt < 32`), and existing tensor-core RMS/argmax gates stay unchanged.
- **No numeric change in the shared-expert, weighted-add, or combine order.**

Out of scope: tensor-core MoE kernels, `T = 16`, upload worker count/link
tuning, warm-up policy, dense small-row kernels, decode changes.

## Phase 1: `T = 8` grouped MoE kernels

### Constants and helpers

- `src/backend/nvidia/prefill.rs`: `pub(crate) const MOE_PREFILL_TILE: usize = 8;`
  (keep `batch_scratch_bytes` using this constant; scratch grows by only
  `bt * n_expert_used * 4 * 4` bytes, ~32 KiB at bt=256).
- `nv-kernels/src/lib.rs`: `const TT: usize = 8;` in all five `*_batch`
  kernels (`moe_gateup_silu_{q4k,iq4xs,q5k}_batch`, `moe_down_{q5k,q6k}_batch`).
- Replace `*_row_dot_t4` with `*_row_dot_t8`. Signature returns an explicit
  8-tuple of `f32` (if codegen spills, switch the return to a struct with 8
  named fields), never an array indexed by a loop variable:

```rust
#[device]
fn q4k_row_dot_t8(
    w: &[u8], off: usize, p: usize, nsb: usize,
    x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32],
    x4: &[f32], x5: &[f32], x6: &[f32], x7: &[f32],
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut sb = 0;
    while sb < nsb {
        // same scale/min decode, byte loads and q0..q7 expressions as
        // q4k_row_dot_t4; each weight term q is multiplied by x0..x7 in that
        // order:
        let xb = sb * 256 + p;
        a0 += q0 * x0[xb]; a1 += q0 * x1[xb]; /* ... */ a7 += q0 * x7[xb];
        // repeat for the remaining 7 terms with the same expressions/order
        sb += 1;
    }
    (a0, a1, a2, a3, a4, a5, a6, a7)
}
```

Mirror the same eight accumulators for `q5k`, `q6k`, and `iq4xs`; weight
decode expressions stay byte-for-byte the same as the `t4` helpers. Use
explicit locals; do not use `[f32; 8]` indexed by a runtime loop.

### Kernel body (all five variants)

Load `t0..t7` from `tiles[base..base+8]`, `ok0..ok7`, dummy `e_k = 0` for
invalid slots, resolve `eid = sel[e0]`, pointer table lookup, then eight
slice pointers and eight reductions/writes:

```rust
let base = tile * TT;
let t0 = tiles[base];
if t0 == u32::MAX { return; }
let t1 = tiles[base + 1];
// ... t2..t7; helper macro/inline expression is not required, write each:
let ok1 = t1 != u32::MAX;
let e0 = t0 as usize;
let e1 = if ok1 { t1 as usize } else { 0 };
// ... e2..e7, ok2..ok7 as explicit locals (same pattern as the T=4 kernels)
let eid = unsafe { sel[e0] } as usize;
let tbase = (layer as usize * n_expert as usize + eid) * 3;
if table[tbase] == 0 { return; }
let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
let u = unsafe { core::slice::from_raw_parts(table[tbase + 1] as *const u8, BLOB) };
let xp = x.as_ptr();
let x0 = unsafe { core::slice::from_raw_parts(xp.add((e0 / 8) * 2048), 2048) };
// ... x1..x7 from e1..e7
let (g0, g1, g2, g3, g4, g5, g6, g7) =
    q4k_row_dot_t8(w, row * 8 * 144, lane, 8, x0, x1, x2, x3, x4, x5, x6, x7);
// same for u -> (s0..s7), then warp::reduce_sum_f32 for each
// lane == 0 writes act[e0 * 512 + row] and each ok_k branch explicitly
```

Keep `e0..e7`/`ok1..ok7` as explicit locals, not arrays indexed by a runtime
loop variable; the per-token arithmetic inside the helper uses explicit named
accumulators. Down kernels mirror this with `act[e_k * 512]` and
`contribs[e_k * 2048 + row]`. `t0` is never `u32::MAX` because the host emits
a tile only with at least one valid entry.

### Launchers and tests

- `kernels.rs`: five launchers validate `tiles.len() >= n_tiles * 8` instead of
  `* 4`; grid sizes stay `n_tiles * 64` (gateup) and `n_tiles * 256` (down).
- `tests/nvidia_kernels.rs`: update `b_tiles` to 8-entry tiles; group sizes
  `1,2,3,4,5,7,8,9,16,17`; sorted and reversed tile order; all three dtype
  combos; assert bit-equality (`max abs diff == 0`).
- `tests/nvidia_bench.rs`: build 8-entry tiles; record gateup/down us/token at
  bt=16/128/256. Compare against the recorded T4 baseline (`bt=128/256`:
  q4k gateup 18.3/17.5 us/token, q5k down 11.8/12.0 us/token).
- **Gate:** PTX rebuild must not spill the new helpers to local memory
  (`st.local`/`ld.local` in the five batch entries) and the bt=128/256
  microbench must beat the T4 baseline by at least 1.4x; if not, stop and
  report before changing the prefill path. If the tuple return itself is the
  issue, try named struct fields once; do not fall back to T4 silently.

## Phase 2: overlapped expert residency and sub-wave launches

### Wave API (`src/backend/nvidia/weights.rs`)

Split `expert_resident` into three crate-visible operations; keep
`expert_resident` as the wrapper used by tests/other callers:

```rust
/// Pin every expert in `experts` against eviction, then queue all misses.
/// Pinned wave members stay protected until `expert_resident_end`.
pub(crate) fn expert_resident_begin(&self, layer: u32, experts: &[u32]) -> R<()> {
    {
        let mut p = self.pins.lock().unwrap();
        p.wave_layer = Some(layer);
        p.wave_ids.clear();
        p.wave_ids.extend_from_slice(experts);
    }
    let res = (|| -> R<()> {
        // Uploader urgent jobs are push_front (LIFO). Post in reverse so the
        // queue head is the ascending group/sub-wave order the caller waits on.
        for &e in experts.iter().rev() {
            self.post_expert(layer, e, true)?;
        }
        Ok(())
    })();
    if res.is_err() {
        let mut p = self.pins.lock().unwrap();
        if p.wave_layer == Some(layer) {
            p.wave_layer = None;
            p.wave_ids.clear();
        }
    }
    res
}

/// Wait for and publish `experts` (a prefix/subset of the active wave).
pub(crate) fn expert_resident_wait(&self, layer: u32, experts: &[u32]) -> R<()> {
    for &e in experts {
        self.wait_expert(layer, e)?;
    }
    Ok(())
}

/// Clear the wave pin even if a wait failed.
pub(crate) fn expert_resident_end(&self, layer: u32) {
    let mut p = self.pins.lock().unwrap();
    if p.wave_layer == Some(layer) {
        p.wave_layer = None;
        p.wave_ids.clear();
    }
}

/// Read-only residency probe (no recency, counters, or upload).
pub(crate) fn expert_is_resident(&self, layer: u32, expert: u32) -> bool {
    self.is_resident(layer, expert)
}
```

`expert_resident` becomes `begin` + `wait` + `end`, with `end` called on both
the success and error paths. Decode is untouched; it already uses
`post_expert`/`wait_expert` through the service loop.

### Tile offset support (`nv-kernels/src/lib.rs`, `kernels.rs`)

Adding a `tile_offset: u32` last parameter (14 parameters total) to the five
batch kernels and launchers lets a wave build its complete tile array once
and launch each sub-wave over a contiguous range, avoiding a pinned-buffer
overwrite race while the previous sub-wave is still running:

```rust
let rel = blk / BPE;
if rel >= n_tiles as usize { return; }
let tile = tile_offset as usize + rel;
let base = tile * TT;
```

Launcher validation becomes
`tiles.len() >= (tile_offset as usize + n_tiles as usize) * 8`; grid remains
`n_tiles * BPE`. Tests call with offset 0 normally and with a nonzero offset
(prepend a sentinel tile) in the tiled-kernel test to catch indexing bugs.

### `moe_step_batch` wave scheduling (`src/backend/nvidia/prefill.rs`)

Keep the existing grouping, wave split (`cap = layer_batch_slots`), and
`wave_event` fence. Add:

```rust
pub(crate) const MOE_PREFILL_SUBWAVE: usize = 4; // experts per launch batch
```

For each wave `groups[g0..g1]`:

1. Classify each group by `w.expert_is_resident(il, e)`.
2. If every expert is resident: no pin/upload; one normal batch for the whole
   wave (same 2 launches as today), record `wave_event`, continue.
3. Otherwise:
   - Build an execution-order batch list: one batch for all already-resident
     groups (no wait), then consecutive missing groups in chunks of at most
     `MOE_PREFILL_SUBWAVE` (4) groups.
   - Pin/post the whole wave up front with
     `expert_resident_begin(layer, &wave_experts)`; record its elapsed host
     time into `st.upload_ns`.
   - Build all 8-entry tiles for the batches into `ps.tiles_pinned` in this
     same execution order, recording `(tile_offset, n_tiles)` per batch, then
     issue one H2D of the complete wave tile array. Because the array is
     written once per wave and the next wave waits on `wave_event`, the pinned
     source is never overwritten while a launch/copy is pending.
   - Launch the resident batch immediately if non-empty. For each missing
     batch: timed `expert_resident_wait(layer, &batch_experts)` add to
     `st.upload_ns`, then launch its gateup/down with its
     `(tile_offset, n_tiles)`. Upload workers continue filling later
     sub-waves on the copy stream while the GPU computes earlier ones.
   - Call `expert_resident_end(layer)` after all launches, on the error path
     too (closure returning `R<()>`, then `end`, then `r?`).
   - Record `wave_event` after the last down kernel, before the existing
     `weighted_add_batch`/`shared_add_batch`.
4. Keep `st.blobs += wave_experts.len()` and `st.waves += 1` semantics so the
   `INFERRAM_STATS` prefill line stays comparable.

Extract the current dtype match + launch block into a helper
`launch_moe_batch(gpu, k, w, ps, il, gd, dd, tile_offset, n_tiles, bt_u)`
(it reads `w.slot_table()` and passes `&ps.tiles`) so resident and sub-wave
batches share one implementation.
The per-wave `weighted_add_batch` still waits for all sub-wave down kernels by
compute-stream order.

### Soundness points

- **Pin lifetime:** `expert_resident_begin` pins every wave expert before any
  upload can evict; `publish`/`post_expert` already exclude wave ids. Next
  wave's `wait_event(wave_event)` fences evictions behind all sub-wave
  kernels. `end` is called on every exit path.
- **Upload order:** reverse posting in `begin` cancels the uploader's urgent
  `push_front` so sub-wave 0 is queued first; `wait_expert` still waits for
  the exact key and stream-waits its copy event before the launch that reads
  its slot-table entry.
- **Concurrent copy/compute:** sub-wave slots are disjoint and later slots'
  table entries are not read by earlier kernels; earlier kernels only read
  entries whose upload events were already stream-waited.
- **Tile staging:** all wave tiles are packed and H2D'd once; launches read
  disjoint `tile_offset` ranges; there is no reuse of the pinned source until
  the next wave is fenced.
- **Arithmetic:** T8 keeps every token's sum order; pipelining only reorders
  kernel launch waits, so outputs stay bit-identical.

## Validation

1. Rebuild PTX: `scripts/build-nv-kernels.sh sm_89`; inspect the five batch
   entries for local-memory spills (`ld.local`/`st.local`); commit
   `nv-kernels/artifact/qwen4_sm89.ptx`.
2. `cargo fmt`; clippy `-D warnings` default and `--features nvidia`;
   `cargo test --release --lib`.
3. GPU tests on both GPUs (one model load per card at a time):
   `CUDA_VISIBLE_DEVICES=0|1 INFERRAM_NVIDIA_TEST=1 cargo test --release
   --features nvidia --test nvidia_kernels --test nvidia_load
   --test nvidia_forward --test nvidia_prefill -- --nocapture --test-threads=1`.
   - `nvidia_kernels`: T4 tiled MoE bit-equal for group sizes 1..9, sorted
     and reversed tiles, nonzero tile offset (sentinel tile).
   - `nvidia_prefill`: batch 16 and 7 remain bit-equal (exercises T4 plus
     sub-wave pipelining and upload overlap); batch 64/tiny-wave/long opt-in
     keep equal argmax + `rms_rel <= 2e-1`.
   - `nvidia_forward` lockstep and tiny-cache cases unchanged.
4. `BACKEND=nvidia scripts/parity.sh` token-exact on GPU0 and GPU1.
5. `tests/nvidia_bench.rs`: T4 gateup/down baseline at bt=16/128/256 (T8
   was measured against it in the same session; see Results).
6. Same-session alternating A/B on the 601-token probe, old (`af34253`) vs new,
   3 pairs per GPU: record tok/s, `INFERRAM_STATS=1` (`expert upload waits`,
   resident blob loads, waves) and per-chunk timing if needed. Sweep
   `MOE_PREFILL_SUBWAVE` 4/8/16 on GPU0/GPU1 and keep the measured best
   (default 4). Record all results in the Results section; keep
   `DEFAULT_PREFILL_BATCH = 256` unless the new measurements show a different
   optimum.

## Files touched

- `nv-kernels/src/lib.rs`, `nv-kernels/artifact/qwen4_sm89.ptx`
- `src/backend/nvidia/kernels.rs`
- `src/backend/nvidia/prefill.rs`
- `src/backend/nvidia/weights.rs`
- `tests/nvidia_kernels.rs`, `tests/nvidia_bench.rs`

## Results

### Phase 1 (T = 8) gate: failed, reverted to T = 4

Same-session alternating microbench (`tests/nvidia_bench.rs`, zeroed data,
64 experts), T4 base `af34253` vs T8, us/token at bt=128/256:

| kernel | GPU1 T4 | GPU1 T8 | ratio | GPU0 T4 | GPU0 T8 | ratio |
|---|---:|---:|---:|---:|---:|---:|
| q4k gateup | 17.1 | 20.8 | 0.82x | 8.3 | 7.8 | 1.06x |
| q5k down | 11.8 | 12.8 | 0.92x | 5.5 | 7.6 | 0.72x |

T8 halved the tile count (512 -> 256 at bt=256) and had zero PTX spills, but
register pressure rose (down 48 -> 55 regs, gateup 56 -> 72 regs; iq4xs 52 ->
90), cutting occupancy enough to lose 8-28% end to end in the kernels despite
half the weight passes. It failed the >=1.4x gate; all T8 helpers/kernel changes
were reverted, and the shipped kernels remain T=4 with the `tile_offset: u32`
parameter (14 marshalled parameters) needed by Phase 2.

### Phase 2 (overlapped uploads) measurements

601-token `forward` probe, base `af34253` vs new, alternating 3 pairs per GPU,
default B=256, warm profile `/tmp/prof.bin`:

| | base (3 runs, median) | new (3 runs, median) | delta |
|---|---:|---:|---:|
| GPU0 tok/s | 659.19 / 654.73 / 653.98 (654.7) | 792.86 / 792.51 / 791.26 (792.5) | **+21.0%** |
| GPU1 tok/s | 169.90 / 169.89 / 169.58 (169.9) | 193.90 / 180.02 / 194.43 (193.9) | **+14.1%** |

Sub-wave sweep (2 rounds per GPU, tok/s): GPU0 sw=4 793.4/792.0, sw=8
783.9/786.0, sw=16 773.3/774.4; GPU1 sw=4 194.7/194.9, sw=8 193.8/193.6,
sw=16 192.5/191.7. Kept `MOE_PREFILL_SUBWAVE = 4`.

`INFERRAM_STATS=1` upload wait on the probe stays ~1862 ms GPU1 / ~279 ms
GPU0: that counter is host time blocked waiting for the wave's uploads, and
the host still waits for every sub-wave to finish. The win is that the GPU now
computes earlier sub-waves during those waits (wall time drops ~0.44 s GPU1 /
~0.16 s GPU0), and upload order is now FIFO so sub-wave 0 is not stuck behind
the reverse-posted wave.

### Validation

- `nvidia_kernels`: 23 passed GPU0 and GPU1; batched MoE T4 bit-exact for
  group sizes 1..9, sorted/reversed tiles, and nonzero tile_offset sentinel.
- `nvidia_load`: 2 passed on both; `nvidia_forward`: 4 passed on both.
- `nvidia_prefill` short on both GPUs: batch 16 / 7 bit-equal
  (248320/248320) through the pipelined path incl. tiny-wave multi-wave case;
  batch 64 RMS/argmax gate passed (rms_rel 6.7-9.4%). Opt-in 2100-token long
  context passed (rms_rel 1.418e-1, limit 2e-1).
- `BACKEND=nvidia scripts/parity.sh`: all short goldens token-exact on GPU0
  and GPU1.
- `cargo fmt`; clippy `-D warnings` clean default + `--features nvidia`; lib
  tests 105 passed / 1 ignored. PTX rebuilt (`sm_89`); five batch entries have
  14 params and no spills in T4.

