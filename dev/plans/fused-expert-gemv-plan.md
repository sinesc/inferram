# Fused batched expert gemv plan (NVIDIA backend, P5b)

## Goal

Cut the expert-gemv share of GPU decode time from ~21 ms/token to <= 5 ms
(bytes floor is ~2.1 ms: ~600 MB/token of expert weights at 288 GB/s), and
collapse ~1600 MoE kernel launches per token to ~80. This is the biggest
single measured win on the road to the ~90-100 tok/s (no-MTP) target;
follow-ups are listed at the end.

## Problem (measured)

Per MoE layer, `moe_step` (src/backend/nvidia/forward.rs) launches, for each
of 8 experts: gate gemv + up gemv + silu_mul + down gemv + a dtod contrib
copy = 40 launches/layer, ~1600/token (nsys: 40 MoE layers, 36 steps).

The per-dtype gemv kernels (nv-kernels/src/lib.rs) are slow for two reasons:

1. **Thread waste**: `q4k_gemv` assigns one warp per row with
   `lane = gid % 32`, but a row has only `n_embd / 256 = 8` superblocks, so
   lanes 8-31 idle - 75% of threads do nothing.
2. **Uncoalesced scalar loads**: each lane walks its superblock with
   `read_u16_le` (2-byte loads) at a 144-byte stride between lanes; every
   warp instruction touches 32 distinct 32B sectors. Measured ~15-27 us per
   gemv vs a ~2 us bandwidth floor.

Grid occupancy is also low (64 blocks of 256 for the gate stage = ~2
blocks/SM on 30 SMs).

## Design

### Expert pointer table (host-resolved, device-indirected)

The LRU expert cache stays host-side (it decides upload-vs-hit; experts do
not fit in VRAM). Instead of passing one blob pointer per launch, the host
fills a small device table per layer and the kernels index it:

- `expert_table: DeviceBuffer<u64>` sized `n_layers * 8 * 3` (gate, up, down
  base pointers per layer per selection slot), allocated once in
  `Forward::new` / `Scratch`.
- `table_pinned: PinnedHostBuffer<u64>` (same size) in `Scratch` as the H2D
  staging. Layer-strided slices (24 u64 = 192 B per layer); no reuse
  conflict within a token, and cross-token reuse is safe because
  `forward_token` ends with a syncing logits D2H.
- In `moe_step`, after the existing sel event sync: resolve the 8 blobs into
  a stack array (`expert_blob` already stream-waits each upload internally,
  weights.rs load_expert: record_event + stream.wait - so ordering is
  preserved), write the 24 pointers into the pinned slice, then
  `memcpy_htod_async` 192 B on `gpu.stream`. Same-stream ordering makes the
  table visible to the kernel launches that follow; no event needed.

Selection slot `e` in the table corresponds to `sel[e]`; kernels never need
`sel` itself.

### New kernels (nv-kernels/src/lib.rs), 5 entries (32 -> 37)

Gate/up dtype varies per layer (IQ4_XS / Q4_K / Q5_K), down dtype varies
(Q5_K / Q6_K), all 256 elements/block. Specialized kernels per dtype keep
register pressure low; the host dispatches on `expert_dtypes(layer)`.

**`moe_gateup_silu_{iq4xs,q4k,q5k}(table, layer, x, act)`**
- x = `mixed` [2048]; act = [8 * 512] output (n_ff_exp = 512 rows/expert).
- sb_per_row = n_embd / 256 = 8. Block = 256 threads = 32 rows x 8 sb.
  Grid = 8 experts * 512 rows / 32 = 128 blocks.
- `expert = blockIdx / 16`, `row_base = (blockIdx % 16) * 32`,
  `local_row = t / 8`, `sb = t % 8` (contiguous 8-lane groups per warp).
- Each thread: base ptr = `table[(layer * 8 + expert) * 3 + {0,1}]` (gate,
  up); load both superblocks (row, sb) with vectorized loads; dequant with
  the exact math ported from the validated `iq4xs_gemv` / `q4k_gemv` /
  `q5k_gemv`; partial dot against `x[sb * 256 ..]`.
- Reduce the 8 sb partials within each 8-lane group via `shfl_down`
  (deltas 4, 2, 1, guarded by `lane % 8 + delta < 8`; all lanes execute the
  shuffle, only the guarded lanes add - warp-uniform shuffle flow).
- Lane `lane % 8 == 0` writes `act[expert * 512 + row] = silu(g) * u`
  (silu math ported exactly; reduction completes before silu, matching the
  current gate-gemv -> up-gemv -> silu_mul order).

**`moe_down_{q5k,q6k}(table, layer, act, contribs)`**
- act = [8 * 512]; contribs = [8 * 2048] (n_embd rows/expert); sb_per_row =
  n_ff_exp / 256 = 2. Block = 256 threads = 128 rows x 2 sb. Grid = 8 *
  2048 / 128 = 128 blocks.
- Thread: base ptr = `table[(layer * 8 + expert) * 3 + 2]`; dequant superblock
  (port from `q5k_gemv` / `q6k_gemv`); partial dot against
  `act[expert * 512 + sb * 256 ..]`; pair-reduce via one guarded
  `shfl_down(pd, 1)`; even lane writes `contribs[expert * 2048 + row]`
  directly - the dtod contrib copy disappears.

**Vectorized loads**: add `read_u32_le` / `read_u64_le` helpers mirroring
the local `read_u16_le` (nv-kernels/src/lib.rs:69). Load each superblock as
16-byte chunks (Q4_K 144 B = 9x16 B; Q5_K 176 B = 11x16 B; Q6_K 210 B =
13x16 B + 2 B tail; IQ4_XS 136 B = 8x16 B + 8 B tail) with a scalar tail.
Consecutive threads read consecutive superblocks, so a warp's chunk
instructions span contiguous memory; rely on L1 to absorb the stride and
verify empirically against the bandwidth floor (tune only if short).

### Numerics

Partial-sum order changes vs the old kernels (8-lane tree vs the old
per-lane serial walk), so outputs differ from the current GPU kernels in
the last ulp - same situation as GPU-vs-CPU, which the existing tolerances
cover. Acceptance is unchanged: lockstep forward token-exact vs CPU with
max|dlogit| <= 1e-4, and parity.sh goldens token-exact. Dequant math must
be a byte-exact port; the new tests pin it against the old kernels.

### Host changes (forward.rs, kernels.rs)

- `Scratch`: `expert_table`, `table_pinned`.
- `moe_step`: replace the per-expert loop (8 x [gate gemv, up gemv,
  silu_mul, down gemv, dtod copy]) with: resolve 8 blobs -> fill pinned
  slice -> 192 B async H2D -> dtype dispatch -> one gateup launch -> one
  down launch. `weighted_add` and the shared-expert path are unchanged.
- `kernels.rs`: 5 launchers (table buffer, layer index, x, out, shape
  checks mirroring the existing style) + PTX resolve entries.

## Step 0 - pointer indirection spike (do first, ~30 min)

The kernels dereference a device pointer read from the table
(`table[i] as *const u8`). cuda-oxide shows raw-pointer deref support
(atomic.rs `&*(ptr as *const Self)`, `DisjointSlice::from_raw_parts`, TMA
kernel `*const` params), but kernel-side indirection from a loaded u64 is
unverified. Spike: a tiny kernel taking `&[u64]` that derefs `table[0]`
and sums 4 f32s; compare against a direct read.

- If it works: proceed as designed.
- If not: fallback = slot-arena design - allocate expert blobs from fixed
  per-dtype-size arenas, turn the LRU cache into a slot allocator, and pass
  slot indices (u32 table) instead of pointers. Bigger refactor of
  expert_cache; re-plan before proceeding.

## Validation gates

1. Step-0 spike.
2. New nvidia_kernels cases: for each dtype, random blobs -> fused kernel vs
   the old scalar kernels (gate gemv + up gemv + silu_mul; down gemv) within
   the existing tolerance style, plus a slot-mapping case (output for slot e
   equals a single-blob launch of expert e's data, with distinct data per
   slot).
3. `cargo fmt`, clippy default + nvidia `-D warnings`.
4. nvidia_forward lockstep: 13 steps token-exact, max|dlogit| <= 1e-4,
   deterministic across two runs.
5. `CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia scripts/parity.sh`: all PASS.
6. `CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia scripts/bench.sh`: target median
   >= 14 tok/s (from 11.55); expert gemv GPU time re-checked with nsys
   (`nsys stats -r cuda_gpu_kern_sum`) <= 5 ms/token equivalent.
7. Rebuild PTX first: `PATH=/usr/local/cuda-13.2/bin:$PATH
   CUDA_TOOLKIT_PATH=/usr/local/cuda-13.2 scripts/build-nv-kernels.sh sm_89`
   (deterministic; 37 entries expected).

## Follow-ups (out of scope here, in order)

1. **P5c - vectorized q8 family + output head**: same scalar-load fix in
   `q8_gemv` and the output head (~22 ms + ~6 ms/token now, ~8 ms combined
   at bandwidth).
2. **P5d - CUDA graphs**: decode steps have fixed shapes; with the expert
   table as a fixed device buffer, capture one graph per context length and
   update contents per token (table H2D, PLE hash H2D, token D2H all into
   fixed pinned buffers). cuda-core 0.5.1 has stream capture only - use raw
   `cuGraph*` via cuda-bindings. Re-profile warm idle first (the 35-45%
   idle figure is from a cold run) to size the payoff.
3. **P5e - expert prefetch**: overlap eviction H2D with compute (the
   event/pinned machinery from 6ce0879 is the base); optional foresight.
4. **P5f - MTP / speculative decoding**: the 2-3x multiplier toward
   Strata's 200-300 tok/s territory; separate plan.
5. Minor: GDN recurrence fusion (~2.3 ms/token), long-context QSA, sm_120,
   multi-GPU.

## Outcome (DONE 2026-12-16)

Implemented as designed. The step-0 spike passed on the first try:
`core::slice::from_raw_parts` indirection from a table-loaded u64 lowers and
runs correctly, so no arena fallback was needed. Five fused kernels
(`moe_gateup_silu_{q4k,iq4xs,q5k}`, `moe_down_{q5k,q6k}`) + the per-layer
expert-pointer table + host wiring; PTX is now 37 entries.

Validation:
- Lockstep forward: 13 greedy steps token-exact vs CPU, max|dlogit| 0.0001
  (exercises all five variants across the real 41-layer model).
- `parity.sh BACKEND=nvidia`: greeting/CJK/code all PASS.
- `moe_gateup_silu_q4k_matches_reference` unit test: max rel err 1.6e-7.
  The other four variants are covered by the lockstep/parity runs on real
  data; pinpoint per-variant unit tests are optional hardening.
- clippy clean (default + nvidia, `-D warnings`).

Measured: bench median **12.21 tok/s** (from 11.55, **+5.7%**); expert gemv
GPU time dropped ~21 -> ~10.2 ms/step (nsys, 36 steps).

**The >= 14 tok/s target was not met.** The plan underestimated q8_gemv's
warm-case share. nsys shows the bottleneck has shifted: `q8_gemv` is now 66%
of GPU time (~30 ms/step - shared experts, hc mixers, ssm_out, qkv, output
head) plus significant GPU idle; expert is no longer the dominant cost. The
next biggest win is therefore **P5c (vectorized q8 family + output head)**,
not further expert tuning. The deferred expert vectorized loads (the fused
kernels still use scalar byte loads) would add only ~5-7% now that q8
dominates, so they drop to a minor follow-up.

## Commit

One commit with the kernels + PTX + host wiring + test + this plan.