# Matmul kernel deep-dive (started as "Q4_K", found the real targets)

Status: Phase 1 DONE (2026-12-15); Phase 2 DONE for the bit-identical part
(`q8_column_blocks`, 1.17x prefill); Phase 3 (AXPY for Q8_0, order change)
scoped but not implemented. v1 targeted the Q4_K kernel; measurement showed
that premise was wrong (see Background).

## Goal

Speed up the batched matmul kernels that dominate prefill, in priority order
of measured impact. The single biggest contained win found so far is the
**elementwise (BF16/F16/F32) batched matmul** (`kernels::matmul_elem`), used
by the QSA indexer projections: it runs at 1.8-6.9 GFLOP/s and is 58% of
attention proj_in (~8.5% of total prefill).

## Background - the dtype landscape (measured 2026-12-15)

`UD-Q4_K_M` is a DYNAMIC mix; "Q4_K" is a minority (49 tensors):

| dtype | count | main users |
|-------|-------|-----------|
| Q8_0  | 414 | attention q/k/v/output, GDN projections, shared experts, hc |
| F32   | 336 | norms, routers, conv (mostly 1-D -> matvec, not batched) |
| Q5_K  | 67  | MoE expert **down** |
| Q4_K  | 49  | (minority) |
| BF16  | 25  | indexer k_proj/q_proj, ple_key/value |
| IQ4_XS| 17  | MoE expert **gate/up** |
| F16   | 2   | a few indexer/ple |

Attention projections are Q8_0 (q/k/v/output) + BF16/F16 (indexer). The MoE
experts are IQ4_XS (gate/up) + Q5_K (down). v1's Q4_K microbench (180.9
GFLOP/s) measured a kernel attention barely uses - which is why nothing
reproduced until the real dtypes were benched.

## Measured bottleneck (real dtypes; bench reproduces production exactly)

`proj_real_dtypes` bench vs production (2488-token prompt, per chunk-layer):

| projection | dtype | bench | GFLOP/s | note |
|-----------|-------|-------|---------|------|
| q   | Q8_0 | 89.2 ms | 96.3 | fused q8_block_dot |
| k/v | Q8_0 | 10.3/10.0 ms | 52/54 | |
| idx_k | BF16 | **76.5 ms** | **1.8** | matmul_elem |
| idx_q | BF16 | **77.3 ms** | **6.9** | matmul_elem |
| proj_in total | | **263 ms** | | production: 258.7 ms |
| proj_out | Q8_0 4096x2048 | 44.9 ms | | production: 48.8 ms |

The BF16 indexer projections are 153.8 of 263 ms (58%) of proj_in at a
catastrophic 1.8-6.9 GFLOP/s. Over the prefill that is ~8.5% of total time
sitting in a naive kernel.

Root cause - `kernels::elem_col_rows` (the matmul_elem inner loop):
```
for i in 0..n_in { let v = dequant(col[i]);
    for r in 0..b { acc[r] += x[r * n_in + i] * v; } }   // STRIDED, scalar
```
- `x[r * n_in + i]` for r=0..b is strided by n_in*4 = 8 KB: every read is a
  separate cache line, no SIMD.
- The Q8_0 path is fast because `column_dot_rows` uses `simd::dot` over a
  contiguous 256-element block; the elementwise path has no such structure.
- Small n_out under-parallelizes: idx_k's 128 columns / chunk_cols(4096 B) =
  64 -> only 2 chunks -> 2 of 8 threads busy (idx_q's 512 -> 8 chunks).

## Phase 1 - elementwise matmul (the contained high-value win)

Make `matmul_elem` fast while staying BIT-IDENTICAL (no golden risk, no
matmul_real.rs change):

1. **Transpose x once** per matmul_elem call: x is [b, n_in] row-major; build
   x_t = [n_in, b] so a fixed input i's b values are contiguous. Transpose
   cost ~0.2 ms (2 MB), negligible vs the ~77 ms matmul.
2. **Rewrite elem_col_rows** as a contiguous SIMD AXPY over rows, same
   summation order (i ascending): for i: `v = dequant(col[i]);` then
   `acc[0..b] += x_t[i, 0..b] * v` (f32x8 FMA). Each acc[r] is still
   `+= x[r,i]*v` in the same order -> bit-identical, but contiguous + SIMD.
3. **Small-n_out parallelism**: shrink chunk_cols (or split the i-reduction)
   so idx_k-like shapes use all 8 threads. Per-column results are independent
   dots, so any column split stays bit-identical.

Decision gate: extend `proj_real_dtypes` (already the baseline) to the new
kernel; require >= 5x on idx_k/idx_q AND bit-identity vs the current
`matmul_elem` on random inputs, before wiring in. Then goldens (should be
unchanged - bit-identical) + full suite + clippy/fmt.

Expected: BF16 indexer 1.8-6.9 -> ~40-60 GFLOP/s (parity with Q8_0 k/v);
proj_in 263 -> ~120 ms/chunk-layer; prefill ~176 -> ~162 s (~8%).

Result (measured 2026-12-15): beat the estimate. BF16 indexer 1.8-6.9 ->
38-140 GFLOP/s (idx_k 76.5 -> 3.5 ms, idx_q 77.3 -> 3.8 ms; 20-22x);
proj_in 263 -> 117 ms/chunk-layer (2.25x). End-to-end 2100-token prefill
151.9 -> 130.0 s (16.16 tok/s, 1.17x); decode unchanged (7.20 tok/s). The
saving exceeds the proj_in-only estimate because matmul_elem also serves the
MoE router (F32 ffn_gate_inp, all 40 layers) and PLE (F16/BF16). Bit-identical
(matmul_real.rs dtype 0/1/30 + 3 short goldens pass). The small-n_out
parallelism tweak was dropped as moot (idx_k is 3.5 ms).

## Phase 2 - MoE diagnosis, which found the Q8_0 batched kernel

MoE measured 54.6 s before Phase 1. It is now **39.1 s** - Phase 1 accidentally
fixed most of it, because the router (`ffn_gate_inp`, F32) runs through
`matmul_elem`. Diagnosed with `INFERRAM_MOE_PHASES=1` (2488-token prompt, 8
threads, after Phase 1):

| sub-phase | time | reading |
|-----------|------|---------|
| `moe_experts` (WALL) | 25.5 s | parallel_for over the 256-expert range |
| &nbsp;&nbsp;`moe_matmul` (CPU) | 173.5 s | /8 = 21.7 s -> **85% parallel efficiency** |
| &nbsp;&nbsp;`moe_gather` / `moe_slot` (CPU) | 0.31 / 0.91 s | negligible |
| `moe_shared` (WALL) | 10.9 s | 3 Q8_0 matmuls at b=256 - **28% of MoE** |
| `moe_combine` (WALL) | 0.17 s | negligible |
| `moe_router` + `moe_topk` + `moe_bucket` | 1.85 s | negligible |

Workload counters: 36112 expert calls, **mean m = 22.0**, **90.3 non-empty
experts per chunk-layer**. Routing is concentrated, not uniform - the "256
experts at m=8" model in v1 of this plan was wrong.

### Dead ends (measured, do not retry)

- **Row-parallel AXPY for the expert dtypes loses.** `tests/moe_axpy.rs`
  (single-thread both sides, real weight slices): IQ4_XS m=22 **0.77x**,
  Q5_K m=22 0.92x, IQ4_XS m=64 1.07x. The expert kernel already dequantises a
  block once and reuses it across rows (`column_dot_rows` + `simd::dot`), so it
  runs at 26-31 GFLOP/s single-thread and has no structural defect to fix.
  (First run of this bench compared pool-parallel `matmul_q` against a
  single-threaded prototype and showed a fake 0.4x - always match thread
  counts on both sides.)
- **Raising `INFERRAM_PREFILL_BATCH` 256 -> 512 is neutral for MoE** (39.2 vs
  39.1 s): mean m doubles (22 -> 38.5) so per-call dequant amortises, but
  experts touched per chunk-layer grow (90 -> 103) and there are half as many
  chunk-layers. Cancelled out.

### The actual Phase 2 win: `simd::q8_column_blocks` (bit-identical, shipped)

The Q8_0 batched path was the worst kernel in the engine: `column_dot_rows`
looped `for r in 0..b { q8_block_dot(...) }`, and `q8_block_dot_avx` converts
the block's 32 i8 weights to f32 *and* runs `hsum256` (a 256-bit store plus 8
scalar adds) **once per row per block** - at b=256 that is 16384 redundant
conversions and reductions per output column. It ran at **13.2 GFLOP/s**
single-thread, half the IQ4_XS rate, despite Q8_0 being the most common dtype
(414 tensors: attention, GDN projections, shared experts, hc).

The fix converts each block once for all rows and interleaves 4 independent row
accumulator chains. **Bit-identical by construction**: each row's sum is still
the same four `_mm256_fmadd_ps` in the same chunk order, reduced by the same
`hsum256`, scaled by the same `d`, accumulated in ascending block order - only
*when* the shared conversion happens moved.

Measured (single-thread Q8_0 b=256): 13.2 -> 15.6 GFLOP/s. With the pool, the
attention projections: q 89.2 -> 76.0 ms, k 10.3 -> 8.4, v 10.0 -> 8.6,
proj_out 44.9 -> 36.0, proj_in total 116.9 -> 100.7 ms/chunk-layer.
End-to-end **2100-token prefill 130.0 -> 111.4 s (16.16 -> 18.85 tok/s, 1.17x)**;
decode unchanged (7.34 tok/s at 2100 ctx) because `matvec_q` keeps its own
`q8_block_dot` path. Verified: `matmul_real.rs` (dtype 8 included), the
differential test (batched vs per-token, exact f32, b=1/64/512), 3 short
goldens, full release suite, clippy/fmt clean.

### Remaining lever: AXPY for Q8_0 at large b (needs an FP order change)

Same bench, Q8_0 b=256: the AXPY prototype (transpose x, one accumulator lane
per row, **no horizontal reduction at all**) is **2.24x** faster than the
shipped kernel (15.4 vs 34.4 ms single-thread). Unlike the expert dtypes, Q8_0
has a reduction every 32 elements, so the reduction is the dominant cost. This
would speed up attention, the 30 GDN layers, hc_mix and the shared expert
together - the largest remaining prefill item.

It is NOT bit-identical: the per-row order becomes strictly i-ascending,
whereas `simd::dot`/`hsum256` combine differently (prototype maxrel 5.4e-4).
Adopting it means the same policy as `simd::dot` and the WY GDN: re-verify all
4 goldens incl. `longctx16k` (~20 min) and accept the near-tie-flip risk.
Gate before implementing: keep the current path for b < ~32 (where AXPY loses) -
the crossover measured here is between b=22 (0.77x) and b=256 (2.24x).

## Out of scope (for now)

- Q4_K path: only 49 tensors; the (already decent) kernel is not a priority.
- matvec_q (batch=1 decode): separate structure; the Q8_0 hoist above does not
  apply to it (one row, nothing to amortise).
- Pre-dequantising weights to f32: memory/speed tradeoff, rejected.
- IQ4_XS/Q5_K batched kernels: measured near-optimal (see dead ends).

## Open questions (resolved)

1. Scope: Phase 1 landed first (bit-identical, contained); Phase 2 (MoE
   experts IQ4_XS/Q5_K) will be scoped separately once benched.
2. Bit-identity: confirmed - matmul_real.rs (matmul_q == matvec_q per-row for
   dtype 0/1/30) + the 3 short goldens pass. The transpose+AXPY preserves the
   mul-then-add i-ascending order (Rust does not contract to FMA by default).