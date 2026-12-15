# Matmul kernel deep-dive (started as "Q4_K", found the real targets)

Status: Phase 1 DONE (2026-12-15); Phase 2 (MoE experts) pending. v1
targeted the Q4_K kernel; measurement showed that premise was wrong (see
Background).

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

## Phase 2 - MoE expert kernels (the bigger phase, separate)

MoE is 54 s (31% of prefill) - larger than all of attention (33.5 s). Its
experts are IQ4_XS (gate/up, 17 tensors) + Q5_K (down, 67). NOT yet benched.
Before optimizing: bench `matmul_q`/`matvec_q` at the IQ4_XS and Q5_K expert
shapes (the moe_step_batch expert-bucketed shapes, variable small b) to find
whether MoE is kernel-bound or routing/overhead-bound. IQ4_XS has a fast
dequant path (iq4_xs_avx); Q5_K has q5_k_avx. Likely better than the elementwise
path but unverified. This phase is a separate plan once Phase 1 lands.

## Out of scope (for now)

- Q8_0 path: already 52-96 GFLOP/s (fused); tiling could help the q
  projection (89 ms) but it is not the disaster the elementwise path is.
- Q4_K path: only 49 tensors; the (already decent) kernel is not a priority.
- matvec_q (batch=1 decode): separate structure.
- Pre-dequantising weights to f32: memory/speed tradeoff, rejected.

## Open questions (resolved)

1. Scope: Phase 1 landed first (bit-identical, contained); Phase 2 (MoE
   experts IQ4_XS/Q5_K) will be scoped separately once benched.
2. Bit-identity: confirmed - matmul_real.rs (matmul_q == matvec_q per-row for
   dtype 0/1/30) + the 3 short goldens pass. The transpose+AXPY preserves the
   mul-then-add i-ascending order (Rust does not contract to FMA by default).