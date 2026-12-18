# Kernel-efficiency pass (P12)

Status: in progress. Starts after P10d (`5427f3e`).

## Where the time goes now

Post-P10d measurement (GPU1 4060 Ti x2, `nsys` 120 tokens, warm profile):

- Wall: ~45 ms/token (25 tok/s). Kernels 28.0 ms/token, `moe_wait` spin the rest.
- P8 left `q8_gemv` at 59% of kernel time (16.4 ms/token) and nothing else above
  3 ms/token. The `q8_gemv` shapes per token are a fixed set (rows, nb n_embd-blocks,
  seg K-split), all Q8_0:

| shape (rows, nb, seg) | grid | calls/tok | bytes/call | what |
|---|---:|---:|---:|---|
| 8192, 8, 1 | 1024 | 82 | 2.23 MB | HC up (attn + ffn) |
| 8192, 64, 1 | 1024 | 10 | 17.8 MB | attn q+gate |
| 8192, 64, 1 | 1024 | 30 | 17.8 MB | GDN qkv |
| 4096, 64, 1 | 512 | 30 | 8.9 MB | GDN z |
| 2048, 128, 1 | 256 | 40 | 8.9 MB | attn output + GDN ssm_out |
| 2048, 16, 1 | 256 | 41 | 1.11 MB | shexp down |
| 256, 256, 4 | 128 | 82 | 2.23 MB | HC down |
| 512, 64, 2 | 128 | 102 | 1.11 MB | attn k/v + shexp gate/up |
| 4, 256, 8 | 4 | 82 | 34.8 KB | HC inject |
| 32, 64, 8 | 32 | 60 | 70 KB | GDN beta/alpha |
| 248320, 64, 1 | 31040 | 1 | 540 MB | lm_head |

Total Q8_0 weight bytes read per token: **2.41 GB**. At GPU1's 288 GB/s that is
8.4 ms; measured 16.4 ms (147 GB/s, 51% of peak) before this pass.

Decode still has an exposed demand-upload wait on GPU1 (~14 ms/token steady state,
`moe_wait` p90 1.2 ms) because its link is x2; on GPU0 the same wait is ~2.6 ms.
That is the transfer-path lever (P10 plan follow-up), separate from kernels.

## 1. Unchecked kernel indexing (DONE)

The first look at the PTX explained the 51%: cuda-oxide emits a bounds check and a
`trap; exit;` for **every** slice index (Lean `#[verify]` proofs are unavailable
here - elan/lake not installed). `q8_gemv` was 435 PTX lines with 21 traps and
`moe_gateup_silu_q4k` 347 lines with 6; the 45 kernels had 307 trap sites in
total. Each access paid a compare+branch, and it also blocked the backend from
optimising the loops.

Fix: `cargo-oxide build --unchecked-indexing` in `scripts/build-nv-kernels.sh`.
That is cuda-oxide's documented `get_unchecked` contract for the whole build
(including `#[device]` helpers). 307 traps -> 7, and those 7 are division/rem
checks (`rem.u64` on a runtime `n`), not slice bounds. `q8_gemv` 435 -> 251 lines,
the 4-block unroll is now 8 scale loads + 4 payload loads + 4 `x` loads + 8 cvt +
4 mul + 4 fma with no branches.

Safety: every launcher validates buffer lengths host-side
(`q8_gemv`: `w >= rows*nb*34`, `x >= nb*32`), and the kernels keep their own
explicit range guards (`if valid`, `if b < status.len()`, `if i < total`). The
trust-me contract is recorded in the build script comment. Validated with
`compute-sanitizer --tool memcheck` over the whole `nvidia_kernels` suite
(16 tests, 0 errors).

Result (alternating A/B, same session, 250-token warm profile):

| case | checked | unchecked | delta |
|---|---|---|---|
| GPU0 warm 250 | 42.88 / 43.12 / 42.43 | **59.71 / 61.46 / 59.50** | **+39%** |
| GPU1 warm 250 | 25.29 / 25.30 / 24.92 | **32.00 / 32.03 / 31.10** | **+27%** |

Kernel time per token (GPU1, nsys 120 tokens): `q8_gemv` 16.4 -> 11.3 ms
(lm_head 2.98 -> 2.18 ms = **248 GB/s, 86% of peak**; the 4096x64 shape
243 GB/s = 97% of peak), `moe_gateup_silu_q4k` 2.65 -> 1.34 ms, `f32_gemv`
0.78 -> 0.36 ms, `moe_down_q5k` 1.30 -> 1.03 ms, `moe_gateup_silu_q5k`
0.96 -> 0.59 ms. Total non-wait kernel time 28.0 -> 19.5 ms/token.

Token-exact: `scripts/parity.sh` on GPU0 and GPU1, `nvidia_forward` lockstep
(max|dlogit| 2e-4), `nvidia_kernels` 16, `nvidia_load` 2.

## 2. `gdn_recurrence` row layout (DONE)

2.40 ms/token (30 calls x 76 us, grid 16) made it the second-largest kernel. The
old mapping was one thread per state row (j) looping over the 128 columns (i), so
a warp's 32 lanes touched 32 cache lines 512 bytes apart (uncoalesced), the state
was read and written **twice** per token, and only 16 blocks were launched.

New mapping: one block per v-head (32 blocks), 8 warps per block, each warp owns a
contiguous chunk of `st/8` rows, each lane four columns (lane, +32, +64, +96). A
row is loaded into four registers, decayed, dotted against k (warp reduce), updated
in place with `k * d_j`, dotted against q (warp reduce) and stored **once**. k/q/v
are staged in shared memory per head, beta and exp(g) in a 2-word shared slot.

| case | before | after | delta |
|---|---|---|---|
| GPU1 warm 250 | 31.28 / 30.60 / 31.66 | **33.54 / 33.33 / 33.73** | **+7.2%** |
| GPU0 warm 250 | 61.61 / 60.98 / 61.08 | **67.25 / 67.67 / 67.24** | **+9.2%** |

`gdn_step_matches_cpu` passes, forward lockstep token-exact, parity on both cards.

## 3. MoE row dots: fewer, wider loads (DONE)

Diagnosis first: `moe_gateup_silu_q4k` ran at 188 GB/s while `q8_gemv` reached
~317 GB/s on the same 8-9 MB shapes. Two experiments pinned it down:

- **Not bandwidth.** Pointing all 8 experts at one L2-resident blob changed the
  time by nothing (53.28 -> 53.49 us), so the kernel was issue-bound, not
  memory-bound.
- **The LSU, not the ALU.** Halving the *arithmetic* (hoisting the 8 scale/min
  decodes per super-block and pairing the two nibble sub-blocks per payload byte)
  changed nothing (50.1 vs 49.8 us). Cutting the *load count* is what moved it:
  the 12 scale bytes were 12 uniform byte loads and d/dmin were 4 more, so a
  super-block cost ~30 LDG instructions per lane. `load_u32` + `load_u16`
  (raw aligned loads, 2+3 instead of 4+12) took gateup_q4k 50.1 -> 41.3 us
  (-17.6%), gateup_q5k 52.6 -> 47.2 us (-10.3%), down_q5k 28.3 -> 26.6 us.

Added `tests/nvidia_bench.rs`: times each kernel shape in isolation with CUDA
events and prints achieved GB/s, so kernel work no longer needs a model load or
an nsys capture. (Streaming shapes vary +-20% between runs on this card - DRAM
placement/clock - but the L2-resident ones and the relative comparisons within a
run are stable.)

Model A/B (250-token warm profile, same session):

| case | before | after | delta |
|---|---|---|---|
| GPU1 | 33.61 / 33.41 / 33.63 | **34.44 / 34.62 / 33.86** | **+2.5%** |
| GPU0 | 68.06 / 68.02 / 67.49 | **69.70 / 69.39 / 69.78** | **+2.5%** |

Also in this change: `nvidia_kernels` now serializes its GPU tests with a mutex.
Two consecutive failures traced to *concurrent CUDA contexts*: with 16 tests
holding 16 contexts, a `cuStreamWriteValue32` publication on the copy stream
sometimes stalled for tens of seconds, so `spike_wait_observes...` and
`moe_wait_exits` exhausted their spin budgets (they failed ~50% of runs, and the
suite took 55 s instead of 0.3 s). Serialized: 6/6 clean runs, 0.4 s.

## 4. q8_gemv: two blocks per warp with paired loads (DONE)

`q8_gemv` was 60-69% of kernel time and issued 4 loads per 32-element block
(2 byte loads for the f16 scale, 1 payload byte, 1 f32 activation) per lane. Now
a warp covers two blocks per iteration: lanes 0..15 take block b0, lanes 16..31
b0+1, lane j of each half holds element positions 2j and 2j+1. The payload is
then one 16-bit load per lane (a 34-byte block only guarantees 2-byte
alignment, so u16 is the widest safe load) and the activation pair is one
64-bit `F32x2` load (`cuda_device::vector::F32x2` -> `ld.global.nc.v2.b32`):
3 loads per 2 blocks instead of 8. An odd trailing block goes to the lower
half-warp.

Microbench (GPU1, isolated):

| shape | before | after | |
|---|---|---|---|
| attn_q 8192x2048 | 55.8 us | **24.4 us** | 732 GB/s |
| gdn_z 4096x2048 | 30.0 | **14.1** | 634 GB/s |
| attn_out/ssm_out 2048x4096 | 30.1 | **16.7** | 535 GB/s |
| hc_down 256x8192 | 9.5 | **5.5** | |
| k/v 512x2048 | 5.8 | **3.8** | |
| lm_head 248320x2048 | 2.06 ms | 2.02 ms | DRAM-bound, unchanged |

Model A/B (250-token warm profile, same session):

| case | before | after | delta |
|---|---|---|---|
| GPU0 | 68.67 / 70.09 / 68.50 | **83.71 / 84.51 / 82.73** | **+22%** |
| GPU1 | 34.76 / 34.32 / 34.99 | 34.78 / 34.79 / 34.60 | neutral |

The split is exactly what the roofline predicts: GPU0 (5070 Ti, 672 GB/s) was
issue-bound on these gemvs (341 GB/s achieved) and is now near its DRAM roof,
while GPU1 (4060 Ti, 288 GB/s) was already DRAM-bound, so the load count barely
matters there. GPU0 went 43 -> 84 tok/s across this pass (+96%), GPU1 25.3 -> 34.8
(+38%).

## 5. Remaining kernel work (ranked by measured time/token)

1. Remaining `q8_gemv` cost after section 4 is DRAM-bound (~3.6 ms/token of
   2.41 GB on GPU0's 672 GB/s roof; lm_head alone is 2.0 ms = 265 GB/s). The
   small shapes `inject` (grid 4, 4.5 us) and `beta/alpha` (grid 32, 2.1 us) are
   launch-latency bound, and 162 small launches/token in total.
2. The MoE fused kernels after section 3: q4k gateup 0.54 ms/token on GPU0 /
   1.22 on GPU1, down_q5k 0.40 / 0.93, iq4xs 0.24 / 0.45, q5k gateup 0.21 / 0.46,
   down_q6k 0.12 / 0.25. `iq4xs_row_dot` still does per-sub-block scale decoding
   (the same hoisting could apply) and `q6k_row_dot` still uses byte loads.
3. `moe_router_topk` 0.33-0.46 ms/token (40 x 8-11 us): the top-k itself is tiny;
   most of it is the mapped-memory publication (10 host-visible stores + a
   system fence).
4. Elementwise/small kernels: `f32_gemv` 0.27-0.36, `bf16_gemv` 0.23,
   `hc_grouped_norm` 0.17, `attend_dense` 0.11, plus ~1.5 ms/token of launch
   dispatch across ~1670 launches - this is where P10e (whole-token graph) pays.
5. On GPU1 the exposed demand-upload wait is now 2x the kernel time (23 ms/token
   vs ~11 ms); on GPU0 it is ~5 ms of ~12 ms. That is the transfer path, not
   kernels.

Beyond kernels, the exposed upload wait (GPU1 ~14 ms/token, GPU0 ~2.6 ms) is the
transfer-path follow-up, and P10e (whole-token graph) would remove ~0.4 ms/token
of launch overhead.

## Method / gates

- `scripts/bench.sh` A/B same-session alternating binaries, 250-token warm
  profile on both cards; `scripts/util.sh` for busy fraction.
- `nsys` kernel sum for attribution; `ncu` when a kernel's bottleneck is unclear.
- Gates for every change: fmt, clippy default+nvidia, lib tests, kernel/load/
  forward suites, parity on GPU0 and GPU1, PTX regenerated.
