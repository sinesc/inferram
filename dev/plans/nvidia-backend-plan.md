# NVIDIA (CUDA) backend implementation plan

Phased plan for turning the `backend::nvidia` stub into a working CUDA backend for
Qwen4-35B-A3B. Coarse on purpose: each phase names its exit criteria and its risks;
kernel-level design comes when a phase starts.

Prereqs already in place (commit 911b932): `Backend`/`BackendSession` traits +
`load()` factory, `--backend nvidia` wiring, stub module. See
`dev/plans/backend-gpu-plan.md` for the split and the initial cuda-rust smoke test.

## Hard constraints (measured / verified facts)

- **The model does not fit in VRAM.** Trunk 23.7 GB + engram 21.7 GB vs 16 GB per GPU
  (RTX 5070 Ti / RTX 4060 Ti). Full offload is impossible; a tiered design is required.
  Strata proves the shape of one: non-expert weights resident, experts in a VRAM cache
  with pinned-host tiers and prefetch (`engine/include/strata/core/expert_cache.hpp`,
  `expert_source.hpp`; run flags `--expert-cache auto --vram-reserve-mib 512`), sparse
  mmap for the engram table (only ~136-byte PLE rows are touched per token), partial
  KV residency. It runs this model at ~200-300 tok/s decode with MTP speculation
  (~62 tok/s observed without it on the 5070 Ti).
- **Weight budget per token** (from CPU perf work): non-expert tensors ~2 GB total
  (GDN proj 769 MB, full-attn 276 MB, HC 343 MB, shared experts 128 MB, output head
  515 MB) - trivially VRAM-resident. Routed experts: 8-of-256 per token, ~560 MB of
  quantized bytes touched per forward; routing is concentrated (~90 distinct experts
  per 256-token chunk-layer), so a VRAM expert cache has good hit potential.
- **Numerics are not required to be bit-exact on GPU.** FP reduction order changes;
  the project already has a near-tie-flip acceptance policy (simd::dot / WY GDN
  precedent): goldens must match token-for-token OR divergences must be provably
  numeric ties (top-1/top-2 margin analysis). Golden re-run budget: ~5 min short,
  ~20 min long (longctx16k), ~5 min user cap per test - long runs need heads-up.
- **Dev GPU is GPU1 = RTX 4060 Ti, sm_89 (Ada), 16 GB.** GPU0 (5070 Ti, sm_120
  Blackwell) is typically occupied. Driver 595.x, CUDA 13.2 toolkit present, no
  conflicts. Target sm_89 first; sm_120 later is a compile-target question, not a
  design one.

## Dependencies

- `cuda-core` + `cuda-bindings` (NVIDIA/cuda-rust, v0.5.x, MSRV 1.89) as an **optional
  cargo feature `nvidia`** - CPU builds stay bindgen/libclang-free (libclang is
  required by cuda-bindings itself and is already installed here). `cuda-async` only
  if we need its lazy-op layer.
- Kernel programming route - **DECIDED: cuda-oxide** (official SIMT model, Rust -> PTX),
  verified working on this machine on 2026-12-16 (see P0 below). The nvcc + cubin route
  stays as an escape hatch only if a specific kernel turns out to be blocked; note the
  LTOIR interop ("Full") even allows Rust kernels to call CUDA C++ device functions if
  we ever need to pull in Strata/CCCL code.
- cutile-rs (Tile model) - poor fit: quantized dequant gemv, GDN recurrence and
  QSA selection are not dense tile math. Not recommended.
- No other new crates expected (no async runtime change; server stays as is).

## What Strata is good for (reference, not a dependency)

- **Per-layer GPU semantics**: `engine/src/q4lite/q4_gemv.cu` (quantized matvec),
  `q4_moe.cu` (router/expert batch), `q4_attn.cu` + `q4_dflash2_bw.cu` (QSA attention),
  `q4_gdn*.cu` (GDN), `q4_hc.cu` (hyper-connections), `q4_mtp.cu` (MTP/spec). These
  encode the exact numeric conventions the CPU port already mirrors from
  `third_party/llama.cpp` - the GPU port should agree with them the way the CPU port
  does.
- **Memory architecture**: `expert_cache.hpp` / `expert_source.hpp` - tiered expert
  storage, VRAM slot accounting, pinned host blobs, foresight prefetch. Copy the
  *design*, not the code (deep C++ template coupling makes direct reuse unrealistic).
- **Methodology**: the frozen-golden parity approach and the margin-analysis recipe
  for tie diagnosis are already ours; reuse them for GPU acceptance.

## Phases

### P0 - Toolchain spike + kernel-route decision gate - DONE 2026-12-16

Result: **cuda-oxide verified usable; route decided.** Evidence (spike project at
`/tmp/oxide_gemv_spike`, ephemeral - P1 recreates it properly in-repo):

- Q8_0 dequant gemv (warp-per-row, f16 scale via `convert::cvt_f32_f16x2_lo`, i8
  payload, `warp::reduce_sum_f32` butterfly): correct vs host reference (max rel
  err 3.2e-5, pure FP add-order) at 138.9 GFLOP/s / 73.8 GB/s on the 4060 Ti - and
  the kernel is naive (no shared memory, no vectorization); the card has ~435 GB/s.
- `SharedArray` + `sync_threads` + two-phase warp/block reduction: correct.
- Compiles for **sm_89 and sm_120a** (PTX `.target` verified; `cargo-oxide clean`
  needed when switching arch - stale device artifacts otherwise).

Setup recipe (reproducible on this machine):
- `rustup toolchain install 1.99.1 --component rust-src,rustc-dev,llvm-tools`
  (one-time; the project's `rust-toolchain.toml` must pin 1.99.1 to match).
- `cargo +1.99.1 install --path <cuda-rust checkout>/cuda-oxide/crates/cargo-oxide`
  (~20 s from source; or `cargo +1.99.1 install --git ... cargo-oxide`).
- Build: `PATH=/usr/local/cuda-13.2/bin:$PATH CUDA_TOOLKIT_PATH=/usr/local/cuda-13.2
  cargo-oxide build --arch sm_89 -- --release`. First build compiles the rustc
  codegen backend (minutes); incremental device builds ~10 s.
- Run with `CUDA_VISIBLE_DEVICES=1` to stay off the busy GPU0.

Feature-matrix findings (cuda-oxide-book appendix `supported-features.md`, reviewed
in full): everything the engine needs is **Full** - static/dynamic shared memory,
warp shuffle/vote/reduce, block reduce/scan, atomics (all scopes), mbarrier, TMA,
wmma/tcgen05 MMA, inline PTX (`ptx_asm!`), libdevice math, cooperative launch,
`gpu_printf!`/`gpu_assert!`. Known gaps that touch us: no device `std`/`Vec`/`String`
(expected; slices + `SharedArray`), no dyn dispatch (generics only), loop unroll
`#[unroll]` misses `a..=b`/`step_by`, `redux.sync` f32 is sm_100+ (use shuffle or
`block_reduce` on sm_89 - both Full), `tf32` wgmma rejected (#1076, irrelevant:
bf16/f16 suffice), Rust `asm!` not implemented (use `ptx_asm!`).

API gotchas found while spike-building (hit these in P1/P2):
- `#[launch_contract]` `requires` grammar: single comparison, no division - pass
  derived sizes (e.g. block counts) as scalar params.
- `DisjointSlice::get_mut` takes a `ThreadIndex`, not a usize; arbitrary-index
  writes need `unsafe get_unchecked_mut` (or Lean-proved contracts).
- `#[verify(...)]` proofs need Lean 4 (`elan`/`lake`) - NOT installed, not needed:
  kernels compile and run fine without proofs (bounds checks stay, minor cost).
- `static mut SharedArray` must be indexed inside `unsafe` blocks; `&mut PART`
  is denied by edition 2024.
- Device math goes through libdevice (`__nv_*`): a few ULP off glibc - fine under
  our near-tie policy, but never for bit-exact host comparisons.

Original goal (kept for reference): one real kernel, end to end, on GPU1,
validated against the CPU path - met by the gemv above.

### P1 - Weight management + memory strategy - DONE 2026-12-16

Landed: `nvidia` cargo feature (optional `cuda-core` dep; CPU builds stay
bindgen-free), `backend/layout.rs` (shared tensor validation extracted from
the CPU model - both backends run the same list), `nvidia/weights.rs`
(resident upload + expert geometry + LRU cache), `nvidia/expert_cache.rs`
(pure host-side LRU + stats, unit-tested), `nvidia/session.rs` (device
KV/GDN/indexer/PLE buffers + memset reset), `nvidia/device.rs` (context,
compute + copy streams, VRAM budget), `--vram-reserve-mib` CLI flag,
`tests/nvidia_load.rs` (gated by INFERRAM_NVIDIA_TEST=1).

Measured on the RTX 4060 Ti (GPU1), real artifacts:
- total VRAM 15927 MiB, budget 15415 MiB (512 reserve)
- resident (all non-expert tensors) 1922 MiB, uploaded in 0.9 s (~2.1 GB/s)
- expert cache cap 13493 MiB (~7,500 of 12,800 blobs resident possible)
- expert blob 1,835,008 B (gate 557,056 + up 557,056 + down 720,896) -
  matches the UD-Q4_K_M geometry exactly
- session(16384) 483 MiB; cache shrinks on session allocation
- H2D is async on the copy stream + event-ordered against the compute
  stream (from_host_async_unchecked; the mmap outlives the copy)

Deviations from the plan text: `LoadOpts { vram_reserve_mib }` was added to
the factory signature (CPU ignores it); validation lives in a new shared
`backend/layout.rs` rather than "reusing validate_and_prepare" (the CPU
method keeps its f32w/conv-prep half). Goldens re-run: all 3 short cases
byte-identical after the extraction.

Original exit criteria: load within a configurable VRAM budget (met),
steady-state RSS/VRAM recorded (VRAM yes; RSS unchanged by design - weights
stay mmap), cache hit-rate instrumentation (CacheStats hits/misses/evictions).

### P2 - Kernels + layers bottom-up - IN PROGRESS

**Integration path DONE (vertical slice, 2026-12-16).** The cuda-oxide ->
host path is proven end to end and is the template for every kernel that
follows:

- `nv-kernels/` - detached device crate (own `[workspace]`, pinned 1.99.1
  toolchain, path deps into the cuda-rust checkout at
  `/workspaces/Projekte/cuda-rust`). Kernels use plain slice signatures
  and NO `#[launch_contract]`/`DisjointSlice`: the host launches through
  the raw driver ABI, where each slice scalarizes to a (ptr, len) param
  pair (verified against the PTX `.param` list). Bounds checked host-side.
- `scripts/build-nv-kernels.sh [sm_89|sm_120a]` - rebuilds via cargo-oxide
  and copies the PTX to `nv-kernels/artifact/qwen4_<arch>.ptx` (checked
  in). The host embeds it with `include_bytes!`, so
  `cargo build --features nvidia` needs neither cuda-oxide nor nvcc - only
  a driver at runtime (PTX is JIT'd for the local arch).
- `backend/nvidia/kernels.rs` - `NvKernels::load(&gpu)` (module load +
  `load_function`) and typed launch helpers marshalling params via
  `cuLaunchKernel` (`api::launch_kernel`).
- Slice kernel: `q8_gemv` (warp-per-row Q8_0 dequant gemv, the naive
  form). Differential test `tests/nvidia_kernels.rs` vs the CPU
  `kernels::matvec_q(dtype=8, ...)` on synthetic data: max rel err
  3.4e-5 (FP add-order only), gated by INFERRAM_NVIDIA_TEST=1.

Next in P2 (each = kernel(s) + differential test vs the CPU path on real
tensor data, in this order): elementwise/norm/rope/silu -> batched matmul
(Q8_0, IQ4_XS, Q5_K, BF16, F32 - the real dtype mix) -> attention/QSA ->
GDN -> MoE -> HC -> PLE -> output head. Production-quality kernel shapes
(shared-memory x staging, coalescing, occupancy) come with the layer work;
the slice kernel intentionally stays naive.

**Batch 1 DONE (2026-12-16): elementwise/norm/rope.** Four kernels added
to nv-kernels (`silu`, `rms_norm`, `gdn_l2_norm`, `rope`) + host launchers
in `backend/nvidia/kernels.rs` + differential test `elementwise_norm_rope_match_cpu`
vs the CPU `kernels` functions on synthetic data: silu 2.3e-7, rms_norm
3.0e-7, gdn_l2_norm 2.6e-7, rope 0..1.8e-6 (pos 0/5/2051). Norm kernels
accumulate in f32 (CPU uses f64 for the square sum) - within tolerance by
design; revisit only if a golden ever flips on a norm. cuda-oxide gotcha
hit: `#[device]` helpers that call `thread::index_1d` need the attribute;
block-wide reductions need two barriers (warp butterfly -> thread 0 folds
8 partials -> barrier -> broadcast via shared slot).

Remaining after batch 1: batched matmuls (the perf-critical ones) ->
attention/QSA -> GDN -> MoE -> HC -> PLE -> head.

**Batch 2 DONE (2026-12-16): quantized matvecs (decode shape, b=1).**
Four more kernels: `q5k_gemv`, `iq4xs_gemv`, `bf16_gemv`, `f32_gemv`
(+ host launchers; Q8_0's `q8_gemv` from the slice covers dtype 8 - all
five dtypes of the real mix now exist). Device-side dequant ports follow
dequant.rs exactly (get_scale_min_k4, KVALUES_IQ4NL, super-block layout).

Tolerance-policy finding (matters for every later differential test):
CPU-vs-GPU comparison on cancellation-heavy random data is a WEAK metric -
each side's f32 summation error deviates from truth by up to ~1e-4 in
|y|-relative terms on its own (measured Q5_K: CPU 9.0e-5, GPU 2.8e-5 vs
f64 oracle; their mutual delta 1.2e-4 looks like a bug but isn't). The
test now judges both against an **f64 oracle** (shared `dequant_block` +
f64 dot) with an **L1-normalized** deviation (sum|terms| denominator -
f32 dot error scales with sum|terms|, not |y|): all four dtypes land at
CPU/GPU <= 3e-7, bug-level divergence would be O(1e-2). Real bug caught
this way: bf16/f32 gemv read `x[base+i]` instead of `x[i]` (OOB on late
rows -> launch failure).

Remaining after batch 2: attention/QSA -> GDN -> MoE -> HC -> PLE -> head,
then wire the decode forward (P3).

**Batch 3 DONE (2026-12-16): dense decode attention.** Three kernels:
`qk_prep` (per-head q/k rms-norm + NEOX rope, one block per head, shared-
memory exchange + iterative-theta rope matching the CPU's f32 sequence),
`kv_append` (f16 cache write via `cvt_f16x2_f32`), and `attend_dense`
(warp-per-cell score dots over staged q, block softmax, per-dim v
accumulation, output gate - one block per q head, GQA via h/group).

Scope decision: this covers the selection-covers-everything case
(n_cells <= 2051, where QSA == dense attention exactly). QSA block-cache
scoring + top-k selection for longer contexts is a later batch; the
launcher rejects n_cells > 2051 with a clear error, so the GPU forward
will support short contexts first (the 3 short goldens) and reject
longctx16k until selection lands. The indexer (raw key store, block
cache, q norm/rope) is skipped entirely in this regime - it only feeds
selection.

Verified on GPU1: kv_append BIT-EXACT vs dequant::fp32_to_fp16 (512
rows - confirms cvt_f16x2_f32 packing + RNE match), qk_prep 2.8e-6,
attend_dense 6.2e-6 max rel err vs a host reference mirroring
attn_position/attn_attend_cells.

Remaining after batch 3: QSA selection (blocks past 2051) -> GDN -> MoE
-> HC -> PLE -> embedding/output head, then wire the decode forward (P3).

**Batch 4 DONE (2026-12-16): GDN decode step.** Kernels: `gdn_conv`
(causal depthwise conv + silu, FUSED with the history shift - one thread
per channel loads all its history rows into registers first, so the
in-place shift is race-free by column ownership; a separate shift kernel
had a cross-block race and wrong indexing for kern>3), `gdn_beta_g`
(sigmoid + softplus-threshold-20 gating), `gdn_recurrence` (delta rule:
decay + sk + rank-1 update + output in fused per-row passes, two v-heads
per 256-thread block, rows disjoint per thread so the op order matches
the CPU), `sigmoid_mul` (gated-norm tail). qn/kn reuse the existing
`gdn_l2_norm` kernel; projections reuse the matvec kernels.

Verified on GPU1 vs host references mirroring ssm_step: conv 3.6e-7 abs,
shift exact, beta_g 1.7e-7, recurrence 9.5e-7 (out) / 2.9e-6 (state) abs
- the residual is exp(g) ULP noise (libdevice vs glibc), as predicted by
the fused-op-order argument. Test-bug lessons: upload a PRISTINE state
(the reference loop mutates in place); near-zero elements make the
|y|-relative metric over-amplify - judge state/conv by absolute error.
A unit-vector probe (q=k=v=e_0, beta=1, g=0) confirmed head pairing and
state indexing before the full-case debugging.

Remaining after batch 4: MoE -> HC -> PLE -> embedding/output head ->
QSA selection (long contexts), then wire the decode forward (P3).

**Batch 5 DONE (2026-12-16): MoE decode step.** Kernels: `softmax_1d`
(router logits, n<=256), `moe_router_topk` (top-k extraction with the
CPU's exact tie semantics - value desc, lower id first - + renormalisation
with the 6.103515625e-5 clamp; serial selection in thread 0 since n=256,
k=8 makes it trivial), `silu_mul` (gate/up activation), `vec_dot`
(shared-expert gate), `weighted_add` (top-k-order combine), `shared_add`
(sigmoid-gated shared-expert tail). The expert matvecs reuse the verified
`iq4xs_gemv`/`q5k_gemv` on the per-expert contiguous slices (expert axis
outermost), offset by e*557056 / e*720896 bytes.

Verified on GPU1 vs CPU references: softmax 2.9e-7, top-k selection EXACT
+ weights 1.2e-7, silu_mul 2.1e-7, vec_dot 8.8e-7. weighted_add/shared_add
at ~2e-5: the device compiler contracts `acc += a*b` into FMA (host Rust
does not) - a ~1-ULP-per-term difference within the near-tie policy;
thresholds relaxed to 1e-4 with that justification in the test.

Remaining after batch 5: HC -> PLE -> embedding/output head -> QSA
selection (long contexts), then wire the decode forward (P3).

**Batch 6 DONE (2026-12-16): HC mixers.** Kernels: `hc_grouped_norm`
(per-stream rms + gamma, one block per stream), `silu_scaled`,
`hc_mix_mean` (stream mean of xn*sigmoid(gate)), `hc_combine`
(res += block_out * 2*sigmoid(inject*inv_hc)); plus `q8_gemv_ptr` - a
pointer-based gemv variant so the forward can address column slices of
wider resident buffers (the down/inject columns of `hc_*_down_inject`,
[8192, 260] Q8_0, 8704 B/column) without copying. Real HC dtypes
verified from the GGUF: down_inject/up Q8_0, norms F32.

Verified on GPU1: hc_grouped_norm BIT-EXACT vs the CPU (f32 square-sum
happened to match the f64 reference here), silu_scaled 2.2e-7, sliced
q8_gemv_ptr 1.2e-6..4.4e-5, hc_mix_mean 2.6e-5 / hc_combine 9.6e-5
(libdevice sigmoid ULPs + FMA contraction, within the near-tie policy).

Remaining after batch 6: PLE -> embedding/output head -> QSA selection
(long contexts), then wire the decode forward (P3).

**Batch 7 DONE (2026-12-16): embedding + PLE kernels.** `q5k_dequant_row`
(token embedding row, Q5_K - bit-exact vs the CPU dequant_row),
`ple_gate` (per-stream signed-sqrt sigmoid gate - bit-exact after fixing
a stray `sgn*mag*` factor the first draft had), `ple_conv` (dilated causal
conv + silu FUSED with the history shift and the residual inject, column
ownership makes the in-place shift race-free; shift verified exact).
The output head needs no new kernel: output.weight is Q8_0 [2048, 248320]
= row-major for `q8_gemv` (n_out = vocab).

PLE orchestration notes for P3: the 16-row hash + engram gather stays
host-side (engram is CPU mmap; ~136 B/row x 16 = 2 KB per token, uploaded
to the device as f32 emb[2048]); key/value projections reuse `bf16_gemv`
(ple_key/ple_value are BF16, verified from the GGUF); the two grouped
norms reuse `hc_grouped_norm`; the token ring advances host-side.

Remaining after batch 7: QSA selection (long contexts, deferred to P5+). P3 forward
wiring is DONE (see below); next is P4 validation.

Original goal (kept for reference): every forward-pass primitive exists on
device and matches the CPU backend.

### P3 - Wire the forward pass behind the Backend trait - DONE 2026-12-16

Goal: `--backend nvidia generate` produces correct text end to end.

- `NvidiaBackend`/`NvidiaSession` implement the existing trait (no trait changes
  expected); decode path first (1-token chunks); prefill as repeated single-token or
  simple chunking - batching is P5.
- Sampler/server/template/tokenizer stay untouched (that was the point of the split).
- Exit criteria: greeting/CJK/code prompts produce sane greedy text; server serves
  `/v1/chat/completions` with streaming; `reset()` semantics verified (the
  session-reuse bug class from c887b25 must not reappear).

**P3 DONE (2026-12-16): decode forward wired + validated.**
`src/backend/nvidia/forward.rs` orchestrates the full per-token decode sequence
(embedding -> HC broadcast -> per layer [PLE at the PLE layer] -> HC mix -> GDN/attention
mixer -> HC combine -> HC mix -> MoE -> HC combine -> final HC mix -> output head) over
the verified batch 1-7 kernels, behind `NvidiaBackend::forward`. `NvSession` carries the
device KV/GDN/indexer/PLE state + the host PLE token ring; `reset()` memsets every device
buffer and clears the ring + pos (the c887b25 reuse class is covered).

Three real bugs surfaced during end-to-end validation and were fixed:
1. **Conv-weight transpose branch order** (`weights.rs`): `ssm_conv1d.weight` is F32 in
   this artifact, so the old dtype-first dispatch uploaded it untransposed while the conv
   kernels index `[kern][ch]`. The name check now comes first and handles F16/F32.
2. **Expert-upload ordering** (`weights.rs`): the async H2D runs on the forked copy
   stream, but the expert gemvs launch on the compute stream via raw `cuLaunchKernel`
   (bypassing cuda-core lease tracking), so an explicit `record_event` + `stream.wait` is
   required - without it the gemvs race the uploads (manifested as varying per-expert
   output truncation + run-to-run non-determinism).
3. **Unsloth Dynamic expert dtypes** (`forward.rs`, `nv-kernels`): gate/up/down expert
   quant varies per layer (IQ4_XS / Q4_K / Q5_K / Q6_K). `ExpertGeom` records the
   per-tensor dtype and `moe_step` dispatches on it; added `q4k_gemv` + `q6k_gemv`
   device kernels (differential-tested vs an f64 oracle). All formats are 256
   elems/block, so block counts are dtype-independent.

Validation (GPU1, 4060 Ti): `tests/nvidia_forward.rs` runs CPU and GPU in lockstep -
**13 greedy steps token-exact, max|dlogit| 1e-4, deterministic across runs**, ~150
ms/token decode. CLI `--backend nvidia generate` emits sane text; `serve` passes
`/health` and streams `/v1/chat/completions` (SSE deltas). All gates green (build,
clippy `-D warnings` default+nvidia, fmt, default suite, nvidia_kernels/load/forward).
CPU/shared code is bit-identical to HEAD, so the CPU goldens are unaffected.

Known gaps carried forward: QSA selection for contexts > 2051 cached cells (`attend_dense`
rejects longer; P5+), prefill batching (P5), and the perf baseline (P4 - the ~150
ms/token here includes a per-layer selection D2H sync + first-touch expert uploads).

### P4 - Parity validation + performance baseline - DONE 2026-12-16

Goal: measured, documented, comparable to Strata.

- Golden runs (short set; long set with heads-up): token-exact or tie-justified.
- tok/s decode + prefill on GPU1 (4060 Ti) recorded against the CPU numbers
  (~8.5 decode / ~18.9 prefill tok/s). Reference ceiling: Strata on the 5070 Ti runs
  ~200-300 tok/s with MTP (~62 tok/s without) - different card and no speculation in
  this backend, so this is context, not a pass/fail gate.
- Leak/park checks: pool parking + per-request RSS behavior carry over; add VRAM
  steady-state assertion to the server smoke.
- Exit criteria: plan status updated; known gaps listed (spec decode, prefill batch,
  sm_120, multi-GPU).

**P4 DONE (2026-12-16): parity + baseline measured.**

- Goldens: `CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia scripts/parity.sh` - greeting, CJK
  and code all PASS token-exact vs the frozen Strata-captured goldens. longctx16k is
  skipped (GPU QSA selection is P5+; `attend_dense` rejects > 2051 cells).
- Perf (GPU1 4060 Ti, `scripts/bench.sh`, median of 3, 64-token greedy): GPU decode
  **10.73 tok/s** vs CPU **8.68 tok/s** (~24% faster; run 1 = 9.15 cold expert cache,
  runs 2-3 ~10.7-10.9 warm). GPU v1 has no prefill batching, so prefill == decode here
  (the CPU's 18.9 prefill is the batched path - GPU batching is P5). Context, not a
  gate: Strata's 200-300 tok/s is a 5070 Ti + MTP speculation.
- `scripts/bench.sh` and `scripts/parity.sh` are now backend-aware (BACKEND=cpu|nvidia).
- VRAM: the expert cache is LRU-bounded by design; a 3-request server run grew
  resident+cache from 5.7 GB to ~13.6 GB (at the ~13.5 GB capacity) and would then
  evict - bounded, no unbounded leak. A formal steady-state assertion in the server
  smoke is deferred (minor).

Known gaps carried to P5+: QSA selection (> 2051 cells), prefill batching (the GPU
prefill == decode gap), speculative decode, sm_120, multi-GPU, and the formal VRAM
steady-state assertion.

### P5+ - Later, out of scope here

Batched prefill on device, speculative decoding (Strata `--spec 2`), int8 KV,
foresight expert prefetch, Blackwell (sm_120) targets, multi-GPU expert tiers.

P5 optimization series (each phase has its own plan document with results):
`moe-device-routing-plan.md` (P5a, async selection fetch + parallel router topk),
`fused-expert-gemv-plan.md` (P5b, fused batched expert gemv),
`q8-vectorize-plan.md` (P5c, dead end, reverted), and
`expert-upload-pooling-plan.md` (P5e, upload-buffer pooling), and
`expert-prefill-plan.md` (P6, routing profile + ranked eviction + background
prefill: +1% long decode, neutral bench, measured 44% fewer misses under cache
overflow), and
`gemv-coalescing-plan.md` (P8, warp-per-element dequant gemv: cold bench 12.91
-> 16.91 tok/s on GPU1, kernel time 50.95 -> 29.82 ms/step, +18% on GPU0).
Between them sits P7, QSA device selection (see its section below). Planned next is
`expert-slot-graphs-plan.md` (P10: per-layer expert slabs plus a device-resolved
pointer table, so residency stops being decided inside a layer, which is the
prerequisite for graph capture and for removing the 41 per-layer host syncs; P10a
added phase attribution and corrected the idle premise, P10b verified the atomic
wait / stream memops / graph capture spikes, P10c implemented the slabs and the
slot table (GPU0 +1.2% warm), **P10d implemented the device-side wait and the
async miss service** - mapped host-memory log, router publication, `moe_wait`,
pins for eviction, no per-layer host sync left in a token. Throughput is neutral:
the remaining decode stall is the exposed upload wait (~2.6 ms/token on GPU0,
measured with `INFERRAM_NVIDIA_NOWAIT`), not host serialisation, so the
kernel-efficiency pass is the next lever and P10e (graphs) would reclaim the ~0.4
ms/token the extra launches cost). **P12 (kernel-efficiency) started** with
`kernel-efficiency-plan.md`: enabling cuda-oxide's `--unchecked-indexing` (the
bounds checks it emits per slice access were ~half the instructions of every
kernel) gave GPU0 +39% and GPU1 +27% with token-exact parity and a clean
compute-sanitizer run; kernel time per token 28.0 -> 19.5 ms on GPU1. Then
gdn_recurrence (coalesced columns, one read/write of the state: GPU1 +7.2%,
GPU0 +9.2%), the MoE row dots (fewer/wider loads after finding the kernel was
LSU-instruction bound, not bandwidth bound: +2.5% both) and q8_gemv (two blocks
per warp, u16 quant + F32x2 activation loads: GPU0 +22%, GPU1 neutral because
it was already DRAM-bound). End of the pass: GPU0 43 -> 84 tok/s, GPU1 25.3 ->
34.8; on GPU0 the gemvs are now at the DRAM roof and the exposed upload wait
(~5 ms) plus launch dispatch (~1.5 ms) are the remaining costs; on GPU1 the
wait (23 ms/token) dominates. **P13 (transfer path)** then found the ranked
prefetch had never run at all (`warm_up` could not build a target list and the
`score >= 2.0` gate filtered out every expert under the 10-token decay window),
fixed both and bounded the background queue to 2 jobs: GPU0 84 -> 94 tok/s
(+12%), GPU1 34.8 -> 41.8 (+20%), misses 2570 -> 2204 and 5169 -> 2476, warm-up
from ~100 to ~25 tokens. Cold (no profile) is unchanged by construction. See
`upload-thread-plan.md` P13. **P13b** then fixed a rare decode hang: `forward()`
was building a fresh `Forward` (50 `DeviceBuffer::zeroed` scratch buffers, each a
synchronous alloc + memset + `cuStreamSynchronize`) per token, and the deferred
`cuMemFree` of those buffers on the cuda-core retirement thread could hold the
driver context lock while the device sat in `moe_wait` for a demand upload the
blocked decode thread still had to post. The scratch now lives in `NvSession`.
GPU0 +5.6% warm / +4% cold, GPU1 +2%; 240 hang-soak runs clean. See
`upload-thread-plan.md` P13b. **Decode boundary** (`decode-boundary-plan.md`):
the sampler's greedy path was the ~450 us host bubble between tokens; a single
unrolled argmax scan plus a rewritten sampled path cut the boundary gap to
125 us mean (103 us p50), GPU0 greedy +4.0%, GPU1 ~+1%, and sampled decode
(`temp > 0, top-k 40, top-p 0.95`) ~1.5-1.8x faster. **Batched prefill (P11)**
(`gpu-prefill-batching-plan.md`): chunked prefill path behind `--prefill-batch`
(default 16, max 256; `--prefill-batch 1` keeps the per-token path), batched
kernels for dense gemms / GDN / attention prep / grouped MoE with a synchronous
per-layer router-D2H + host residency protocol and profile-ranked prefetch
service; output bit-identical to the per-token path (40-token prompt and a
2100-token QSA-selection prompt, 248320/248320 logit bits). 601-token prompt:
GPU0 102 -> 334 tok/s (1.80 s), GPU1 40 -> 103 tok/s (5.86 s). Remaining B3
tuning (token-tiled MoE, upload overlap, q8_gemm/PLE) listed in the plan.
P5d (CUDA graphs)
was ruled out by profiling and never implemented; the expert *prefetch* idea in
the list above was also measured and rejected - the steady state is GPU-busy,
not stalled - so its follow-up on this card is reducing H2D bytes (cache
capacity/admission), not overlapping them.

## P6b: VRAM budget measured from free + honest failure reporting (fix, not a perf phase)

Reported symptom: a webui answer cut off after ~270 tokens with no error, and the
follow-up "Continue" returned nothing at all. Reproduced exactly: the expert cache
filled the card, the first upload that could not be served failed with
CUDA_ERROR_OUT_OF_MEMORY, and the request died. Three separate defects stacked up:

1. `Gpu::new` queried `cuMemGetInfo_v2(&mut free, &mut total)` and used only `total`:
   `budget = total - 512 MiB`. On this card the driver hands out 15842 MiB of the 16303
   nvidia-smi reports (~460 MiB reserved before any context exists) and a context costs
   ~230 MiB more, so the budget was optimistic by ~700 MiB and the cache ceiling
   (`budget - resident`, then `- session`) was unreachable.
2. `LruCache::insert` can only evict a value that already exists, and the demand path
   allocated before inserting, so "cache full" had no way back: every later request
   failed at its first miss and the server never recovered.
3. `server.rs` wrote a bare `{"error":...}` SSE frame with no finish chunk and no
   `[DONE]`, and the webui reads only `choices[].delta` - so a failure looked exactly
   like a model that had finished talking.

Fixed:

- `device.rs`: `free_bytes()` plus a pure `cache_capacity(free, headroom)` rule; the
  ceiling is measured after the resident upload and again after the session allocation,
  holding back `--vram-reserve-mib` plus 192 MiB of named overhead (upload pool,
  in-flight prefill blobs, per-forward scratch). `budget_bytes` is informational only.
- `weights.rs`: `load_expert` releases the coldest blobs on an out-of-memory (recycled
  upload buffers first, then cache entries, fenced by the same compute-stream event the
  pool uses) and retries, then holds the cap to the size that demonstrably fits.
  Background prefill failures are counted and turn prefill off instead of failing a
  token, and the in-flight queue is bounded (`PENDING_MAX_BLOBS`, derived from the
  headroom; compile-time checks tie the two together).
- `server.rs`: `max_tokens` clamped to `ctx - prompt`; a failed job now streams
  `{error}` + `finish_reason: "error"` + `[DONE]` (non-streaming: 200 with the partial
  answer plus the error object), a panicking job no longer takes the worker down, and
  `INFERRAM_STATS=1` logs VRAM/cache/pool counters after every request.
- `webui/index.html`: renders the failure inside the turn ("stopped: ...") and the
  max-tokens field goes up to 16384.
- `Backend::context_limit()` + `effective_ctx()` in the CLI: the GPU attention window
  (2051 cells, dense only until QSA selection lands on device) is applied to `--ctx` at
  startup with a printed note, so long GPU turns end at `length` instead of erroring
  mid-answer, and the session costs 116 MiB instead of 483 MiB.

Measured after the fix (RTX 5070 Ti, `serve --backend nvidia`, the original request):
2018 completion tokens ending `finish_reason: length`, expert cache 11466/11466 MiB with
9044 evictions and zero allocation failures, 362 MiB free at the end, 25.4 tok/s. The
follow-up "Continue" is an immediate 400 naming the context limit instead of 60 s of
silence. Parity: 3 goldens token-exact on both backends; fmt, clippy and the full test
suite clean. The VRAM numbers can be re-measured with
`INFERRAM_VRAM_PROBE=1 ... --test nvidia_load -- nvidia_vram_wall`.

Remaining gap this exposed (not a defect): QSA selection on GPU. It landed in P7
(`qsa-device-selection-plan.md`); the 2051 clamp described above is gone.

## P7: QSA selection on the GPU (`qsa-device-selection-plan.md`)

Removes the last functional gap from P6b: the nvidia backend now serves the full context
window. Ten device-side pieces: `indexer_pool` (mean -> rms_norm -> rope, f64 square sum to
match `rms_scale`), `indexer_score` (per-head relu dots, one thread per block, reference
accumulation order) and a `cells` indirection added to `attend_dense` (identity list is
bit-identical to the old dense read). Selection itself runs on the host through
`backend::qsa_select::select_cells`, which the CPU reference now calls too - one definition of
the (score desc, index asc) order instead of two that could drift - and the `+1e9` tail bias is
applied as an f32 add host-side. The block-score D2H is event-gated and overlapped with the
q/k/v projections (the `moe_step` pattern); measured cost is 24.3 tok/s past the threshold vs
25.4 before it.

Results: parity token-exact on both backends, crossover lockstep 2179 steps with 0 mismatches,
GPU runs deterministic, `INFERRAM_QSA_DUMP` traces both backends' selections in one format (that
is how the one real CPU/GPU divergence was classified as activation drift + a tie: cell sets
agree exactly in the first three QSA layers and degrade with depth). `Backend::context_limit`
is unused by nvidia again; `NvSession::new` refuses a `cap` that does not fit free VRAM with
both numbers in the message. Also fixed here: `nvidia_load_and_cache`'s pool assertion, which
had been unsatisfiable since P6b (cap 0 evicts the blob still held by its consumer).

Still not on GPU: batched prefill (long prompts are fed one token at a time) and MTP.

## P8: dequant gemv coalescing (`gemv-coalescing-plan.md`)

Every quantized gemv mapped one quant block per lane, so a warp's byte loads
had a 34-210 byte inter-lane stride (32 sectors requested per 32 useful bytes)
and the HC tensors left 24 of 32 lanes idle. Inverting the nest - lanes take
element positions, the block loop strides forward - is layout-free and cut
kernel time from 50.95 to 29.82 ms/step on GPU1: cold 64-token bench 12.91 ->
16.91 tok/s (+31%), warm-profile 250-token 16.5 -> 24.9 (+51%), GPU0 +18%.
lm_head went from 6088 to 2152 us per call, i.e. 256 GB/s = 89% of that card's
peak, and `moe_down_q5k` from 4.66 to 1.39 ms/step. A host-chosen `seg`
parameter then splits one row's block range across warps (shared-memory fold)
for the few-rows/long-K HC projections (+2.8% on GPU0).

GPU1 is now link-co-bound: 31.5 ms/step of H2D against 29.8 ms/step of kernels
at 87% union busy, so the next byte on this card comes from the transfer path
or from CUDA graphs, not from more kernel tuning.

## P9: decode was host-bound on the expert upload path (`upload-thread-plan.md`)

Reported symptom (nvtop, GPU0): inferram holds ~75% GPU utilisation at ~115 W
while Strata sits at ~100% and ~215 W on the same card and prompt. Confirmed and
attributed with `INFERRAM_STATS=1` host-stall accounting (no profiler), 250
tokens, warm routing profile:

| | GPU0 (5070 Ti, x16) | GPU1 (4060 Ti, x2) |
|---|---|---|
| wall per token | 26.2 ms (38.16 tok/s) | 48.1 ms (20.78 tok/s) |
| kernel time per token (nsys) | 19.25 ms | 29.8 ms |
| compute thread blocked in expert uploads | **4.77 ms (18%)** | **9.32 ms (19%)** |
| demand-path `gpu.stream.wait` | 0.01 ms | 0.01 ms |
| `service_prefetch` (the "background" path) | 0.03 ms | 0.04 ms |
| GPU busy | ~75% | ~75% |

The 75% is not a kernel problem and not a link problem: it is the **compute
thread parked inside `cuMemcpyHtoDAsync`**, which cannot launch the next ~1672
kernels while it is parked. Both cards land at ~75% busy for the same reason.

Findings:

1. **The copies are pageable, so they are not asynchronous.**
   `upload_expert` does `copy_from_host_async_unchecked(&copy_stream, data)`
   where `data` is the GGUF mmap slice. For pageable sources the driver pins the
   pages (get_user_pages over 160 pages per tensor), bounces them through
   `cuMemAllocHost` staging (visible at 3.8 calls/token in the runtime trace) and
   returns only after that is done. Measured 246 us per 1.81 MiB blob =
   7.4 GB/s on a link that sustains 35 GB/s, and 80% of the wall time in the
   trace is host, not device.
2. **All of it runs on the compute thread, and prefill does almost nothing.**
   9599 MiB comes in over 5118 `upload_expert` calls, i.e. 19.4 blobs/token,
   while `PREFILL_BUDGET_BYTES = 4 MiB` allows ~2/token, and `service_prefetch`
   is called *from* `forward_token`. Its total measured cost, 8.45 ms over 264
   tokens, shows it is effectively no-ops: the demand path serves nearly every
   miss. P6's "background" prefill is therefore neither background nor ahead of
   the demand.
3. **Short runs are far worse than the steady-state table suggests.** Same build,
   GPU0, 32 tokens: 15.17 tok/s = 65.9 ms/token, of which **60.70 ms/token** is
   upload blocking (85 first-touch blobs/token, 92% of the token). The 250-token
   numbers above are the already-warm case. This is why the GPU1 cold 64-token
   bench sits at 16.9 tok/s while the same card reaches 20.8 warm over 250 tokens
   (and GPU0 38.2), and it is
   what a warm-up phase attacks: Strata logs "pre-filled 5393 of 5393 slots from
   the profile in 3.4 s" before it decodes, so its first token is not a cold one.
   A bounded, off-thread session warm-up (fill from the ranked profile at link
   speed before generating) is part of fix 1 below, not an extra.
4. **Disk and clocks are fine.** The model lives on local ext4 (dm-crypt);
   random 640 KiB preads measure p50 0.07 ms, so the page cache serves the reads
   (~1.85 GB/s sequential is available if it ever stops). SM clocks were
   1912 MHz averaged over the run against 2872 max - a symptom of the thread
   parking between kernels, not a power limit.

Fix, in the order that pays:

1. Move reads + copies to a **dedicated upload thread** with a ring of pinned
   staging buffers (mmap -> pinned on the upload thread, pinned -> device on the
   copy stream, publish on completion). The compute thread then only posts
   (layer, expert) requests and never blocks on bytes it did not need yet.
2. **Pace prefill to stay ahead of demand** instead of 4 MiB/token: budget from
   measured link throughput, and let prefill claim cache capacity before the
   demand path consumes it (it currently loses that race by construction).
3. **Copy one contiguous run per expert** where gate/up/down are adjacent in the
   file, to cut API calls (and the ~58 events/token that cuda-core's
   stream-ordered free path creates per buffer) by 3x.
4. Then re-open CUDA graphs: with the host unblocked, the remaining ~2 ms/token
   of launch gaps is what graphs remove.

Implemented as `upload-thread-plan.md`: 4 worker threads with private pinned
rings, `pread` on their own descriptors, batched per-layer demand, session
warm-up from the ranked profile. Same-session alternating A/B against P8:
GPU0 cold 64-token **+10.4%** (37.4 -> 41.4), GPU0 warm 250-token **+7.8%**
(39.9 -> 43.0), GPU1 warm 250 +2.7%, GPU1 cold 64 +0.7%. Decode-thread stall on
GPU0 went 4.81 -> 2.59 ms/token and utilisation ~75% -> ~83%.

The GPU1 cold case did *not* move, and the reason is arithmetic: a 64-token run
touches ~4600 experts = 130 MB/token across a 2-lane link doing 3.2 GB/s, i.e.
~40 ms/token of transfer that overlap cannot remove. GPU1's remaining path is
fewer bytes, not better scheduling.

Raising the prefill budget also exposed two costs that were already on the decode
thread: `expert_job` was doing a **linear scan of the GGUF tensor index** per
tensor (8.3 ms/token, now precomputed offsets) and the ranked target list was
re-filtered and re-sorted every couple of tokens (now throttled to every 32
tokens, and resident experts are filtered at build time). `prefill service` is
0.02 ms/token. `is_out_of_memory` never matched cuda-core's
`CUDA_ERROR_OUT_OF_MEMORY` spelling, so the P6b retry path was partly dead.

## P11 (deferred by decision, measured 2026-12-17): batched prefill on the GPU

The nvidia backend processes the prompt one token per step, so every prompt token pays
the full weight trip. Timed on GPU0 with two prompt sizes against a load baseline
(`--max-tokens 2`, warm profile, ~1430-token prompt):

| path | ms/token | tok/s |
|---|---|---|
| nvidia, no batching | 17.2 | **58** |
| cpu backend, `prefill_batch` = 256 (default) | 38.6 | 26 |
| Strata, GPU0 | - | **6229** |

The GPU is only 2.2x faster than the *batched CPU* here, and ~107x off Strata: a
4K-token prompt takes ~71 s versus ~0.7 s, a 16K prompt ~4.6 min. This is the largest
remaining user-visible gap (time to first token) and the reason `longctx16k` is opt-in
in the parity harness.

Related defect to fix whenever this is picked up: `--prefill-batch` parses in
`main.rs` and is a silent no-op in `NvidiaBackend::set_prefill_batch`; it must warn.

Kept out of P10 deliberately (different code: batched expert/attention/GDN/HC shapes),
but P10c's device-resolved expert table is exactly what a batched MoE kernel needs to
index per-row experts without host work, so P10 makes P11 cheaper, not harder.

## Resolved questions

1. Kernel route: **cuda-oxide**, verified by the P0 spike (above); nvcc only as a
   last-resort escape hatch.
2. Golden acceptance on GPU: near-tie policy confirmed by user - token-exact OR
   divergence proven a numeric tie via top-1/top-2 margin analysis.
3. Expert cache v1: plain LRU + async H2D without Strata-style foresight prefetch,
   confirmed by user.

## Open questions

(none)