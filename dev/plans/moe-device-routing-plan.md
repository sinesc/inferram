# Device-side MoE routing plan (NVIDIA backend, P5a)

## Problem

`moe_step` (`src/backend/nvidia/forward.rs`) fetches the router selection with
`s.sel.to_host_vec(&gpu.stream)` once per MoE layer (40 per token). That call
allocates a `Vec`, issues an async D2H, then **synchronizes the whole compute
stream**. The per-layer sync serializes host and GPU:

- the host cannot run ahead to queue the expert/shared kernels while the GPU is
  still working on earlier layers, and
- the GPU idles while the host wakes from the sync, does 8 LRU lookups
  (`NvWeights::expert_blob`), and re-primes ~35 kernel launches.

Per-layer wall time becomes roughly (host prime + GPU exec) instead of their
overlap, and the 40 syncs per token add wakeup latency on top.

Scope note: `moe_router_topk` already runs on device. The host still must see
`sel` because the LRU expert cache decides upload-vs-hit per expert on a miss,
and experts do not fit in VRAM. So the goal is **not** "sel never touches the
host" but "the fetch is cheap, allocation-free, and overlapped with GPU work".

## Verified APIs (cuda-core 0.5.1)

- `cuda_core::memory::memcpy_dtoh_async<T>(dst: *mut T, src: CUdeviceptr, ...)`
  (memory.rs:150) - async D2H; destination must be pinned for true async.
- `cuda_core::PinnedHostBuffer<T>::zeroed(&Arc<Context>, len)`, with
  `as_mut_ptr()` / `as_slice()` (pinned_host_buffer.rs; re-exported at crate
  root, lib.rs:50). `Gpu.ctx` is `Arc<CudaContext>`; if `CudaContext` is not
  literally `Context`, adapt at impl time (alias check, one-line).
- `CudaContext::new_event() -> Event` (runtime.rs:699);
  `Event::record(&Stream)` / `Event::synchronize()` (runtime.rs:625+). Events
  are reusable: re-`record` overwrites the previous capture.
- `DeviceBuffer::cu_deviceptr()` - already used in `forward.rs`.

## Changes

All in `src/backend/nvidia/forward.rs`; no kernel or PTX changes.

### 1. Scratch additions

```rust
// in Scratch
sel_pinned: cuda_core::PinnedHostBuffer<u32>, // len == n_expert_used
sel_event: cuda_core::Event,
```

Constructed once in `Forward::new`:
`PinnedHostBuffer::<u32>::zeroed(&gpu.ctx, a.n_expert_used)` and
`gpu.ctx.new_event()`.

### 2. `moe_step` reorder

Current order: router -> topk -> **blocking sel D2H** -> expert loop ->
`weighted_add` -> shared-expert gemvs -> `shared_add`.

New order:

1. Router `f32_gemv` + `softmax_1d` + `moe_router_topk` (unchanged, on device).
2. Async D2H of `sel` into `sel_pinned` via `memcpy_dtoh_async`, then
   `sel_event.record(&gpu.stream)`.
3. Launch the shared-expert gemv chain **here**: `g_sh`, `u_sh`, `silu_mul`,
   `sh`, `shgate`. These write only their own scratch buffers - they do not
   touch `block_out`, `contribs`, or anything the expert loop uses - so moving
   the launches earlier cannot change results. This keeps the GPU busy while
   the host waits on the event.
4. `sel_event.synchronize()`. (Equivalent total wait to the old full-stream
   sync - `sel` genuinely depends on all prior work - but the queued
   shared-expert kernels now execute during/after it instead of serially.)
5. Copy `sel` out of the pinned buffer into a stack array before the expert
   loop, to end the borrow on `s`:
   ```rust
   let mut sel_ids = [0u32; 16];
   assert!(a.n_expert_used <= sel_ids.len());
   sel_ids[..a.n_expert_used]
       .copy_from_slice(&s.sel_pinned.as_slice()[..a.n_expert_used]);
   ```
6. Expert loop unchanged (LRU `expert_blob`, gate/up/down gemvs, `silu_mul`,
   contrib `memcpy_dtod_async`).
7. `weighted_add`, then `shared_add` - both stay in their current positions.

**Numerics:** `block_out` accumulation order (`weighted_add` before
`shared_add`) and every kernel invocation are unchanged; only launch timing
moves. Outputs must be bit-identical to the current GPU backend.

### 3. Remove the old fetch

Delete the `s.sel.to_host_vec(...)` call and its comment ("a 32-byte D2H per
layer is cheaper than restructuring"). The device `sel` buffer stays (topk
writes it; the D2H reads it).

## Validation gates

1. `cargo fmt` + `cargo clippy --all-targets --release -- -D warnings`
   (default and `--features nvidia`).
2. `tests/nvidia_forward` lockstep: still 13 greedy steps token-exact vs CPU,
   max|dlogit| <= 1e-4, deterministic across two runs.
3. `CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia scripts/parity.sh`: greeting/cjk/code
   all PASS token-exact.
4. Perf: `CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia scripts/bench.sh` (median of
   3, 64-token greedy). Baseline: **10.73 tok/s**.

## Expected gain and fallback

Expect a modest gain (roughly 5-15%): the per-token Vec allocation and the
exposed host cache-lookup/prime time get hidden behind shared-expert GPU work,
but the serial dependency chain (layer i+1 needs layer i's `block_out`) means
the host stays in the loop per layer no matter what.

If the measured gain is under ~5%, the real bottleneck is elsewhere - most
likely raw per-launch host overhead (~2000 `cuLaunchKernel` calls per token).
The next levers, explicitly **out of scope** here: fuse `silu_mul` into the
down-gemv (saves ~9 launches/layer), write the down-gemv output directly into
its `contribs` slot (saves ~8 dtod copies/layer), foresight expert prefetch,
prefill batching.

## Questions

- Keep this scope tight (routing/sync restructure only), or bundle the two
  launch-count micro-opts (silu fusion, contribs direct-write) into the same
  pass? Recommendation: tight scope first, measure, then decide.

**Outcome (decided): tight scope implemented and measured - perf-neutral**
(median 10.68 vs 10.73 tok/s baseline, within noise). The per-layer stream
sync was not the bottleneck. An nsys profile of a 32-token run (~55% GPU
busy) located the real costs: `moe_router_topk` at 169 us/call x 40 =
~7%/token (one block, thread 0 only, 2048 serial global loads in the
selection sort) and the output-head `q8_gemv` at ~6 ms/token (~30% of
memory bandwidth). The topk kernel rewrite (shared-memory cache + warp
argmax rounds with the identical tie comparator) is the identified next
win; the restructure is kept anyway (removes 40 syncs + Vec allocs per
token; the event/pinned machinery is the prerequisite for expert prefetch).

## Commit

One commit with the implementation + this plan (marked DONE with measured
numbers). Do not commit the plan alone.