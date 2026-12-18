# P9: expert uploads on their own threads (pinned staging + session warm-up)

## Problem

Decode held the GPU ~75% busy on both cards (nvtop: GPU0 ~75% util / ~115 W,
where Strata on the same card and prompt sits at ~100% / ~215 W). The measured
cause, from `dev/plans/nvidia-backend-plan.md` "P9 diagnosis": the single host
thread that issues ~1700 kernel launches per token was parked inside
`cuMemcpyHtoDAsync`, because `upload_expert` copied expert bytes straight from
the GGUF mmap. That source is **pageable**, so the call is not asynchronous: the
driver pins 160 pages per tensor and bounces them through internal
`cuMemAllocHost` staging before returning - 246 us per 1.81 MiB blob, 7.4 GB/s on
a link that sustains 35 GB/s. 4.8 ms/token on GPU0, 9.3 ms/token on GPU1, and
60.7 of 65.9 ms/token on a cold 32-token run.

## Design

New module `src/backend/nvidia/uploader.rs`. The decode thread stops touching
bytes; it posts jobs.

```
decode thread:  submit (layer, expert) -> mutex push + condvar signal   ~100 ns
worker thread:  pread(file, pinned slot) -> cuMemcpyHtoDAsync(pinned)  ~250 us
                record slot event, record blob event, publish outcome
```

- **`WORKERS = 4` threads**, each with a private ring of `SLOTS = 8` pinned slots
  sized to the largest single expert tensor (~896 KiB, derived from
  `ExpertGeom` at load rather than hardcoded, because Unsloth Dynamic varies the
  expert dtype per layer). 4 workers also shorten a layer's demand wait, since its
  misses are fetched in parallel.
- Workers use **their own `File` descriptor and `pread`** instead of receiving mmap
  pointers, so no mapping reference crosses a thread boundary. Offsets come from
  the new `GgufFile::tensor_file_range` (bounds checks inherited from
  `tensor_data_range`) and are **precomputed per layer** into `ExpertGeom::off`.
- Copies go through `cuda_core::memory::memcpy_htod_async` from pinned memory,
  which really is async: the worker returns while the DMA runs, and slot reuse is
  fenced by the slot's own reused `CudaEvent` (a fresh event per copy would mean
  ~58 `cuEventDestroy` calls/token, which block on pending work).
- A per-job `promised` set dedupes: a demand miss for a key that prefill already
  queued adopts the in-flight upload instead of paying for a second copy, and an
  urgent job jumps ahead of prefill work in the queue.
- Outcomes are published only after `CudaEvent::query()` reports the copy done
  (`service_prefetch`), so **a cache hit never needs cross-stream ordering**; the
  demand path still explicitly `gpu.stream.wait`s the blob event, because the
  expert gemv kernels receive raw device pointers through the expert table and
  bypass cuda-core's lease tracking.
- `Uploader::stop()` joins the workers from `Drop` before the mmap or context can
  go away. OOM inside a worker surfaces as a per-job error, so `load_expert`'s
  existing evict-and-retry loop keeps working unchanged.
- `NvWeights::warm_up()` queues the profile's ranked experts at session start
  (`new_session`, after the cache is resized) - the decode equivalent of Strata's
  "pre-filled 5393 of 5393 slots from the profile in 3.4 s", so the first tokens
  are not 85 sequential cold misses each.
- `NvWeights::expert_blobs(layer, &experts)` resolves a layer's selected experts as
  a batch: post every miss first, then collect. One at a time was eight
  sequential ~250 us waits per MoE layer.

## Incidental costs this exposed (both were on the decode thread)

Raising the per-token prefill budget from 4 MiB (P6, where the queue was nearly
always empty anyway) to 64 MiB made the queueing path actually run, which showed:

1. `expert_job` looked each tensor name up through `GgufFile::tensor`, a **linear
   scan of the tensor index**, plus a `format!` per tensor: 168 scans/token,
   8.3 ms/token. Fixed by precomputed `ExpertGeom::off` (arithmetic only).
2. The ranked target list was rebuilt whenever it drained, and it drained every
   couple of tokens because already-resident experts were popped and skipped.
   Fixed by filtering resident keys inside `rank_targets` and throttling rebuilds
   to every `RANK_REFRESH_TOKENS = 32` tokens (8 rebuilds over 264 tokens).
   `prefill service` went 8.31 -> 0.02 ms/token.

`is_out_of_memory` also never matched cuda-core's `CUDA_ERROR_OUT_OF_MEMORY`
debug spelling (it looks for "out of memory" with a space), so the P6b OOM retry
was partly dead; added the underscore form.

## Results (same-session alternating A/B against the P8 build, 3 runs each)

| case | P8 (`e8b9934`) | P9 | gain |
|---|---|---|---|
| GPU0 cold 64-token | 37.37 / 37.64 / 37.34 | **41.34 / 41.35 / 41.45** | **+10.4%** |
| GPU0 warm 250-token | 39.96 / 40.03 / 39.88 | **43.03 / 43.05 / 43.13** | **+7.8%** |
| GPU1 warm 250-token | 20.68 / 20.63 / 20.60 | **21.14 / 21.21 / 21.19** | +2.7% |
| GPU1 cold 64-token | 17.97 / 17.87 / 18.09 | 18.01 / 18.24 / 18.12 | +0.7% |

Host-stall accounting on GPU0, same build before -> after:

| decode thread blocked | P8 | P9 |
|---|---|---|
| expert upload | 4.77 ms/token | - (moved to workers) |
| demand wait for bytes | 0.01 ms/token | 2.57 ms/token |
| prefill service | 0.03 ms/token | 0.02 ms/token |
| **total** | **4.81** | **2.59 ms/token** |

Worker threads spend 4.49 ms/token doing that work in parallel with decode; GPU0
utilisation went from ~75% to ~83% (wall 23.2 ms/token vs 19.25 ms/token of
kernels).

**GPU1 is and stays link-bound in the cold case**: a 64-token run touches ~4600
experts = 130 MB/token of H2D, and the 2-lane link moves 3.2 GB/s, i.e. ~40
ms/token of transfer that no amount of overlapping can remove. Only fewer bytes
(bigger cache, smaller quant, or a card with more VRAM) change that; this is why
GPU1 gains ~1% cold and ~2.7% warm while GPU0 gains ~10%.

Absolute numbers in this environment drift across sessions by ~10-20% (host
page-cache state); the P8 build measured 12.91 cold in its own session and
measures 17.5 today. Only same-session alternating A/B ratios are meaningful, and
the table above is one session per row.

## Validation

- `cargo fmt`; clippy `-D warnings` clean on default **and** `--features nvidia`.
- `cargo test --release --lib`: 97 passed, 1 ignored.
- `nvidia_kernels` 10, `nvidia_forward` 2 (13-step lockstep token-exact,
  max|dlogit| <= 2e-4 - the fetch path is what these exercise), `nvidia_load` 2.
- `BACKEND=nvidia scripts/parity.sh`: token-exact vs golden on GPU1 **and** GPU0.
  Residency cannot change numerics, and this confirms it: the same 14 GPU tests
  plus goldens pass with uploads 4-threaded and event-ordered.
- Throughput and stall numbers: `INFERRAM_STATS=1` "expert io:" line, above.

## Follow-ups

1. **CUDA graphs** (P5d, rejected while residency was decided inside the layer):
   with the decode thread unblocked it is now the remaining lever - ~1672
   launches/token and ~2 ms/token of launch gaps on GPU0.
2. Demand wait is still 2.6 ms/token. Batch-submitting the *next* layer's
   candidates (the router for layer L+1 is computed while L's experts load) would
   trade a little bandwidth for that.
3. GPU1 cold: fewer bytes per token, i.e. session-persistent cache across requests
   (the profile already persists; the blobs do not) or an IQ3-class quant tier.
4. The `promised` accounting is approximate for `room_for_prefetch` (assumes the
   average blob size); exact per-job byte tracking would only matter if blob sizes
   diverged further.