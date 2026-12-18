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
## P13: the background prefetch was dead, and fixing it

**Diagnosis.** `INFERRAM_STATS=1` reported `urgent: 5144 jobs` against 5144 total
jobs, and a temporary counter showed `prefetch: attempts 0`: the ranked
prefetch never queued a single blob. Two independent gates caused it.

1. `prefetch_pass` only rebuilt the target list when
   `toks - rank_epoch >= RANK_REFRESH_TOKENS (32)`. `warm_up` runs at session
   start with `toks == 0` and `rank_epoch == 0`, so the call that exists to fill
   the cache before the first token built nothing, and the first list appeared at
   token 32.
2. `rank_targets` dropped every expert whose `profile_score < 2.0`. The profile
   decays every 2 tokens by 0.85, so the steady-state score of an expert routed
   once per token is 12.8, but one routed once every 10 tokens is ~1.3 and the
   average expert (8 of 256 per layer per token) is ~0.2-0.4. The gate kept a
   handful of experts per layer, all of which were already resident.

So the cache was filled only by demand misses, one exposed upload wait at a
time, and 900 of the 5960 slots were still empty after 250 tokens.

**Fix.** Build the first target list immediately (`n_rank == 0`), gate on
`score <= 0.0` instead of `< 2.0` (anything ever seen is worth a *free* slot; the
existing `prio > coldest` admission rule already refuses one that would displace
a hotter resident), and bound the background queue to
`PREFETCH_INFLIGHT_MAX = 2` jobs (queued or in flight, tracked as
`prefetch_out` in the uploader). The bound matters because every copy shares the
one copy stream: an unbounded queue would put a demand miss behind megabytes of
speculation.

**A/B, 250-token warm profile, alternating in one session:**

| case | before | after | delta |
|---|---|---|---|
| GPU0 | 84.50 / 82.03 / 83.33 | **94.43 / 91.90 / 93.99** | **+12%** |
| GPU1 | 34.83 / 34.88 / 34.91 | **41.87 / 41.84 / 41.78** | **+20%** |

Misses over the run: 2570 -> 2204 on GPU0 (97.0% hit, 251 evictions), 5169 ->
2476 on GPU1. nsys per-token `moe_wait` spin: GPU0 steady state 1.18 -> 0.76
ms/token, and the cache now warms in ~25 tokens instead of ~100 (was 16 ms/token
of spin at token 1, 31.5 ms at token 0 and 14 ms/token at token 10). GPU1 is
~2.5 ms/token of spin in steady state.

Cold case (no profile, 64 tokens): neutral, 74.0/75.0 -> 74.2/74.6 GPU0 and
26.9 -> 26.9 GPU1. With no profile `rank_targets` has nothing to rank, so the
change is a no-op there.

**Tried and rejected on measurement** (all neutral): rank refresh every 8 or 4
tokens instead of 32; in-flight cap 4 instead of 2; profile decay 0.95 / 0.99 /
1.0 instead of 0.85; pausing prefetch while demand jobs are outstanding (it
slows the fill as much as it shortens the demand wait).

**Where a demand miss spends its time** (`tests/nvidia_transfer.rs`, new):
standalone on GPU0 a job is 60 us of page-cache `pread` + 63 us of pinned copy
(32 GB/s read, 29 GB/s copy); on GPU1 the copy is 600 us (3.1 GB/s on the x2
link). Four concurrent workers see 1.9 MB preads at 10-20 GB/s each (host
page-cache copy bandwidth), which is the rest of the ~280 us in-model miss
latency. The trunk file stays page-cache resident (45 GB of page cache holds
trunk + engram mmap; disk reads during a run are zero).

Remaining transfer-path cost: ~0.8 ms/token exposed on GPU0 and ~2.5 ms/token on
GPU1. On GPU1 the 3.1 GB/s link moves ~10 GB over a 250-token run, i.e. 3.2 s of
the 6 s run, so what is left there is bytes, not latency.

## P13b: the hang was the per-token scratch allocation

**Symptom.** About one run in tens of a GPU decode ended with the session banner
and nothing else; `timeout` had to kill it. `nvidia-smi` showed the GPU pegged at
100% util and ~40 W (a spinning `moe_wait`), the four upload workers idle on
their condvar, the decode thread asleep in a futex (not spinning in `service`),
and the `cuda-resource-retirement` thread burning 100% of a core. It reproduced
with the pre-P13 build too, on both cards, in both the profile and cold paths.

**Diagnosis.** A throwaway watchdog thread drained the routing log every 2 s
while the process was stuck and showed: device stuck in a `moe_wait` at layer L,
host blocked inside `cuLaunchKernel` (it never got to service the miss), workers
idle, `cuMemAlloc_v2`/`cuMemFree_v2`/`cuStreamSynchronize` each occurring ~13 000
times in a 264-token run. `NvidiaBackend::forward` constructed a fresh
`forward::Forward` per call, and decode calls `forward(&[next])` once per token:
so every token allocated ~50 `DeviceBuffer::zeroed` scratch buffers, each
`cuMemAlloc` + memset + **`cuStreamSynchronize`** on the decode thread, and then
dropped them at the end of the call. Their frees are deferred to the
`cuda-resource-retirement` thread (`Allocation::drop` -> `cuMemFree_v2`, a
*synchronous* free that waits for the context to drain). That free could land
while the next token's device was sitting in `moe_wait` waiting for a demand
upload: the retirement thread spun inside the driver holding the context lock,
the decode thread's next `cuLaunchKernel` blocked on it, so nobody could post the
missing upload - deadlock until the `moe_wait` budget expired.

**Fix.** `Scratch` now lives in `NvSession` (`Option<forward::Scratch>`, taken by
`forward()` for the duration of the call and put back on both the success and
error paths). `Forward` borrows `&mut Scratch` instead of owning it. The session
allocates it once, before `resize_cache(0)` measures free VRAM, so the expert
cache accounting sees it.

**Measured** (same-session alternating A/B, `/tmp/inferram_pf` vs the fix):

| case | before | after | delta |
|---|---|---|---|
| GPU0 warm 250 | 93.54 / 89.46 / 91.07 | **97.19 / 96.98 / 97.42** | **+5.6%** |
| GPU0 cold 64 | 73.50 / 74.21 | **77.03 / 77.29** | **+4%** |
| GPU1 warm 250 | 41.89 / 41.82 / 41.84 | **42.83 / 42.81 / 41.62** | **+2%** |
| GPU1 cold 64 | 26.57 | **27.17** | **+2%** |

nsys runtime-API trace: `cuMemAlloc_v2` 13 364 -> 914 (load/session only),
`cuMemFree_v2` 13 364 -> 914, `cuStreamSynchronize` 13 364 -> 914,
`cuMemAllocHost_v2` 534 -> 36, `cuMemFreeHost` 535 -> 37.

**Hang soak.** New build: 160 warm 250-token runs (80 per card) and 80 cold
64-token runs (40 per card) with no failure. The old build reproduced the hang
within tens of runs (e.g. run 36 of a 60-run warm GPU0 soak, and twice in an
8-run cold GPU1 A/B).

Validation: `cargo fmt`, clippy `-D warnings` on default and `--features nvidia`,
98 lib tests, `nvidia_kernels` 16, `nvidia_load` 2, `nvidia_forward` 3,
`parity.sh` token-exact on GPU0 and GPU1.
