# Expert residency: usage profile, ranked eviction, background prefill (P6)

## Goal

Follow-up to P5e (`expert-upload-pooling-plan.md`). P5e established that the
expert miss path costs ~0.65 ms per blob on GPU1's 2-lane PCIe link and that the
compute stream waits on every demand upload. P6 was scoped to lower the miss
count by making residency profile-ranked instead of recency-ranked, and to
overlap the remaining uploads with compute.

## Step 0: what the misses actually are (measured, and it reshaped the plan)

`INFERRAM_STATS=1` on `generate` (GPU1, Unsloth UD-Q4_K_M, 6478-slot cache):

| workload | lookups | hits | misses | evictions | distinct experts used |
|---|---|---|---|---|---|
| 64-token bench prompt | 21,760 | 82.8% | 3,748 | **0** | 3,748 |
| 311-token story run | 104,320 | 94.9% | 5,307 | **0** | 5,307 |

Two facts follow. First, **misses equal distinct experts**: every miss is a
first touch, and the working set (5,307 of 10,240 experts) fits the cache
(6,478 slots) with room to spare - the profile's own coverage report reads
`1.000 at that size`, i.e. a perfect oracle on *this* workload could only remove
the first-touch cost, not steady-state misses. Second, **evictions are zero**, so
recency-vs-frequency ranking has nothing to decide. That is why the end-to-end
gain is small (below), and why the policy work has to be justified on the
overflow case instead.

## What was built

1. `src/backend/nvidia/profile.rs` - `ExpertProfile`: per-`(layer, expert)`
   routing counts with multiplicative decay every `period` tokens (defaults
   every 2 tokens at 0.85, following Strata's mid-coverage cache which adapts
   every-4/every-2 with decay 0.70-0.92). Provides `ranked(layer)` (score desc,
   id asc, so a profile always yields the same resident set), `coverage(layer,
   slots)` / `mean_coverage` (the hit fraction a ranked cache of that size would
   have achieved - the number the sizing decisions are read from), and a
   `to_bytes` / `from_bytes` file format (`INFEPRO1` + geometry, geometry
   mismatch refused). Pure host code, 4 unit tests.
2. `expert_cache.rs` - eviction is now priority-qualified: entries are keyed in
   the eviction order set by `(priority, tick, key)`, so the coldest-by-frequency
   entry goes first and recency only breaks ties. Equal priorities reproduce
   plain LRU exactly. New `admits(size, prio)` answers "would this entry survive
   an insert" - checked *before* uploading, so a doomed expert is not paid for
   twice. `get` takes the current priority so a hot entry is not aged out.
3. `weights.rs` - background prefill. `rank_targets()` walks the ranking and
   interleaves by rank (rank 0 of every layer, then rank 1, ...) up to
   `capacity / n_layer` per layer, skipping anything with a score below 2 uses
   and skipping entirely when nothing is known yet (a cold start must not spend
   the link guessing). `service_prefetch(budget)` publishes completed uploads,
   refills the target list when it drains, then issues up to `budget` bytes of
   new ones.
4. **The correctness crux**: a prefetch must never make the compute stream wait,
   otherwise it just moves the stall. So `upload_expert` (no ordering) is split
   out from `load_expert` (demand path, records an event and waits on it), and a
   prefilled blob is inserted into the cache only after `CudaEvent::query()`
   reports its copy complete. A cache hit therefore always names bytes whose
   transfer already finished, and no cross-stream event is needed on the hit
   path. The demand path keeps its explicit `copy_stream.record_event` +
   `gpu.stream.wait`, which is mandatory because the fused expert kernels launch
   via raw `cuLaunchKernel` and bypass cuda-core's lease tracking.
5. Wiring: `moe_step` records the token's selection into the profile and calls
   `service_prefetch(4 MiB)` (about 2 blobs) in the window right before it
   blocks on `sel_event.synchronize()`; `forward_token` closes the token so the
   decay window slides; `shrink_cache_for_session` drops in-flight prefetches
   (they were sized against the old budget). `Backend::stats_lines` reports
   cache, pool and profile numbers under `INFERRAM_STATS=1`. New flags
   `--expert-profile FILE` (load at open, save after `generate`; portable across
   cards since it holds only routing statistics) and `--expert-prefill on|off`.

## Results

| | before (P5e, `fe8d51c (hash moved in a rebase)`) | after |
|---|---|---|
| 311-token story run, GPU1 | 17.0 tok/s (16.97, 17.07) | **17.17** (17.17, 17.17) |
| 64-token bench, GPU1 | 12.91 / 12.93 / 12.93 | 12.91 / 12.91 / 12.94 (neutral) |
| misses per 311-token run, loaded profile | 5,307 | 4,859 (-8.4%) |
| hit rate, same run | 94.9% | 95.3% |

Honest reading: **end-to-end this is roughly +1% on long decode and neutral on
the 64-token bench**, exactly as Step 0 predicted - on a workload with zero
evictions there is no steady-state miss to remove, and first-touch bytes cannot
be predicted on the run that discovers them.

The eviction policy is validated where it does matter. A synthetic overflow test
(`ranked_eviction_beats_recency_when_the_working_set_overflows`: 19,200 lookups,
Zipf-like routing over 1,024 experts, cache holding 20% of them) gives
**ranked 53.9% vs LRU 45.8% hit rate - 44% fewer misses**. That is the
long-session / multi-user / smaller-card case, which this benchmark workload
never reaches but a server will.

Kept because: it is parity-safe by construction (residency cannot change
results - verified token-exact on both GPUs), it is the prerequisite structure
for CUDA graphs (no host work inside a captured segment), and the overflow
benefit is measured. The prefill budget stays modest on purpose; on a 2-lane
link the profile set and the demand path compete for the same 3.2 GB/s.

## Also corrected: where P5e's +5.8% came from

P5e was attributed to recycling upload buffers, but this run shows
`reuses 0, evictions 0` on the bench prompt while the +5.8% reproduces across
sessions (today: 12.27/12.30 vs 12.92/12.90/12.93). The win is from the
allocation *call*, not the free list: `DeviceBuffer::uninitialized_async` issues
a stream-ordered `cuMallocAsync` on the copy stream, whereas
`from_host_async_unchecked` allocated through the synchronous path. The pool
container earns its keep only when the cache overflows. Follow-up: use
`uninitialized_async` for the other per-request allocations too (session buffers).

## Measurement discipline note

An earlier long-run measurement on the pre-P6 binary read 12.04 tok/s and the
same command after P6 read 17.17 - a 42% swing with *identical* miss counts.
System state (page cache, other GPU work) dominates single runs here. Every
number above comes from alternating A/B between two binaries in one session.

## Validation

- `cargo fmt --check`; clippy `-D warnings` clean on default and `--features nvidia`.
- `cargo test --release --lib`: 89 passed, 1 ignored (profile round-trip/decay/coverage,
  cache priority + scan-resistance + overflow comparison).
- `CUDA_VISIBLE_DEVICES=1 INFERRAM_NVIDIA_TEST=1 cargo test --release --features
  nvidia --test nvidia_forward --test nvidia_load --test nvidia_kernels`:
  lockstep 13 steps token-exact vs CPU, 9 kernel tests, load/cache accounting.
- `BACKEND=nvidia scripts/parity.sh`: token-exact on GPU1 **and** GPU0.
- Profile written on GPU1 loads and drives prefill on GPU0
  (`nvidia: expert profile loaded from ...`).

## Follow-ups

1. **Kernel efficiency (P7) - the actual bottleneck.** GPU1 decode is ~47
   ms/step of kernel time against a ~10 ms bandwidth floor; `q8_gemv` is 66% of
   it. The lane-to-address mapping in the gemv kernels (`q8_gemv`: one warp per
   row, adjacent lanes 34 B apart, activations striding 1024 B) is the suspected
   cause, which also explains why P5c's load-widening regressed.
2. Prefill for the server path: `persist` runs after `generate`; a long-lived
   server should save on shutdown (or periodically) so later sessions start warm.
3. Revisit CUDA graphs now that residency is not decided inside the layer - that
   was the stated blocker in P5d.
4. Adaptive prefetch budget from measured link throughput, as Strata's tiered
   cache does (it switches to an asynchronous tier when its swaps stall tokens).