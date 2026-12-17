# Expert upload cost study and buffer pooling (NVIDIA backend, P5e)

## Scope as opened

P5d (CUDA graphs) was ruled out by profiling: median inter-kernel gap 0.6 us, so
launch overhead is negligible, and single-graph capture cannot span the per-layer
host sync the VRAM expert cache requires. P5e was therefore scoped to prefetch
expert weights so that the miss path stopped stalling the GPU. This plan records
the Step-0 measurement, which refuted the prefetch premise, and the change that
measurement did support.

## Findings

### 1. The measured stalls were host RAM pressure, not the code path

`NvWeights::load_expert` calls `GgufFile::tensor_data_range`, which is O(1)
bounds-checked arithmetic returning `&self.mmap[..]` - no copy, so it cannot
stall. The stall was the H2D DMA page-faulting non-resident mmap pages:

| per 1.81 MiB blob | ms | rate |
|---|---|---|
| H2D from mmap, pages cold (resident fraction 0.00) | 3.386 | 535 MiB/s |
| H2D from mmap, pages resident | 0.818 | 2215 MiB/s |
| stage mmap -> host Vec | 0.907 | 1998 MiB/s |
| H2D from resident host Vec | 0.783 | 2314 MiB/s |

3.39 ms matches the ~3 ms profile stalls. But after host RAM was freed, a full
decode run left `/proc/<pid>/io` `read_bytes` constant at 4096 - **zero disk
reads** - and throughput was unchanged (12.25 vs 12.21 tok/s). The warm profile
then showed **85% GPU busy** (not 51%), with only 168 stalls >1 ms totalling
621 ms over 120 tokens. The earlier idle was memory pressure, already gone.

Staging experts into a second host cache buys nothing: once pages are resident,
uploading from the mmap (0.818 ms) is as fast as from a copied Vec (0.783 ms),
and the copy itself costs 0.907 ms. Prefetch was not implemented.

### 2. GPU1's PCIe link is 2 lanes wide, so H2D is capped at ~3.2 GB/s

`nvidia-smi --query-gpu=pcie.link.width.current` reports 2 for GPU1 under load
(Gen 4 x2), 16 for GPU0. Bulk 64 MiB pinned transfers measure 3.17 GB/s on GPU1
against 35.1 GB/s on GPU0. At ~41 expert blobs/step x 1.81 MiB = 74 MB/step,
the copy stream needs ~23 ms of the ~77 ms step, and no software change makes
bytes cross a starved link faster. GPU clocks are not a factor: 2790 MHz SM,
8751 MHz memory, no throttle reasons active during decode.

Same binary, same weights: **24.96 tok/s on GPU0 vs 12.25 on GPU1**.

### 3. The actionable cost was per-upload allocation, not the transfer

`DeviceBuffer::from_host_async_unchecked` allocates a fresh buffer per tensor
(~120 allocations/token at this miss rate) and frees them on eviction.
Separating allocation from transfer, and pageable from pinned sources
(`tests/nvidia_h2d.rs`):

| per 1.81 MiB blob | GPU1 (x2) | GPU0 (x16) |
|---|---|---|
| pageable mmap + fresh alloc (old path) | 0.909 ms | 0.419 ms |
| pageable mmap + preallocated buffer | 0.645 ms | 0.118 ms |
| pinned + fresh alloc | 0.787 ms | 0.192 ms |
| pinned + preallocated buffer | 0.621 ms | 0.080 ms |
| bulk 64 MiB pinned (link ceiling) | 3.17 GB/s | 35.1 GB/s |

Removing the allocation is worth 0.26 ms/blob on GPU1 and 0.30 ms/blob on GPU0;
pinning adds almost nothing on the starved link. On GPU0 the allocation costs
more than the transfer itself, three times over.

## Change implemented

Recycle expert upload buffers instead of allocating per upload.

- `expert_cache.rs`: `LruCache::insert` and `set_capacity` return the evicted
  values (`Vec<V>`) instead of dropping them unseen, so the owner can recycle
  them. `remove`/`evict_lru` return the value. New unit test asserts evicted
  values come back.
- `weights.rs`: `BlobPool`, free lists bucketed by byte length (expert tensor
  sizes take only a handful of distinct values), bounded by `POOL_PER_LEN` = 12
  per length and `POOL_MAX_BYTES` = 64 MiB so the reserve cannot grow.
  `take_buf` reuses a buffer or allocates one on the copy stream
  (`DeviceBuffer::uninitialized_async`); `load_expert` fills it with
  `copy_from_host_async_unchecked`; `recycle` returns evicted blobs whose
  `Arc::try_unwrap` succeeds (cache held the last host reference).
- Reuse ordering: the expert pointer table hands raw device pointers to kernels
  queued on the compute stream, so an eviction is not a use barrier. Each
  pooled buffer carries an event recorded on the compute stream at recycle time
  (one per batch), and the copy stream waits on it before the buffer is
  refilled. Copies themselves need no extra ordering - reuse is FIFO on the
  copy stream.
- `PoolStats` (reuses / allocs / drops / held bytes) exposed via
  `NvWeights::pool_stats`, asserted in `tests/nvidia_load.rs`.
- `tests/nvidia_h2d.rs` (new, env-gated): the upload-cost study above, plus a
  `/proc/self/pagemap` residency probe used to separate cold-mmap from
  resident-mmap transfers.

## Results

| | GPU1 (4060 Ti, x2) | GPU0 (5070 Ti, x16) |
|---|---|---|
| before | 12.23 tok/s | 25.34 tok/s |
| after | **12.92 tok/s** (+5.8%) | **27.61 tok/s** (+9.0%) |
| long run (311 tokens) | 16.86 -> 17.1 tok/s | - |

Alternating A/B on the same binaries (3 pairs) to cancel page-cache drift:
GPU1 base 12.22/12.23/12.23 vs pool 12.91/11.94/12.90; GPU0 base
25.34/24.48/25.38 vs pool 27.33/27.90/26.85. Run-to-run variance also dropped
(12.91/12.92/12.94 vs the 9.15-10.86 spread seen before pooling), consistent
with removing allocator churn from the critical path.

Pool effectiveness under eviction pressure (`nvidia_load`, 48 blobs through a
20 MiB cache): 120 reuses, 36 allocs, 0 refused, 2 MiB held - i.e. 83% of
uploads avoided a fresh allocation.

## Validation

- `cargo fmt --check`; `cargo clippy --all-targets --release -- -D warnings`
  and the same with `--features nvidia`: clean.
- `cargo test --release --lib`: 82 passed.
- `CUDA_VISIBLE_DEVICES=1 INFERRAM_NVIDIA_TEST=1 cargo test --release
  --features nvidia --test nvidia_forward --test nvidia_load --test
  nvidia_kernels`: lockstep 13 steps token-exact, max|dlogit| 1e-4; 9 kernel
  tests pass; load test asserts pool recycling.
- `BACKEND=nvidia scripts/parity.sh` on GPU1 and GPU0: all cases token-exact
  vs goldens (longctx16k still skipped - GPU QSA is beyond this phase).
- 400-token stress run to completion, clean exit, VRAM back to baseline.

## Follow-ups

1. **Cut H2D bytes, not latency.** On a 2-lane link the cache hit rate is the
   only lever: 74 MB/step of misses costs ~23 ms/step of transfer. Options:
   shrink `resident_bytes` (2775 MiB) to widen the cache, admission policies
   better than plain LRU, or a smaller on-VRAM expert representation.
2. **Kernel efficiency is now the main GPU1 cost.** Warm steady state is 47
   ms/step of kernel time against a ~10 ms bandwidth floor: `q8_gemv` 31
   ms/step (66%), `moe_down_q5k` running at roughly 15% of peak bandwidth and
   `moe_gateup_silu_q4k` near 40%. Load width is not the issue (P5c dead end);
   look at occupancy and the small-row shapes that dominate the launch count.
3. **MTP / speculative decoding** - the multiplier toward Strata's rates.
4. Long-context QSA beyond 2051 cells, prefill batching, and native sm_120
   codegen (the sm_89 PTX currently JITs and runs on Blackwell at 27.6 tok/s).
5. Operational note: `cargo test --release` without `--features nvidia`
   overwrites `target/release/inferram` with a CPU-only binary, which makes
   `BACKEND=nvidia scripts/parity.sh` report empty generations. Rebuild with
   the feature after any default-feature test run.