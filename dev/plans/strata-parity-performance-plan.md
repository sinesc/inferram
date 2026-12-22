# Strata-parity performance plan (Qwen4-35B-A3B, 16 GiB GPU)

Status: implementation plan. Bit-exact results are explicitly not a goal.
Numeric validation uses tolerances, KL/quality checks, and benchmark task gates.

## Target hardware and baseline

Reference configuration and target numbers are the Strata 512K run on GPU0
(RTX 5070 Ti, 16 GiB, SM 120):

| Metric | Strata target | Inferram baseline (`32b4b95`) |
|---|---:|---:|
| 4K prefill | 5.8k tok/s (690 ms) | ~1.6-1.9k tok/s warm; cold first prompt ~0.4k tok/s |
| 16K prefill | 7.1k tok/s | ~2k tok/s |
| 32K prefill | 6.9k tok/s | ~2k tok/s |
| 477K prefill | 4.7k tok/s | host KV works, QSA/host KV path slow |
| Decode, spec 3 | 199-235 tok/s | ~60-80 tok/s natural text |
| Verify window, 4 rows | ~11 ms warm | ~30-40 ms |
| Decode expert-cache hit | 91-97% | 60.7% short prompt; 7.9% over 4K prompt |
| Cache slots/layer | ~125 | 131-139 |

The dominant measured problems:

1. Prefill destroys the profile cache and stages ~48-51 GiB for a 4K prompt
   across eight 512-token chunks; Strata streams ~10.3 GiB in one 4096 chunk and
   preserves its hot profile slots.
2. There is no persistent host expert arena. Expert reads use per-miss `pread`
   + pinned staging; a cold first 4K prompt took 10.3 s vs 2.6 s warm.
3. Verify dense and routed MoE run on SIMT kernels (`q8_gemv_multi2`,
   `moe_gateup_grouped`/`moe_down_grouped`); Strata runs int8 Tensor Core
   kernels for N=2..16 windows with shared activation quantization.
4. Prefill MoE uses a 32-token tile at 512-2048 tokens; average routed rows per
   expert is 16-64, and weight passes are repeated every chunk. GDN (no GPU
   tensor-core WY), QSA selection (score D2H + host top-k), and attention are
   all well behind Strata's fused kernels.
5. Long-context verify uses host QSA selection between captured segments and
   scales with `bt * context / ratio` D2H traffic.
6. Speculation uses the full vocabulary draft head, MTP only, and no adaptive
   draft count/lookup drafting.

## Numeric and validation policy

Bit-exactness with the previous SIMT/CPU paths is not required. New kernels may
use int8 Tensor Cores, packed layouts, BF16/FP16 intermediate math, and CPU
experts.

Keep these gates:

- Numeric quality: on the canonical prompt suite (chat, code, JSON/tool call,
  4K/32K/477K needle), teacher-forced logits against the current reference stay
  within `rms_rel <= 0.20`; target argmax agreement >= 90% on short prompts;
  task outputs (needle answer, valid JSON/tool call, non-degenerate text) pass.
- A build is deterministic for fixed prompt/seed, but different kernels do not
  have to match each other byte-for-byte.
- Replace byte-exact speculative/plain equality tests with quality and
  rollback tests:
  - `tests/nvidia_spec.rs` checks target verify logits against plain logits with
    `rms_rel <= 0.20`, >= 90% top-1 agreement on a fixed prompt, determinism of
    repeated runs, valid continuation/needle outputs, and that commit/rollback
    leaves session state consistent (prefix reuse vs fresh with the same
    tolerance).
  - GPU parity tests compare logits/tokens with tolerance; exact golden checks
    remain only for non-numeric components (tokenizer, sampler ordering, tool
    call structure, server protocol).
- Keep safety checks exact: bounds, graph capture/replay state transitions,
  prefix-cache end position, no CUDA errors, `compute-sanitizer` memcheck on the
  kernel suite.
- Each phase edits `dev/scripts/parity.sh` / tests as needed in the same commit
  as the kernel change; do not leave assertions that require old arithmetic.

New debug-only env knobs go in `dev/doc/env-vars.md`; user-facing options go in
`doc/cli-arguments.md`.

## Phase 0 - Baseline harness and relaxed tests

Deliverables:

- Add `dev/scripts/bench_strata_targets.sh` (or extend the existing bench
  harness) that reports:
  - prefill tok/s and phase breakdown at 4K/16K/32K/477K,
  - chat/harness decode tok/s (spec3 and spec0), acceptance/round, draft/verify/
    commit ms, expert-cache hit rate, cache slots/layer, staged bytes, GPU0
    device info.
- Make all existing numeric GPU tests tolerance-based as described above.
- Record the current reference logits/needle baseline used for quality gates.

Exit gate: the benchmark and quality suite run from one command and all tests
pass with tolerance checks.

## Phase 1 - Expert arena, profile-preserving cache policy, transfer

Goal: stop trashing the profile cache and remove the cold-disk cliff. This is
the largest single lever for both prefill and decode.

### 1.1 Persistent host expert arena

Add a `HostArena` loaded at model open (when it fits host RAM):

```rust
pub struct PartSpan { pub off: usize, pub len: usize }

pub struct HostArena {
    // Stable pinned/registered allocation holding every expert part.
    buf: PinnedHostBuffer<u8>,
    spans: Vec<[PartSpan; 3]>, // indexed layer * n_expert + expert
}

impl HostArena {
    pub fn src(&self, idx: usize, part: usize) -> (*const u8, usize) {
        let s = self.spans[idx][part];
        unsafe { (self.buf.as_ptr().add(s.off), s.len) }
    }
}
```

- Allocate one stable pinned allocation (try `cudaHostRegister` on a roomy
  allocation / `cuMemHostAlloc`; fall back to pageable host memory if pinning
  fails). Load the three expert tensors for every `(layer, expert)` into it at
  model open, using parallel file reads and validating offsets/sizes against the
  existing expert geometry.
- Host RAM preflight: enable when `expert_bytes <= MemAvailable - 4 GiB`
  (reuse the session preflight helper); add CLI option
  `--expert-host-arena auto|off` (default `auto`) and document it in
  `doc/cli-arguments.md`.
- Change `uploader::Job` to carry pinned source pointers/lengths from the arena
  instead of file offsets; keep the file-backed path as fallback:

```rust
pub struct Job {
    pub key: (u32, u32),
    pub src: [(*const u8, usize); 3],
    pub dst: [u64; 3],
    pub entry: u64,
    pub doorbell: u64,
    pub urgent: bool,
}
```

Workers perform only pinned `memcpy_htod_async` on `copy_stream` (plus slot
entry/doorbell writes), no `pread`. Keep `WORKERS` tunable and measure 4 vs 8
with the arena; combine wave posts so one layer wave issues all its copies
together.

Stats: add arena bytes/load time, host-arena hit vs file fallback, and copy
bytes/time. Log the cold-start load time once at open.

### 1.2 Protected profile slots plus prompt scratch slots

Partition each layer's slots into a protected profile prefix and a scratch
tail. Protected slots are never evicted by prompt or decode activity; prompt
streams experts through the scratch tail only.

- At session creation, read the loaded profile ranking per layer. With `slots`
  cache entries and `n_used` routes:
  - `scratch = (slots / 4).clamp(16, 40).max(n_used)`, capped so at least
    `n_used + 8` slots remain protected when possible;
  - `protected = slots.saturating_sub(scratch)`;
  - protected ids are the top `protected` ranked experts of that layer.
- Extend the LRU eviction/insertion path with a predicate; `post_expert` may
  only evict unprotected entries (except explicit cache resize, which clears
  protection). Prompt wave pinning uses the scratch capacity:
  `layer_batch_slots_scratch = scratch - n_used`.
- Fill the cache synchronously before serving: add
  `NvWeights::warm_up_blocking()` that queues profile targets, waits for upload
  events/publishes them, and repeats until all slots are filled or a timeout
  expires. Call it once in `NvidiaBackend::new_session` after the cache is
  allocated. With the host arena this should be ~0.2-0.5 s, matching Strata.
- After a prompt, background prefetch refills only scratch slots with the next
  profile ranks (never protected); stats report protected/scratch resident and
  hits separately.

Snippet of the policy decision:

```rust
// LayerCache
protected: HashSet<u32>, // top-ranked profile ids, never evicted
// post_expert eviction choice:
let victim = l.lru.coldest_unprotected_except(&pins.ids[..pins.n],
                                               &wave,
                                               &l.protected);
if urgent {
    victim.ok_or_else(|| ModelError("no evictable scratch slot".into()))?
} else { /* admission priority check against victim */ }
```

### 1.3 Transfer/overlap measurement and cleanup

- Verify prefill upload waves use all scratch slots without evicting protected
  entries; remove now-unneeded background prefetch during active prompt waves.
- Measure effective pinned copy throughput (target >= 30 GB/s on GPU0 x16,
  close to the raw `cuMemcpyHtoDAsync` probe), prompt staged bytes, and wait time.
- Update `NvWeights::stats_lines` with arena/cache-policy counters.

Exit gates (4K real prompt, profile loaded):

- 4K prompt staged bytes drop to <= ~15 GiB (same-order as Strata's 10.3 GiB)
  and upload waits <= 150 ms when chunking is raised in Phase 2; after Phase 1
  alone, no more than ~1/3 of the current wait.
- Cold-first-prompt vs warm time differs by <= 20% (no page-cache cliff).
- After the 4K prompt, decode cache hit rate >= 90%, protected slots 100%
  resident, and verify expert upload wait <= 2 ms/window.
- Short-prompt decode hit rate >= 85%.

Validation: tracked cache/stats tests; memory-mapped and pinned paths produce
the same logits within tolerance; `compute-sanitizer` on upload/kernel tests;
no regression in prompt output quality.

### Phase 1 implementation follow-up (shipped)

- `src/backend/nvidia/arena.rs`: `HostArena` loads all expert parts into one
  stable allocation at model open (parallel contiguous reads, 18.8 GiB for
  this artifact). `cuMemHostRegister_v2` is resolved via `libloading` (the
  bindings crate does not shim it); on failure the buffer stays pageable and
  copies still work. Preflight: `expert_bytes <= MemAvailable - headroom`
  with headroom 4 GiB (`INFERRAM_ARENA_HEADROOM_MIB` debug override).
  CLI `--expert-host-arena auto|off` (default auto).
- `uploader::Job` carries per-part source pointers (`src`), lengths, and file
  offsets; a nonzero `src` means a direct pinned copy with no pread and no
  staging slot. File path retained as fallback; workers that cannot allocate
  pinned staging still serve arena jobs. `INFERRAM_UPLOAD_WORKERS` (default
  4) A/Bs the worker count.
- Protected/scratch partition per layer: `prot_n` is the number of actual
  top-ranked profile ids (capped by the plan's scratch formula), slots
  `1..=prot_n` are physically reserved for them, and eviction pools are
  separate (`evict_coldest_unprotected` / `evict_coldest_protected`).
  `warm_up_blocking` fills the cache synchronously at session creation;
  `set_slot_capacity` clears protection (explicit resize).
  `layer_batch_slots` reports scratch capacity so prompt waves only pin
  scratch experts.
- Stats: arena line (bytes, pinned, load ms, jobs arena/file, copied MiB),
  policy line (protected/scratch slots and residency, per-pool hits/misses).

Measured on GPU1 (RTX 4060 Ti, narrower link than the GPU0 target):

- Arena load 32 s cold / 8 s warm; warm-up after a loaded profile filled
  2986/2986 protected slots in ~2 s.
- 4417-token prompt: staged bytes ~4.7 GiB (baseline 48-51 GiB), expert
  upload waits 56.7 ms total across 9 chunks (baseline dominated by multi-
  second waits), protected 100% resident during the prompt.
- Short-prompt decode with profile + arena: 100% hit rate, 0 file jobs.
- Greedy outputs byte-identical between arena-on and arena-off runs.
- `nvidia_prefill`, `nvidia_forward` (8 tests incl. lockstep vs CPU and
  tiny-cache eviction), `nvidia_spec` pass.
- Upload workers A/B (`INFERRAM_UPLOAD_WORKERS` 4 vs 8): warm-up identical
  (3.07 s) on this link, so the default stays 4; a GPU0 x16 measurement
  should revisit this.
- `compute-sanitizer --tool memcheck` reports "potentially made before
  memory is allocated" reads inside the expert slabs. These are pre-existing
  false positives of the P10d design (slabs are allocated on `copy_stream`
  via the stream-ordered allocator and ordered against compute kernels by
  the doorbell/entry publication, which memcheck cannot see). The baseline
  commit reports the identical error class and count under the same test;
  Phase 1 introduced no new sanitizer errors. A memcheck-clean run would
  require allocating the slabs synchronously or inserting redundant event
  fences - not planned.

## Phase 2 - Prompt path parity

Goal: 4K >= 5.5k tok/s, 16K/32K >= 6.0k tok/s, with the prompt path no longer
dominated by MoE weight passes, GDN, or QSA host round-trips.

### 2.1 Chunk size and scratch policy

- Set `DEFAULT_PREFILL_BATCH` to 2048 and use 4096 in `scripts/run.sh` and the
  benchmark config; keep `MAX_PREFILL_BATCH = 4096`. Document the memory /
  cache-slot tradeoff in `doc/cli-arguments.md`.
- Account for prefill scratch in session sizing before choosing cache slots;
  with protected profile slots, the reduced slot count at 4096 is acceptable.
- Do not reintroduce a cold prefill path: every chunk must use the Phase 1
  protected/scratch policy and host arena.

### 2.2 Device MoE planning and larger TC tiles

Replace host `sel` D2H + sort + pinned tile packing with device planning for
the normal (non-CPU-share) prompt path:

1. `moe_count_experts_256(sel, counts, n_entries)`: block/atomic count.
2. `moe_prefix_experts_256(counts, offsets, meta, n_tiles)` and
   `moe_scatter_order(sel, offsets, cursor, order)`.
3. `moe_make_tiles_width(order, offsets, tiles, meta, n_experts, tile_width)`:
   writes fixed-width `tile_width` tiles; unused slots `u32::MAX`; `meta[0]`
   holds total tiles. Fixed grid bound:
   `max_tiles = min(n_entries, n_experts + n_entries.div_ceil(tile_width))`.

Generalize the int8 TC grouped MoE kernel to tile widths 32/64/128 without
increasing per-thread accumulators. Keep 8 warps and constant output work per
block by reducing weight rows per block as the token tile grows:

```rust
// const TT literal per wrapper: 32, 64, 128
const RPB: usize = 2048 / TT; // 64, 32, 16 weight rows per block
const WM: usize = RPB / 16;   // warp groups over weight rows: 4, 2, 1
const WN: usize = 8 / WM;     // warp groups over token slots: 2, 4, 8
// Each warp handles 16 weight rows x 16 token columns (two n8 MMAs),
// identical register budget to the current TT=32 kernel.
```

- Decode helper parameterizes threads per row as `256 / RPB`; shared weight
  tile and activation layout are indexed from `(row, k_block)`.
- Instantiations: `moe_gateup_silu_tc64`, `moe_down_tc64`,
  `moe_gateup_silu_tc128`, `moe_down_tc128` (plus existing tc32 fallback for
  small chunks).
- Tile-width rule per layer: `avg = bt * n_used / n_expert`.
  Use 128 when `avg >= 112`, 64 when `avg >= 24`, else 32. This matches
  Strata's 64/128-row tile evidence and keeps 4K chunks at TT128, 2K at TT64.
- Config/no-profile test batches keep the same kernels; `tiles`/`order` buffers
  are allocated in `PrefillScratch` using the fixed-grid bound.
- Keep CPU share path only when enabled for short chunks; it can still request
  `sel` D2H asynchronously, but the non-CPU-share path must not sync on `sel`.
- Gateup/down remain separate launches initially. Add fusion of
  `quant_act_tiles` into the gateup epilogue only if profiling shows >0.5 ms
  per chunk after TT64/128.

### 2.3 GPU GDN WY recurrence

Implement the chunked WY form on GPU for batched prefill. Use BF16/FP16 MMA
where useful; exactness is not required.

- Keep existing conv/silu/l2norm/beta-alpha front end (already batched).
- Add prep kernel per `(layer, k_head, subchunk)` computing `KK = K K^T`,
  `QK = Q K^T`, decay-weighted `A`, and `T = (I + A)^{-1}` (unit lower
  triangular, C=32 or 64).
- Add scan kernel per `(layer, v_head)` walking subchunks C at a time:
  `SK = S0 K^T`, `Y = beta (v - exp(c) SK)`, `D = T Y`,
  `O = exp(c) S0 Q^T + P D`, and
  `Sout = exp(sigma) S0 + sum_t exp(sigma-c_t) k_t D_t`.
  Use tensor-core matmuls for `S0 K^T`, `T Y`, `P D`, and state update; state
  stays in shared/register tiles per v-head.
- Parallelize prep across subchunks/heads; scan is parallel across 32 v-heads
  and state dimensions, serial only over subchunks.
- A correctness subchunk of C=1 must reduce to the existing recurrence; accept
  small f32 differences from the WY summation order.

Target: GDN phase <= 90 ms for a 4096-token chunk (currently ~410 ms at 4096 /
~134 ms at 1024), reducing to <= 60 ms after tuning.

### 2.4 Device QSA selection and faster prompt attention

Implement device-side QSA top-k on block scores (single CTA per query for this
phase):

- Keep QSA block scoring on device. Replace host selection and score D2H with
  `qsa_select_blocks_dev(scores, nb, width, ratio, tail_bias, blocks, meta)`:
  - Convert f32 score to ordered u32 key; single-pass 8-bit radix select with
    shared 256-bin histogram, selecting top `K_full = width / ratio` full
    blocks plus the always-included partial tail block if present;
  - Sort selected block ids ascending in shared memory (bitonic over <= 1024
    entries);
  - Write selected block ids and `meta = [n_blocks, tail_start, tail_end]` on
    device. Cell-level ordering may be approximate; quality gates cover recall.
- For `nb <= 67584` blocks (up to ~270K tokens), cache the query's block scores
  in a per-thread register array (up to 66 blocks per thread at 1024 threads)
  for a single DRAM read per block, following the Strata radix design.
- Do not allocate an expanded `cells` matrix for prefill. Update sparse
  attention kernels to consume selected block ids plus tail meta and expand
  cells inside the CTA/shared state.
- Add TC prompt attention paths:
  - device-fp16 `attend_batch_tc` already uses f16 MMA; add multi-query tile
    reuse so each K/V tile loaded into shared is multiplied against several
    query rows (query tile 4 or 8 per head);
  - host-backed int8 KV: add `attend_batch_tc_host` that loads int8 K/V rows
    from ring/stage/host into shared and dequantizes per 64-group scale inside
    the MMA pipeline, rather than the current scalar/int8 fallback.
- QSA selection must become part of the prompt/eager path without any per-layer
  host synchronization; profile `attn` phase separately from QSA.

Target: attention + QSA <= 110 ms for a 4096-token chunk at 4K context
(profile baseline was ~460 ms combined at 4096; ~140 ms attention at 1024 plus
QSA host cost).

Shipped: `qsa_select_batch` (phase 2.4 first step, prefill path). One CTA per
token sorts a padded `(score_key, block_id)` u64 array in shared memory (bitonic
over `next_pow2(nb)`, up to 4096 keys = 32 KiB) with the reference's `+1e9`
partial-tail bias, expands the winning blocks into ascending cell ids with a
warp-prefix-sum pass over blocks, and writes `cells_rows`/`cell_counts` directly
on device. Identity prefixes (`n_cached <= width`) and ties match the CPU
selector; a kernel test checks all regimes plus max 4096-key rows. Prefill no
longer does score D2H, host top-k, or cells H2D and the attention dispatch runs
asynchronously with no per-layer sync. When `INFERRAM_STATS=1`,
`INFERRAM_QSA_DUMP` is set, or stride > 4096, the old host path is used (debug
parity/traces). GPU0 4K prompt: attn+QSA 179 -> 140 ms, profile total
1035 -> 1000 ms, greedy ids identical to the host path; nsys shows
`qsa_select_batch` ~0.24 ms/layer, `indexer_score_batch` ~0.42 ms/layer,
`attend_batch_tc` ~93 ms (10 layers). Still open in 2.4: multi-query attention
tile reuse, block-id sparse cells (no expanded matrix), int8 host KV attention
TC path.

### 2.5 Dense prompt fusions

- Fuse HC down+inject+silu and gate/up+silu where still separate.
- Keep BF16 cuBLAS dense GEMMs; ensure the first-chunk JIT/warmup cost is paid
  before the first timed prompt (warm at session creation or open, matching
  Strata's warmed GEMM libraries).
- PLE: keep direct/sparse table reads, prefetch/gather the next PLE tile on the
  host while the current tile runs, and use an async copy stream so PLE gather
  overlaps projection kernels.

Exit gates (GPU0, real prompts, profile loaded, chunk 4096):

- 4K prefill >= 5.5k tok/s (total <= 745 ms), 16K and 32K >= 6.0k tok/s.
- Chunk 4096 profile: MoE <= 300 ms, GDN <= 90 ms, attention+QSA <= 110 ms,
  other dense <= 100 ms, upload wait <= 150 ms (or fully hidden).
- Quality gates pass on 4K/16K/32K prompts and needle test.

### Phase 2 implementation follow-up (2.1 + 2.2 + 2.3 shipped)

2.1 chunk size:

- `DEFAULT_PREFILL_BATCH = 2048`, `MAX_PREFILL_BATCH = 4096`;
  `scripts/run.sh` selects 4096. Documented in `doc/cli-arguments.md` with
  the ~409 KiB/token scratch tradeoff. Session preflight already counts the
  scratch, so the cache shrinks automatically (GPU0 ctx 32768: 142 slots/layer
  at B=512, 132 at B=2048, 121 at B=4096).

2.2 device MoE planning + wide TC tiles:

- New kernels: `moe_count_experts_256` (1-block global histogram),
  `moe_prefix_experts_256`, `moe_scatter_order`, `moe_make_tiles_width`
  (expert permutation input: host puts resident experts first so every
  fully-resident wave is one contiguous launch and missing experts follow),
  `moe_gateup_silu_tc64/tc128` and `moe_down_tc64/tc128` (same 16-row x
  16-column warp work as tc32: RPB=32/TT64 with 2 K blocks per shared
  iteration, RPB=16/TT128 with 4; 32-word swizzled shared tiles; no spills),
  and `quant_act_tiles` takes a tile-width parameter.
- The non-CPU-share TC path (`bt >= 32`, `INFERRAM_MOE_CPU_SHARE` auto is off
  on x16 links) no longer does a full `sel` D2H: it launches the planner,
  copies back only the 256-entry histogram (1 KiB) overlapped with the
  shared-expert GEMMs, feeds the profile from the histogram, and computes
  wave tile ranges from the counts. The CPU-share host path is kept for
  short chunks (`bt <= 512`) where it applies.
- `moe_gateup_silu_tc128` and `moe_down_tc128` cooperatively stage each K
  step's quantized activations and scales into shared memory with the weight
  decode (one barrier), removing dependent global loads from the MMA loop;
  this cut gateup tc128 from 119 to 80 registers (3 blocks/SM) and ~10% of
  MoE time. `INFERRAM_MOE_TILE_WIDTH` is a debug A/B override.

Measured on GPU0 (RTX 5070 Ti, 4417-token prompt, `/tmp/prof_real2.bin`, 64
protected/scratch partition, `INFERRAM_MOE_CPU_SHARE=0`):

| run | B=512 | B=2048 | B=4096 |
|---|---:|---:|---:|
| forward tok/s (host-sel path before 2.2) | 2713-2893 | 3089 | 3083 |
| forward tok/s (device planner + wide tiles) | 2550 | 3013 | 3098 |
| MoE ms chunk 0 / later | 237 / 76-83 | 367 / 211 | 503 / 105 |

- 4K chunk profile with B=4096: ple 41, hcmix_a 149 (first-chunk cuBLAS
  warmup; later chunks 35), gdn 263, attn+QSA 181, hccomb 19, hcmix_f 70,
  moe 503, hccomb2 19. Gateup tc128 222 -> ~190 ms and down ~100 -> ~90 ms
  after staging (nsys before staging: tc128 gateup 222 ms, down 100 ms,
  quant_act_tiles 11 ms, moe_make_tiles_width 8 ms).
- Upload waits stay small (63 ms over 161 waves on the 4K chunk); protected
  slots stay 100% resident. Kernel correctness: planner + tc64/tc128 vs
  scalar differential tests pass (`rms_rel <= 5e-2`).
- Follow-up tuning on the same kernels (GPU0, 4K prompt): the int32 MMA
  accumulator now starts at the exact-float magic `0x4B400000` so each dot
  converts with one FADD instead of I2F, and scale products are factored
  (`p = sw*sx`, scaled activation sums staged in `SM`); activation staging
  uses two `U32x4` copies and weight shared stores are paired 64-bit writes.
  Registers dropped to 72 (gateup) / 64 (down); all 6 MoE kernel tests pass.
  MoE phase 450 -> 413 ms (gateup 152.7 -> 138.8 ms + down 121.5 -> 104.4 ms
  total across the two chunks).
- **Not yet at the Phase 2 exit gate**: 4K is ~3.1k tok/s vs 5.5k target.
  The 503 ms MoE (target <= 300) is still instruction-issue bound: each
  tc128 K step executes ~174 instructions around 4 MMA instructions for
  scale/min conversion and activation math, and at 4096 tokens the observed
  ~35 TFLOPS is ~8% of the 400 TFLOPS int8 MMA microbenchmark on this card.
  GDN (263 ms vs <= 90 target) and attention+QSA (181 vs <= 110) plus the
  2.5 dense fusions are also still open. Next Phase 2 work: cut the scale/
  min f32 instruction count (or move MoE to BF16 MMA, which the microbench
  puts at 102 TFLOPS and which needs no per-K-block rescale), GDN WY,
  device QSA selection, and dense warmup/fusions.

2.3 GPU GDN WY recurrence (partial: implemented, target not met yet):

- Two kernels added: `gdn_wy_prep_batch` (one block per sub-chunk x k-head:
  transposed K shared, KK/QK dot products, gamma cumsum, A/T=(I+A)^-1/P
  per v-head; T/P stored column-major for coalesced scan loads) and
  `gdn_wy_scan_batch` (one block per v-head x 16 value rows, C=32 sub-chunks
  in order; state tile in shared memory).
- The scan runs `S K^T`, `S Q^T` and the state update `WD^T K` on FP16
  m16n8k16 tensor cores (FP32 accumulate) with bank-conflict-free packed f16
  shared layouts; `T Y`, `P D` and the WY epilogue stay scalar f32 per
  sub-chunk. Chunk >= 32 and `INFERRAM_GDN_WY != 0` selects WY; shorter/verify
  windows keep the old recurrence (batch 7/16 tests remain bit-equal).
- `PrefillScratch` adds gamma/T/P buffers (~33 MiB at B=4096) and
  `batch_scratch_bytes` includes them. Precision: synthetic WY vs recurrence
  max out/state diff ~3e-5/1.4e-4 over C=32..64 (FP16 rounding); model
  `nvidia_prefill` batch=64 rms_rel 0.075 prompt / 0.098 decode-after
  (recurrence path: 0.068 / 0.085); gate threshold 0.2 unchanged.
- Measured GPU0 (4K prompt, B=4096): `gdn_wy_scan_batch` dropped from 166 ms
  (first scalar-shared version) to 85 ms total across the two chunks after
  moving the three matmuls to FP16 tensor cores; `gdn_wy_prep_batch` 18 ms;
  GDN phase 263 -> 237 ms. Still above the <=90 ms exit target: the remaining
  time is ~70 ms tensor-core scan, ~18 ms prep, ~26 ms conv/L2 and ~107 ms
  Q8 projections (the same BF16-cuBLAS dequant path as the dense mixers).
  Next levers: fuse prep into scan or widen C, and attack dense projection
  weight dequant/GEMM cost (Phase 2.5 + packed S8).

2.5 Dense warmup (shipped early; fusions still open):

- `PrefillScratch::new` calls `warm_cublas` at session creation for batches
  >= 512: runs each of the 12 distinct dense Q8-projection shapes (HC
  down/up/inject, GDN qkv/z/ba/out, attention q/k/v/o, shared expert
  gate/up/down) through `gemm_bf16` once using the already-zeroed scratch
  buffers as dummy operands and synchronizes. This pays cuBLAS's first-call
  kernel/workspace setup before the first timed prompt. First-chunk
  `hcmix_a` on GPU0 dropped from 139-143 ms to 70.3 ms (steady-state cost);
  4K prompt 3378 -> 3559 tok/s before the MoE vector tuning (3665 tok/s after).
- Cached BF16 activations (shipped): `PrefillScratch` has a reusable
  `act_bf16` buffer (HC `xn` plus low-rank `lo` slices, reused on the stream by
  later layers). `prepare_bf16_act` converts shared GEMM inputs once and
  `q8_gemm_deq_cached` skips the duplicate f32->bf16 pass in cuBLAS paths:
  HC down+inject share `xn`, HC up uses `lo`, GDN qkv/z/ba share `mixed`,
  attention q/k/v share `mixed`, shared-expert gate/up share `mixed`. GPU0 4K
  prompt: hcmix_a/hcmix_f 70 -> 60.7 ms each, gdn 237 -> 233.8, moe
  415 -> ~389, chunk sum 1000 -> 949 ms, 4027 tok/s. Greedy output is
  unchanged (same GEMM math, only the conversion buffer moved).
- Fused HC combine+norm (shipped): `hc_combine_norm_batch` updates the
  residual streams from the mixer/MoE block output and RMS-normalizes the
  updated rows into `xn` in one CTA per residual row. Prefill defers the combine
  into the next `hc_mix_batch_inner` (attn/ffn), except before PLE (which
  overwrites `res`) and after the last layer. GPU0 4K prompt: hcmix_a/hcmix_f
  become ~70 ms each including the combine, hccomb ~0 -> sum 949 -> 932 ms,
  4087 tok/s; greedy ids match the separate-kernel path.
- Still open: fuse HC down+inject (one GEMM), PLE overlap, and larger dense
  fusions.

## Phase 3 - Small-batch decode and verify engine parity

Goal: bring a 4-row verify window from ~30-40 ms to <= 12 ms and unlock
200+ tok/s with speculation. Exactness with SIMT decode is not required.

### 3.1 Packed S8 dense projection layout

Replace per-kernel Q8_0 block decoding for dense trunk projections with a
packed int8 layout (the lm_head output row stays Q8_0 because it is already
near bandwidth and is only read once per window).

```rust
pub struct PackedDense {
    pub rows: usize,
    pub k: usize,
    pub k_pad: usize,          // multiple of 64
    pub q: DeviceBuffer<i8>,   // [rows][k_pad]
    pub scale: DeviceBuffer<u16>, // [rows][k/32] f16 bits
}
```

- Loader converts GGUF dense tensors to `PackedDense` (per-32 f16 scale, int8
  payload, row padded with zeros). Keep an enum/helper to return BF16 weights
  for prefill cuBLAS from the packed form; delete the duplicate Q8_0 resident
  copy for packed matrices.
- Add activation quantization:
  `quant_act_s8(x, xq, xs, bt, k)` producing `xq[bt][k]` i8 and `xs[bt][k/32]`
  f32/f16 scales. Quantize a shared input tensor once per stage and reuse it
  for all matrices fed by that tensor:
  - HC down + inject (+ silu),
  - GDN qkv + z + beta/alpha,
  - attention q + k + v (and gate),
  - shared expert gate + up (then down from g_sh),
  - PLE projections.
- Add fused grouped launchers taking several `(PackedDense, out)` pairs and one
  quantized activation buffer; one kernel handles all rows/groups to reduce
  launches and activation reads.

### 3.2 Small-batch int8 TC GEMM and decode GEMV

Implement `s8_gemm_small` using `mma_m16n8k32_s32_s8`:

```rust
#[kernel]
#[allow(clippy::too_many_arguments)]
pub fn s8_gemm_small(
    wq: &[i8], ws: &[u16], xq: &[i8], xs: &[f32], out: &mut [f32],
    rows: u32, nb: u32, bt: u32, seg: u32,
) {
    // Block: 128/256 weight rows x 8 token columns, fixed grid.
    // Each 32-element K block: int32 MMA accumulate, then
    // acc_f32 += acc_i32 * w_scale * x_scale.
    // `seg` splits K across blocks when rows are small; partials combine in
    // fixed order in the epilogue.
}
```

- Grid: `ceil(rows / ROWS_PER_BLOCK) * ceil(bt / 8) * seg`; fixed per shape
  for graph capture. Process up to `bt = 9` (8 drafts + target row) with two
  N=8 MMA groups.
- For single-token decode (`bt == 1`), add `s8_gemv` (dp4a row-blocked, 4 rows
  per warp) and the fused variants needed by decode: HC down+inject, HC up_mix,
  GDN qkv+z, beta/alpha, shared expert gate/up+silu. Both the single-token and
  multi-token paths read the same packed weights; outputs may differ slightly
  from each other.
- lm_head keeps the existing Q8_0 GEMV path (single-token `q8_gemv`,
  multi-token `q8_gemv_multi2`).

### 3.3 Verify MoE on int8 Tensor Cores and device tile building

Reuse the prefill TC32 grouped MoE kernels for verify windows instead of SIMT
grouped kernels:

- Add/extend device tile builder for the small window: `moe_make_tiles_width`
  with tile width 32 on `bt * n_used <= 72` entries (single-block sort is
  fine), writing `tiles[max_tiles * 32]` and `meta[0]` actual tile count.
  `max_tiles = min(n_entries, n_expert)` for this case.
- Launch `moe_gateup_silu_tc32` and `moe_down_tc32` with fixed grid
  `max_tiles * 8` blocks; each block exits if `tile >= meta[0]` or first tile
  entry is `u32::MAX`. Make `quant_act_tiles` fixed-grid/state-driven in the
  same way so the whole sequence captures in a graph.
- Keep `moe_wait_batch`/doorbell async upload. After Phase 1's cache policy,
  demand wait must be <= 1-2 ms; the TC MoE path replaces the ~6.8 ms SIMT
  kernel time.
- Fuse the shared-expert gate/up/SiLU/down onto the packed S8 path and run it
  on a low-priority side stream overlapped with routed MoE upload/compute.
  Join before `weighted_add`/combine.

### 3.4 Fused attention/GDN/PLE and multi-stream captured verify

- Selected/dense attention for windows: add a small-batch TC attention path
  (query tile = window tokens sharing K/V loads; f16 or int8 dequant in shared
  with MMA), and consume selected block ids/tail meta once Phase 4 lands.
  Target attention <= 1.5 ms/window at 4K and <= 3 ms/window at 32K.
- Verify GDN/PLE: keep device PLE; fuse PLE embedding gather/prefetch with an
  async copy stream, and fuse conv+beta/gate/norm where profitable. Target
  recurrent/PLE phases <= 1.5 ms/window.
- Graph shape: one captured verify graph per document/window length (2..9)
  containing the side-stream fork/join for shared expert and any independent
  side mixers. No host service calls during capture; demand upload service
  happens on the host thread while the graph's `moe_wait_batch` spins.
- Reduce commit latency: keep checkpoint restore/commit under 1 ms; copy only
  the accepted-row state instead of writing full checkpoints when possible.

Exit gates (GPU0, greedy/spec3, 4K and 32K prompts):

- Verify window (4 rows) <= 12 ms steady (stretch <= 10 ms), draft <= 1.5 ms,
  commit <= 1 ms.
- Short-prompt chat decode >= 180 tok/s before speculation tuning; 4K/32K
  >= 180 tok/s with current MTP acceptance.
- No host-side QSA D2H or upload wait inside the timed verify path for dense
  contexts.
- Quality gates pass; `compute-sanitizer` clean on new kernels.

### 3.5 Implementation status (shipped checkpoint)

- **3.1 done:** `PackedDense` stores Q8_0 dense tensors (all 2-D Q8_0 except
  `output.weight`) in an MMA-fragment layout plus f16 scales; prefill dequantizes
  to BF16 (`packed_dequant_bf16`) for cuBLAS and `quant_act_s8` quantizes
  activations. The loader no longer keeps a duplicate Q8_0 resident copy.
- **3.2 done for small-batch TC GEMM and single-token GEMV:** `s8_gemm_small` +
  `s8_gemm_reduce` handle `bt < 32`; `s8_gemv` is a warp-split dp4a GEMV for
  `bt == 1` used on projections with `rows >= 1024` (small rows keep the split-K
  MMA kernel for memory-level parallelism). `INFERRAM_S8_GEMV=0` forces the
  bit-exact MMA path for tests/A-B.
- **Decode fusions (partial):** two-segment kernels `s8_gemm_small2`,
  `s8_gemm_reduce2`, and `s8_gemv2` share one quantized activation and fuse HC
  down+inject, GDN qkv+z and beta/alpha, and shared-expert gate+up. Fused paths
  are enabled by default when `bt == 1`; `INFERRAM_S8_GEMV=0` keeps the old
  separate calls for strict bit equality. Attention q/k/v and fused output
  epilogues are still separate.
- **3.3 implementation note:** verify async MoE uses the device-side
  `moe_make_tiles4` builder and the width-4 grouped batch kernels (not TC32).
  For 4-row windows TC32 under-parallelizes (8 active tiles x 8 blocks); the
  width-4 grouped path is faster and needs no `quant_act_rows` staging. TC32
  remains the prefill device-planned path. Shared-expert gate/up now share one
  quantization on decode; verify still runs it serially.
- **3.4 not started:** small-batch TC attention, PLE side-stream overlap,
  multi-stream graph fork/join, and reduced commit copy remain open.
- **Quality:** `s8_gemm_small2/gemv2` match separate kernels within ~1.5e-5;
  compute-sanitizer memcheck reports 0 errors on the new kernels
  (`s8_gemm_small`, `s8_gemv`, `packed_dequant_bf16`, fused two-segment). The
  prefill test keeps a strict bit-equal pass with `INFERRAM_S8_GEMV=0` and a
  tolerant production-path pass because int8 activation requantization amplifies
  tiny accumulation-order differences.
- **Measured (GPU0 power-limited ~54 W, so absolute rates are depressed):**
  short-prompt plain decode improved from ~101 tok/s (fused/GEMV off) to
  ~114-121 tok/s; short-prompt verify window ~16.5-17.3 ms, draft ~2.1 ms,
  commit ~1.7-2.2 ms; 4K prefill unchanged within ~1% (`sum ~943 ms`). Exit
  gates (verify <= 12 ms, decode >= 180 tok/s) are not yet met.
- **Tooling warning:** do not run `nsys`/CUPTI on GPU0 with driver 595.99.02;
  it triggered a GSP Xid 120 firmware crash (`CUPTI worker th`) and reset-needed
  state. Use in-process timers instead.

## Phase 4 - Long-context QSA/KV and whole-window graphs

Goal: 477K prefill >= 3.5k tok/s (stretch 4.5k), 477K decode >= 120 tok/s
(stretch 130), with decode/verify graphs covering the select regime.

### 4.1 Scalable device QSA selection

- Extend `qsa_select_blocks_dev` past 270K tokens using a two-pass hierarchical
  scorer (approximate selection explicitly allowed):
  - Build per-64-token superblock envelopes from int8 block keys (min/max
    bounds plus scale) when storing/updating indexer blocks;
  - Pass 1 scores superblocks with an upper bound over 16 fine blocks and uses
    the same single-CTA radix select to pick the top ~128-256 superblocks
    (2048-4096 fine blocks, 4-8x the 512-block budget);
  - Pass 2 computes fine scores only for candidate blocks and runs the final
    top-`K_full` radix select; verify needle/quality recall so no meaningful
    recall loss remains.
- Store selected block ids and tail metadata on device; update both prompt and
  verify attention kernels to consume them directly.

### 4.2 Remove host QSA segments from verify graphs

- Delete `fetch_verify_scores`, `wait_verify_scores`,
  `qsa_select_verify_host`, and `verify_segment_graphs` from the verify path.
  One captured verify graph per window length now covers both dense and select
  regimes, with device selection between QSA layers and no host sync.
- Inside that graph, old KV cells are read from the VRAM ring, then the
  pre-staged block table, then mapped host fallback (`kv_row_ptr` ordering).
  Host-side staging remains on the eager prompt path where the host is already
  in the loop; no staging table update happens between graph nodes.
- Keep a debug env fallback (`INFERRAM_QSA_HOST_SELECT=1`) only for A/B
  diagnosis, documented in `dev/doc/env-vars.md`.

### 4.3 Host-backed KV streaming and sparse attention

- Replace per-layer cell-list D2H with compact block-id metadata; keep staging
  decisions host-side only where required for eager prompt execution.
- Increase host-KV staging capacity when VRAM allows (default adaptive from
  free VRAM / cache tail, e.g. up to 512 64-cell blocks per full-attention
  layer when it does not cost protected profile slots); reuse Phase 1 scratch
  partition accounting. Expose the count in stats.
- Add `attend_select_batch_blocks` and `attend_batch_tc_host`:
  - consume selected block ids + tail directly, no expanded cell matrix;
  - read ring cells first, then staged blocks, then mapped host fallback;
  - vectorized int8 loads with per-64-group scale fused into shared-memory
    f16/int8 tiles for MMA;
  - multi-query K/V reuse: process query tiles (4-8 tokens) per KV block and
    skip blocks selected by no query in the tile. For long prompt chunks use a
    block-centric path with query lists so a KV block is loaded once for all
    queries in the chunk that selected it.
- Overlap staging copies on `kv_stream` with attention/matmul work for prompt
  chunks; do not synchronize the compute stream until the staged event is
  needed.

Exit gates:

- 477K prompt prefill >= 3.5k tok/s (stretch 4.5k) with correct needle answer.
- 477K decode >= 120 tok/s (stretch >= 130) with spec3, and select-regime
  verify time within 1.5x the 4K verify time.
- `INFERRAM_STATS` host KV show staged/VRAM hit improvement; no `qsa sync` on
  the decode/verify hot path; `nvidia_forward` staging test and long-context
  quality tests pass with tolerance.

## Phase 5 - Speculation, CPU share, and final tuning

Goal: close the remaining decode gap to 200-235 tok/s and the short-prompt
prefill gap, then lock in docs/stats.

### 5.1 Draft vocabulary and cheaper draft head

- Add CLI `--draft-vocab <path>` (little-endian u32 token ids; optional; full
  vocab when omitted) and document it. Load a compact draft head subset
  (Q8_0 or packed S8) for the listed token ids; map draft subset argmax back to
  global token id; target verification still uses the full target head.
- Add a small corpus ranker subcommand or helper script that writes a
  `draft_vocab` file ranked by token frequency (default size ~106k, excluding
  unusable control/NUL ids), matching the Strata prepared list behavior.
- Keep full-vocab fallback when the subset head does not fit VRAM.

### 5.2 Suffix/lookup drafter and adaptive draft count

- Add a suffix/lookup draft source in `src/spec.rs`: maintain recent token
  history and propose the continuation after the longest earlier occurrence of
  the current suffix when its match length >= 2; otherwise use MTP. Verify
  suffix proposals in the same target window.
- Adaptive round width: track per-position acceptance with an EMA; grow toward
  `--spec N` while tail acceptance >= 0.6 and shrink toward 1 on repeated
  rejects. Cache graphs for the widths actually used (1..9). Log source
  (MTP/suffix), width, acceptance, and emit rate in stats.
- Audit MTP acceptance against the reference on natural text; fix drafter math
  only if acceptance remains below Strata's 50-80% band.

### 5.3 CPU worker pool for prompt share and verify misses

- Implement an AVX2/AVX-512 CPU expert worker pool (physical cores - 1,
  default 7) with Q4_K/Q5_K/IQ4_XS row-dot kernels written to match the
  existing GPU quant math within tolerance. Use it for:
  - prompt chunks <= 3072 tokens on experts with <= 8 routed tokens, using the
    measured link/CPU throughput to choose split (enable automatically on x16
    cards when CPU per-expert time < copy time);
  - verify misses when the predicted upload wait exceeds CPU compute time
    (write CPU contributions to pinned staging and merge on GPU; no bit-exact
    requirement). If Phase 1/3 cache hit rates leave verify wait <= 1 ms, keep
    CPU share prompt-only and record that in stats.
- Add CPU-share stats (experts taken, bytes saved, ms) and an off switch via
  `--cpu-share auto|off` if benchmark variance needs A/B.

### 5.4 Final tuning and docs

- Tune grid/block shapes and K-split per shape via `tests/nvidia_bench.rs`;
  prune old SIMT paths and dead env toggles when superseded.
- Update `doc/cli-arguments.md` for `--expert-host-arena`, `--prefill-batch`
  defaults, `--draft-vocab`, `--cpu-share`, and handler-visible changes;
  update `dev/doc/env-vars.md` for debug fallbacks removed/added.
- Update this plan with a follow-up section per implementation commit (commits
  include the plan section along with code/tests).
- Update project memory with the new cache policy, packed S8 format, device QSA
  selection, and final measurements.

Exit gates (all on GPU0 512K config, spec3, real prompts):

- 4K prefill >= 5.5k tok/s; 16K/32K >= 6.0k tok/s; 477K >= 3.5k (stretch 4.5k).
- Chat/harness decode >= 200 tok/s, 4K decode >= 190 tok/s, 477K decode >= 120
  tok/s (stretch 130).
- Verify window <= 10-12 ms, draft <= 1.5 ms, commit <= 1 ms.
- Quality suite (chat, code, JSON/tool call, needle across 4K/32K/477K) passes
  with tolerance gates; full clippy / lib / kernel / prefill / forward / spec
  / parity suites pass with the relaxed numeric policy.

## Key design decisions

- Bit-exact old-path parity is dropped; quality is gated by tolerance and task
  outputs. Speculative decoding verification remains the target model's own
  sampler decision over its verify logits, but plain-vs-spec token equality is
  not required.
- Expert cache protection is a hard partition per layer (top profile prefix
  protected, prompt/decode misses use scratch tail); protected entries are only
  cleared on explicit cache resize.
- All expert bytes come from a pinned host arena when it fits host RAM; the
  file-backed uploader remains the fallback.
- Prefill MoE uses device expert planning and variable-width int8 TC tiles
  (32/64/128) with constant register work per thread via weight-row reduction.
- Dense trunk decode uses packed S8 weights; multi-token verify/GEMM uses int8
  TC, single-token decode uses packed dp4a GEMV, output head stays Q8_0.
- QSA selection moves fully on-device (approximate hierarchical envelope above
  the single-CTA register limit); attention consumes block ids directly and
  verify graphs no longer split at QSA boundaries.
- Speculation uses a compact draft-vocab head, optional suffix drafts, and
  adaptive window width; CPU share is allowed for prompt and verify misses.
