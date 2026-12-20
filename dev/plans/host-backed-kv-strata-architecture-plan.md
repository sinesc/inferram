# Host-backed KV and long-context performance plan

## Goal

Reach the measured Strata 512k-context target on Qwen4-35B-A3B on a 16 GiB
card (GPU0 RTX 5070 Ti) without starving the expert cache:

| Benchmark (GPU0, 512k config) | Strata target |
|---|---:|
| 4K prompt prefill | 5,824 tok/s |
| 16K / 32K prompt prefill | 7,133 / 6,876 tok/s |
| 477k-token prompt prefill | 4,716 tok/s (101.3 s) |
| Chat / harness-like decode (includes MTP) | 202-235 tok/s (final gate in MTP follow-up) |
| Expert cache at 512k | ~4,991 slots / 9.14 GiB VRAM |
| Full-context KV memory | 5.16 GiB int8, pinned host RAM + 32k-cell VRAM ring |

The architecture behind those numbers:

1. Full-context KV lives in **pinned, device-mapped host RAM**, not VRAM.
   `--kv-resident 32768` keeps a sliding ring of the most recent cells per
   full-attention layer in VRAM; older cells are read through the mapped host
   pointer (and may be staged later if measurements require it).
2. The QSA indexer does not keep full-length raw keys in VRAM. Only the last
   `ratio` rows of raw keys per layer are needed for block pooling.
3. Session VRAM shrinks from O(context) to roughly **1-1.5 GiB at 512k**, so
   the expert cache keeps ~9 GiB and ~5k slots.
4. Long-context prefill uses batched/device-side QSA selection, tensor-core
   attention/GDN/dense GEMMs, and the existing int8 TC grouped MoE path.
5. Non-MTP decode recovers the cache/streaming losses; the remaining gap to
   200+ tok/s is planned as a separate MTP/speculative-decoding follow-up.

The plan is ordered so each phase is independently testable and keeps the
existing small-context path exact until the new path has passed its gates.
Performance gates target GPU0 (RTX 5070 Ti) first; GPU1 is kept correct and
smoke-tested. The model's 1M context is supported by the host-backed path; the
512k benchmark is the target configuration.

## Phase 0 - Baseline harness and invariants

Add `dev/scripts/longctx_bench.sh` (or extend `dev/scripts/bench.sh`) that
records, on GPU0 with the standard Qwen4 model:

- server/CLI load banner: session VRAM, host KV MiB, expert cache cap and slots;
- dense decode: 256 greedy tokens at short context;
- select decode: 1139-token and 2339-token prompts + 80 greedy/sampled tokens;
- prefill: 601-token, 4K, 16K, 32K and optional 477k-token prompts.
- record Strata at `--spec 0`/MTP-off with the same 512k config as the
  non-spec decode baseline for Phase 6 (the MTP-on numbers stay the follow-up
  target).

Invariants for every phase:

- `--kv-cache fp16` and the existing device-only path stay token-exact against
  existing parity goldens and the batch 16/7 bit-equal prefill tests.
- Prefix-cache restore/replay, dense decode graphs, select segment graphs, and
  expert upload/deadlock behavior are covered by tests after every phase.
- User options are CLI flags documented in `doc/cli-arguments.md`; only debug
  and test hooks are environment variables in `dev/doc/env-vars.md`.

## Phase 1 - KV format abstraction and int8 KV

### Design

Add `src/backend/nvidia/kv.rs` with the format, row geometry and offsets:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    Fp16,
    Int8,
}

pub const KV_GROUP: usize = 64;
pub const KV_MAX_Q: i8 = 127;

/// Per-cell byte layouts for one full-attention layer.
/// int8: K[512 i8] | V[512 i8] | K scales[8 u16] | V scales[8 u16] = 1056 B
/// fp16: K[512 u16] | V[512 u16] = 2048 B
pub fn row_bytes(format: KvFormat, n_kv: usize, head_dim: usize) -> usize {
    let elems = n_kv * head_dim;
    match format {
        KvFormat::Fp16 => elems * 2 * 2,
        KvFormat::Int8 => elems * 2 + 2 * (elems / KV_GROUP) * 2,
    }
}
```

One `u8` row buffer per layer is the canonical layout; kernels address the
K/V payload and scale regions by fixed offsets. This lets a whole cell (or a
contiguous block of cells) be copied with one pointer and one byte count when
host streaming is added.

Add CLI `--kv-cache auto|fp16|int8` to `forward`, `generate`, and `serve`;
carry it through `LoadOpts` to `NvSession::new`. Default is `auto`: a
device-only session (`cap <= kv_resident`) uses `fp16` so existing bit-exact
tests and goldens are unchanged, while a host-backed session
(`cap > kv_resident`) uses `int8`. Explicit `fp16`/`int8` override this. This
is the easiest path: one code path per session kind, no golden churn, and the
512k target uses int8 without extra flags.

### Kernels

`nv-kernels/src/lib.rs` adds int8 variants:

- `kv_append_q8` / `kv_append_q8_batch`: per (pos, KV head, 64-element group),
  compute `amax` and `scale = amax / 127`, store `scale` as f16, quantize
  `round(x / scale)` clamped to `[-127, 127]` (round-to-nearest-even explicitly,
  matching the reference test).
- `attend_dense_q8` / `attend_batch_q8`: same schedule as `attend_dense` /
  `attend_batch`; K dot and V accumulation dequantize with the per-64 group
  scale (`x = q as f32 * f16_scale`). Shared-memory score/softmax code is
  unchanged.

`src/backend/nvidia/kernels.rs` resolves the new PTX entries and exposes
launchers with explicit byte/shape validation. Rebuild PTX with
`dev/scripts/build-nv-kernels.sh sm_89` and commit the updated artifact.

### Tests and gate

- `tests/nvidia_kernels.rs`: synthetic quantize/dequantize reference
  (`max |x - dequant(q)| <= scale/2 + 1e-4`), clamping at +/-127, zero groups;
  int8 attention vs an f32 reference on random K/V.
- `tests/nvidia_kv.rs`: int8 model batch 64/long-2100 logits vs fp16 within
  the existing batched-prefill gate (`rms_rel <= 2e-1`, equal argmax), greedy
  token agreement on a 32-token continuation >= 30/32, and a 4k/32k needle
  still found.
- All existing fp16 tests remain bit-equal. Exit gate: no VRAM or cache change
  yet; int8 is correct and measurable.

## Phase 2 - Host-backed KV with a sliding VRAM ring

### Memory model

Add `MappedBytes` in `src/backend/nvidia/device.rs` (generic form of the
existing `MappedHost`): one pinned allocation with `CU_MEMHOSTALLOC_PORTABLE |
CU_MEMHOSTALLOC_DEVICEMAP` and a device pointer from
`cuMemHostGetDevicePointer_v2`, exposed as `(host_ptr, dev_ptr, len)`.

For each full-attention layer:

- **Host backing (always):** `cap * row_bytes` in one `MappedBytes`. This is
  the source of truth for every position.
- **VRAM resident ring:** when `cap > kv_resident`, `kv_resident * row_bytes`
  in a `DeviceBuffer<u8>`, with `kv_resident` a power of two (default 32768).
  `--kv-resident <cells>` is a CLI option; `cap <= kv_resident` keeps today's
  device-only allocation so all existing 8k/16k/32k sessions are unchanged.
- **Scales/indexer:** pooled indexer blocks stay in VRAM (Phase 3 trims raw
  keys); raw key handling is Phase 3.

`NvSession::kv` becomes a `Vec<KvLayer>`:

```rust
pub struct KvLayer {
    pub host: MappedBytes,              // cap * row_bytes, device-mapped
    pub ring: Option<DeviceBuffer<u8>>, // kv_resident * row_bytes
    pub ring_start: u32,                // lowest position valid in ring
    pub ring_end: u32,                  // highest position written in ring
}
```

KV row writes always go to host backing and, for every appended position, to
ring slot `pos & (kv_resident - 1)`. `kv_append_q8`/fp16 append kernels take
both destinations plus `ring_mask` and write each row to both. Host writes to
mapped memory are small per token (10.5 KiB int8 / 20 KiB fp16 across all
layers); prefill chunks write row runs in one kernel.

### Attention read path

One device helper chooses ring vs mapped host per cell and returns a raw
pointer (cuda-oxide kernels already use `as_ptr()` / `from_raw_parts`):

```rust
#[inline]
fn kv_row_ptr(
    host: &[u8],
    ring: &[u8],
    row_bytes: usize,
    ring_mask: usize,
    ring_start: u32,
    ring_end: u32,
    cell: u32,
) -> *const u8 {
    let ring_valid = ring_start <= ring_end && cell >= ring_start && cell <= ring_end;
    if !ring.is_empty() && ring_valid {
        let slot = (cell as usize) & ring_mask;
        unsafe { ring.as_ptr().add(slot * row_bytes) }
    } else {
        unsafe { host.as_ptr().add(cell as usize * row_bytes) }
    }
}
```

The kernel receives `host_kv` (mapped device pointer), optional `ring_kv`,
`ring_mask`, `ring_start`, `ring_end`; each cell selects a row pointer once
and reads its fields from there. Because the host pointer is a normal CUDA
device address, graph capture stays valid: pointers and ring geometry are
constant for the session, and the ring range is dynamic state. Extend
`DS_*` decode state with `DS_KV_RING_START` / `DS_KV_RING_END` (all
full-attention layers share one range because they append the same positions
with the same window): `begin_decode_token` writes the range computed for the
token being launched, the graph-captured kernels read it from `state`, and the
batched prefill kernels receive the range as explicit arguments.

### Ring validity, prefix cache, reset

`NvSession` owns the ring state per full-attention layer. Rules:

- Empty range is encoded as `ring_start = u32::MAX`, `ring_end = 0`
  (`ring_start > ring_end`; `kv_row_ptr` checks this). Fresh session starts
  empty.
- Append positions `pos0..pos0+bt`: write `pos & mask`; if the range was
  empty, `ring_start = pos0`, `ring_end = last`; otherwise keep `ring_start`
  and advance `ring_end = last`; when
  `ring_end - ring_start + 1 > kv_resident`, set
  `ring_start = ring_end + 1 - kv_resident`.
- `reset()` / prefix restore to `ckpt_pos`: set the empty range, so all reads
  fall back to host backing until replay appends repopulate the ring.
  Appending replay tokens extends the valid range exactly as above. Host
  backing rows for positions >= `ckpt_pos` are overwritten during replay;
  positions < `ckpt_pos` remain valid.
- The dense graph path only exists for positions < 2051; with a fresh session
  the ring covers them (kv_resident >= 4096). After a prefix restore in the
  dense regime, host fallback is correct; if profiling shows a cost, preload
  the dense window from host with one H2D copy in `restore_checkpoint`.

### Budget and preflight

Replace `session_bytes` with two functions:

- `session_vram_bytes(arch, cap, kv_format, kv_resident, batch)` = resident
  ring + pooled indexer blocks + raw key storage (Phase 3) + decode/prefill
  scratch.
- `session_host_bytes(arch, cap, kv_format)` = full-context KV backing.

`NvSession::new` preflights VRAM against `free_bytes()` as today. Before the
pinned host allocation, do the trivial host-memory check (Linux `/proc/meminfo`,
skip if the file is absent or unreadable):

```rust
fn check_host_ram(need_bytes: usize) -> R<()> {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else { return Ok(()) };
    let available_kib = text.lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|r| r.trim().split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok());
    let Some(kib) = available_kib else { return Ok(()) };
    let need = need_bytes.saturating_add(256 << 20) as u64 / 1024;
    if need > kib {
        return Err(ModelError(format!(
            "host KV needs {:.0} MiB plus 256 MiB headroom, but only {:.0} MiB RAM is available; lower --ctx",
            need_bytes as f64 / (1 << 20), kib as f64 / 1024.0
        )));
    }
    Ok(())
}
```

A pinned-allocation failure still reports the requested MiB. The startup banner
prints session VRAM, host KV MiB and expert cache slots. The large `--ctx`
warning added in 64044be only fires if slots are still below 100.

### Tests and gate

- Host-backed fp16 is **bit-exact** with device-only fp16 when using the same
  `KvFormat`: `tests/nvidia_kv.rs` runs a real-model session with a small
  resident window (e.g. `--ctx 512 --kv-resident 64` test override or CLI
  `--kv-resident 64` for tests) and compares logits/prefill/prefix restore to
  `--ctx 512 --kv-resident 512` (`max |dlogit| == 0` in fp16).
- `nvidia_forward` dense decode and tiny-cache lockstep still pass; prefix
  cache reuse still passes.
- At `--ctx 524288 --kv-cache int8 --kv-resident 32768` on GPU0: load
  succeeds; session VRAM <= 4.5 GiB (full raw indexer keys still present
  until Phase 3); expert slots >= 4000 total across layers; the large-ctx
  warning no longer fires.
- Run the 477k-token prompt through the server/CLI and verify the needle; check
  that decode at the end is not catastrophic. Prefill throughput gate is Phase 5.

## Phase 3 - Indexer storage, session slimming and prefix state

### Raw indexer keys become a ring

Only the last `ratio` raw key rows of a layer are ever read: completed-block
pooling reads positions `blk*ratio..(blk+1)*ratio`, and partial-tail pooling
reads the current block. Replace `cap * indexer_dim` f32 per QSA layer with
`ratio * indexer_dim` f32.

Kernel changes:

- `indexer_key_store_state(keys, idx_k, state, ratio, dim)` writes row
  `(pos % ratio)`.
- `indexer_pool_state` and eager `indexer_pool` read raw rows from slot
  `(start + m) % ratio`; arithmetic for mean/rms/rope is unchanged, so pooled
  blocks are bit-equal to the full-buffer path.

Prefill chunks need contiguous raw keys for blocks inside the chunk. Add to
`PrefillScratch` an `idx_keys_ext` buffer of `(ratio + bt) * indexer_dim` f32
representing absolute positions `base = pos0 - (pos0 % ratio)` through
`pos0 + bt - 1`. Copy the `pos0 % ratio` rows of the current block from the
session ring into rows `0..pos0 % ratio`, copy the chunk's computed raw keys
into rows starting at `pos0 % ratio`, pool blocks by indexing `start - base`
in this buffer, and at chunk end copy the last `min(ratio, base + bt)` rows
of `idx_keys_ext` (absolute positions `max(0, base + bt - ratio) .. base + bt - 1`)
back into ring slots `pos % ratio`. Never write the whole chunk into the
session ring.

Prefix snapshots must preserve the ring: NvSession's prefix `state_elems`
becomes `prefix::state_elems(arch) + qsa_layers * ratio * indexer_dim`. Capture
appends the raw rings after the recurrent/PLE block; restore copies them back.
CPU sessions keep the existing snapshot size and layout.

### Pooled blocks and budget

Keep pooled indexer blocks in VRAM as f32 initially: at 512k, 10 QSA layers *
`cap/4 * 128 * 4` = ~671 MiB. Add this and the raw ring size to
`session_vram_bytes`; recompute the 512k slot count and keep the >=5000-slot
gate. The host KV size at 512k int8 is ~5.16 GiB (fp16 ~10.3 GiB).

### Tests and gate

- Indexer kernel tests compare ring output against the full-buffer reference
  bit-for-bit, including block boundaries and tail blocks.
- Prefill across chunk boundaries and prefix restore/replay at positions that
  are not block-aligned compare logits against the current full-key path.
- 512k session load passes with session VRAM <= 1.8 GiB, >=5000 total expert
  slots (~125+/layer), and no large-ctx warning; startup banner and
  `INFERRAM_STATS` report host KV MiB, ring MiB and slots/layer.

## Phase 4 - KV miss handling, overlap and graph integration

Phase 2 gives correctness with a direct mapped-host fallback for cells outside
the ring. At 512k, recent-cell hit rates should be high, but missed selected
cells must not serialize decode behind host reads.

### Design

- **Dedicated KV copy stream:** add `kv_stream: Arc<Stream>` to `Gpu`.
  Selected cells/blocks outside `[ring_start, ring_end]` are staged from the
  pinned host backing into a small per-layer VRAM staging buffer (or the
  resident ring block) with `memcpy_htod_async` on `kv_stream`, followed by one
  event that the compute stream waits on before attention. Keep expert uploads
  on `copy_stream` so expert prefetching cannot head-of-line block KV staging.
- **Block-granular staging:** stage 64-cell contiguous rows from host backing
  (row layout is contiguous per cell). A per-layer small LRU of staged blocks
  (or a reusable staging slot array) avoids copying the same hot older block on
  every token; the kernel's `kv_row_ptr` first checks the resident ring, then
  staged slots, then the mapped host fallback. The mapped fallback remains the
  correctness guarantee if a block is not staged. Name the host-side planner
  `ensure_blocks(layer, cells) -> staged_cells`; it returns the cells that must
  be added to the table/staging update for this attention launch.
- **Decode graphs:** `host_select_cells` already runs between QSA segment
  graphs. After selection, compute the needed blocks for that layer, enqueue
  copies on `kv_stream`, record `kv_event`, and make the compute stream wait on
  it before launching the attention segment. No new per-token host sync is
  introduced beyond the existing QSA selection.
- **Prefill:** prefill uses the direct host fallback plus whatever ring/staged
  blocks are already valid; do not try to stage all `bt * width` selected cells
  per chunk (unbounded). Prefill optimization is Phase 5.
- **Eviction/rewind:** reset/replace/restore invalidates staged entries at or
  after the restored position; ring validity follows Phase 2 rules.

### Gate

- Same logits as Phase 2 on long select-regime prompts and prefix restore.
- At 256k/512k context, decode at positions >2051 reaches >=70 tok/s on GPU0
  with the existing single-token graph path (before speculative decoding).
- GPU1 runs the same correctness/prefix tests; its performance is not gated.
- No expert-upload starvation or deadlock in the 60-second soak / tiny-cache
  tests; `INFERRAM_STATS` shows host KV staged bytes and miss count.

## Phase 5 - Prefill path to the target

Long-context prefill currently pays per-token QSA score D2H/selection waits and
still uses scalar attention/GDN and partially scalar dense/MoE paths.

1. **Batched QSA selection in prefill:** score all `bt` indexer queries in one
   kernel, pool completed blocks in a batched kernel, and perform selection in
   a device/host-batched step without one `wait_event` per token per layer.
   Keep the exact block ordering/tail bias of the current reference so fp16
   goldens/bit-exact tests still hold.
2. **Prompt attention/GDN tensor-core paths:** replace the scalar
   `attend_batch`/`attend_batch_q8` attention with a tensor-core prompt kernel
   (selected width 2051, f16/int8 dequant as appropriate), and add tensor-core
   GDN recurrence/WY prompt kernels where the decode recurrence is not already
   optimal for large `bt`.
3. **Dense projections:** extend the tensor-core dense path beyond Q8_0 (BF16/
   FP16 cached dequant or native quant GEMM), keeping the RSM/argmax gate.
4. **MoE prompt:** fuse gate/up+SwiGLU+down for int8 TC tiles where beneficial;
   tune `--prefill-batch` (currently 512, max 1024) and CPU-share thresholds
   using the long-context sweep; `--ctx` no longer limits the batch scratch.
5. **Streaming prefill KV:** use the ring/staged block path for reused/locality
   hits; only send selected old cells over PCIe as needed. Strata reports ~71%
   VRAM block hits on the 477k prompt; target similar locality without copying
   per-token cell lists blindly.

### Gate

- GPU0 (primary target) 4K/16K/32K prompts reach >=5.5k/6.0k/6.0k tok/s
  (target: 5.8k/7.1k/6.9k).
- 477k-token prompt completes and reaches >=3.5k tok/s in Phase 5, with the
  final >=4.5k target completed after Phase 5 tuning; needle answer exact.
- Existing short parity goldens and batch 16/7 bit-equal tests pass; int8 KV
  quality gates from Phase 1 pass.

## Phase 6 - Non-MTP decode path, profile warm-up and acceptance

MTP/speculative decoding is a separate follow-up plan. This phase closes the
architecture work: profile prefilling, graph/streaming integration, and the
non-spec decode/throughput gates on GPU0.

1. **Expert profile persistence and warm-up:** keep `--expert-profile` as a
   server option and persist the learned profile after requests or on clean
   shutdown; `new_session` already calls `warm_up` when a profile is loaded.
   On a 512k config the cache should prefill ~5k slots before the first request.
2. **Decode graph integration:** dense decode stays graph-captured with
   device-state ring bounds; select decode uses the segment graphs plus
   `host_select_cells` -> `ensure_blocks` -> `kv_stream` event -> attention
   segment. Ensure `LOOKAHEAD_LAYERS` and upload servicing remain deadlock-free
   with the extra KV stream and exception paths (`reset`, error mid-token,
   prefix restore).
3. **Tuning:** use the Phase 0 harness to tune `--kv-resident`, prefill batch,
   CPU-share thresholds, and decode prefetch behavior at 256k/512k context on
   GPU0. Record host KV/staged bytes, expert cache slots, and decode rates in
   `INFERRAM_STATS`.
4. **Acceptance and docs:** update `doc/cli-arguments.md` for `--kv-cache`
   (`auto|fp16|int8`) and `--kv-resident`; update `dev/doc/env-vars.md` for any
   test/debug hooks; remove or reword the large-`--ctx` warning where the new
   architecture no longer starves the cache.

### Gate

- Non-MTP harness-like request (`temp 1`, `top_k 20`, `top_p 0.95`, thinking
  on, 256 tokens) reaches >=90% of the Strata MTP-off baseline recorded in
  Phase 0 on GPU0 at 512k config; dense short-context decode matches or beats
  the pre-change rate.
- Greedy decode `--kv-cache fp16` parity goldens stay token-exact; int8
  quality gates from Phase 1 pass; prefix restore/replay leaves KV/indexer
  state exact.
- Full validation matrix: clippy both feature sets, lib tests, `nvidia_kernels`,
  `nvidia_load`, `nvidia_forward`, `nvidia_prefill` short + long opt-in,
  long-context KV/prefix tests, parity goldens on GPU0 and GPU1 correctness
  smoke; PTX artifact rebuilt.
- Follow-up plan: MTP/speculative decode (`blk.40` drafter + verify windows)
  targeting Strata's measured 200-235 tok/s decode.

## Implementation status (current change)

Implemented now:

- Phase 1: `kv.rs`, `--kv-cache auto|fp16|int8`, host-backed fp16/int8 append
  and attention kernels, PTX rebuilt.
- Phase 2: `MappedBytes`, pinned host KV backing, power-of-two VRAM ring,
  ring range state (`DS_KV_RING_START/END`), host-RAM preflight, reset/restore
  invalidation.
- Phase 3: raw indexer keys reduced to `ratio`-row rings with prefill
  `idx_keys_ext`, raw rings included in prefix snapshots, session VRAM budget.
- Phase 6 (partial): `--expert-profile` now persists after every server request;
  `scripts/run.sh` defaults to `$HOME/.cache/inferram/qwen4-35b-a3b.profile`.
- CLI/help/docs for `--kv-cache` and `--kv-resident`; host-backed fp16 exactness
  and prefix/ring test (`nvidia_forward::host_kv_fp16_ring_and_prefix_reuse_match_fresh`).

Measured on GPU0:

| Config | Session VRAM | Host KV | Expert slots | Result |
|---|---:|---:|---:|---|
| `--ctx 262144` | 923 MiB | 2,640 MiB | 143/layer | 19-token load/forward works |
| `--ctx 524288` | 1,244 MiB | 5,280 MiB | 138/layer (~5,520 total) | 19-token load/forward works |
| ctx 524288, 2339-token prompt | | | | prefill ~778-865 tok/s, decode ~44-46 tok/s sampled (old ctx262k: ~35 tok/s) |

Host-backed fp16 logits are bit-exact against device-only fp16 across ring
sizes 64/256/512/1024 on the 601-token probe. Int8 on the same probe changes
the top logit by ~0.06. ### Phase 4 (shipped in e3a74bc)

- Host-backed KV old-block staging on a dedicated `kv_stream`; selective
  64-cell block staging with LRU eviction and mapped-host fallback; staged
  block tables exported to dense/batch attention kernels; `INFERRAM_KV_STAGE=0`
  A/B switch; `nvidia_forward::host_kv_staging_matches_direct_fallback_at_select`.

### Phase 5 (current change - partial)

Implemented:

- Batched QSA selection: block-level `cells_from_blocks_into` (reused sort
  buffers), batched indexer pooling/scoring, device score matrix D2H, parallel
  host selection. QSA phase dropped from ~19 ms to ~2 ms per chunk.
- Tensor-core prompt attention (`attend_batch_tc`): f16 MMA with device f16 KV
  raw vector loads, vectorized V transpose, bank-conflict-free shared stride
  padding; host fp16/int8 ring/stage fallback retained.
- Batched PLE (`ple_layer_batch`): double-buffered pinned embedding staging,
  batched BF16 key/value projections, grouped norms/gate/conv with history
  carry; fixed `ple_conv_batch` residual-add FMA contraction so the batched
  path stays bit-exact against per-token PLE on the short probe.
- GDN prefill: recurrence split over row blocks, state hoisted into registers
  for the whole chunk, 8-token shared load chunks; batched beta/alpha projection
  fused into one 64-row Q8 GEMM.
- Dense/MoE prefill: generic Q8 dequant + BF16 TC GEMM for small-row dense
  projections, already-TC shapes use direct Q8 TC; MoE TC32 grouped kernels;
  vectorized Q4_K/Q5_K/Q6_K/IQ4_XS GGUF block decoding (bit-identical outputs).
- Config/docs: `MAX_PREFILL_BATCH=4096` (default remains 512; `scripts/run.sh`
  uses 1024), `INFERRAM_PREFILL_PROFILE=1`, PTX artifact rebuilt.

Validation: clippy clean default+nvidia; lib tests; `nvidia_kernels` 24/24
(TC test updated to TC32 tiles); `nvidia_load` 2/2; `nvidia_forward` 8/8;
`nvidia_prefill` short + long opt-in (rms 1.457e-1); parity goldens token-exact
on GPU0.

Measured on GPU0, 4096-token probe (synthetic repeating ids):

| `--prefill-batch` | time | tok/s |
|---:|---:|---:|
| 512 | 1.93 s | 2,122 |
| 1024 | 1.77 s | 2,309 |
| 2048 | 1.60 s | 2,566 |
| 4096 | 1.53 s | 2,677 |

B=4096 phase breakdown: `ple=25`, `hcmix=151`, `gdn=412`, `attn=264`,
`moe=653` (including ~377 ms expert upload wait), `hccomb=37` ms.

### Phase 5 follow-up (this change)

Real-token profiling of an agentic server session (ctx262144, host int8 KV,
B=1024) exposed three context/prefill issues and their fixes:

- `profile_begin_chunk` decayed the loaded routing profile once per token, so
  a 1024-token chunk wiped every priority before its first layer; it now
  decays once per chunk. Combined with capping MoE prefill waves at 32 experts
  (instead of pinning all cache slots in one wave, which thrashed every chunk),
  resident hot experts survive and real-prompt expert uploads drop ~35%.
- Host-backed int8 attention in `attend_batch_tc` used scalar per-element
  `i8 * scale` loads. K/V now load vectorized code words, load one scale per
  32/64-dim chunk, and transpose V pairs directly; the attention phase at
  ctx262144 drops from ~190 ms to ~115-135 ms per 1024-token chunk and grows
  much less with context.
- QSA scoring now keeps each head's query fragment in registers and reads each
  pooled block key once for all heads. When the score matrix exceeds the
  bounded scratch (long contexts), scoring runs in token groups with one
  batched score/D2H/selection round per group instead of the old per-token
  scoring/wait fallback.
- PLE host row gathers for the file-backed 21 GiB engram table run in parallel
  across workers per tile, overlapping random page faults.
- Measured real-text 16384-token prompt, ctx262144, B=1024: chunks take
  ~0.66-0.80 s (~1280-1540 tok/s; first chunk cold ~0.98 s) versus ~1.0 s
  (~1000 tok/s) before; expert upload wait ~352 ms/chunk; attention host int8
  ~48/114 -> 136 ms (dense/selected to 15k context); warm PLE ~7 ms/chunk.
  Small uncached agentic chunks now pay the same per-chunk floor instead of a
  context-proportional cliff; the long-context score-matrix fallback cliff is
  removed.

### Phase 5 follow-up 2 (small-chunk waves and batch default)

Real-session replay (18,060 tokens across user-observed read sizes at
ctx262144, B=1024, loaded profile) showed two remaining fixed costs:

- Small chunks paid inter-wave serialization even when every selected expert
  fit in the slab at once (36 tokens: 132 waves per chunk, ~76 ms upload wait,
  139 ms total). When a chunk's distinct expert groups fit in the layer's
  batch slots (slots minus routing headroom), pin and upload them as a single
  wave. 36-token read: 139 ms -> 109 ms, 76 -> 61 ms upload wait, 132 -> 40
  waves (+27% tok/s). Larger chunks are unchanged.
- Replaying the session's reads showed `--prefill-batch 1024` pays the expert
  upload floor several times per long read. `scripts/run.sh` now defaults
  `PREFILL_BATCH` to 2048: the same 18,060-token read-session drops from
  14.48 s to 12.38 s (~14.5% faster) while small reads stay ~same speed
  (36-token read 108 ms vs 110 ms; 132 vs 138 cache slots/layer). B=4096
  reaches 11.84 s (-18.2%) but loses 17 cache slots/layer and slows
  500-1000-token reads and the 36-token read by ~10%; B=2048 is the
  balance.

### Phase 5 follow-up 3 (dense GEMM, GDN conv, QSA host, KV append)

Real-text 2048-token chunks (ctx262144, host int8 KV) exposed four
non-MoE bottlenecks; fixing them cuts the warm chunk from ~1135 ms (~1800
tok/s) to ~948 ms (~2160 tok/s):

- **Dense Q8 projections via cuBLAS:** prompt dense GEMMs dequantize Q8_0
  weights and f32 activations to BF16 in the existing `ps.contribs` scratch
  and run `cublasGemmEx` (BF16 in, f32 out) on the compute stream. cuBLAS is
  loaded with `dlopen` (`libloading`, optional dependency) and the handle is
  created lazily on the first batched forward so its internal workspace does
  not shrink the expert cache; if the library is unavailable the custom BF16
  tile kernels are used unchanged. `INFERRAM_CUBLAS=0` disables it for A/B.
  GDN projections 205 -> 134 ms/chunk (with the conv fix below), hcmix
  96 -> 69 ms, attention projections ~10 ms. Custom wmma kernels reach
  ~25-30 TFLOPS on these shapes; cuBLAS reaches ~85-90 TFLOPS.
- **GDN conv batch:** the old kernel launched one thread per channel (8192
  threads, 32 blocks) looping over all tokens sequentially. The new kernel
  uses one block per 32 channels x 32 positions, stages the FIR window
  (including the 3 history rows) in shared memory with coalesced loads, and
  updates history from block y=0; same arithmetic order. 1.2 -> ~0.2 ms per
  GDN layer (~30 ms/chunk).
- **QSA selection host + score kernel:** `cells_from_blocks_into` now finds
  the partial boundary block in score order, then sorts only the ~width/r
  selected block ids and expands them ascending instead of sorting all
  `width` cells (host selection 5.3 -> 2.7 ms/layer at pos2048; 9.3 -> 3.9 ms
  at pos4096). `indexer_score_batch` fast path now uses one warp per token
  looping over blocks (ceil(bt/8) blocks instead of bt*grid_x), keeping query
  fragments in registers and letting warps share key rows through L1; same
  f32 arithmetic order.
- **Host int8 KV batch append:** `kv_append_host_q8_batch` previously used one
  thread per (token, 64-element group) writing 64 scattered bytes into mapped
  host and ring rows, taking ~5 ms per attention layer. It now uses one block
  per token with one warp per group: lane-paired 2-byte elements, warp
  `reduce_max_f32` for the group amax, and coalesced 32-byte host/ring writes.
  Attention phase 180 -> 141 ms/chunk (~40 ms saved); bit-identical
  quantization.

Warm 2048-token chunk breakdown after this change: `ple=13.5 hcmix_a=34.6
gdn=134.3 attn=140.8 hccomb=9.2 hcmix_f=34.6 moe=571.7 hccomb2=9.1
upload=401 ms` (`moe` non-upload ~170 ms, upload is the x16 link floor).
Validation: clippy default+nvidia; lib 141 passed/1 ignored; nvidia_kernels
24/24; nvidia_prefill short + long (bt64 rms 8.079e-2, long rms 1.190e-1);
nvidia_forward 8/8; parity goldens token-exact.

### Phase 5 follow-up 4 (router GEMM and QSA host selection)

- **Router GEMM via cuBLAS F32:** CUDA-event profiling of a warm MoE layer
  showed the router `f32_gemm` taking ~1.2 ms per layer (~48 ms/chunk), while
  the shared expert plus D2H wait took ~0.2 ms. The custom warp-per-row f32
  GEMM rereads the activation matrix for every expert row; cuBLAS F32 SGEMM
  on the same `2048 x 256 x 2048` shape runs in ~0.11 ms. `Cublas::gemm_f32`
  now handles the router for `bt >= 32` (the tensor-core prefill regime);
  otherwise (short scalar prefill and bit-exact tests) the custom `f32_gemm`
  path is unchanged. MoE phase 560 -> 517 ms/chunk.
- **QSA host selection order statistic:** in the common long-context case
  (`nb > width/r + 1`) every block except the last contributes exactly `r`
  cells, so the boundary block is determined from one `select_nth_unstable`
  over blocks (top `ceil(width/r)+1`) and the partial-tail count, followed by
  a single ascending sort of ~514 selected block ids instead of sorting the
  block keys by score and then sorting ids again. Small-`nb` early-selection
  contexts keep the previous path. Unit tests check the new path against the
  cell-level reference for partial tails, ties, and widths; host selection
  dropped 3.4 -> 1.8 ms/layer near the selection start and 3.0 -> 2.0 ms/layer
  at pos4096.

Warm 2048-token chunk after this change: `ple=14.4 hcmix_a=34.6 gdn=134.5
attn=134.2 hccomb=9.2 hcmix_f=34.5 moe=516.8 hccomb2=9.2 sum=887.3 ms`
(upload 390 ms). Warm REQ ~0.889 s (~2305 tok/s); cold 4096-token REQ ~2.16 s
(~1893 tok/s). Validation: clippy default+nvidia; lib 142 passed/1 ignored;
nvidia_kernels 24/24; nvidia_prefill short + long (bt64 rms 6.807e-2, long rms
1.504e-1); nvidia_forward 8/8; parity goldens token-exact.

### Phase 6 follow-up 1 (decode selection attention)

Nsight Systems decode profiling (`cuda-graph-trace=node`) showed the select
decode kernel budget dominated by one attendance block per head: device FP16
`attend_dense` took 3.77 ms/token (377 us/layer) and host-backed INT8
`attend_dense_host` took 10.62 ms/token (1.06 ms/layer) at 4k context. Both
had only 16 blocks (one per head, underusing the GPU) and the INT8 path
recomputed the row pointer and scale per element in scalar loops.

- **Four-kernel decode selection attention** (used when `select == true`; the
  dense pos <= 2051 path keeps the original bit-exact kernel):
  - `attend_select_score_dev|host`: chunk-major grid of
    `n_head * ceil(width / 128)` blocks (272 at width 2051), one block per
    (128-cell chunk, head), 8 warps scoring 16 cells each. Chunk-major order
    keeps the query heads sharing a KV head on the same cache rows in L2.
    Device FP16 loads each lane's 8 contiguous dims as one 16-byte `U32x4`;
    host INT8 loads the lane's 8 codes as two `u32` words and hoists the
    shared-per-64 scale once per cell; host rows are resolved once per block
    into shared memory instead of once per lane.
  - `attend_select_softmax`: one 256-thread block per head over the global
    score array, preserving the original max/exp/sum loop and reduction order
    and therefore the exact probability values.
  - `attend_select_v_dev|host`: `n_head * ceil(width / 256)` blocks (144 at
    width 2051), 256 threads = one per head dim, each accumulating its chunk's
    cells in ascending order into a chunk partial. Host INT8 preloads the 4
    scale groups per cell into shared memory together with the row pointers.
  - `attend_select_finalize`: sums the chunk partials in ascending chunk
    order and applies the sigmoid output gate. Only this chunk-sum regrouping
    differs in arithmetic from the sequential cell loop; the kernel test
    compares it against old `attend_dense` over 700 cells (3 chunks) and
    measures max rel err 2.6e-5.
- **Measured decode** (GPU0, real 4096-token prompt + `prof_real2.bin`,
  greedy, generated after prefill):
  - ctx 8192, device FP16 KV: 63.3 -> 82.5 tok/s (100 tokens; ~12.1 ms/token).
  - ctx 262144, host INT8 KV: 40.5 -> 77.2 tok/s (60 tokens; ~13.0 ms/token).
  - ctx 524288, host INT8 KV: old ~44-46 -> 76.2 tok/s (60 tokens), meeting
    the Phase 6 non-MTP decode >=70 tok/s gate at 512k config.
  - Kernel sum after split at 262k (Nsight): selection attention ~1.17 ms/token
    total (`score 0.11 + softmax 0.02 + V 1.02 + finalize 0.01`) versus
    10.62 ms/token before; V shared row/scale preload further reduced it.
- **Validation:** clippy default+nvidia; lib 142 passed/1 ignored;
  `nvidia_kernels` 25/25 including new
  `attention_select_chunks_match_dense`; `nvidia_forward` 8/8 including
  host staging select test (bit-exact staging vs fallback); `nvidia_prefill`
  short+long; parity goldens token-exact. PTX artifact rebuilt (sm_89).

Remaining Phase 6 non-MTP decode budget after this change: `q8_gemv` ~4.5
ms/token over 553 launches (HC/GDN/shared-expert/attention projections, plus
~0.65 ms output head near bandwidth peak), `moe_wait` ~2.5-4 ms/token waiting
for demand uploads (expert cache misses/PCIe latency), `indexer_score_state`
~0.5 ms, router/top-k and MoE experts ~2 ms. Next non-MTP targets are fusing
the small Q8 projection launches and reducing MoE upload wait latency; the MTP
follow-up remains the path to the 200-235 tok/s headline target.

### Phase 6 follow-up 2 (decode q8 fusion, router warp top-k, indexer spread)

Non-MTP decode kernel profile after follow-up 1: `q8_gemv` 4.50 ms/token over
553 launches, `moe_wait` 3.47, select V 1.02 (now 0.49 after host row/scale
preload), router top-k 0.56, indexer score 0.49, MoE experts ~2.0, GDN
recurrence 0.28. The next round removed launches and short-kernel latency:

- **Fused Q8 launches** (all arithmetic bit-identical to the previous kernels,
  verified by new kernel test `q8_gemv_fusions_match_separate`):
  - `q8_gemv_dual`: one launch over a contiguous row stack `[out0 | out1]`,
    preserving each part's original `seg`, block layout and reduction order;
    optional `silu(v*scale)` folded into `out0`. Used for HC down+inject+silu
    (80/81 HC mixes; 2 launches remain per mix) and GDN beta+alpha.
  - `q8_gemv_dual_seg1`: specialized seg=1 contiguous pair for GDN qkv+z
    (`attn_qkv_gate` merged rows).
  - `q8_gemv_up_mix`: one warp per embedding element computes the 4 HC gate
    rows and their sigmoid mix in one pass, without materialising the `hc_dim`
    gate buffer (replaces HC up + `hc_mix_mean`; also used by final HC mix).
  - `q8_gemv_gateup_silu`: shared-expert gate/up dot products plus
    `silu(gate)*up` in one launch (replaces 3 launches).
  - Per-layer q8 launches dropped from ~19 to ~9; total graph nodes per token
    from ~1636 to ~1255 before router/indexer changes.
- **Router top-k warp-only:** `moe_router_topk` now uses one 32-thread warp,
  each lane holding 8 candidates (registers), and k rounds of warp-shuffle
  argmax + `shuffle_sync` winner broadcast + per-lane dead bitmask; no
  `sync_threads` barriers. Selection order/weights bit-identical to CPU in
  `moe_step_matches_cpu`; router kernel cost ~0.56 -> ~0.1 ms/token.
- **Indexer decode score spread:** `indexer_score_state` keeps the exact
  sequential per-block dot order but maps threads column-major over a fixed
  grid derived from `scores.len()` (`t = block + tid*grid`, grid =
  `ceil(max/32).min(256).max(ceil(max/256))`), spreading a 1k-block context
  from 4 SMs to ~32-256 blocks. The kernel still reads `state[DS_POS]` for the
  current block count. Indexer score phase core time dropped substantially
  with zero arithmetic change (`nvidia_kernels` state indexer test still
  bit-equal to scalar; `nvidia_prefill` long rms stayed 1.504e-1).
- **Graph-capture constraint found:** select decode uses CUDA segment graphs
  replayed across tokens, so kernel arguments and grid dimensions are baked at
  capture time. Passing host `pos+1` into `indexer_score_state` froze the score
  block count at capture (long prefill vs per-token test rms rose to 0.247
  while argmax still matched); fixing it to state-driven `nb` + capacity-fixed
  grid restored 0.1504.
- **Uploader findings (no code change):** `WORKERS=8` and `--expert-prefill
  off` were both neutral/slightly worse at ctx262k (~76-77 tok/s pre-fusion),
  so the remaining `moe_wait` (~3.5 ms/token, concentrated in ~8 layers with
  missed experts) is upload bandwidth/read latency bound rather than worker
  queue depth.
- **Measured decode** (GPU0, real 4096 prompt, greedy, `prof_real2`):
  - ctx 8192 fp16: 82.5 -> 91.0 tok/s (100 tokens, 1.10 s)
  - ctx 262144 int8: 77.2 -> 84.0 tok/s (60 tokens, 0.71 s)
  - ctx 524288 int8: 76.2 -> 81.6 tok/s (60 tokens, 0.74 s)
- **Validation:** clippy both; lib 142; `nvidia_kernels` 26 (new fusion test
  bit-exact); `nvidia_forward` 8 incl. staging select; `nvidia_prefill` short
  + long rms 1.504e-1; parity goldens token-exact; PTX sm_89 rebuilt.

Remaining non-MTP targets before MTP: `moe_wait` upload latency (overlap
per-expert ready inside gateup or host-side cache; workers/prefetch tuning was
neutral), q8 shared-attention projections (~0.4 ms), select V host kernel can
share each kv head across its 8 query heads (~0.3 ms), and further HC/GDN
launch or kernel tuning. MTP/speculative decode remains the separate follow-up
plan toward the 200-235 tok/s headline target.

Still outstanding from Phase 5: the 4K >=5.5k and 16K/32K >=6k prefill gates
and the 477k gate are not met yet. Main remaining gaps are attention without
cross-token KV reuse for arbitrary QSA selections, MoE upload/cache locality
(link floor + profile coverage), GDN tensor-core WY recurrence, and
host-backed KV attention path vectorization. Phase 6 non-MTP decode tuning and
the separate MTP follow-up remain open.

## Key files

- `src/backend/nvidia/kv.rs` (new): `KvFormat`, row layout, `KvLayer`,
  ring/host/stage access helpers, budget calculations.
- `src/backend/nvidia/device.rs`: `MappedBytes`, `kv_stream`.
- `src/backend/nvidia/session.rs`: host KV/ring/staged buffers, raw rings,
  prefix state, memory preflight, reset/restore rules.
- `src/backend/nvidia/forward.rs`: attention/KV launch path, host selection,
  segment/dense graphs, restore invalidation.
- `src/backend/nvidia/prefill.rs`: batched QSA selection, ring validity,
  `idx_keys_ext`, prefill staging/selection.
- `src/backend/nvidia/kernels.rs`, `nv-kernels/src/lib.rs`:
  fp16/int8 KV append + attention, indexer ring kernels, staging/prefill kernels.
- `src/backend/mod.rs`, `src/main.rs`, `doc/cli-arguments.md`: `--kv-cache`,
  `--kv-resident` (MTP `--spec` options belong to the follow-up plan).

## Decisions from feedback

1. **Default KV format:** use `--kv-cache auto` (default): `fp16` for
   device-only sessions (`cap <= kv_resident`), `int8` for host-backed sessions
   (`cap > kv_resident`). `fp16|int8` remain explicit overrides. This is the
   easiest path: existing exact tests stay on fp16 and 512k sessions use int8
   without extra flags.
2. **MTP scope:** MTP/speculative decoding is a follow-up plan. This plan stops
   at the non-MTP architecture and its decode/prefill gates; the 200-235 tok/s
   headline target is marked as the follow-up goal.
3. **Host RAM preflight:** use the trivial `/proc/meminfo` `MemAvailable` check
   in Phase 2 (skip if unavailable), plus the pinned-allocation error path.
4. **Target card:** performance gates target GPU0 first; GPU1 runs correctness
   and smoke validation only.
