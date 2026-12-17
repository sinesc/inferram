# P7: QSA selection on the GPU (nvidia backend beyond 2051 cells)

## Goal

Make the nvidia backend serve the full context window instead of stopping at 2051
cached cells. Today `forward::attn_step` returns an error past that point
(`MAX_DENSE_CELLS`), the CLI clamps `--ctx` to it, and long GPU turns end at
`finish_reason: "length"` around ~2018 tokens. This plan runs the lightning indexer
(block pooling + scoring) on device and wires the top-`width` cell selection into the
attention kernel, so a GPU session behaves like a CPU session: sparse attention over
`width` selected cells at any context length.

Acceptance:

1. `BACKEND=nvidia scripts/parity.sh` (3 short goldens) stays token-exact - the dense path
   must not change behaviour or numerics.
2. A GPU run that crosses position 2051 keeps producing tokens past it, ending
   `finish_reason: "stop"` or `"length"`, never the QSA error.
3. The selection contract is verified against the CPU ordering code on real score
   distributions (dump/compare, step 7.4), and the cross-backend token comparison
   (step 7.6) is run once with an explicit time approval because it needs ~10 min.
4. Decode speed past 2051 stays within 10% of the dense-at-2051 speed on this card
   (measured: `INFERRAM_STATS=1` + `scripts/bench.sh`).
5. `cargo fmt --check`, `cargo clippy --release --all-targets` (with and without
   `--features nvidia`), `cargo test --release --features nvidia` all clean; the plan is
   committed together with the implementation.

## Facts this plan relies on (verified against this repo and artifact; re-check if the artifact changes)

Model (`qwen4exp`, trunk `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`):

- `block_count` 41, `nextn_predict_layers` 1 -> `arch.n_layer` = 40 (MTP blk.40 is not run).
- 30 recurrent (GDN) layers, **10 full-attention layers** at trunk indices 3, 7, 11, ..., 39;
  `qwen4exp.attention.compress_ratios` = 4 there, 0 elsewhere.
- `head_count` 16, `head_count_kv` 2, `head_dim` 256, `gqa_group` 8, `embedding_length` 2048,
  `rope.dimension_count` 64, `rope.freq_base` 1e7, `context_length` 1048576.
- indexer: `head_count` 4, `key_length` 128, `top_k` 2048
  -> **selection width = top_k + ratio - 1 = 2051** (where `MAX_DENSE_CELLS` came from).
- indexer tensors are **already resident in VRAM**: `NvWeights::load` uploads every
  non-expert tensor, so `blk.N.indexer.k_proj.weight` [2048 -> 128] and
  `blk.N.indexer.q_proj.weight` [2048 -> 512] are in `resident` (dtype 30 = BF16 ->
  `bf16_gemv`) and `blk.N.indexer.{q,k}_norm.weight` [128] in `resident_f32` (dtype 0).
- `session::NvSession::new` already allocates, per QSA layer, `keys` = `cap * 128` f32 and
  `blocks` = `(cap / r) * 128` f32. `forward.rs` never reads or writes them today.

Reference semantics (`src/backend/cpu/model.rs`: `qsa_pool_block`,
`qsa_score_and_select`, `store_indexer_row`, `indexer_q_norm_rope`, `attn_position`):

1. Store the raw key `k_proj @ mixed` at `keys[pos]` (no norm, no rope).
2. When `r` consecutive positions complete: `pooled = mean(raw keys)` ->
   `rms_norm(indexer.k_norm)` -> `rope` at the block's **first** position -> `blocks[blk]`.
3. Query `q_proj @ mixed`, per head: `rms_norm(indexer.q_norm)` -> `rope` at `pos`.
4. `score(b) = sum_h relu(dot(q_h, block_b))` (relu per head, then summed over heads). The
   partial tail block (its `n_cached % r` present members) is pooled on the fly and gets
   `+1e9`.
5. Select the top-`width` **cells** by (score desc, cell index asc); each cell inherits its
   block's score; then sort ascending - that order is the attention order.
6. If `n_cached <= width` the selection covers every causal cell: identical to dense
   attention. The CPU takes that short circuit; the GPU sits exactly at it today.

Measured on this machine:

- CPU `qsa_score_and_select` (scoring + selection) at width 2051: 0.151 ms/layer at
  n=2100, 0.277 at 4096, 0.544 at 8192, 1.109 at 16384 (`tests/qsa_bench.rs`).
- **Pure selection** (`select_nth_unstable_by` + truncate + sort) over per-cell scores:
  0.034 ms/layer at n=16384, 0.137 ms at n=65536 (throwaway bench). Over 10 QSA layers that
  is ~0.34 ms/token at 16k, under 1% of a ~40 ms token.
- Session VRAM: 483 MiB at cap 16384 (KV f16 369 MiB + indexer caches 115 MiB), 116 MiB at
  cap 2051.
- Wall times that matter for the test plan: both backends are decode-only on GPU and the
  prototype CPU is ~9-15 tok/s, so a 2100-position lockstep run is ~10 min end to end.

## Design decisions (resolved here; do not re-litigate in code)

**D1 - Device scores, host top-k.** The indexer projections, block pooling and block
scoring run on the GPU; the score array (cap 16k: 4096 f32 = 16 KiB) returns over an
event-gated D2H and the top-k runs on the host. Justified by the measurement above, by
reusing the CPU's ordering code (one definition of ties, nothing to drift), and by the
`moe_step` precedent for hiding exactly this kind of round trip behind independent device
work. A device-side selection kernel is Phase B, conditional on measurement.

**D2 - The tail block lives in `blocks[n_full]`.** With `n_full = n_cached / r`, the tail
slot index always equals `n_full`, and when a block matures it is written to
`blocks[n_full - 1]` - the slot the previous step's tail occupied - so no separate tail
buffer is needed. This requires `blocks` sized `cap.div_ceil(r)`: today `cap = 2051, r = 4`
yields 512 rows while `n_full` reaches 512 (S2).

**D3 - One attention kernel.** `attend_dense` gains a `cells` slice parameter; `cells.len()
== 0` means identity (dense), which keeps the dense path's arithmetic untouched (same loop,
one uniform predicate) and avoids duplicating ~100 lines of tricky attention. `n_cells`
becomes the selected count, still `<= width <= 2051`, so the shared-memory `SCORES` array
and the kernel's `MAX_CELLS` bound stay as they are. If `cells.len()` turns out to be
unavailable inside the kernel, pass an extra `use_cells: u32` parameter instead.

**D4 - The `+1e9` tail bias is applied on the host**, to `scores[n_full]` when
`n_cached % r != 0`, as an f32 add (`s + 1e9f32`), mirroring the CPU expression. The score
kernel stays free of special-case parameters, and the bias dominates any pooling
difference, so the tail is selected on both backends.

**D5 - Key/block maintenance runs from token 0; query, pooling of the tail, scoring and
selection run only once `n_cached > width`.** The block cache is consumed later, so it must
be filled from the start; the indexer query feeds nothing but the scoring. Skipped work must
not change state: the pooled tail row is only written in the scoring branch and is
recomputed there every step.

**D6 - Selection state lives in `Scratch`, sized from `cap`** (`scores`, `cells`, pinned
staging for both, one event, one reused host `Vec`), not in the session. Sessions are
serialised on the single worker thread and `Scratch` is already the per-forward home.

**D7 - Drop the artificial cap, add a real preflight check.** `NvidiaBackend::context_limit`
goes back to the trait default (`None`), the CLI note disappears with it, and
`NvSession::new` refuses a `cap` whose `session_bytes` does not fit what the driver reports
free - naming both numbers - instead of failing on the 40th `DeviceBuffer::zeroed`.

**D8 - Guard the kernel's fixed 2051 bound against another artifact.** The shared `SCORES`
array and the `cells` buffer are sized `MAX_DENSE_CELLS`. `NvWeights::load` checks
`arch.indexer_top_k + max(compress_ratios) - 1 <= MAX_DENSE_CELLS` when QSA is present and
errors with the computed width, so an artifact with a larger budget fails at load instead of
corrupting attention.

## Step 1 - Shared selection core on the host (`src/backend/qsa_select.rs`, no feature gate)

New module `src/backend/qsa_select.rs`, declared from `src/backend/mod.rs` (ungated, so the
units run in a CPU-only build too).

```rust
/// Top-`width` cells by (score desc, index asc), ties by lower index, result sorted
/// ascending. The single ordering definition: the CPU reference and the nvidia host path
/// both call this. Requires 1 <= width <= scores.len().
pub fn select_cells(cell_score: &[f32], width: usize) -> Vec<u32> {
    debug_assert!(width >= 1 && width <= cell_score.len());
    let mut order: Vec<u32> = (0..cell_score.len() as u32).collect();
    order.select_nth_unstable_by(width - 1, |&x, &y| {
        cell_score[y as usize]
            .partial_cmp(&cell_score[x as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    order.truncate(width);
    order.sort_unstable();
    order
}

/// Expand per-block scores into the per-cell view and select. `scores` holds
/// `n_cached.div_ceil(r)` block scores, tail bias already applied by the caller.
pub fn cells_from_blocks(scores: &[f32], r: usize, n_cached: usize, width: usize) -> Vec<u32> {
    let mut cell_score = vec![0.0f32; n_cached];
    for (b, &s) in scores.iter().enumerate() {
        for c in (b * r).min(n_cached)..((b + 1) * r).min(n_cached) {
            cell_score[c] = s;
        }
    }
    select_cells(&cell_score, width)
}
```

Then change `cpu::model::qsa_score_and_select` to end with
`select_cells(&cell_score, width)` (delete its inline `order` block): same comparator, same
truncate, same final ascending sort, now shared by both backends.

Tests in the module:

- `select_cells` tie behaviour: equal scores -> lowest indices, result ascending.
- `cells_from_blocks` == `select_cells` on a hand-expanded cell array: random scores with
  injected duplicates, `width == n_cached`, tail sizes 0..3 at `width = 2051` (the mid-block
  cut case), and the property that the result is ascending, of length `width`, a subset of
  `0..n_cached`, and contains every tail cell.
- Deterministic LCG for the random cases (no new dependencies).

## Step 2 - Session buffers (`src/backend/nvidia/session.rs`)

- `blocks` allocation `(cap / r)` -> `cap.div_ceil(r)` (D2), with `session_bytes` using the
  same expression so accounting matches reality.
- One shared formula: `pub fn n_blocks(n: usize, r: usize) -> usize { n.div_ceil(r) }`, used
  by the buffer sizing, the scratch allocation and the score launch.
- Preflight (D7), before any allocation:

```rust
let need = session_bytes(arch, cap);
let free = gpu.free_bytes().unwrap_or(usize::MAX);
if need + device::CACHE_OVERHEAD_BYTES > free {
    return Err(ModelError(format!(
        "session of {cap} positions needs {} MiB but only {} MiB is free; lower --ctx or --vram-reserve-mib",
        need / (1 << 20),
        free / (1 << 20),
    )));
}
```

## Step 3 - Device kernels (`nv-kernels/src/lib.rs`)

Rebuild with `scripts/build-nv-kernels.sh sm_89` (writes `artifact/qwen4_sm89.ptx`, embedded
by the host; needs `CUDA_OXIDE_ROOT=/workspaces/Projekte/cuda-rust`, CUDA 13.2, the pinned
1.99.1 toolchain). Toolchain facts that bit before: changing `--arch` needs
`cargo-oxide clean` or stale PTX is kept; device math is libdevice (a few ULP off glibc), so
nothing computed here may be asserted bit-equal to the host; warp collectives must sit in
warp-uniform control flow; `#[unroll]` does not handle ranged loops with step.

**3a. `indexer_pool`** - one block's `mean -> rms_norm -> rope`, mirroring
`qsa_pool_block` including the reduction order (dim is 128 for this family):

```rust
#[kernel]
pub fn indexer_pool(
    keys: &[f32],          // raw keys [position][dim]
    k_norm: &[f32],        // [dim]
    out: &mut [f32],       // [dim] pooled key for this block
    start: u32, end: u32,  // rows to average (end - start <= r)
    dim: u32, eps: f32, theta_scale: f32, n_rot: u32, rope_pos: u32,
) {
    let tid = thread::index_1d().get() % 256;
    let d = dim as usize;
    let rows = (end - start) as usize;
    static mut X: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut SS: SharedArray<f32, 1> = SharedArray::UNINIT;
    if tid < d {
        let mut sum = 0.0f32;
        let mut m = 0;
        while m < rows { sum += keys[(start as usize + m) * d + tid]; m += 1; }
        unsafe { X[tid] = sum / rows as f32 };
    }
    thread::sync_threads();
    if tid == 0 {
        // one thread, index order: the same sequence as the CPU rms_scale
        let mut ss = 0.0f32;
        for i in 0..d { let v = unsafe { X[i] }; ss += v * v; }
        unsafe { SS[0] = (ss / d as f32 + eps).sqrt() };
    }
    thread::sync_threads();
    if tid < d {
        let s = 1.0 / unsafe { SS[0] };
        unsafe { out[tid] = X[tid] * s * k_norm[tid] };  // rms_norm_gamma operand order
    }
    thread::sync_threads();
    if tid == 0 {
        // rope_text / the existing `rope` kernel body, same theta sequence
        let half = (n_rot / 2) as usize;
        let mut theta = rope_pos as f32;
        let mut p = 0;
        while p < half {
            let c = theta.cos();
            let sn = theta.sin();
            let x0 = out[p];
            let x1 = out[p + half];
            out[p] = x0 * c - x1 * sn;
            out[p + half] = x0 * sn + x1 * c;
            theta *= theta_scale;
            p += 1;
        }
    }
}
```

**3b. `indexer_score`** - one thread per block score, heads and dims in index order (the
same accumulation sequence as the reference `score_of`; no warp collectives needed):

```rust
#[kernel]
pub fn indexer_score(blocks: &[f32], q_idx: &[f32], scores: &mut [f32], n_heads: u32, dim: u32) {
    let t = thread::index_1d().get();
    if t >= scores.len() { return; }
    let d = dim as usize;
    let mut score = 0.0f32;
    let mut h = 0;
    while h < n_heads as usize {
        let mut dot = 0.0f32;
        for i in 0..d { dot += q_idx[h * d + i] * blocks[t * d + i]; }
        score += dot.max(0.0);            // relu per head, then sum (reference)
        h += 1;
    }
    scores[t] = score;
}
```

At cap 16384 that is 4096 threads x 512 MACs per layer, reading the 2 MiB pooled-block array
once instead of every raw key.

**3c. `attend_dense` gains the cell indirection** (D3): extra `cells: &[u32]` parameter, and
in phase 1 (K reads) and phase 3 (V reads)

```rust
let use_cells = cells.len() > 0;
// per selected index c:
let cc = if use_cells { unsafe { cells[c] } as usize } else { c };
// kv_k[cc * n_kv * HD + kvh * HD + d], same for kv_v; SCORES stays indexed by c
```

Keep `n_cells <= MAX_CELLS (2051)` as a hard guard (it now bounds the selected count; D8
guards the artifact numbers).

## Step 4 - Host kernel wrappers (`src/backend/nvidia/kernels.rs`)

Add `Function` fields plus `resolve("indexer_pool")` / `resolve("indexer_score")` entries and
follow the existing marshalling style (every PTX parameter as a `&mut`, slices as pointer +
element-count pairs, host-side shape checks before launch):

- `indexer_pool(&self, gpu, keys: &DeviceBuffer<f32>, k_norm: &DeviceBuffer<f32>, out_ptr: cuda_core::sys::CUdeviceptr, start: u32, end: u32, dim: u32, eps: f32, theta_scale: f32, n_rot: u32, rope_pos: u32)`
  - one block of 256 threads; the caller computes `out_ptr` as `blocks.cu_deviceptr() + row * dim * 4`
    (precedent: `gdn_l2_norm_ptr`, `q5k_gemv_ptr`); check `dim <= 128`, `end > start`,
    `end - start <= 8`.
- `indexer_score(&self, gpu, blocks, q_idx, scores, n_blocks: u32, n_heads: u32, dim: u32)`
  - `blocks = (n_blocks as usize).div_ceil(256)`; checks `blocks.len() >= n_blocks * dim`,
    `q_idx.len() >= n_heads * dim`, `scores.len() >= n_blocks`.
- `attend_dense(...)`: insert a `cells: &DeviceBuffer<u32>` argument (pass a zero-length
  buffer for dense; `session.rs` already creates one for an unused `ple_hist`) and keep the
  existing checks.

## Step 5 - Wire it into the decode step (`src/backend/nvidia/forward.rs`)

`Scratch` additions (D6), allocated in `Scratch::new` from `cap` and the arch numbers:

```
// QSA indexer (attention layers with compress_ratio > 0 only)
idx_k: DeviceBuffer<f32>,              // [indexer_dim] raw key for this position
idx_q: DeviceBuffer<f32>,              // [indexer_n_heads * indexer_dim] gemv output
idx_qn: DeviceBuffer<f32>,             // same, after rms_norm (rms_norm needs out != in)
scores: DeviceBuffer<f32>,             // [n_blocks(cap, r)]
cells: DeviceBuffer<u32>,              // [MAX_DENSE_CELLS]
cells_empty: DeviceBuffer<u32>,        // zero-length: the dense path's "identity" marker
scores_pinned: PinnedHostBuffer<f32>,  // [n_blocks(cap, r)] staging for the D2H
cells_pinned: PinnedHostBuffer<u32>,   // [MAX_DENSE_CELLS] staging for the H2D
scores_host: Vec<f32>,                 // reused, holds the biased copy for selection
scores_event: CudaEvent,               // marks the score D2H complete
```

In `attn_step`, replace the `pos + 1 > MAX_DENSE_CELLS` rejection with the width
computation (`let width = (a.indexer_top_k + r - 1).min(MAX_DENSE_CELLS); let r =
a.compress_ratios[il];` and a hard error if `r == 0` on an attention layer, which `arch.rs`
already rejects), then per attention layer:

```
// always (D5): raw key -> keys[pos]; completed block -> blocks[n_full - 1]
k.bf16_gemv(gpu, w.resident!("{b}indexer.k_proj.weight")?, mixed, &mut s.idx_k, a.n_embd as u32)?;
memcpy_dtod_async(keys.ptr + pos * dim * 4, s.idx_k.ptr, dim * 4, gpu.stream);
if (pos + 1) % r == 0 {
    let blk = (pos + 1) / r - 1;
    k.indexer_pool(keys, k_norm, blocks.ptr + blk * dim * 4,
                   pos + 1 - r, pos + 1, dim, eps, ts, n_rot, (blk * r) as u32)?;
}

let n_cached = pos + 1;
let dense = n_cached <= width;
if !dense {
    // query: gemv, then per-head norm + rope with two existing kernels.
    // rms_norm takes x and out separately (rows = len/n), so it writes idx_qn;
    // rope then rotates the 4 heads in place (heads = len/head_dim).
    k.bf16_gemv(gpu, w.resident!("{b}indexer.q_proj.weight")?, mixed, &mut s.idx_q, a.n_embd as u32)?;
    k.rms_norm(gpu, &s.idx_q, q_norm, &mut s.idx_qn, dim as u32, eps)?;
    k.rope(gpu, &mut s.idx_qn, dim as u32, n_rot as u32, pos as u32, ts)?;
    let n_full = n_cached / r;
    if n_cached % r != 0 {
        // partial tail block, recomputed every step (D5), lives in blocks[n_full] (D2)
        k.indexer_pool(keys, k_norm, blocks.ptr + n_full * dim * 4,
                       n_full * r, n_cached, dim, eps, ts, n_rot, (n_full * r) as u32)?;
    }
    let nb = n_cached.div_ceil(r);
    k.indexer_score(blocks, &s.idx_qn, &mut s.scores, nb as u32, n_idx_h as u32, dim as u32)?;
    // event-gated D2H, overlapped by the q/k/v projections queued right after it
    memcpy_dtoh_async(s.scores_pinned.as_mut_ptr(), s.scores.ptr, nb * 4, gpu.stream);
    s.scores_event.record(&gpu.stream)?;
}

// unchanged: attn_q / attn_k / attn_v gemvs, qk_prep, kv_append
// ...

if dense {
    k.attend_dense(gpu, &s.qg, kbuf, vbuf, &s.cells_empty, &mut s.attn_gated, n_cached, ...)?;
} else {
    s.scores_event.synchronize()?;                    // scores_pinned is valid now
    s.scores_host.clear();
    s.scores_host.extend_from_slice(&s.scores_pinned.as_slice()[..nb]);
    if n_cached % r != 0 {                            // D4: f32 +1e9 tail bias
        s.scores_host[nb - 1] = s.scores_host[nb - 1] + 1e9f32;
    }
    let sel = qsa_select::cells_from_blocks(&s.scores_host, r, n_cached, width);
    debug_assert_eq!(sel.len(), width);
    s.cells_pinned.as_mut_slice()[..width].copy_from_slice(&sel);
    memcpy_htod_async(s.cells.ptr, s.cells_pinned.as_ptr(), width * 4, gpu.stream);
    k.attend_dense(gpu, &s.qg, kbuf, vbuf, &s.cells, &mut s.attn_gated, width as u32, ...)?;
}
```

Implementation notes:

- Both transfers go on `gpu.stream` (the compute stream) exactly as `moe_step` does; the
  stream is in-order, so the upload is guaranteed visible to the attention kernel and the
  only host-side requirement is not to touch `scores_pinned` before
  `scores_event.synchronize()`.
- Pinned staging for both directions (like `sel_pinned` / `table_pinned`), so no pageable
  copies and no allocation per step; `scores_host` is reused.
- The `bf16_gemv` + `memcpy_dtod` pair for the raw key can become one launch later by adding
  a `bf16_gemv_ptr` variant (precedent: `q5k_gemv_ptr`) that writes straight into
  `keys[pos]`; do that only if step 7.7 shows the extra launch mattering.
- Optional `INFERRAM_QSA_DUMP=<path>`: one line per (step, layer) with `pos`, `n_cached`,
  `nb`, the scores and the selected cells. This is what step 7.4 checks the contract with,
  and what makes a selection-related divergence explainable after the fact.
- `INFERRAM_STATS=1` gains a per-request line: tokens served through the selection path and
  the smallest observed boundary margin (`scores[width-1] - scores[width]`), which is the
  evidence for calling a golden mismatch a tie.

## Step 6 - Remove the cap, keep the diagnostics (`src/backend/nvidia/mod.rs`, `src/backend/nvidia/weights.rs`, `README.md`)

- Delete `NvidiaBackend::context_limit` and the `cap.min(forward::MAX_DENSE_CELLS)` in
  `new_session`; keep the `resize_cache(0, false)` re-measurement and the startup line, which
  now report the bigger session and the correspondingly smaller cache ceiling.
- Keep the trait method and `main.rs::effective_ctx` as generic machinery (other backends or
  future limits can use them).
- `forward::MAX_DENSE_CELLS` stays but its comment changes: it is the selection width bound
  (kernel shared memory + cell buffer), not a context limit.
- Add the D8 guard to `NvWeights::load`.
- `stats_lines`: add the QSA line from step 5.
- README: the nvidia section says the backend is capped at 2051 positions and lists "QSA
  selection beyond 2051 cells" as not-on-GPU (4 places: the `--backend` paragraph, the
  Context paragraph, the layout note, and the P6b line in `dev/plans/nvidia-backend-plan.md`).
  Rewrite them, and say plainly that prompt feeding is still one token at a time, so a 16k
  prompt still costs minutes before the first reply.

## Step 7 - Tests and validation (repo root; times are for this artifact on this card)

Build first: `scripts/build-nv-kernels.sh sm_89 && scripts/build.sh --features nvidia`.

1. `cargo test --release` (no features): the new `qsa_select` units plus everything else.
   ~1 min. This is the CPU-parity guard for step 1's refactor.
2. `cargo test --release --features nvidia`: full suite; GPU tests skip without
   `INFERRAM_NVIDIA_TEST=1`. ~2 min.
3. Kernel-level (`tests/nvidia_kernels.rs`, gated, needs a free GPU):
   `indexer_pool` vs a host mirror of `qsa_pool_block` (dim 128, 4 heads, r 4, ~300 blocks,
   assert max rel err <= 5e-7) and `indexer_score` vs a host mirror of `score_of`
   (<= 1e-5 relative, plus an assertion that the *descending order* of the score vector
   matches, since order is what selection consumes). ~3 min including module load.
4. Selection contract on real scores (gated, the cheap correctness gate for the crossover):
   run the GPU over ~2100 positions with `INFERRAM_QSA_DUMP=/tmp/qsa.txt` (~2 min including
   model upload), then a host test reads the dump and asserts for every dumped step/layer
   that `cells_from_blocks(scores, r, n_cached, width)` equals the cells the backend used,
   that the tail cells are present, and that cells are ascending with length `width`.
   Catches every host/device contract bug without a 10-minute CPU run.
5. Crossed threshold live check (~4 min): `CUDA_VISIBLE_DEVICES=0 INFERRAM_STATS=1
   target/release/inferram serve --backend nvidia --ctx 8192` and the P6b request; expect a
   reply well past 2018 tokens ending `stop` or `length`, the QSA stats line active, no
   `error`, and no VRAM exhaustion (`INFERRAM_VRAM_PROBE=1 ... --test nvidia_load` gives the
   free-memory baseline).
6. Cross-backend token comparison, ~10 min, **needs explicit approval before running**
   (project rule: no test over 5 min without a heads-up): `tests/nvidia_forward.rs` extended
   with a QSA case - the same 2100 ids through both backends, compare ids step by step for
   the generated tokens; on mismatch print step, layer, boundary margin, and the top-1/top-2
   logit margin so the divergence is classified (tie vs bug) instead of argued about.
   Acceptance follows the standing GPU policy: token-exact, or divergence proven numeric.
7. Perf (`scripts/bench.sh`, plus step 5's stats): decode tok/s past 2051 vs the
   dense-at-2051 baseline; target within 10%. Record the numbers in this plan's P7 section of
   `dev/plans/nvidia-backend-plan.md` when committing.
8. Long golden `INCLUDE_LONG=1 BACKEND=nvidia scripts/parity.sh` (16k prompt through the
   decode-only path, 10-15 min): run once with approval, as the closing check on selection
   quality at 4096 blocks; if it diverges, apply the margin evidence from step 6.

## Risks and mitigations

- **Selection flips against the CPU golden.** Device pooling/scoring differ from the host by
  libdevice and fma rounding (a few ULP; 3e-7 measured on comparable kernels in P1), and a
  near-tie at the width boundary changes the attended set, which can change a token.
  Mitigated by the boundary-margin counter, the established tie policy, and by scoring on
  the device in one place rather than mixing two scoring implementations.
- **Host round trips per layer.** Ten waits plus ten uploads per token. D1's measurements,
  the `moe_step` overlap pattern (the projections, `qk_prep` and `kv_append` are queued before
  the wait), and Phase B if the measured cost exceeds the target.
- **VRAM at long context.** A 16k session costs 483 MiB, so the expert cache gives up ~370
  MiB and evicts more; the preflight (S2) plus P6b's `resize_cache` keep the accounting
  honest and the stats line makes the trade visible.
- **cuda-oxide sharp edges.** Fixed-shape `SharedArray<f32, 128>` in `indexer_pool` (assert
  `dim <= 128` host-side), warp-uniform requirement for collectives, stale PTX when the arch
  flag changes, and no `&mut` to a `static mut` (index inside `unsafe` blocks).

## Phase B (only if step 7.7 shows the host round trips cost more than ~5% of decode)

Device-side selection so nothing leaves the card: a `qsa_select_cells` kernel taking
`scores[nb]` and writing `cells[width]`, finding the k-th element with a two-level 8-bit
histogram over the orderable-integer image of the f32 scores (count pass, gather pass, ties
resolved by ascending index using an atomic ticket - same total order as
`select_cells`, and the `beats()` comparator in `moe_router_topk` is the precedent for
encoding it). Acceptance: identical cell lists to `cells_from_blocks` for the same score
arrays, checked in `tests/nvidia_kernels.rs` from a fixed buffer.

## Out of scope

Batched prefill on GPU (prompt tokens are still fed one at a time), MTP, a native sm_120a
artifact, changes to the indexer's caching scheme (block size, top_k), and any CPU change
beyond sharing `select_cells`.

## Implementation results (2026-12-17, committed with the implementation)

Everything above was built as described; three places deviated on purpose:

- `indexer_pool` accumulates the sum of squares in **f64**, not f32. `cpu::kernels::rms_scale`
  sums in f64 and only then narrows, so an f32 block reduction would have shifted every pooled
  key; with the f64 accumulator the pooled rows match the reference to 2.4e-7 absolute.
- The selection trace is symmetric: `qsa_select::dump_selection` is called by BOTH backends
  (the CPU from inside `qsa_score_and_select`, the nvidia path from `attn_step`) in one format.
  That is what made the divergence below attributable instead of arguable.
- `boundary_margin` is measured at **block** level. A cell-level gap at the cut is always
  exactly 0 (the boundary block's cells share one score), so the cell view measures nothing.

### Verified

| Check | Result |
| --- | --- |
| `indexer_pool` vs `qsa_pool_block` | max abs err 2.384e-7 (rel 1.17e-5 where the rotation cancels) |
| `indexer_score` vs the reference `score_of` | max rel err 2.736e-7, score ranking preserved |
| Selection from device scores | identical cell lists to `qsa_score_and_select` (synthetic, 20 of 67 cells) |
| `attend_dense(identity cells)` | bit-identical to the dense run |
| `attend_dense(selected cells)` | matches a host reference over the same rows (< 1e-4) |
| Parity, 3 goldens | token-exact on cpu and on nvidia |
| `cargo test --release --features nvidia` | 138 passed, 0 failed; clippy clean with and without the feature; fmt clean |
| Crossover lockstep (`INFERRAM_NVIDIA_CROSSOVER=1`) | 2179 steps, 67 past the threshold, 680 device selections, **0 token mismatches**, min boundary margin 6.5e-4, 333 s |
| GPU determinism | two runs of the same 2379-token prefix: identical dumps and identical top-3 logits |
| Long generation (the P6b symptom) | 3000 delta chunks streamed past the old 2018-token wall, `finish_reason: length`, `[DONE]`, usage present; the follow-up request answers instead of returning nothing |
| Perf past 2051 cells | 24.3 tok/s (vs 26.6 dense at ~1820 cells, 25.4 at the old cap) - within the 10% target |
| VRAM at cap 16384 | session 483 MiB, expert cache cap 11146 MiB (was 11466 at the 2051 cap), 22233 evictions, zero allocation failures |

### The one divergence found, and its classification

On a realistic 2343-token prompt the CPU and GPU greedy streams agreed for 36 of 120 generated
tokens. Dumping both backends' selections for the same 2379-token prefix (3280 layer-steps,
10 QSA layers x 328 positions) shows why, and shows it is not the selection logic:

- mean cells swapped out of 2051, per QSA layer: 0.01, 0.00, 0.02, 0.58, 5.8, 15.0, 19.5, 25.6,
  24.4, 25.0 - i.e. **exact agreement in the early layers, monotonically worse with depth**,
  which is the signature of upstream activation drift, not of a scoring difference.
- score deltas follow the same shape: max rel 5.6e-6 in layer 0 up to 2.2e-1 in layer 9.
- at the diverging step the block-level boundary gap in layer 0 was 3.9e-4 against cross-backend
  score noise of ~1e-4, and the CPU's own top-1/top-2 logit margin was 0.0151 while CPU-vs-GPU
  logit deltas at that position measured 0.03-0.16. The flip is smaller than the disagreement
  between the two engines, so it is a tie under the standing GPU policy (no nvidia-specific
  golden, per review).

Conclusion recorded: P7 makes long GPU contexts *work*; byte-identical long-context token
streams between backends are not achievable at this numeric fidelity, and the dump tooling is
the way to tell a tie from a bug in the future.

### Side fix found while validating

`tests/nvidia_load.rs::nvidia_load_and_cache` had been failing since P6b (silently, because it
is env-gated): it forced the cache cap to 0 to create eviction pressure, but at cap 0 `insert`
evicts the blob that was just added - which is still borrowed by its consumer - so recycling is
correctly impossible and the pool could not show reuse (12 reuses / 144 allocs). The test now
checks the degenerate cap separately and applies realistic pressure (cap ~2 blobs), where
pooling is strong: 51 evictions, 147 reuses, 12 allocs, and the assertions were tightened to
require at least half of the uploads to come from the pool.

## Open questions (resolved at review)

1. The two runs above the 5-minute budget were approved and executed on request: the crossover
   lockstep (333 s) and the dump comparisons; `longctx16k` through `scripts/parity.sh` was left
   as a manual check (the 16k prompt costs 10+ min of decode-only prefill for information the
   2379-token comparison already provided).
2. Validation used GPU0, as decided.
3. No nvidia-specific golden was added; the long-context comparison is documented as margin
   evidence in the table above instead.
