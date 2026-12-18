# NVIDIA batched prefill plan (P11)

## Goal and measured baseline

GPU prefill currently runs the decode path one token at a time: every prompt
token re-reads all dense weights (~1.85 GB), re-runs the output head (540 MB),
and syncs through `mark_done`/`wait_token`. Measured on this machine
(`inferram forward --prompt <601-token prompt>`, warmed profile):

| | GPU0 (5070 Ti) | GPU1 (4060 Ti) | Strata GPU0 | Strata GPU1 |
|---|---:|---:|---:|---:|
| prefill tok/s | 98 | ~48 | 6229 | 1689 |

Target with batched prefill (chunk B = 16):

- **GPU0: 98 -> ~500-650 tok/s (5-6x)**; the 601-token prompt drops from 6.1 s
  to ~1 s.
- **GPU1: ~48 -> ~150-250 tok/s (3-4x)**; GPU1 is capped by the x2 copy link:
  at the measured ~3% expert miss rate a chunk uploads ~250 MB (80 ms at
  3.1 GB/s), which is the floor for any B at the current cache size.
- Long context (16K): 2-4x; per-position QSA selection and capped-width
  attention stay sequential per position.

Not in scope: Strata-level GEMM tiling (we keep the dequant-fused FMA
arithmetic), spec decode, sm_120, multi-GPU, chunked WY-form GDN.

## Invariant: batched output matches the per-token GPU path

The batched path must produce the **same logits** as running the existing
per-token path (`--prefill-batch 1`) over the same tokens. Every new batched
kernel reproduces the existing kernel's per-(token, row/element) accumulation
order, so in practice results are bit-identical; the acceptance gate is
`max |dlogit| <= 2e-4` between the two paths (the same tolerance as the
CPU/GPU lockstep test) plus exact golden-token parity, in case a reduction
order has to change. Concretely:

- `q8_gemm` keeps `q8_gemv`'s lane/block mapping, `q8_seg` split, and
  shared-memory fold order per (row, token); it only removes redundant weight
  loads by computing up to `TILE = 8` tokens per warp.
- `f32_gemm`/`bf16_gemm` keep the per-lane `i += 32` strided order and
  warp reduce of `f32_gemv`/`bf16_gemv`.
- Batched elementwise/norm/conv/recurrence/attention kernels are per-row copies
  of the single-token kernels (same reduction trees, same formulas).
- Grouped MoE kernels call the existing `*_row_dot` helpers unchanged and keep
  the top-k slot accumulation order (`weighted_add` loop order).

Gate: for a prompt, `forward` with chunk size 16 and chunk size 1 must agree to
`max |dlogit| <= 2e-4`, and the parity goldens must pass unchanged. Kernel
unit tests still assert per-row equality against the single-token kernel
(exact f32 where the order is unchanged, `<= 1e-5` relative otherwise).

## Configuration

- `DEFAULT_PREFILL_BATCH = 16`, `MAX_PREFILL_BATCH = 256`. The limit is only a
  sanity cap: nothing in the algorithm requires a small B (unlike llama.cpp,
  which needs per-position logits/activations for its whole batch, we keep only
  the last token's logits). The batched scratch is `~401 KiB/token` plus up to
  `~8 KiB/token` of long-context cell rows:

  | B | scratch + cells | share of GPU1 cache (10.6 GB) |
  |---:|---:|---:|
  | 16 | 6.4 MiB | 0.06% |
  | 64 | 25.6 MiB | 0.24% |
  | 256 | 102.3 MiB | 0.95% |
  | 512 | 204.5 MiB | 1.9% |

  `PrefillScratch` is allocated for the **configured** batch, not for the
  maximum, so a default session pays 6.4 MiB (about 0.1 slot/layer on GPU1).
  Account the scratch in the session preflight (`NvSession::new` free-VRAM
  check) so an over-large `--prefill-batch` fails with a clear message.
- B choice is a throughput tradeoff measured in B0/B3: larger B amortises the
  per-layer host sync and dense weights better (and lets the hot-expert
  token-tiling reuse weights across more tokens), but once `B` touches more
  distinct experts per layer than the slab holds (~142-149 slots), every chunk
  reloads the excess over the copy link. Rough estimate at B=256: GPU1 link
  traffic ~33 MB/token (~94 tok/s cap) vs ~16 MB/token at B=16 (~180 tok/s
  cap), while GPU0 (x16 link) can prefer larger B.
- `NvidiaBackend` gains `batch: usize`; `prefill_batch()` returns it;
  `set_prefill_batch(n)` stores `n.clamp(1, MAX_PREFILL_BATCH)` and prints a
  one-line note when `n > MAX_PREFILL_BATCH` or `n == 0`. `--prefill-batch`
  already reaches `set_prefill_batch` in `forward`/`generate`/`serve`.
- `NvidiaBackend::new_session(cap)` passes `self.batch` to `NvSession::new`,
  which allocates `PrefillScratch` sized `bt = batch` (None when `batch == 1`).
  `resize_cache(0)` then sees the scratch VRAM.
- `NvidiaBackend::forward(sess, tokens)`:
  - `tokens.len() == 1 || self.batch == 1`: the existing decode loop
    (`forward_token` per token), unchanged. Decode, doorbells, `moe_wait`,
    `LOOKAHEAD_LAYERS`, `service()` all stay as they are.
  - otherwise: chunked prefill path (below); the final token's logits are
    returned.
- Phase B0 measures the per-layer unique-expert curve (see Steps) and fixes the
  default B (16 tentatively).

## Chunked forward

New module `src/backend/nvidia/prefill.rs`.

```text
forward(sess, tokens):
    chunks = tokens.chunks(batch)
    for chunk in chunks:
        forward_chunk(gpu, k, w, sess, chunk, pos0)   // all layers, all B positions
        pos0 += chunk.len()
    // head for the last token only:
    copy res row (B-1) of the last chunk into decode Scratch.res
    hc_mix_final(gpu, k, w, decode_scratch)            // existing forward.rs fn
    q8_gemv(output.weight, decode_scratch.mixed -> decode_scratch.logits)
    memcpy_dtoh_async(logits_pinned, logits, vocab*4)
    wait for D2H (event query spin), return logits_pinned[..vocab].to_vec()
```

`forward_chunk` per chunk (positions `pos0 .. pos0+B`):

```text
tok_ids H2D (pinned B u32 -> device)
q5k_embed_batch(token_embd, x, tok_ids, emb_blocks, B)
hc_bcast_batch(x, res, n_embd, hc_count, B)
for il in 0..n_layer:
    if ple_layers.contains(il):  ple for p in 0..B (per position, see below)
    hc_mix_batch(il, "attn")
    if recurrent[il]: gdn_step_batch(...)   else attn_step_batch(...)
    hc_combine_batch
    hc_mix_batch(il, "ffn")
    moe_step_batch(il)                       // grouped experts, see below
    hc_combine_batch
sess.pos += B
w.profile_end_token() x B                        // B/2 decay passes, matches B tokens
```

Slot counters (`ssm_slot`, `kv_slot`, `idx_slot`) increment per layer exactly
as in `forward_token`; each layer's batched step uses its slot for all B rows.
The decode path's `begin_token` / `mark_done` / `wait_token` / doorbell
protocol is **not** used here.

### PrefillScratch

Every per-token buffer is `[cap_b][per-token size]`; allocated once in
`NvSession::new`:
- core: `x[n_embd]`, `res[hc_dim]`, `xn[hc_dim]`, `mixed[n_embd]`,
  `lo[hc_low_rank]`, `gate[hc_dim]`, `inject[hc_count]`, `block_out[n_embd]`;
- GDN: `qkv[ssm_conv_channels]`, `z[ssm_inner]`,
  `beta_raw/alpha_raw/beta/g[ssm_v_heads]`, `g_conv[ssm_conv_channels]`,
  `qn/kn[ssm_state*ssm_k_heads]`, `o/g_gn[ssm_inner]`;
- attn: `qg[2*head_dim*n_head]`, `kk/vv_a/kn_a[head_dim*n_head_kv]`,
  `attn_gated[head_dim*n_head]`, `idx_k[indexer_dim]`,
  `idx_q/idx_qn[indexer_n_heads*indexer_dim]`;
- moe: `logits_r[n_expert]`, `sel[cap_b*n_expert_used]`,
  `weights_m[cap_b*n_expert_used]`, `g_sh/u_sh[n_ff_shexp]`, `sh[n_embd]`,
  `shgate[1]`, `act[cap_b*n_expert_used*n_ff_exp]`,
  `contribs[cap_b*n_expert_used*n_embd]`, `entries[cap_b*n_expert_used]`
  (device, fed from the pinned staging buffer), `tok_ids[cap_b]` (device, fed
  from pinned);
- single-row QSA staging as in decode `Scratch`: `scores[score_slots]`,
  `scores_pinned`, `cells`/`cells_pinned[MAX_DENSE_CELLS]`, `scores_event`;
  plus `cells_rows_pinned[cap_b * width_max] u32` and
  `cell_counts_pinned[cap_b]` where `width_max = indexer_top_k + ratio_max - 1`;
- single-row PLE staging as in decode `Scratch` (`emb`, `ple_key`, `ple_val`,
  `query`, `key_n`, `gated`, `ple_gn`, `ple_co`, `res_row`, `emb_host`);
- pinned host staging: `sel_pinned[cap_b*k] u32`, `weights_pinned[cap_b*k] f32`,
  `entries_pinned[cap_b*k] u32`.

## Batched dense kernels

All new kernels go in `nv-kernels/src/lib.rs` with launchers in
`kernels.rs` (same parameter-marshalling pattern, host shape checks, `blockDim
= 256`), and the PTX artifact is regenerated.

### `q8_gemm` (bit-identical to `q8_gemv`)

```rust
/// out[t*rows + r] = dot(dequant(w[r]), x[t]) for t in 0..bt.
/// Same per-(t, r) arithmetic as q8_gemv: same 2-blocks-per-step lane
/// mapping, same block order, same seg split and fold order.
#[kernel]
pub fn q8_gemm(w: &[u8], x: &[f32], out: &mut [f32], nb: u32, rows: u32, bt: u32, seg: u32) {
    const TILE: usize = 8;
    let gid = thread::index_1d().get();
    let wid = (gid / 32) as usize;
    let lane = (gid % 32) as usize;
    let wb = wid % 8;
    let seg = seg.max(1).min(8) as usize;        // 1 | 2 | 4 | 8
    let gpb = 8 / seg;                           // (row, tile) groups per block
    let group = (wid / 8) * gpb + wb / seg;
    let part = wb % seg;
    let rows = rows as usize;
    let bt = bt as usize;
    let ntiles = bt.div_ceil(TILE);
    let tile = group % ntiles;
    let row = group / ntiles;
    let valid = row < rows;
    let nb = nb as usize;
    let per = nb.div_ceil(seg);
    let lo = part * per;
    let hi = (lo + per).min(nb);
    let b0 = tile * TILE;
    let ntok = if valid && b0 < bt { (bt - b0).min(TILE) } else { 0 };
    let mut a0 = 0.0f32; /* .. a1..a7 */
    if valid && lo < hi && ntok > 0 {
        let g = lane / 16;
        let j = lane % 16;
        let base = row * nb * 34;
        // SAFETY: x holds bt*nb*32 floats (256-byte aligned)
        let xv = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const F32x2, bt * nb * 16) };
        let nfull = (hi - lo) / 2;
        let mut p = 0;
        while p < nfull {
            let b = lo + 2 * p + g;
            let o = base + b * 34;
            let d = f16_bits_to_f32(load_u16(w, o));
            let q = load_u16(w, o + 2 + 2 * j);
            let xb = b * 16 + j;
            // one weight load, up to 8 token FMAs; the branch is warp-uniform
            if ntok > 0 { let xq = xv[(b0 + 0) * nb * 16 + xb].to_array();
                          a0 += (q & 0xff) as u8 as i8 as f32 * d * xq[0];
                          a0 += (q >> 8) as u8 as i8 as f32 * d * xq[1]; }
            /* .. repeated for b0 + 1 .. b0 + 7 (guarded k < ntok) */
            p += 1;
        }
        if ((hi - lo) & 1) != 0 && g == 0 {
            /* same odd-block tail as q8_gemv, per token */
        }
    }
    // warp reduce per token (unconditional, intra-warp collectives), then
    // seg == 1: lane 0 writes out[(b0+k)*rows + row];
    // seg > 1: SLOT[wb*8 + k] = sum_k (SharedArray<f32, 64>), sync_threads,
    //   part == 0 && lane 0 folds SLOT[(wb - part + i)*8 + k] for i in 0..seg
    //   in ascending i and writes out[(b0+k)*rows + row].
}
```

Problem to avoid: the per-token step must be explicit locals (`a0..a7`), not an
array indexed by a runtime loop variable, or LLVM spills them to local memory
(the same reason `argmax` needed explicit lanes). The tail tile `ntok < 8` uses
the `if ntok > k` guards. Grid: `blocks = ceil(rows * ntiles / (8/seg))`;
`q8_seg(rows, nb)` picks the same `seg` as `q8_gemv`.

Launchers: `q8_gemm(&self, gpu, w, x, out, nb, rows, bt, seg_unused)` deriving
`seg = q8_seg(rows, nb)` (checks `w.len() >= rows*nb*34`, `x.len() >=
bt*nb*32`, `out.len() >= bt*rows`), and `q8_gemm_ptr` taking
`(ptr, bytes)` + `out_rows` for the HC column slices and GDN merged matrices
(`out_len` cannot be derived from the buffer anymore, so pass `rows`).

### Others (same "per-row copy" pattern)

- `f32_gemm(w, x, out, n_in, rows, bt)`: warp per (row, tile of 8), same
  `acc_k += w[base+i] * x[k*n_in+i]` loop (`i = lane; i < n_in; i += 32`) and
  warp reduce as `f32_gemv`; used for the router (`rows = n_expert`) — replaces
  `f32_gemv` in the batched path.
- `bf16_gemm(w, x, out, n_in, rows, bt)`: same shape for indexer
  `k_proj`/`q_proj`.
- `q5k_embed_batch(w, out, tok_ids, n_blocks, bt)`: block per token, body =
  `q5k_dequant_row` with `row_off_blocks = tok_ids[t] * n_blocks`, output row
  `t*n_blocks*256`.
- `vec_dot_batch(a, b, out, n, bt)`: block per token, same thread-strided
  loop and `block_sum_256` as `vec_dot` (shared-expert gate).
- `hc_bcast_batch(x, res, n, hc_count, bt)`.
- `hc_grouped_norm_batch(res, gamma, xn, n, hc_count, eps, bt)`: block per
  `(t, c)`, `base = (t*hc_count + c)*n`; body identical to `hc_grouped_norm`.
- `hc_mix_mean_batch(xn, gate, mixed, n, hc_count, inv_hc, bt)`.
- `hc_combine_batch(res, block_out, inject, n, hc_count, inv_hc, bt)`.
- `rope_batch(x, head_dim, n_rot, pos0, heads_per_token, theta_scale, bt)`:
  block per `(t, head)`, `pos = pos0 + t`, body identical to `rope` (used for
  the indexer query; `qk_prep_batch` already covers q/k).
- `hc_mix_batch(il, side)` in `prefill.rs` is the same call sequence as
  `forward.rs::hc_mix` with `hc_grouped_norm_batch` and `q8_gemm`/
  `q8_gemm_ptr` (`rows = hc_low_rank` for down, `hc_dim` for up,
  `hc_count` for inject), then `hc_mix_mean_batch`.
- `weighted_add_batch(out, contribs, weights, n_sel, n, bt)`: thread per
  `(t, j)`, sums `ei` in slot order exactly like `weighted_add`.
- `shared_add_batch(out, sh, shgate, n, bt)`: thread per `(t, j)`, uses
  `shgate[t]`.
- `softmax_rows(x, n, bt)`: block per row, body = `softmax_1d` on
  `x[t*n .. (t+1)*n]`.
- `rms_norm_rows(x, gamma, out, n, eps, bt)`, `sigmoid_mul_rows(x, z, n, bt)`,
  `silu_mul_rows(x, y, n, bt)`, `silu_scaled_rows(x, scale, n, bt)`: row/element
  copies of the existing kernels with an explicit `bt` (rows `0..bt` or
  elements `0..bt*n`); use `n` = row length for the elementwise ones and pass
  the element count.

All batched launchers take the chunk size `bt` explicitly and hand it to the
kernel; **no batched kernel derives the chunk length from `buffer.len()`**
(scratch buffers are allocated for `cap_b`, and the last chunk is usually
smaller). Host-side shape checks use `bt * <per-token size>`.

## Batched per-position kernels

GDN (30 layers), per chunk: batched projections (`q8_gemm_ptr` x4: qkv_gate
first `qkv_cols`, `z`, `beta`, `alpha`) then:

- `gdn_beta_g_batch(beta_raw, alpha_raw, dt_bias, ssm_a, beta, g, vh, bt)`:
  one thread per `(t, h)`, same formula.
- `gdn_conv_batch(conv_out, hist, qkv, w, ch, kern, bt)`: one thread per
  channel, loops positions inside with the `kern-1` history values held in
  registers (`hv[0..7]`), writing `conv_out[p*ch + c]`; after the loop writes
  the shifted history back to `hist`. Bit-identical per position.
- `gdn_l2_norm_qk_batch(g_conv, qn, kn, ch_stride, q_elems, kh, st, eps, bt)`:
  block per `(t, head)` (q and k rows in one launch), same body as
  `gdn_l2_norm` on the strided q/k regions of `g_conv`.
- `gdn_recurrence_batch(state, qn, kn, g_conv, v_off, ch_stride, beta, g, out,
  st, kh, vh, bt)`: grid = `vh` blocks (one per v-head) as today; the block
  loops `p in 0..bt`, reloading `SD/SQ/SV/SB` from row `p` and doing the same
  row loop (state read/written per position -> bit-identical). It reads `v`
  directly from `g_conv[p*ch_stride + v_off + h*st ..]` (no `vv` copy).
- `rms_norm_rows(o, ssm_norm.weight, g_gn, st, eps, bt*vh)` and
  `sigmoid_mul_rows(g_gn, z, ssm_inner, bt)`.
- output projection: `q8_gemm(ssm_out, g_gn, block_out, ssm_inner/32, n_embd, bt)`.

Attention (10 layers), per chunk:

- `bf16_gemm` indexer `k_proj` -> `idx_k`, one `memcpy_dtod_async` of
  `bt*dim*4` into `keys[pos0*dim ..]` (rows are contiguous).
- `q8_gemm` x3 (`attn_q`, `attn_k`, `attn_v`), `qk_prep_batch`,
  `kv_append_batch`.
- `qk_prep_batch(qg, kk, kn, q_norm, k_norm, pos0, theta_scale, eps, n_rot,
  n_head, n_kv, bt)`: block per `(t, head)`; `pos = pos0 + t`; body identical
  to `qk_prep`.
- `kv_append_batch(kn, vv, kv_k, kv_v, pos0, n_kv, head_dim, bt)`: thread per
  `(t, head, dim)`, writes cache row `pos0 + t`.
- Indexer keys/blocks:
  - If every position in the chunk is dense (`pos0 + bt <= width`, the common
    short-context case): pool each block that completes in the chunk with the
    existing `indexer_pool` (<= ceil(bt/ratio) calls per layer: 4 at ratio 4),
    no `q_proj`, no scores.
  - Otherwise (chunk crosses the selection threshold): batched `bf16_gemm`
    `indexer.q_proj` -> `idx_q`; `rms_norm_rows(idx_q, q_norm, idx_qn, dim,
    eps, bt*indexer_n_heads)`; `rope_batch(idx_qn, indexer_dim,
    rope_dim_count, pos0, indexer_n_heads, theta_scale, bt)` (per-row pos,
    body = `rope`); then for each position p in the chunk
    (ascending, using the single-row QSA staging buffers): pool completed
    block if `n_cached % ratio == 0`; if `n_cached > width`: pool partial tail
    block, `indexer_score` (row p of `idx_qn`; pointer-offset launcher),
    async D2H of scores + event, spin on `scores_event`, apply the `+1e9`
    tail bias, `qsa_select::cells_from_blocks`, `note_selection`/`dump`, store
    the row into `cells_rows_pinned[p*width..]` and `cell_counts_pinned[p] =
    width`; else store `0..n_cached` into the row and `counts[p] = n_cached`.
    One H2D of `cells_rows` + `counts` after the loop.
- `attend_batch(qg, kv_k, kv_v, cells, counts, out, pos0, width, n_head, n_kv,
  gqa_group, bt)`: block per `(t, head)` (grid = `bt*n_head`), body =
  `attend_dense` with the `q`/`out` row of `(t, h)`. If `cells.len() == 0`,
  `n_cells = pos0 + t + 1` (dense causal; caller keeps today's
  `pos0 + bt <= MAX_DENSE_CELLS` check for indexer-less layers); otherwise
  `n_cells = counts[t]` and the cells row is `cells[t*width ..]` (`width` is
  the layer's row stride). Gives the same result as calling `attend_dense` per
  position.
- `q8_gemm` `attn_output`.

PLE (1 layer): kept per position. Copy `res` row `t` into the single-row
`res_row` (memcpy_dtod 32 KB), run the existing `ple_step` body against the
single-row PLE buffers (same kernels, same ring/hash/engram host code), copy
`res_row` back into row `t` of batched `res`.

## MoE step (router, residency, grouped experts)

Per layer of a chunk:

1. `f32_gemm` router -> `logits_r[bt][n_expert]`; `softmax_rows`;
   `moe_router_topk_batch(logits_r, sel, weights_m, n_expert, n_expert_used,
   bt)`: one block of 256 threads per token, body of `moe_router_topk`
   (selection loop + renormalise + clamp) writing `sel[t*k+q]`,
   `weights_m[t*k+q]`; no doorbell/log/publication.
2. Async D2H of `sel[bt*k]` and `weights_m[bt*k]` into pinned staging + record
   `sel_event`.
3. Overlap: shared-expert batched gemms (`q8_gemm` gate/up/down,
   `silu_mul_rows(g_sh, u_sh, n_ff_shexp, bt)`, `vec_dot_batch` shgate).
4. Spin on `sel_event.query()` (no `service()`, see below). Then on the host:
   - `w.profile_record(layer, &sel_pinned[..bt*k])` (one lock per layer).
   - Group entries: `entry = t*k + slot`; counting-sort entries by
     `sel_pinned[entry]` (256 buckets) -> `entries_pinned[0..bt*k]` sorted by
     expert, and the unique expert list with per-group ranges.
   - Residency with `w.expert_resident(layer, &wave_experts)` in waves with
     `wave_experts.len() <= w.layer_batch_slots(layer)` (`capacity -
     inflight.len()`, normally 1 wave: B=16 touches ~102 <= 142-149 slots).
     If there is more than one wave: record an event after each wave's kernels
     and wait it before posting the next wave's evictions.
   - Upload the wave's `entries` slice via the pinned staging buffer
     (`memcpy_htod_async` on the compute stream) and launch:
     - `moe_gateup_silu_<dtype>_batch(table, sel, layer, n_expert, x=mixed,
       act, entries)`: exactly the single-token kernel with `entry = entries[e]`
       (`eid = sel[entry]`, `tok = entry / NEXP`), reading `x` from token row
       `tok` (`core::slice::from_raw_parts(x.as_ptr().add(tok*NIN), NIN)`),
       calling the same `*_row_dot`, writing `act[entry*ROWS + row]`.
     - `moe_down_<dtype>_batch(table, sel, layer, n_expert, act, contribs,
       entries)`: `xa = act[entry*512..]`, writes `contribs[entry*2048 + row]`.
5. `weighted_add_batch(block_out, contribs, weights_m, k, n_embd, bt)` then
   `shared_add_batch(block_out, sh, shgate, n_embd, bt)`.

Why this is sound without the doorbell protocol: the per-layer host wait is on
the router D2H event, which is ordered after every earlier kernel on the
compute stream, so when the host reads `sel` and posts/evicts for this layer,
the previous layer's MoE kernels have completed. Within a wave all posts happen
before any publish (`expert_resident` posts all, then waits), so a wave cannot
evict its own members.

Prefill must **not** call `w.service()`: `drain_log` would re-read the last
decode token's log against a stale base. Background prefetch is left alone:
`warm_up` leaves at most `PREFETCH_INFLIGHT_MAX = 2` jobs, which are published
by the next decode `service()` pass (or adopted by `expert_resident` if the
same key is demanded); `layer_batch_slots` accounts for their slots.

New `NvWeights::layer_batch_slots(&self, layer: u32) -> usize` =
`l.lru.cap_bytes() - l.inflight.len()` (0 before `resize_cache`).

Profile: record per layer during the chunk (one `profile_record` call with
`bt*k` ids) and call `profile_end_token()` `bt` times at the end of the chunk
(`bt/2` decay passes = one per two tokens). This only orders decay slightly
differently than decode; the profile is a cache hint and does not affect
numerics.

## Expected performance (estimate, B = 16)

| component per chunk | GPU0 | GPU1 |
|---|---:|---:|
| dense q8 gemm (1.85 GB) | 3.5 ms | 7 ms |
| experts (8 GB reads, LSU-bound fused dots) | 15-20 ms | 40-50 ms |
| expert miss uploads (~250 MB at 3% miss) | 10 ms (overlapped) | 80 ms (floor) |
| per-position GDN + attention + PLE + sync | 4-5 ms | 8-10 ms |
| chunk total | ~25-30 ms | ~85-100 ms |
| prefill tok/s | **~530-640** | **~160-190** |

The 601-token prompt: GPU0 6.1 s -> ~1.0 s; GPU1 ~12.5 s -> ~3.5 s.

## Steps

### B0 - measurement (in the implementation commit)
- Record baseline prefill tok/s (601-token prompt) on GPU0 and GPU1.
- Measure the per-layer unique-expert count and distinct miss count for
  B = 8/16/32/64/128/256 on that prompt (temporary print of `sel` in a B=1 run
  -> offline union) and confirm the default B and the wave threshold. Fix
  `DEFAULT_PREFILL_BATCH` from the data (expected ~16: the GPU1 link traffic
  grows once B exceeds the per-layer slab).
- Gate: numbers recorded in this plan's result section; no behaviour change.

### B1 - batched kernels + launchers + unit tests
- Add all kernels above to `nv-kernels/src/lib.rs`, launchers to `kernels.rs`,
  regenerate `nv-kernels/artifact/qwen4_sm89.ptx`.
- Tests in `tests/nvidia_kernels.rs`: each batched kernel is compared to the
  existing per-token kernel called per row, for random data, bt in
  {1, 3, 8, 16}, all `seg` values for `q8_gemm` (shapes covering seg 1/2/4/8),
  arbitrary entry permutations for the MoE batched kernels, and dense + cells
  paths for `attend_batch`. Expect exact equality; assert `max |d| <= 1e-5`
  relative (`norm_rel_err`) so a legitimate reduction-order change is not a
  false failure.
- Microbench entries in `tests/nvidia_bench.rs` for `q8_gemm` (bt = 1/8/16)
  and the batched MoE kernels; `compute-sanitizer --tool memcheck` over
  `nvidia_kernels`.
- Gate: all existing tests still pass; new tests pass; PTX committed.

### B2 - chunked forward (batched path)
- `prefill.rs` (`PrefillScratch`, `forward_chunk`, step helpers);
  `session.rs` (`pbatch: Option<PrefillScratch>`, sized by the batch argument
  in `NvSession::new`); `weights.rs` (`layer_batch_slots`,
  `profile_record` usable from prefill); `mod.rs` (`batch` field,
  `prefill_batch`/`set_prefill_batch`, `new_session` passes batch, `forward`
  dispatch); make `forward.rs::hc_mix_final` `pub(crate)` and reuse it for the
  head.
- New `tests/nvidia_prefill.rs` (`INFERRAM_NVIDIA_TEST=1`, `GPU_TEST_LOCK`):
  1. 40-token prompt, fresh sessions: `batch = 16` vs `batch = 1` logits
     equal within `max |dlogit| <= 2e-4` on both cards (report the observed
     max; expected exactly 0).
  2. Same with `batch = 7` (tail chunk + tail token tile).
  3. Two chunks (30 tokens at batch 16) followed by a decode step: the decode
     step's logits match the batch = 1 run within the same tolerance.
  4. Opt-in (`INFERRAM_LONG_PREFILL=1`): 2100-token prompt (exercises the QSA
     selection path) within the same tolerance.
- Gates: `parity.sh` goldens pass on GPU0 and GPU1 (default batch 16 runs the
  new path); decode warm 250-token throughput unchanged (existing A/B);
  `tests/nvidia_forward.rs` lockstep passes.

### B3 - measurement and tuning
- Add an `INFERRAM_STATS` prefill line: chunks, ms/chunk, unique experts/layer,
  waves, miss upload ms, router-wait ms, dense vs expert vs position time.
- Bench: `inferram forward --prompt <601-token>` before/after on both cards;
  `INCLUDE_LONG=1 scripts/parity.sh` (16K) timing before/after.
- Tune, in measured order of payoff:
  1. Token-tiled grouped MoE kernels (`TILE = 4`): for an expert group with
     `count >= 2`, load/dequantise each weight block once and accumulate up to
     4 tokens (register accumulators, same per-token summation order);
     only worth it if the B0 union curve shows hot experts with count > 1.
  2. Overlap expert uploads with layer compute during prefill: after the router
     wait, optionally run a bounded ranked `prefetch_pass` so the copy link
     streams upcoming layers' hot experts while the current layer computes
     (needs the eviction guard: only post non-urgent jobs for *later* layers,
     and publish finished uploads via `publish_ready` without `drain_log`).
  3. `gdn_recurrence_batch` register-resident state across positions (state per
     v-head is 16 rows x 4 columns per lane = 64 f32; explicit unroll), to drop
     the per-position 4 MB state read/write (0.2 ms/token -> ~0).
  4. `indexer_score_batch` + one D2H/selection/H2D per layer at long context
     (removes the per-position sync at >2051 cells); batched `indexer_pool`.
  5. B default/value re-check with the measured chunk breakdown.
- Each sub-item only kept if the same-session A/B or chunk timing shows a win
  (revert otherwise, as usual).

### B4 - docs and tracker
- Update `dev/plans/nvidia-backend-plan.md` tracker and `dev/plans/kernel-efficiency-plan.md`
  remaining-work item for prefill; note the measured prefill tok/s in README if
  decode/prefill numbers are listed there.

## Validation standard (every commit)

`cargo fmt`; `cargo clippy --all-targets --release -- -D warnings` **and**
`--features nvidia`; `cargo test --release --lib`; GPU tests
`nvidia_kernels`, `nvidia_load`, `nvidia_forward`, `nvidia_prefill` on GPU0
and GPU1 (one model per card at a time); `BACKEND=nvidia scripts/parity.sh` on
GPU0 and GPU1; decode warm A/B unchanged; PTX regenerated and committed when
kernels change; `--prefill-batch 1` keeps the old path as an escape hatch.

## Files touched

- `nv-kernels/src/lib.rs`, `nv-kernels/artifact/qwen4_sm89.ptx`
- `src/backend/nvidia/kernels.rs` (launchers)
- `src/backend/nvidia/prefill.rs` (new: PrefillScratch, forward_chunk, steps)
- `src/backend/nvidia/forward.rs` (expose `hc_mix_final`, keep decode path)
- `src/backend/nvidia/session.rs` (PrefillScratch in NvSession)
- `src/backend/nvidia/weights.rs` (`layer_batch_slots`)
- `src/backend/nvidia/mod.rs` (batch config + forward dispatch)
- `tests/nvidia_kernels.rs`, `tests/nvidia_bench.rs`, `tests/nvidia_prefill.rs` (new)
- `dev/plans/gpu-prefill-batching-plan.md`, `dev/plans/nvidia-backend-plan.md`

## Decisions

1. `DEFAULT_PREFILL_BATCH = 16`, `MAX_PREFILL_BATCH = 256`, scratch allocated
   for the configured batch; `--prefill-batch` above 256 clamps with a stderr
   note. B0 confirms the default from the measured curve.
2. Batched-vs-per-token gate: `max |dlogit| <= 2e-4` plus exact golden-token
   parity (small tolerance accepted; kernels still designed as per-row copies).
3. The head (final HC mix + output head) runs once per `forward` call, for the
   last token only, with a single blocking D2H wait. Nothing needs
   intermediate-token logits: the `Backend::forward` contract returns only the
   last token's logits (the CPU backend does the same), and `generate`/`serve`
   consume only that vector.


## Results (B0-B2 implemented)

### B0 measurement (601-token probe prompt, dumped per-token router selections)

`n_layer = 40`, `n_expert_used = 8`, slab ~138-149 slots/layer. Per-layer distinct
experts touched by a chunk and the LRU-simulated upload traffic (chunk-level LRU,
capacity 145 slots/layer, ~1.9 MB/blob):

| B | unique/layer (mean / p50 / max) | upload traffic/token | GPU1 link time | GPU0 link time |
|---:|---|---:|---:|---:|
| 8 | 34 / 34 / 51 | 15.3 MB | 4.9 ms | 0.6 ms |
| 16 | 49 / 49 / 77 | 15.4 MB | 5.0 ms | 0.6 ms |
| 32 | 59 / 59 / 86 | 15.8 MB | 5.1 ms | 0.6 ms |
| 64 | 70 / 69 / 106 | 15.8 MB | 5.1 ms | 0.6 ms |
| 128 | 83 / 80 / 130 | 17.5 MB | 5.7 ms | 0.7 ms |
| 256 | 98 / 96 / 147 | 17.5 MB | 5.7 ms | 0.7 ms |

Routing is far more skewed than uniform: even at B=256 the chunk's per-layer union
(mean 98, max 147) almost fits the slab, and the upload traffic per token is nearly
flat from B=8 up. Mean entries per unique expert at B=16 is 2.59 (45% have count 1,
21% count 2, 19% count 3-4) - the fact B3's token-tiling can exploit. Default B=16
accepted (dense gemm roofline optimum on GPU1 is ~B=16-32; B>64 only adds scratch).

### B1 kernels

All batched kernels landed in `nv-kernels/src/lib.rs` + launchers in `kernels.rs`
(PTX regenerated): `q8_gemm` (+ptr variant), `f32_gemm`, `bf16_gemm`,
`q5k_embed_batch`, `vec_dot_batch`, `hc_bcast_batch`, `hc_grouped_norm_batch`,
`hc_mix_mean_batch`, `hc_combine_batch`, `weighted_add_batch`, `shared_add_batch`,
`softmax_rows`, `rms_norm_rows`/`sigmoid_mul_rows`/`silu_mul_rows`/
`silu_scaled_rows`, `gdn_beta_g_batch`, `gdn_conv_batch`, `gdn_l2_norm_qk_batch`,
`gdn_recurrence_batch`, `qk_prep_batch`, `kv_append_batch`, `attend_batch`,
`rope_batch`, `moe_router_topk_batch`, `moe_gateup_silu_{q4k,iq4xs,q5k}_batch`,
`moe_down_{q5k,q6k}_batch`, plus the `service_prefill` backdoor into the uploader.

Tests: `tests/nvidia_kernels.rs::batched_prefill` (5 tests) compares every batched
kernel to its per-token counterpart over bt in {1, 3, 8, 9, 16}, all seg values,
permuted entry lists, dense+cells attention: **438 comparisons, all bit-equal
(max abs diff 0.000e0)**. `q8_gemm` shapes added to `tests/nvidia_bench.rs`.

`q8_gemm` final shape (deviates from the first sketch, measured):
- R=4 rows per warp, TILE=8 tokens per warp-tile, 32 explicit accumulators;
- x loaded as `F32x2` pairs directly (L1-hot), no shared-memory staging (the
  shared-staged variant serialized every step behind two block barriers and was
  ~2.5x slower); block order is row-group-major so all token tiles of a row group
  run concurrently and share weight lines in L2; hot path has no per-row or
  per-token branches (guarded loads inside the row loop exposed the load latency
  per row and made it ~7x slower than its issue bound).
- GPU1 bench (bt=16): attn_q 8192x2048 119-149 us (per token 7.4-9.3 us vs 25.4 us
  for q8_gemv), gdn_z 4096x2048 61 us, attn_out 2048x4096 54 us, hc_down 256x8192
  21 us, k/v 512x2048 13 us.

### B2 chunked prefill

`src/backend/nvidia/prefill.rs` (new), `PrefillScratch` in `NvSession`,
`NvidiaBackend::{batch, prefill_batch, set_prefill_batch}`, forward dispatch
(`tokens.len() == 1 || batch == 1` = decode path unchanged; else chunked prefill),
`NvWeights::{layer_batch_slots, service_prefill, prefill_add, prefill_stats}`,
`forward::{head_logits_from_row, note_selection, ple_rows_hash, hc_mix_final}`
exposed crate-internally. Added `INFERRAM_STATS` prefill line.

**Prefetch bound bug found while validating decode after prefill**: `prefetch_out`
was never incremented in `Uploader::submit` (P13), so `PREFETCH_INFLIGHT_MAX`
never bounded anything - `prefetch_outstanding()` was always 0 and a
`prefetch_pass` call could queue up to the 64 MB budget (~33 jobs). With a
correct count, the decode path's old value 2 now really caps it and costs 6%
decode (40.7 tok/s); `PREFETCH_INFLIGHT_MAX` is therefore raised to **8**
(decode 43.3 tok/s, matching the pre-fix binary, and worker busy time drops from
9.4 s to 3.3 s). A prefill-only prefetch service (`service_prefill`, called once
per layer with a deeper cap) was tried and removed: with correct accounting it
only contended with the demand uploads during prefill (~2% slower prefill).

Decode after batched prefill: a 250-token decode following a 15-token prompt
runs ~37-39 tok/s after the batched prefill vs ~43 tok/s after the per-token
prefill on GPU1. That is the cold cache fill moving: the old, slow prompt path
spent ~1.2 s in which the decode service loop prefetched profile-ranked experts
in the background, while the batched prefill returns so quickly that the fill
happens during the following decode. Total wall for prompt + 250 tokens is
still lower with batched prefill (GPU1 9.70 s vs 9.88 s), and a server session
keeps its cache warm across requests, so prefill requests benefit without the
warm-up penalty.

One bug found by the long-context test and fixed: in the select path a completed
block must be pooled per position (same order as the per-token path), because
earlier positions' partial-tail pooling overwrites that block row.

**Tests** (`tests/nvidia_prefill.rs`):
- `prefill_batch_matches_per_token_decode`: 40-token prompt, fresh sessions, batch
  16 and batch 7 vs the per-token path: prompt logits and a following decode step
  are **bit-equal (248320/248320 bits)**.
- `prefill_long_context_matches_per_token` (opt-in `INFERRAM_LONG_PREFILL=1`):
  2100-token prompt exercising QSA selection: **bit-equal (248320/248320)**.

**Measured** (`forward --prompt <601 tokens>` with the warm profile):

| | before (per-token) | after (batch 16) | speedup |
|---|---:|---:|---:|
| GPU0 prefill | 100-102 tok/s (5.88-6.00 s) | **313-320 tok/s (1.88-1.92 s)** | 3.1x |
| GPU1 prefill | 40 tok/s (14.9 s) | **101 tok/s (5.94 s)** | 2.5x |

Same-session tiers: GPU0 steady chunk (16 tokens) ~48 ms = ~330 tok/s; GPU1 steady
chunk ~104-128 ms = ~125-155 tok/s. Breakdown on GPU1 (nsys, 121 tokens): kernels
538 ms (expert gateup/down 38 ms/chunk, q8_gemm 21 ms/chunk, GDN/attention/PLE
~9 ms/chunk), expert upload waits 1.8 s over the prompt (cold fill of ~5.5 GB of
distinct experts at 3.1 GB/s; steady state ~5-8 ms/chunk), remaining ~0.17 s
launch/sync.

Targets were 500-650 tok/s GPU0 / 150-250 tok/s GPU1; GPU0 is at ~317 and GPU1 at
~101 because the first two chunks are link-bound on GPU1 (cold cache fill) and the
dense q8_gemm is still ~2.5x off its DRAM roofline on GPU1 (0.6 GB/token-chunk
ideal ~6.4 ms vs 16-21 ms measured). The B3 items below remain.

### B3 remaining (not yet done, in payoff order)

1. **Token-tiled grouped MoE kernels**: at B=16 mean 2.59 entries per unique
   expert. Batched gateup (627 us/layer) + down (379 us/layer) currently process
   each of the 128 entries independently (only ~8% faster than 16 single-token
   calls). Tiling T=4 tokens per weight pass (same rational as q8_gemm: load and
   dequantise each sub-block once, accumulate up to 4 tokens in registers,
   preserving per-token summation order) cuts weight passes to ~65% of entries
   (~1.5x expert kernel speedup -> ~15 ms/chunk saved on GPU1).
2. **Overlap demand uploads with compute in the select path**: split a layer's
   groups into resident-first and missing; launch the resident groups' kernels
   before `expert_resident` for the missing ones (hides part of the wait).
3. **q8_gemm**: further tile/stream tuning (T=16 with R=2 or wider shared-x
   double buffering) to close the 2.5x gap to DRAM roofline on large gemms.
4. **PLE batched projections**: gather emb for all chunks positions on the host,
   batch the two bf16 gemvs (`bf16_gemm`), keep the conv/gate per position
   (~2.5 ms/chunk GPU1 currently from 32 serialized 89 us bf16_gemv calls).
5. **gdn_recurrence_batch register-resident state**, `indexer_score_batch` for
   long context (per-position selection currently syncs per position above 2051
   cells).
