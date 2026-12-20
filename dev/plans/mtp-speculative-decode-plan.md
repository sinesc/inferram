# MTP speculative decoding (qwen4exp blk.40 drafter)

Status: implementation plan; committed with the code.

## Scope

Add MTP/speculative decoding to the nvidia backend using the in-file Qwen4
MTP block (`blk.40`, `nextn_predict_layers=1`). The drafter is a full
attention block with hyper-connections, a 256-expert Q5_K MoE and `nextn`
input/output heads. Draft tokens are only proposals: every emitted token is
decided by the target model's verify logits, so a drafter numerical
difference can never change the target distribution.

Phase 1 (this commit):
- load and requantize the drafter when `--spec N` is non-zero;
- implement one MTP cell (`mtp_cell`) with a 4096-cell dense ring KV window
  and a 64-cell prompt residual ring filled before the first draft;
- implement greedy and sampled speculative rounds on top of the existing
  batched prompt path (`forward_chunk`), with exact rollback of recurrent /
  PLE / indexer state (restore snapshot + replay accepted rows);
- add `q8_gemv_multi` for 2..8-row batched Q8 projections (bit-exact with
  single-token `q8_gemv`, used by small verify/replay chunks);
- wire `--spec N` through `generate` and `serve`;
- validate token-exact equivalence against plain decoding, measure draft
  acceptance and throughput, and add kernel/integration tests.

Phase 2 follow-up (not this commit): the Phase 1 verify window still runs the
prompt `forward_chunk` path (no CUDA graph; per-layer MoE host selection waits)
and replays accepted rows after a rejection. Measured Phase 1 at a short
prompt: verify ~35 ms/round, replay ~17-26 ms on rejected rounds, MTP draft
~2 ms/3 drafts. At high draft acceptance (94%, repetitive prompt) this is
slightly faster than plain decode (106 vs 101 tok/s); on natural text with
~56-67% draft acceptance it is slower (44-62 vs ~100 tok/s). Phase 2 replaces
the verify/replay path with a graph-captured small-batch decode window
(batched q8 projections, batched QSA selection attention, asynchronous expert
service, and cheap state rollback). Reaching the 200+ tok/s target at 512k
depends on that path; Phase 1 establishes the lossless speculation loop,
acceptance measurements and state semantics.

## MTP mathematics (from the Qwen4 GGUF and Strata `q4_mtp.hpp`)

For cell `i` (rope position `i`), the drafter consumes the target's final
4-stream residual `R_i` (8192 floats) and token `x_{i+1}`:

```
en      = rms_norm(embed(x_{i+1}), nextn.enorm, 2048)
e2      = fc_embedding @ en                     # eh_proj[:, :2048]
hn      = rms_norm_flat(R_i, nextn.hnorm, 8192)  # one RMS over 4 streams
h2[c]   = fc_hidden @ hn[c*2048..]               # eh_proj[:, 2048:]
Rm[c]   = h2[c] + e2                             # c = 0..3
Rm     += attn(hc_attn_read(Rm))                 # own KV cache, dense window
Rm     += moe(hc_ffn_read(Rm))                   # router + shared + 256 routed
mixed   = hc_head_read(Rm)                       # nextn.hc_head_{norm,down,up}
logits  = output_head @ mixed                    # shared output.weight
```

`hc_head` uses the same grouped norm + low-rank mix as the trunk final HC
mix. The drafter's KV cache is one full-attention layer; QSA selection is not
used by the drafter in Phase 1. Dense attention over the last min(4096, valid)
draft cells gives higher quality than the model's sparse attention but only
affects draft acceptance.

## Weight loading (`NvWeights::load`)

`Arch` exposes `n_mtp` and `mtp_compress_ratio` (from the original metadata,
before trunk truncation).

`LoadOpts.spec` (default 0) enables loading `blk.40`. All MTP tensors live in
VRAM; no expert-cache slots are used for them:

- Q5_K dense matrices are dequantized on the host with
  `dequant::dequant_tensor` and requantized row-wise to Q8_0
  (`mtp::quantize_q8_0`), then stored under their original names in
  `NvWeights::resident`:
  `attn_{q,k,v,output}`, `hc_{attn,ffn}_{down_inject,up}`,
  `nextn.hc_head_{down,up}`, `ffn_{shexp gate/up/down}`.
- `nextn.eh_proj` (`[2*2048, 2048]`) is column-split into Q8_0
  `blk.40.nextn.fc_embedding.weight` and `blk.40.nextn.fc_hidden.weight`.
- F32 1-D norms, `ffn_gate_inp.weight` and `ffn_gate_inp_shexp.weight` use the
  existing `resident_f32` upload.
- The 256 routed experts stay raw Q5_K in three resident buffers
  (`ffn_{gate,up,down}_exps.weight`); a `DeviceBuffer<u64>` table
  `[256][3]` stores each expert's three device pointers. `MtpWeights` holds
  that table. Expert geometry is validated against Q5_K 512x2048 / 2048x512.
- `indexer.*` and `hc_*` packed-down half rows are unused by the dense Phase 1
  drafter and are not loaded.

Requantization is draft-only: wrong quantization moves drafts, never emitted
tokens.

## Kernels (`nv-kernels/src/lib.rs`)

New kernels, rebuilt into `nv-kernels/artifact/qwen4_sm89.ptx`:

- `mtp_add_bcast(h2, e2, res, n, hc)`:
  `res[c*n+i] = h2[c*n+i] + e2[i]`.
- `mtp_attend_window(qg, kv_k, kv_v, out, pos, n_head, n_kv, gqa_group,
  window_mask, first_cell)`:
  same arithmetic/order as `attend_dense`, but the causal range is
  `[max(first_cell, pos+1-(mask+1)) ..= pos]` and cache row is
  `abs_cell & mask`; shared scores bound 4096 cells. One block per head.

Existing kernels reused by the drafter cell: `q5k_dequant_row`,
`rms_norm`, `q8_gemv`, `q8_gemv_ptr`, `hc_grouped_norm`, `q8_gemv_dual_ptr`,
`q8_gemv_up_mix`, `qk_prep`, `kv_append_batch` (called at ring slot
`pos & mask`), `hc_combine`, `f32_gemv`, `softmax_1d`,
`moe_router_topk_batch` (bt=1), `q8_gemv_gateup_silu`, `vec_dot`,
`moe_gateup_silu_q5k` / `moe_down_q5k` (MTP table, layer 0, n_expert 256),
`weighted_add`, `shared_add`.

Add a raw-pointer `q8_gemv_raw(gpu, w_addr, w_len, x_addr, x_len, out_addr,
out_len, nb)` launcher for the four `fc_hidden` stream slices (addresses
passed as `usize`, cast inside `unsafe` to satisfy clippy).

## MTP cell (`src/backend/nvidia/mtp.rs`)

`mtp_cell(gpu, k, w, scratch, mtp_state, cell_pos, tok, want_logits) -> R<Option<u32>>`:

1. Write `mtp.state[DS_TOK]=tok`, `[DS_POS]=cell_pos` with
   `uploader::write_u32` (stream-ordered device writes; no pinned H2D race).
2. Embedding gather `q5k_dequant_row` on `token_embd`, `rms_norm(enorm)`,
   `q8_gemv(fc_embedding)`.
3. `rms_norm` flat 8192 of `mtp.res_in` with `nextn.hnorm`; four
   `q8_gemv_raw(fc_hidden)` slices into `mtp.h2`; `mtp_add_bcast` into
   `scratch.res`.
4. `forward::hc_mix(..., 40, "attn")`; q/k/v projections; `qk_prep` with
   `mtp.state`; append K/V into MTP ring at slot `cell_pos & mask`
   (`kv_append_batch(... pos0=slot, bt=1)`); `mtp_attend_window`; output
   projection; `hc_combine`.
5. `hc_mix(..., 40, "ffn")`; router `f32_gemv` + `softmax_1d` +
   `moe_router_topk_batch`; shared expert gemvs; `moe_gateup_silu_q5k` /
   `moe_down_q5k` with `mtp.weights.table`; combine; `hc_combine`.
6. Copy final `scratch.res` (8192 f32) to `mtp.res_in` for the next cell.
7. If `want_logits`: `nextn.hc_head_*` mix (same code as `hc_mix_final` with
   names), `q8_gemv(output.weight)`, async D2H to `weights.logits_pinned`,
   synchronize, host argmax -> token. Return `Some(token)`.

KV floor: `MtpState.floor: Option<usize>` is the first valid cell in the
ring. On first write set `floor=Some(cell_pos)`; `mtp_attend_window` receives
`first_cell = floor.unwrap_or(cell_pos)` and `window_mask=4095`.

`MtpState::new(gpu, arch)` allocates: KV rings `[4096][n_kv*hd]` f16 K/V,
`res_in`, `pending_target`, `window_res [MAX_SPEC+1][hc_dim]`,
`prompt_res_ring [64][hc_dim]`, `en`, `hn`, `e2`, `h2`, `logits_r`, `sel`,
`weights`, `state`, `ssm_snap`, `ring_snap`, `ple_snap`, and host bookkeeping
`floor`, `primed_pos`, `pending_pos`, `first_draft`, prompt interval/token ring,
counters and saved verify metadata. `MAX_SPEC_DRAFTS = 8`.

## Target residual and session state

After every successful normal `NvidiaBackend::forward` (prompt chunk or
single-token decode), copy the final target residual row (`ps.res` last row for
batched, `scratch.res` for decode) into `MtpState.pending_target` and set
`pending_pos = Some(sess.pos - 1)`; clear `primed_pos`. This 32 KiB D2D copy
only happens when `weights.mtp.is_some()`.

`NvSession::reset` and `restore_checkpoint` invalidate `MtpState` (`floor=None,
primed_pos=None, pending_pos=None, first_draft=None`, clear counters only on
reset). A subsequent forward restores `pending_target`.

Draft round:
- `spec_drafts(sess, pending_tok, k)`:
  - If `primed_pos != Some(sess.pos-1)`: require
    `pending_pos == Some(sess.pos-1)`; run `mtp_cell(pos-1, pending_tok,
    want_logits=true)` on `pending_target`; set `primed_pos=Some(pos-1)` and
    `first_draft=Some(argmax)`.
  - `d0 = first_draft.take()`; for `j=1..k`: run
    `mtp_cell(pos + j - 1, drafts[j-1], want_logits=true)` using the MTP
    residual left in `res_in`; collect argmax.
  - Return `k` drafts (clamped to remaining context and `k<=8`).

Verify window:
- `spec_verify(sess, window_tokens)`:
  - require `window_tokens.len() = k+1 <= self.batch` and `pbatch` present;
  - snapshot before forward: `ssm` states+conv, raw indexer rings, `ple_hist`,
    host `ple_toks`, `pos`, `kv_ring_start/end` (D2D async on compute stream);
  - run one `prefill::forward_chunk(..., window_tokens, s.pos)`;
  - copy `ps.res[0..T]` to `mtp.window_res`; for each row compute logits with
    `forward::head_logits_from_row` (blocking per row; T <= 9);
  - leave session advanced and snapshot active; return `T` logit vectors.
- `spec_commit(sess, window_tokens, accepted, next_tok)`:
  - accepted is the number of window rows fed to the target that are kept
    (`1..=T`); next_tok is the pending target token after those rows (not yet
    fed);
  - if `accepted < T`, restore ssm/ple/indexer snapshot D2D, restore
    `ple_toks`, `pos = start + accepted`, reconstruct host KV ring range with
    `kv::ring_range_after(saved_start, saved_end, start, accepted,
    kv_resident)`; if `accepted == T`, keep device state and set ring metadata
    from the same formula;
  - on rollback restore the pre-window snapshot and replay the accepted rows
    `window[..accepted]` through `prefill::forward_chunk` at `start` (the
    recurrent state cannot be rewound by position alone; KV rows overwrite in
    place and raw indexer rings / PLE tokens are restored first);
  - refresh MTP cells for accepted rows `i=start..start+accepted-1`: copy
    `window_res[i-start]` into `res_in`, token =
    `window_tokens[i-start+1]` for `i<start+accepted-1` else `next_tok`; run
    `mtp_cell(i, token, want_logits = last)`; the last cell's argmax becomes
    `first_draft`, `primed_pos=Some(start+accepted-1)`;
  - copy last accepted `window_res` row into `pending_target` and set
    `pending_pos=Some(start+accepted-1)`;
  - record only `window_tokens[..accepted]` in the prefix cache history via
    `sess.prefix_after_forward` (rejected rows are never recorded).
  - MTP KV cells beyond accepted remain stale but are overwritten by the next
    draft chain before any query can attend them; the window kernel never
    attends past `pos`.

Snapshot safety: a rejected block written by the verify chunk is overwritten
when the replayed block completes; the raw key ring and recurrent/PLE state
are restored exactly. `blocks` rows below the accepted position are untouched
by subsequent tokens; tail scoring recomputes from the raw ring.

## Backend API and specs

Add to `Backend` trait (defaults = unsupported/no-op):
```
fn spec_drafts(&self, sess: &mut dyn BackendSession, pending: u32, k: usize) -> R<Vec<u32>>;
fn spec_verify(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<Vec<Vec<f32>>>;
fn spec_commit(&self, sess: &mut dyn BackendSession, tokens: &[u32], accepted: usize, next: u32) -> R<()>;
fn spec_stats(&self, sess: &dyn BackendSession) -> Option<String>;
```
`NvidiaBackend` stores `spec: usize` from `LoadOpts`; `spec_drafts` returns
an error if MTP is not loaded or `spec==0`, and clamps `k` to
`min(spec, 8, cap-pos-1)`. If `pbatch` is missing or T > batch, `spec_verify`
returns an error; the caller falls back to plain decoding for that request.

## Speculative generation loop

Shared by `generate` and `serve` (helper in `src/spec.rs`):
- Keep the existing prompt prefill and first token sample. Emit/record the
  sampled pending token exactly as before.
- While `model.spec_drafts` is available and budget remains:
  - `drafts = spec_drafts(pending, spec)`;
  - `window = [pending] ++ drafts`;
  - `rows = spec_verify(window)`;
  - for `j in 0..=drafts.len()`:
    - sample `tok = sample_step(&rows[j], ...)` with the same sampler/RNG as
      plain generation (greedy `temp==0` -> argmax; sampled uses target draw);
    - if `j < drafts.len() && tok == drafts[j]`: token accepted; emit/stream
      `tok`; if emission hit a stop token, set `accepted=j+1, next=tok` and
      stop the loop after commit; else continue;
    - otherwise: `tok` is the true next token; emit/stream it;
      `accepted=j+1; next=tok`; stop the row loop and commit;
  - `spec_commit(window, accepted, next)`; `pending = next`;
  - if a stop token was emitted, generation ends (the stop token itself is
    emitted in the answer but not forwarded; `accepted` excludes it when it
    was a draft match at row `j`, because accepted counts target-fed rows);
  - if any verify/commit error occurs, fall back to plain forward from the
    current pending token (after resetting any half-applied MTP state).
- Sampling with target draws + equality check is distribution-exact: a draft
  is kept only when the target's own draw equals it; a mismatch emits that
  target draw and discards the rest of the window. Under the bit-exact
  small-batch prefill path, fixed-seed sampled output matches plain decoding.
- Plain decoding (CPU backend, `spec==0`, `spec_verify` unsupported) keeps the
  existing loop.

## CLI / server / docs

- `LoadOpts.spec: usize` default `0`.
- `generate` and `serve` accept `--spec N` (0..8 drafts; default 0), passed
  to `LoadOpts`. `serve` exposes the same per-request speculation for all
  requests (single worker session).
- `INFERRAM_STATS=1` prints MTP counters: rounds, drafts proposed/accepted.
- `doc/cli-arguments.md` documents `--spec N`.

## Validation

- `cargo clippy --release --all-targets --features nvidia` and default.
- `cargo test --release --lib`.
- New kernel tests:
  - `mtp_add_bcast` vs reference;
  - `mtp_attend_window` with a wrapped ring and `first_cell > 0` vs a CPU
    reference (or existing dense attention over packed K/V), tolerance f32.
- New integration test `tests/nvidia_spec.rs`:
  - open with `LoadOpts { spec: 3, ..Default::default() }` on a short prompt;
  - run speculative greedy generation for 24 tokens and plain generation on a
    fresh session; require identical token ids and identical next decoded
    token after the 24 tokens (validates rollback/refresh state);
  - run a fixed-seed sampled (`temp=0.8, top_k=20, top_p=0.95`) comparison on
    a shorter run; require identical output tokens if verify is bit-exact;
  - assert drafts proposed > 0 and report accepted counts / speed.
- Existing suites: `nvidia_kernels`, `nvidia_forward`, `nvidia_prefill`
  (short+long), parity goldens.
- Measurements (GPU0, greedy, `--spec 3`):
  - prompt 40 real tokens: 45.8% draft acceptance, 24 drafts / 8 rounds,
    41-45 tok/s vs ~98-115 tok/s plain (Phase 1 verify overhead);
  - prompt 4096 real tokens: 56.1% draft acceptance, 66 drafts / 22 rounds,
    39 tok/s plain-context baseline ~84-115 tok/s;
  - repeated synthetic prompt: 94.4% draft acceptance, 106 tok/s vs 101 tok/s
    plain (throughput turns positive only at very high acceptance);
  - sampled (`temp .8, top_k 20, top_p .95`, seed 7) tokens exactly equal to
    plain decoding.

## Known follow-ups / open items

- Phase 1 verify uses the prompt `forward_chunk` path, which is not optimised
  for T=2..9: per-layer MoE selection waits and scalar small-batch scans limit
  round speed. Phase 2 adds a small-batch decode window graph (batched q8
  projections, batched QSA selection attention, async expert service) and
  MTP prompt KV fill over the last window cells. Acceptance measured on a
  short prompt decides whether prompt KV fill is needed for the 200 tok/s
  target.
- Sampled acceptance uses target-draw equality (exact, lower acceptance than
  stochastic rejection for flat distributions); stochastic proposal acceptance
  can be added later without changing the outer loop.

### Phase 2 (small-batch verify, checkpoint rollback, batched QSA scoring)

Implemented on top of Phase 1:

- **`q8_gemv_multi2`** (`nv-kernels/src/lib.rs`): two weight rows x up to four
  tokens per warp, same lane mapping / block order / `seg` split as `q8_gemv`,
  so outputs stay bit-identical to single-token decode. `prefill::q8_gemm_deq`
  routes `bt <= 4` here (previously one row per warp for all `bt <= 8`),
  halving activation traffic on small chunks; guarded by the existing kernel
  bit-equality test. Larger verify/replay batches (`bt <= 8`) stay on
  `q8_gemv_multi`; `bt >= 9` unchanged.
- **Batched verify head**: for `tlen <= 8`, `spec_verify` runs `hc_mix_final`
  per row into `PrefillScratch::x`, then one batched output-weight GEMV
  (`q8_gemv_multi2` for `<= 4`, `q8_gemv_multi` otherwise) into
  `MtpState::verify_logits` and one D2H + sync instead of one blocking head
  D2H per row. `verify_logits` / pinned host copy are included in
  `MtpState::state_vram_bytes`.
- **Per-row verify capture + checkpoint restore** (`VerifyCapture`,
  `forward_chunk` capture arg, `restore_gdn_checkpoint`):
  - `forward_chunk` captures, for a verify window, each recurrent layer's
    per-token `qkv` and `ba_raw` (before conv/recurrence), each QSA layer's
    per-token raw indexer keys (`idx_k`), and the PLE conv history after every
    token (bt < 32 path).
  - On rejection (`accepted < window`), `restore_checkpoint` restores the
    pre-window SSM/conv/ring/PLE snapshot, replays only the GDN tail kernels
    (`gdn_beta_g_batch_comb` -> `gdn_conv_batch` -> `gdn_l2_norm_qk_batch` ->
    `gdn_recurrence_batch`) for the accepted rows from the captured `qkv`/
    `ba_raw`, overwrites the raw indexer ring slots for the accepted rows from
    the captured `idx_k`, copies the captured PLE history for row
    `accepted-1`, rebuilds host `ple_toks` / `kv_ring_start/end`, and sets
    `pos = start + accepted`. No full-model replay.
  - Stale KV rows / pooled indexer blocks beyond the accepted prefix remain
    subject to the existing invariant: they are overwritten before any query
    can read them (causal masks/block counts derive from `pos`).
  - `prefix_after_forward` still records only `window[..accepted]`.
- **Batched QSA scoring spread** (`indexer_score_batch` fast path): the
  `nh=4,dim=128` kernel now maps `grid_x` warps per token (each warp strides
  `grid_x` blocks) instead of one warp per token looping every block.
  `attn_step_batch` launches `bt * grid_x / 8` blocks with
  `grid_x = clamp(ceil(2048/bt), 1, 512).min(stride)`, keeping all tokens
  concurrent and filling the GPU at long context while preserving per-block
  arithmetic order. Host selection only spawns threads when
  `gn * stride >= 32768` (small score rows scan faster on one thread).
- **MoE router**: dropped the unused `weights_m` D2H copy in
  `moe_step_batch` (weighted_add consumes the device buffer).

Measured (GPU0, greedy, `--spec 3` unless noted; relative numbers can vary
with expert-cache/disk warmth):

| Case | Phase 1 | Phase 2 |
|---|---|---|
| short real prompt verify / commit | ~32-36 ms / ~21-26 ms | ~22-26 ms / ~1.9 ms |
| 4K-context prompt (ctx 32768) verify | ~42 ms | ~26-31 ms |
| 16K-context prompt verify | not measured | ~27 ms |
| repeated synthetic prompt, 40 tok | ~106 tok/s | ~157 tok/s |
| same run plain decode | - | ~98 tok/s |
| short real prompt k2/k3 | ~41-49 tok/s | ~70-78 tok/s (vs ~75 plain in the same run) |

Validation: greedy/sampled spec output still equals plain decoding
(`spec_decode_matches_plain`; `nvidia_kernels` q8 bit-exact test extended with
`q8_gemv_multi2`); long-context (2100-token prompt, selected attention)
spec-vs-plain greedy ids match for 8 tokens; `nvidia_prefill` short + long
(rms `1.504e-1`), `nvidia_forward` 8/8, parity goldens, lib 142 pass, clippy
clean (default + nvidia).

Remaining Phase 2/3 work toward the 200+ tok/s 512k target: the verify window
still runs the host-driven batched `forward_chunk` loop (per-layer MoE router
D2H + host grouping + synchronous expert wait; ~12-16 ms/chunk, of which
expert uploads ~4-10 ms). A genuine CUDA-graph verify window needs dynamic
position/token arguments in the batched kernels (today `pos0` is baked at
capture), asynchronous batched MoE publication/wait (T tokens per layer through
the doorbell/log system), and host PLE gather staging moved out of the graph;
that is the next step for the 512k/200 tok/s target.

### Phase 3 (dynamic batched kernels, async batched MoE, device PLE, dense verify graph)

Implemented the three prerequisites plus a first graph-captured verify window:

- **Dynamic position/ring state for batched kernels**: batched QSA/attention
  kernels (`qk_prep_batch`, `kv_append_batch`, `attend_batch`,
  `attend_batch_host`, `rope_batch`, `kv_append_host_{f16,q8}_batch`,
  `indexer_{score,pool_complete,pool_tail}_batch`, `attend_batch_tc`) now read
  `state[DS_POS]` instead of a baked `pos0`; `attend_batch_host` also reads
  `DS_KV_RING_START/END` from `state`; `kv_append_batch` takes a `ring_mask`
  (MTP ring uses `MTP_WINDOW_MASK`, prefill uses 0). `PrefillScratch` owns a
  `route_state` device buffer (written and H2D-uploaded on every chunk, with
  `DS_POS`, `DS_TOK`, `DS_SEQ`, `DS_HEAD_BASE`, and host KV ring range).
  New fixed-geometry helpers: `indexer_keys_ext_batch_state`,
  `indexer_pool_complete_batch_dyn`, `indexer_ring_save_batch_state`; verify
  uses these instead of host-looped copies so a captured chunk has fixed nodes.
- **Async batched MoE**:
  - `NvWeights` shared routing log expanded to `MAX_ROUTE_BATCH = 9` entries
    per layer with a monotonic `head_next`; `begin_token_batch(t)` opens a
    T-entry log batch, `layers_logged()` counts completed layers,
    `end_batch_pins()` drops pins. `drain_log` drains a whole layer's T log
    entries at once, pins the union of all selected ids (`MAX_PIN_IDS = 144`),
    records profile/touches and posts misses; T=1 decode is unchanged.
  - New device kernels: `moe_router_topk_batch_pub` (one block/token, writes
    sel/weights/masks + log entries), `moe_publish_batch` (system fence +
    release store of the layer head), `moe_wait_batch` (waits all T tokens'
    doorbells with stop/status/fast path), `moe_make_tiles` (single-thread
    grouping of `bt*8` entries into 4-entry tiles on device), and persistent
    grouped kernels `moe_gateup_grouped` / `moe_down_grouped` (fixed grid over
    `tile_stride` tiles looping over all `max_tiles`, supporting Q4_K/Q5_K/
    IQ4_XS gate/up and Q5_K/Q6_K down). Verify windows use these instead of
    per-layer host router D2H + host sorting + synchronous subwaves.
  - `service_demand` / `wait_token_demand` serve routing logs and finished
    uploads without queueing background prefetch during a verify window.
- **Device PLE layer**: `prepare_ple_embeddings` performs the host row hashing
  / engram gather / token-ring update and H2D into `ps.ple_emb_b`;
  `enqueue_ple_device` runs the whole PLE layer with existing batched kernels
  (captureable); `restore_ple_history` rebuilds conv history for an accepted
  prefix from the still-resident `ps.ple_gn_b` rows. `VerifySaved.device_ple`
  selects this restore path.
- **Split verify forward + dense graph**:
  - `prepare_verify_chunk` (host: profile pins, begin_token_batch, route state,
    token ids, PLE gather/H2D), `enqueue_verify_body` (device-only: embed, all
    layers with device PLE + dynamic attention/QSA plumbing + async grouped
    MoE + checkpoint copies), `finish_verify_chunk` (status D2H, mark_done,
    wait_token_demand, status check, pos advance). `forward_chunk` routes
    `capture = Some(cap)` windows through these; normal prefill keeps the
    grouped synchronous path.
  - `NvSession.verify_graphs: HashMap<usize, TokenGraph>` caches one captured
    dense verify graph per window length `T`. `spec_verify` uses a graph when
    `graph_enabled && !graph_disabled && tlen <= MAX_SPEC_T &&
    start + tlen <= dense_limit(a)`; it prepares eagerly, launches the graph,
    then runs the eager finish tail. Capture failure sets `graph_disabled` and
    falls back to eager `forward_chunk`. Long-context windows (past
    `dense_limit`) still use eager async verify with host QSA selection.
- **Measurements** (GPU0, greedy, `--spec 3`):
  - dense repeated prompt, 40 tokens: ~133-138 tok/s (vs ~143-157 tok/s in
    Phase 2 with host-driven grouped MoE; the graph removes host launch work
    but the async wait for draft-token cold experts ~5 ms/round now dominates,
    so steady-state speed is roughly flat/slightly lower until expert
    residency/prefetch is tuned);
  - dense short real prompt: verify ~21-26 ms/round, commit ~1.9 ms;
  - 4K-context prompt (graph disabled, eager async): verify ~31-35 ms/round;
  - prompt 2100 tokens (selected attention, eager async) greedy `--spec 3`
    ids match plain decoding for 8 tokens.

Validation: clippy clean default + nvidia; lib 142; `nvidia_kernels` 28/28
(batched attention/q8 tests updated for state/ring parameters);
`nvidia_forward` 8/8; `nvidia_prefill` short + long (rms `1.504e-1`);
`nvidia_spec` greedy/sampled exact match (exercises captured dense verify graph
and device-PLE checkpoint restore); parity goldens pass.

Known follow-ups: capture QSA-segment verify graphs for long context (host
selection between segments, like decode) or move QSA selection on-device;
reduce async MoE wait (~5 ms/round of cold draft-expert uploads) via
draft-aware warm/residency or overlapping `moe_wait_batch` with next-layer
compute; optional dynamic `n_tiles` grid sizing / further persistent-kernel
tuning.

### Shutdown safety follow-up

- `moe_wait` / `moe_wait_batch` timeout budget changed from spin count
  (`100M` spins; arch/JIT dependent) to wall-clock microseconds via
  `%globaltimer`, default `MOE_WAIT_TIMEOUT_US = 2_000_000` (2 s).
- Added Unix SIGINT/SIGTERM handler in `main` (`nvidia::install_signal_cleanup`)
  that sets the active model's mapped stop word and exits with 128+signal, so
  context teardown does not wait minutes on a spinning wait kernel.
- Streaming server disconnects now stop generation (`client_gone`) and reset
  the session instead of burning the remaining token budget.


### Phase 4 (select-regime verify segment graphs)

Long-context verify windows (past `dense_limit`) now also replay captured
QSA-segment graphs:

- **State-driven score layout/prefix**:
  - Added `DS_BT = 6` to the shared route state (written by both verify
    preparation and normal prefill; decode sets it to 1).
  - `indexer_score_batch` derives its per-token row stride from
    `ceil((state[DS_POS] + state[DS_BT]) / ratio)` instead of the capture-time
    scalar, so a captured segment graph keeps valid score packing as context
    grows. The scalar argument remains as the fallback when `DS_BT == 0`.
  - `indexer_pool_tail_batch` derives its partial-block prefix from
    `state[DS_POS] % ratio` instead of the baked `prefix` argument.
  - `PrefillScratch` QSA score buffers are sized for at least
    `MAX_SPEC_T * n_blocks(cap, ratio)` so a verify window can always hold its
    full score matrix.
- **Verify segment body and host selection**:
  - `verify_attn_pre` (indexer key projection/pooling/score, q/k/v projections,
    qk prep, KV append, raw-ring save) and `verify_attn_post` (selected
    attention + `attn_output`) split the attention layer exactly at the QSA
    selection boundary.
  - `enqueue_verify_segment_body` walks the model between QSA layers using the
    existing device-only recurrent/PLE/async-MoE/capture helpers.
  - Host helpers `fetch_verify_scores`, `wait_verify_scores` (services demand
    uploads while polling the D2H event), and `qsa_select_verify_host` apply the
    partial-tail bias, run the shared `qsa_select` ordering, and upload
    fixed-width cell rows/counts for the next segment.
  - `NvSession.verify_segment_graphs` caches one graph per layer range for each
    verify window length; `spec_verify` uses it when `start + tlen > dense_limit`
    and `select_graph_supported(a)`, falling back to eager verify on capture
    failure. Dense windows keep the single whole-body graph.
- **Measurements** (GPU0, greedy `--spec 3`, 4K prompt):
  - steady-state verify ~29.6-29.8 ms with select graphs vs ~30.8 ms eager
    (first window pays ~6-8 ms graph capture overhead);
  - 2100-token prompt with `--ctx 262144` (host-backed int8 KV) greedy ids match
    plain decoding; segment verify ~40 ms/round in that run.
- **Experiment not kept**: raising uploader workers from 4 to 8 gave no
  measurable change in verify time (still ~29.3-29.8 ms steady), so the worker
  count stays at 4; the remaining wait is PCIe bandwidth on cold draft experts.

Validation: clippy clean default + nvidia; lib 142; `nvidia_kernels` 29/29;
`nvidia_forward` 8/8; `nvidia_prefill` short + long (rms `1.504e-1`);
`nvidia_spec` now also runs a 2200-token select-regime greedy comparison
against plain decoding and passes; parity goldens pass.
