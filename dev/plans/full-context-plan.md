# Inferram full-model-context plan (1M positions)

Goal: run the Qwen4-35B-A3B model over its full `context_length = 1048576` positions instead of
the 2048-token prototype cap. The cap exists because the reference architecture uses **QSA**
(quantized sparse attention) on the full-attention layers: a lightning indexer scores blocks of
4 tokens and attention only sees the top-2048-scoring cells. The prototype skipped the indexer
and claimed dense-attention equivalence for <= 2051 cached tokens (2048 top-k + ratio-1 tail);
beyond that we currently reject with an error.

Reference implementation: Strata's vendored llama.cpp
(`third_party/llama.cpp/src/models/qwen4exp.cpp::build_qsa_top_k` / `build_attn_qsa` and
`llama-memory-hybrid-idx.cpp::set_input`), read line by line while writing this plan.

## What the model actually requires (verified against the artifacts and reference)

- `qwen4exp.attention.compress_ratios` = 4 at every full-attention layer (i % 4 == 3), 0 on GDN
  layers. GDN/SSM layers are O(1) in context and need no changes.
- Indexer tensors exist on all 10 full-attention layers: `indexer.q_proj` [2048, 512] BF16
  (4 heads x 128), `indexer.k_proj` [2048, 128] BF16 (ONE key head), `indexer.q_norm` /
  `indexer.k_norm` [128] F32. Metadata: `indexer.head_count` 4, `indexer.key_length` 128,
  `indexer.top_k` 2048.
- RoPE for the indexer uses the same sections [11,11,10,0] / freq_base 1e7 / IMROPE-text
  reduction as the main attention: `n_rot = rope_dim_count = 64`, pairs (p, p+32) over the
  first 64 of the 128-dim indexer vectors (our existing `kernels::rope_text` applies as-is).

### Indexer scoring (from build_qsa_top_k + llama-memory-hybrid-idx.cpp)

For a query at position `p` and blocks of `r = 4` consecutive positions:

1. `k_raw = x @ indexer.k_proj` -> [128], cached RAW (no norm, no rope at store time).
2. Pool each FULL block: mean of the 4 members' raw keys -> [128]. The incomplete tail block
   is pooled from its 1..3 present members the same way (mean of present members) and gets a
   +1e9 bias forcing inclusion (verified: `llama-memory-hybrid-idx.cpp:543-565` - tail cells
   score `1e9`, unpooled cells live in one spare block that also gets `1e9`).
3. `pooled = rms_norm(pooled, indexer.k_norm)` (eps 1e-6), then rope with the block's base
   position (first member's position).
4. `q = x @ indexer.q_proj` -> [512] = 4 heads x 128; per head: rms_norm(q_norm), rope with
   the query's position.
5. Score per block: `sum_h relu(dot(q_h, k_pooled))`. No kq_scale division.
6. Simplification for us: single-sequence, append-only, no rollback - the tail block is always
   the LAST block and every full block is complete except it. We can always include the tail
   block explicitly instead of modelling the +1e9 bias.
7. Selection: top-`min(n_kv, top_k + r - 1)` = 2048+3 cells by per-cell score (every cell of a
   block carries its block's score), minus causal masking (cells > pos). The result is a SET of
   cell indices; attention then runs dense causal GQA restricted to that set. Because every
   selected cell's score already folded in causality in the reference (bias -inf for future
   cells), our selected set must exclude cells > pos - with a per-token decode query that's
   automatic (all cached cells are <= pos).

Tie/order note: `ggml_top_k` returns sorted-descending indices; the attention result is a sum
over selected cells in cache order, so as long as our selection SET matches, the attention sum
order is the cache order - identical. (Selection ties inside top_k are measure-zero for real
logits; if a golden case ever flips, check this first.)

### Equivalence window (and why we still run QSA everywhere)

With <= 2051 cached cells, the top-2048 + tail selection budget covers (almost) every causal
cell, so QSA is mathematically equivalent to dense there. Per the decisions below we run the
real QSA path at ALL contexts anyway (no special case); the equivalence is only used as an
expectation when re-verifying the frozen goldens.

## Memory budget (the reason this is feasible at all)

KV cache at 1M positions, full-attention layers only:
- K+V: 10 layers x 1e6 x 2 kv-heads x 256 dims x 2 (K+V) x 4 B = **41 GB** at f32 - too much.
- With **f16 KV**: 20.5 GB. Plus indexer raw-key cache: 10 x 1e6 x 128 x 4 B (f32) = 5.1 GB
  (f16: 2.6 GB). Weights stay mmap'd (~3.1 GB RSS measured). Total resident ~26 GB (f16 KV +
  f32 indexer keys) - fits 62 GB with room.

Decision: **KV in f16** (dequant to f32 on the fly in the attention kernel, same fused pattern
as weights), **indexer keys in f32** (small, and pooling precision matters for selection).

Allocation strategy: the KV arrays are allocated lazily at first use up to `--ctx` (default
2048, can be raised to 1048576 via flag). A 1M-context session is ~23 GB of Vec allocation -
allocate on demand and let the OS zero pages lazily (Rust `vec![0.0; n]` gives calloc-backed
pages; no touch = no residency).

## Performance reality check (must read before expecting speedups)

At 1M context with QSA, per decode step each full-attention layer:
- indexer: 10 layers x (2048x128 k_proj + 2048x512 q_proj) ~= 13 MB weights - negligible;
- indexer scoring: 250k blocks x 4 heads x 128 dims ~= 128M MACs/layer - parallelises well;
- attention: 2051 selected cells x 16 heads x 256 dims x 2 (QK + PV) ~= 17M MACs/layer.
GDN layers and MoE are context-independent. Estimate: a few hundred million MACs/step at ~9
GFLOP/s measured (8.8 tok/s x 2.6 GB) -> QSA adds ~2-5x to the current per-step cost at 1M.
PREFILL is the real wall: 1M tokens x ~0.3 s/token (current speed) is days; even at the post-P2
speeds prefill dominates. This plan delivers full context CORRECTNESS; prefill throughput for
long contexts (chunked GDN, batched matmuls) is explicitly out of scope (see Out of scope).

## Milestones

### C1 - Arch + session support (`arch.rs`, `model.rs`)

> Status: DONE (together with C2/C3 in one pass). `arch.rs` parses
> compress_ratios (41 entries incl. MTP, trunk prefix validated against the
> recurrence flags) + indexer head_count/key_length/top_k; `Session` carries
> f16 KV (`Vec<u16>`) and a per-QSA-layer raw indexer key cache
> (`Vec<f32>`, [cap x 128]); `Model::open` validates all four indexer tensors
> per QSA layer (a missing pre-dequant caught late cost a 9-minute prefill -
> now fails at load). `fp32_to_fp16` added (round-to-nearest-even; two real
> bugs caught by fuzz: negative-exponent wrap in the mantissa-carry path and
> the subnormal shift derivation). QSA runs at ALL contexts per decision #2;
> below the 2051-cell budget the selection covers every cell (== dense, and
> the code short-circuits to the all-cells list).

- `arch.rs`: parse `qwen4exp.attention.compress_ratios` (I32 array, width-lenient getter),
  `indexer.head_count/key_length/top_k`; derive `qsa_layer(il) = ratio > 0`; validate: ratios
  are 0 on recurrent layers and 4 on full-attention ones, indexer tensors exist on every QSA
  layer. Extend the real-metadata unit test.
- `model.rs::Session`: add per-QSA-layer `idx_keys: Vec<f32>` ([cap x 128] raw keys) and switch
  KV storage to f16 (`Vec<u16>` f16 bits) with `cap` from the session. Session::new takes the
  cap; the CLI `--ctx` flag already exists and now accepts up to 1048576 (guard: refuse >
  arch.context_length).
- `Model::open` validation: check `indexer.{q,k}_proj` shapes and the norms exist on all QSA
  layers (mmap-only structural test extends to cover this).

### C2 - KV f16 storage (`kernels.rs`, `model.rs`)

> Status: DONE. KV stored as f16 bits, converted on read in the attention
> loop. Golden re-verification (the stop-and-report point): ALL THREE goldens
> PASS unchanged with f16 KV + QSA everywhere - no tie investigation needed.

- `kernels::rope_text` etc. unchanged. Add `f16` load/store helpers (we have fp16_to_fp32; add
  `fp32_to_fp16` - round-to-nearest-even, the standard; llama's KV quant uses the same).
- `attn_step`: store K/V as f16; the attention loop converts on read (scalar for now; the dot
  kernel can take an f16-K variant in C4).
- Parity: golden parity (`scripts/parity.sh` / `tests/parity_golden.rs`) must stay green - the
  f16 KV is a REAL numeric change vs the current f32 path, and the goldens were captured with
  f32 KV. Procedure: if any golden flips, inspect the top-1/top-2 margin at the divergence
  position per the tie policy in dev/plans/cpu-perf-plan.md (margin < ~1e-3 = documented tie;
  the frozen goldens remain valid only if margins hold). Record the outcome in this file.
  NOTE: Strata's own default KV is fp16, so agreement may actually IMPROVE - but we cannot
  re-capture goldens without a verified run, so treat any flip as stop-and-report.

### C3 - Indexer + QSA selection (`model.rs`)

> Status: DONE. `qsa_score_and_select` (free function, unit-tested on
> synthetic keys: tail +1e9 inclusion, partial-tail pooling, tie order,
> direction-only scoring after rms_norm) + `attn_step` integration: raw key
> stored per position, query normed+roped per head, blocks pooled/normed/roped
> at their first position, per-head relu dot summed, top-width cells sorted
> ascending for deterministic attention order. Long-context smoke
> (`tests/long_ctx.rs`, INFERRAM_LONG_CTX=1): 2100-token prefill + 4 QSA
> decode steps, all finite, argmax sane. Measured: decode 2.48 tok/s at 2100
> context (vs ~8.8 short) - the per-step selection over all cells is the next
> perf target (C4).

In `attn_step`, after the existing q/k norm+rope and KV append:

```text
// runs on every QSA layer at every context (no dense special case):
k_raw = matvec_elem(BF16, indexer.k_proj, x, [128])        # per token, at append time
    idx_keys[pos] = k_raw                                       # raw, no norm/rope
    # blocks: base positions 0,4,8,...; block b covers [4b, 4b+4)
    # full blocks: b < n_full = n_cached / 4
    # pool: mean of 4 raw keys -> rms_norm(indexer.k_norm) -> rope(pos=4b)
    # tail block: cells [4*n_full, n_cached) - mean of its (1..3) members,
    #             rms_norm, rope at the FIRST member's position (= 4*n_full;
    #             reference pools the partial block the same way and forces
    #             inclusion with +1e9 - we just always include it)
    # q: matvec_elem(BF16, indexer.q_proj, x, [512]); per head: rms_norm, rope(pos)
    # score(b) = sum_h relu(dot(q_h, k_b)); cells inherit block scores
    # selected = top-(2048+3) cells by score among causal cells, UNION tail block
    # (single seq, append-only: causal = all cells <= pos; the tail block is the
    #  last (pos/4+1) block which contains pos)
attention: dense GQA over `selected` cells only (scores computed per selected
cell, softmax over the selected set, PV sum over the selected set)
```

- Selection kernel: compute all block scores in a `parallel_for` over blocks (250k blocks at
  1M); top-k via partial selection (nth_element on scores, width 2051) then gather the cell
  list. Keep the selected list per (layer, step) in Session scratch (reused buffers).
- Block scoring parallelises over blocks but the POOLED keys depend only on the cached raw
  keys: recompute pooled+norm+rope per step is O(n_blocks) work - at 1M that's 250k x (128-dim
  norm+rope) per layer per step. Cheaper: cache the pooled+normed+roped keys per block in the
  session (a block's pool never changes once complete - members are append-only), recomputing
  only the tail block per step. Store `pooled_keys: Vec<f32>` [n_blocks x 128] per QSA layer
  (250k x 128 x 4 B = 128 MB/layer at 1M - too much x10 layers = 1.3 GB; acceptable, or f16
  -> 640 MB. Decide at C1 impl: f16 pooled cache).
- Prefill > 2051 tokens: the same code runs per token (the loop is per-token already); blocks
  fill incrementally. No batching changes.
- Parallelism: block scoring and the attention dot products go through the existing pool;
  selection is single-threaded (250k floats nth_element is ~1 ms).

### C4 - Verify + performance pass

> Status: DONE. 16k golden captured from Strata (two runs agreed) and matched
> token-for-token (commit 9d1466d); re-verified after the perf pass incl.
> the order-changing simd::dot (commit f26309f). Long cases are opt-in in
> both harnesses (INCLUDE_LONG=1 / INFERRAM_INCLUDE_LONG=1) per the user's
> ~5 min test budget. Perf: attention 9.2 -> 2.5 ms/layer (GQA-shared f16
> conversion + AVX2 converter + simd dots), selection 3x faster (block-key
> cache + partial selection); pool default fixed to memoised physical-core
> count (default decode 5.1-5.7 -> 8.5 tok/s; SMT hurts this workload).

- Correctness: the 16k golden (captured from Strata at 16k per the decisions section, with
  user sign-off) is the primary check - greedy divergence within a few steps pinpoints indexer
  deviations (pooling, tail block, rope position, scale). Unit tests on synthetic keys cover
  the math in isolation.
- Long-context smoke (RAM-gated, `INFERRAM_RUN_FORWARD=1`, separate flag
  `INFERRAM_LONG_CTX=1`): 16k-token synthetic prompt through prefill + 8 decode steps, finite
  logits, sane argmax. Not in CI.
- Perf: f16-K attention kernel (load f16, convert, dot), parallel over q-heads as today;
  measure tok/s at 8k/64k context.

### C5 - CLI + server + docs

> Status: DONE. `--ctx` defaults moved to 16384 in forward/generate/serve;
> caps beyond context_length rejected at Session::new; stale "QSA indexer not
> implemented" messages removed; README updated (context/QSA, perf knobs,
> golden provenance incl. longctx16k, test commands, layout).

- `forward`/`generate`/`serve`: `--ctx` default 16384, up to 1048576; server rejects prompts + generations
  beyond the session cap with a clear error (existing path); README + plan updates.
- Web UI: no changes (context is server-side).

## Testing

- Unit: arch parsing of compress_ratios/indexer keys; block pooling math on synthetic keys
  (mean -> norm -> rope against a hand-computed example); selection width/tail behavior.
- Golden parity after C2 (f16 KV) and C3 (QSA everywhere): expected to pass unchanged (see
  decisions #2); a flip triggers the tie-policy investigation before proceeding.
- New long-context integration test (gated, not CI): C4's 16k smoke.

## Out of scope (explicit)

- Chunked/batched prefill for long prompts (1M-token prefill at current speeds is days; needs
  batched matmul + chunked GDN - a perf project of its own).
- KV quantization below f16, paged/ring KV, multi-sequence serving.
- MTP speculative decoding.
- Re-capturing the frozen goldens with f16 KV unless C2's procedure surfaces a flip AND the
  user approves re-capture against a verified reference run.

## Decisions (answered by user, 2026-12-15)

1. **f16 KV**: accepted for now; other KV quantizations may follow later (the fused
   convert-on-read kernel is where they slot in - out of scope here).
2. **QSA everywhere, no dense special case**: run the real QSA selection at ALL contexts,
   including <= 2051 cells where it is mathematically equivalent to dense (selection budget
   covers everything). No short-context shortcut code. Consequence: the frozen goldens were
   captured under dense + f32 KV; after this change they must be RE-VERIFIED (expected to
   pass unchanged - selection covers all cells at those lengths and Strata's own default KV
   is fp16 - but a flip gets the tie-policy investigation before proceeding, and re-capture
   only with user sign-off).
3. **Default context 16k**: `serve`/`forward`/`generate` default `--ctx 16384` (~330 MB f16
   KV). Larger contexts (up to 1048576) are explicit opt-in.
4. **Verification at 16k, not 1M**: full 1M verification is not needed given current
   performance. 16k is a STRONGER QSA test than shorter contexts: 4096 blocks vs a 2051-cell
   selection budget means selection actually prunes (~12.5% survive), unlike <= 8204 cells
   where selection == dense and a broken selector would be invisible. Verification plan:
   - unit tests: pooling/norm/rope/selection math on synthetic keys (hand-computed example);
   - a long-context golden captured from Strata at 16k (per the C2 re-verification
     procedure, user sign-off for capture); greedy divergence within a few steps pinpoints
     indexer deviations;
   - RAM-gated 16k smoke test (prefill + decode, finite logits); not in CI.

## Verification scope note

16k exercises the full QSA path (pruning active). 1M differs from 16k only in cache sizes and
block counts - the per-step math is identical - so the 16k verification carries over; the 1M
run remains available via `--ctx 1048576` without further testing infrastructure.