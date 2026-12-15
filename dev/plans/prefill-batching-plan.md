# Prefill batching plan

## Goal

Raise prefill (prompt-processing) throughput from the current per-token loop to a
chunked batched pass. Measured baselines (dev machine, Ryzen 7 7800X3D, 8 physical
cores, release build):

| measurement | value | source |
|---|---|---|
| prefill, 2100-token prompt | 596 s (3.52 tok/s) | `tests/long_ctx.rs` smoke, pre-perf-pass |
| prefill, 16384-token prompt | ~37 min wall (~135 ms/token) | `INCLUDE_LONG=1 parity.sh` run, post-perf-pass |
| decode, short ctx | ~8.5 tok/s | `scripts/bench.sh` |
| decode, 2100 ctx | ~2.5 tok/s (pre-pass) | `tests/long_ctx.rs` |

Per-token cost structure (phase profile, short ctx): moe ~52%, token_mixer ~21%,
hc_mix ~12%, output_head ~8.5% (final token only), ple ~2%. Each forward touches
~2.6 GB of unique weight bytes (GDN projections 769 MB, HC mixers 343, full-attn
276, routed experts 560, shared expert 128, output head 515) because dequant is
done on read - with B tokens per chunk, every weight byte is read once per chunk
instead of once per token.

**Realistic target: 5-10x prefill speedup** (16k prompt: ~37 min -> ~4-8 min).
Not 30x: see "What remains sequential" - per-position attention at the capped QSA
width (~25 ms/token above 2051 cells) and the GDN recurrence are irreducible
per-token costs under the bit-identity invariant below.

## The invariant: batched prefill is BIT-IDENTICAL to per-token

Batching is loop restructuring, not an algorithm change. The contract:

> For every output element, the f32 accumulation order must equal today's
> `matvec_q`/`matvec_elem` order: same quant-block sequence, same within-block
> order, same per-token top-k accumulation order.

Consequences (these are the soundness checks):
- The 3 short goldens in `tests/parity_golden.txt` must pass **exactly** - any
  flip is a bug, not an accepted near-tie.
- A differential test (chunked vs per-token, same prompt) asserts **exact f32
  bit equality** of the final logits, not a tolerance.
- No existing SIMD kernel is replaced; batched matmul reuses the exact same
  per-column kernels (`column_dot`, `q8_block_dot`, `dequant_block_fast`).

## Design

### Chunked forward

`forward(sess, tokens)` splits `tokens` into chunks of at most `B` (default 256,
override `--prefill-batch` / `INFERRAM_PREFILL_BATCH`; decode = one 1-token chunk,
same code path). Each chunk runs `forward_chunk(sess, chunk)`:

```text
for il in 0..n_layer:
    embed gather            batched (dequant_row per token - already independent)
    ple_step (blk.1)        per-token (1 layer; conv history is sequential)
    hc_mix (attn side)      batched matmul
    token mixer:
      GDN  (30 layers)      projections batched; state recurrence per-token
      attn (10 layers)      projections batched; KV append, QSA selection and
                            attention per-position (position order preserved)
    hc_combine              batched elementwise
    hc_mix (ffn side)       batched matmul
    moe_step                router batched; experts grouped per expert;
                            per-token accumulation in top-k order
hc_mix_final                batched (only matters for the last chunk)
output head                 unchanged - final token of the whole prompt only
```

### New kernel: `kernels::matmul_q`

```rust
/// y[b][o] = dot(x[b], W[:, o]) for b in 0..B, using the SAME per-column
/// kernels as matvec_q (column_dot / q8_block_dot / dequant_block_fast), so
/// every (b, o) is bit-identical to the equivalent matvec_q call. Weights are
/// dequantised once per column and reused across all B rows (the bandwidth win).
pub fn matmul_q(
    dtype: u32, w: &[u8],
    x: &[f32],   // [B * n_in]
    y: &mut [f32], // [B * n_out]
    b: usize, n_in: usize, n_out: usize,
) -> Result<(), String>;
```

Implementation: same structure as `matvec_q` - `parallel_for` over output columns
(chunked as today), per column: dequant quant-blocks into the existing scratch and
accumulate `acc[r] += dot(block, x[r*seg..])` for every row r. Parallelism splits
columns only; each column's per-row order is untouched, so results are independent
of thread count (same guarantee `matvec_q` already has).

### MoE batching

- Router: `matmul_q` over the chunk -> `[B, n_expert]`; per-token softmax/top-k
  unchanged (same kernels, per row).
- Experts: build `(token, slot, expert)` pairs for the chunk, bucket by expert;
  per bucket run `matmul_q` for gate/up (silu*up) and down over the bucket's rows.
  Dequantised expert blocks are shared across the bucket's rows (deterministic per
  block, so identical values).
- Per-token weighted accumulation stays in **top-k slot order** (existing
  contributions pattern), so each token's sum order is unchanged.
- Shared expert: batched like any projection.

### GDN (30 layers)

Batch the projections only: `attn_qkv_gate` (8192 cols) + `ssm_beta_alpha` + the
conv-related matvecs via `matmul_q`. The state recurrence
(`S *= exp(g)`, `sk = S^T k`, `d = (v - sk) * beta`, `S += k d^T`, output read)
stays a per-token loop consuming the batched rows - it is a true sequential
dependency (~2 MB state/layer/token) and cannot be batched without the chunked
WY-form rewrite, which is out of scope.

### Attention (10 layers) + QSA

- Batch: q/k/v projections, output projection, indexer `q_proj`/`k_proj`.
- Per position (ascending order, exactly as today): q/k norm+rope, KV append
  (f16), indexer key store + block-cache fill, QSA selection
  (`qsa_score_and_select`), attention over the selected cells.
- Attention scratch (the `nh * width` scores buffer, ~131 KB at full width -
  above glibc's mmap threshold, so it faults per position per layer today) is
  hoisted into reusable per-chunk buffers. Arithmetic unchanged.
- The dense-equivalence short-circuit (n_cached <= 2051 -> all cells) is kept.

### What remains sequential (the post-batching floor)

| component | per-token cost at long ctx | why |
|---|---|---|
| attention at capped width | ~25 ms/token (10 layers x 2.5 ms) | per-position dots; tiling changes summation order -> separate golden-gated effort |
| QSA selection | ~1-6 ms/token above 2051 cells | per-position; incremental scoring is semantics-changing -> follow-up |
| GDN recurrence | ~2-4 ms/token | sequential state dependency |
| expert FFN FLOPs | ~3-5 ms/token | irreducible per token (weight traffic is amortised, FLOPs are not) |

## Steps

### P0 - kernel + baselines
- Measure and record prefill tok/s at 2k and 16k (long_ctx smoke + a 16k timing
  run; the 16k one needs user heads-up per the ~5 min test budget - after this
  work it shrinks to minutes).
- `kernels::matmul_q` + unit tests: bit-identity vs looping `matvec_q` on random
  inputs for every dtype in use (F32, F16, BF16, Q8_0, Q4_K, Q5_K, IQ4_XS),
  several B values, plus thread-count invariance (INFERRAM_THREADS=1 vs 8).

### P1 - chunked skeleton, B=1
- Restructure `forward` into chunks + `forward_chunk`; at B=1 everything stays
  per-token. Gate: 3 short goldens pass exactly; decode bench unchanged
  (~8.5 tok/s, decode now shares the chunked path).

### P2 - batch the projections (B>1)
- HC mix, GDN projections, attn/indexer projections, MoE (router + expert
  grouping + shared), embed gather, hc_combine, hc_mix_final per the design.
- New gated differential test (real artifacts): logits of a multi-token prompt
  bit-identical across B in {1, 64, 256, 4096}; exact f32 equality.
- Gate: short goldens pass exactly.

### P3 - wire-up, scratch hoisting, docs
- `--prefill-batch N` on forward/generate/serve (default 256; server config
  passthrough), attention scratch hoisting.
- Bench prefill at 2k/16k before/after; README + plan status update.

### P4 (optional, explicitly out of scope here)
- Chunked WY-form GDN prefill (removes the recurrence wall) and tiled attention
  (removes the attention wall). Both change or need careful handling of
  accumulation order -> golden-gated, separate plans.

## Verification summary

1. `matmul_q` bit-identity unit tests (P0).
2. Differential chunked-vs-per-token test, exact bit equality (P2).
3. Short goldens pass **unchanged** at every step (they must, bit-identity).
4. `INFERRAM_LONG_CTX=1` smoke passes; 16k golden re-run via
   `INCLUDE_LONG=1 scripts/parity.sh` (user heads-up; inferram side drops to
   minutes after P2).
5. Decode bench unchanged (~8.5 tok/s) - decode shares the chunked path at B=1.

## Open questions

1. Default chunk B: proposing 256 (activations are trivial - a few MB; weight
   amortisation saturates well below 1024 at these weight sizes). OK?
2. Should `serve` expose the batch size, or keep it internal (env only)?
   Proposing internal + env override for now.
3. QSA selection during prefill stays per-position (~1-2 min of the 16k run
   after batching). An incremental-update scheme would change scores on ties ->
   golden-gated follow-up, not this plan.
4. Expectation check: 5-10x, not 30x - attention at capped width dominates
   afterwards. If the goal is specifically fast 16k golden runs, the tiled-
   attention follow-up (P4) is where the next 10x lives.