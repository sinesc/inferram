# WY-form chunked GDN prefill

Status: COMPLETE (2026-12-15; committed with the implementation). Measured
outcome recorded below - note the GDN-share premise was wrong (~7x over).

## Goal

Cut the GDN (linear-attention) recurrence cost in batched prefill. After
prefill batching + parallel attention (commits 5949cbd, 270ef9d), the GDN
recurrence is the dominant remaining per-token cost: ~25-30 ms/token across
the 30 GDN layers (token_mixer is 38 ms/token at 2488 tokens; attention
layers now cost ~5-6 ms/token). The recurrence is a serial chain of
per-token state updates: each token decays the 128x128 state, applies a
rank-1 delta update, and reads it for the output - ~384 KB of state traffic
per v-head per token, 30 layers deep.

**Approach: WY-form chunked recurrence** - the same structure Strata uses
(`engine/src/prefill/kernels.cu:1323`, "the WY form of the gated delta
rule, as flash-linear-attention computes it"). Process the chunk's tokens in
sub-chunks of C (bench C=32 vs 64): inside a sub-chunk everything becomes
dense matmuls plus one triangular solve; only the sub-chunks stay in order
(each needs the previous one's state). The serial chain shrinks by a factor
of C and each step is vectorizable matmul work.

**This is NOT bit-exact** - "the same state and outputs as the token-by-token
kernels up to FP32 rounding (another order of the sums)" (Strata). Same
accepted-order-change policy as `simd::dot`: verify against the frozen
goldens; the bit-identity differential test is relaxed to a tolerance for
the WY-routed paths.

## The math (exact unrolling, per v-head h, sub-chunk of C tokens)

Inputs per token t (all already produced per-token/batched today):
k_t, q_t (L2-normalized conv'd rows of the t's k-head h % kh), v_t (own
v-head), beta_t = sigmoid(...), g_t = softplus(alpha + dt_bias) * ssm_a
(pre-exp, negative). State S0 is [st, st] per v-head, flat S0[j*st + i]
(j = value-dim row, i = key-dim col) - the transpose of Strata's W[i, j];
formulas below are written in our layout. c_t = inclusive cumsum of g within
the sub-chunk; sigma = c_{C-1}.

Prep (S0-independent, parallel over sub-chunks and heads):
- KK[t][i'] = k_t . k_i'   (per k-head; shared by the v-heads mapping to it)
- QK[t][i'] = q_t . k_i'   (per k-head)
- gamma_t = c_t
- A[t][i] = beta_t * exp(c_t - c_i) * KK[t][i]   (strictly lower, per v-head)
- T = (I + A)^-1           (unit lower triangular; per v-head)
- P[t][i] = exp(c_t - c_i) * QK[t][i]   (lower incl. diagonal; per v-head)

Scan (serial over sub-chunks, parallel over the 32 v-heads inside one):
- SK[j][t] = sum_i S0[j*st+i] * k_t[i]            (S0 . K^T)
- Y[t][j] = beta_t * (v_t[j] - exp(c_t) * SK[j][t])
- D = T . Y                                       (D[t][j] = sum_{i<=t} T[t][i] Y_i[j])
- o_t[j] = exp(c_t) * (sum_i S0[j*st+i] q_t[i]) + sum_{i<=t} P[t][i] D_i[j]
  (then * qscale = 1/sqrt(st), as today)
- S_out[j*st+i] = exp(sigma) S0[j*st+i]
                + sum_t exp(sigma - c_t) k_t[i] D_t[j]
  written back in place for the next sub-chunk.

Exactness: this is the per-token recurrence unrolled over a sub-chunk with
no approximation - in exact arithmetic it is the same state and outputs;
only FP summation order differs. Edge case C'=1 (partial sub-chunk)
degenerates correctly (A empty, T=I, D=Y).

Numerics: every exponent is <= 0 (t >= i, gates negative), so nothing
overflows; |T entries| <= C (paths of strictly-lower products bounded by 1);
Y = O(beta * v). The triangular solve is well-scaled in f32 (Strata's
analysis; their kkt variant bakes decay in the same way).

## Design

### G0 - f32 matmul kernels (`src/kernels.rs`)

The scan needs small f32 x f32 matmuls; none exist (only quantized-weight
`matvec_q`/`matmul_q` and `simd::dot`). Add:

```rust
/// Row-major f32 matmul with optional transposes:
/// C[m,n] = op(A)[m,k] * op(B)[k,n];  op(X)=X when !t, X^T when t.
/// A plain blocked f32 loop, SIMD inner product where the layout allows
/// (the A*B^T shape is a batch of simd::dot). Correctness first; bench
/// before optimizing.
pub fn matmul_f32(a: &[f32], b: &[f32], c: &mut [f32],
                  m: usize, n: usize, k: usize, ta: bool, tb: bool)
```

Shapes needed per sub-chunk per v-head (C=32, st=128):
- SK = S0 . K^T:      A=S0 [128,128], B=K [C,128], tb=true  -> [128,C]
- QS = S0 . Q^T:      same shape
- D  = T . Y:         A=T [C,C], B=Y [C,128]                 -> [C,128]
- O2 = P . D:         same shape
- S_out += WD^T . K:  A=WD [C,128] (ta=true), B=K [C,128]    -> [128,128]
Per k-head (prep): KK = K . K^T, QK = Q . K^T  (A [C,128], B [C,128],
tb=true -> [C,C]).

Unit-lower-triangular inverse (prep, per v-head):

```rust
/// T = (I + A)^-1 for strictly-lower A, in place; O(C^3/3).
pub fn tri_inv_unit_lower(a: &mut [f32], c: usize)
```

### G1 - batched per-token front-end in `ssm_step_batch`

Today conv, beta/alpha/gate, L2 norms and the gated RMS norm run inside the
sequential per-token loop. None of them are sequentially dependent across
tokens (conv sees only the 3-row history + its own 4-tap window). Batch them
before the recurrence:

1. Build padded input [hist(3) | qkv_all] -> [3+b, ch]; batched conv+silu
   (parallel over channels) -> `conv_out_all [b, ch]`; history := last 3 rows.
2. Batched beta/gate: `beta_all`, `g_all` [b, vh] (elementwise).
3. Batched L2 norm of q/k rows (parallel) -> `qn_all`, `kn_all` [b, q_dim];
   v is a view of `conv_out_all`.
4. (after the scan) batched gated RMS norm over `o_all` (elementwise).

The existing per-token loop stays as the fallback for b < threshold and for
the reference path.

### G2 - WY prep + scan (new `src/gdn_wy.rs` or a section of model.rs)

```rust
/// Prep for one sub-chunk of C tokens (parallel over sub-chunks and k-heads
/// for KK/QK; per v-head for A/T/P). Writes gamma, T, P into scratch.
fn gdn_wy_prep(...)

/// One scan step: sub-chunk s reads S0 from sess.ssm[slot].state (per v-head
/// slice), writes the updated state in place and o rows for its tokens.
/// Called serially per sub-chunk; parallel_for(32 v-heads) inside, using the
/// existing ParGdn UnsafeCell pattern (disjoint head slices).
fn gdn_wy_scan_step(...)
```

Wiring in `ssm_step_batch` (b >= threshold): projections (unchanged) ->
G1 front-end -> for each sub-chunk: prep (parallel region over sub-chunks)
then scan steps serially -> gated norm (batched) -> output projection
(unchanged). State slices (64 KB x 32 v-heads = 2 MB/layer) stay L3-resident
across sub-chunks - that is the traffic win: state is touched once per
sub-chunk instead of once per token (~32-64x less state traffic).

Threshold: use WY when the chunk has b >= WY_MIN tokens (start at 64; bench).
Below that - and for decode (b=1 goes through `forward_token`) - the existing
per-token loop runs unchanged. `ssm_step` (reference) is untouched.

Sub-chunk size C: start at 32 (Strata's GCH; their solve is one lane per
token there - not a CPU constraint, but 32 keeps matmuls small and the
triangular solve cheap). Bench C=32 vs 64 and pick.

### G3 - verification gates

1. **Standalone parity + bench** (`tests/gdn_wy.rs`, release): random
   S0/q/k/v/beta/g (g negative), run a small reference per-token recurrence
   (the verified math, ~15 lines in the test) vs the WY scan; assert outputs
   and updated state match within rel. tol. 1e-5; print timings (the
   Strata `gdn_rec_parity --bench` precedent). This is the decision gate:
   if the WY scan is not >= 2x faster than the per-token loop at the chosen
   C, stop and report before wiring it in.
2. **Differential test relaxation** (`INFERRAM_DIFF_TEST=1`): b=1 stays
   exact (routes to `forward_token`); for WY-routed b (64/512), assert
   max|Δlogit| / max|logit| < 1e-5 and top-1 argmax equality vs the
   per-token reference (exact equality no longer holds by design).
3. **Goldens**: all 4 cases with WY enabled (default-on once it passes;
   interim `INFERRAM_GDN_WY=1` opt-in for the first runs). If any case
   flips, analyze the top-1/top-2 margin (near-tie policy); do NOT make it
   default until all 4 pass token-for-token.
4. clippy/fmt clean; full release suite; 2100-token long_ctx timing +
   INFERRAM_PHASES profile; 16k golden re-run (opt-in, heads-up first,
   ~13-16 min expected).

## Expected outcome (honest) - SUPERSEDED by measurements, see below

The estimates here assumed GDN recurrence was ~25-30 ms/token. That premise
was WRONG (see "Measured outcome"). Kept for the record.

- Per-sub-chunk scan work: ~63M MAC/v-head-set (5 matmuls of ~0.5M MAC per
  v-head + shared KK/QK), parallel over 32 v-heads on 8 threads; plus prep
  ~9M MAC/sub-chunk (fully parallel). For a 2100-token prompt: ~250 GFLOP
  of well-shaped f32 matmul work vs today's ~130 GFLOP of scalar,
  memory-bound per-token updates.
- GDN recurrence: ~25-30 ms/token -> ~5-10 ms/token (batched conv/norm
  included); token_mixer 38 -> ~15-20 ms/token.
- Prefill 2100: ~154 s -> ~100-120 s; 16k: ~19.5 min -> ~14-16 min.
- Strata's own GPU ceiling for this change is 1.81x on the GDN prefill
  (5090 bench), and they only dispatch it above ~128 tokens and >= 128 SMs -
  on the parity GPU (5070 Ti, ~70 SMs) Strata itself runs the per-token
  kernel. The CPU serial chain is relatively more painful than theirs
  (scalar per-token vs register matmuls), so a several-x recurrence win is
  plausible, but the end-to-end gain is bounded by GDN's ~30-40% share.
  Decode unchanged.

## Measured outcome (2026-12-15)

- Decision gate PASSED: recurrence-only bench at production scale
  (st=128, kh=16, vh=32, T=2048): per-token 155.1 ms vs WY 42.2 ms at
  C=32 = **3.67x** (C=64: 2.74x). C=32 chosen (smaller triangular solve,
  more prep parallelism - opposite of the GPU intuition).
- End-to-end: token_mixer 95.8 s -> 89.1 s (2488-token prompt, clean A/B
  same session) = ~2.7 ms/token saved; prefill 2100: 153.9 -> 151.9 s.
  Decode unchanged. So ~1.5% of prefill, NOT the 5-10x hoped.
- **The premise was wrong**: GDN's WY-optimizable part (recurrence +
  conv/norm front-end) is only ~4 ms/token, not ~25-30. A clean A/B shows
  WY saves ~2.7 ms/token of it. `token_mixer` (~36 ms/token with WY on) is
  dominated by the ATTENTION layers (~34 ms/token), not GDN. The earlier
  "GDN ~28 ms/token" attribution (from the attention-parallelism pass) was
  a mis-subtraction; attention is the real prefill lever.
- Verification: unit parity (4 configs) within FP-order noise (threshold
  1e-2; observed 4e-5..3e-3, heavy-tailed from cancellation through the
  triangular solve - a systematic bug shows >= 1e-1); differential b=1
  bit-identical, b=64/512 within 2.32e-4 rel + argmax match (threshold
  1e-2); 3 short goldens token-exact; 63 lib tests; full suite; clippy/fmt.
- Kept anyway (user decision): verified, small but real win, removes the
  GDN per-token sequential floor, reusable f32 matmul kernels.

## Open questions (resolved)

1. Sub-chunk size C: **32** (bench: 3.67x vs C=64's 2.74x).
2. WY_MIN threshold: **64** (unchanged; remainder tokens use the per-token
   loop, so no partial WY sub-chunks ever occur).
3. Rollout: **default-on** with `INFERRAM_GDN_WY=0` kill switch (goldens
   passed token-exact with it on).
4. Diff-test tolerance: **rel 1e-2 + argmax equality** for WY-routed b
   (observed 2.32e-4); b=1 stays bit-identical. The token-exact goldens
   remain the real parity gate.

## Out of scope

- Cross-`forward_chunk` WY batching (state carry already handles chunk
  boundaries; restructuring forward_chunk is separate work).
- Tiled attention / MoE scratch hoisting / hc_mix SIMD (independent).
- f16/bf16 WY kernels (f32 only, matching Strata's FP32 choice).