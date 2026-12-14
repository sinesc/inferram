# Inferram CPU inference performance plan (M8)

Goal: raise single-user decode throughput from the current **~0.35 tok/s** (release build,
single-threaded scalar) to **10-20 tok/s** on the dev machine (Ryzen 7 7800X3D, 8 cores,
AVX2/AVX-512, dual-channel DDR5). No new crate dependencies. Parity with the Strata reference
must stay green (`scripts/parity.sh`, three greedy cases) after every phase.

## Measured baseline (2026-12, dev machine)

| Metric | Value | Source |
|---|---|---|
| Decode speed, release, 1 thread | 0.32-0.37 tok/s | `inferram generate` timing |
| Weights touched per token | ~2.6 GB | M4 accounting (GDN 769 MB, head 515 MB, experts 560 MB, HC 343 MB, attn 276 MB, shared 128 MB) |
| Scalar `matvec_q` Q8_0 2048x4096 | 6.4 ms = **1.39 GB/s** | microbenchmark (removed after measuring) |
| Scalar `matvec_q` IQ4_XS 2048x512 | 1.18 ms = **0.47 GB/s** | same |
| `RUSTFLAGS=-C target-cpu=native` | no significant change | same |
| Memory roofline (DDR5 dual channel) | ~60-70 GB/s sustained | platform spec |
| Reference (Strata, GPU + expert cache) | ~62 tok/s decode | M7 parity runs |

Conclusions:
- Decode is **compute-bound in scalar dequant + dot**, not memory-bound (~1 GB/s effective vs
  ~60 GB/s available). Threading and vectorization are multiplicative wins.
- `target-cpu=native` does not help by itself: the dequant table lookups and dependency chains
  don't autovectorize. Manual kernels are required.
- The dequant-on-read design caps throughput at roughly roofline/2.6 GB ~= 23-27 tok/s;
  **10-20 tok/s is the realistic band**, 25+ would need weight-resident redesign (out of scope).

## Invariants

1. `scripts/parity.sh` (greeting/CJK/code, greedy, token-for-token) passes after each phase.
   Vectorized dots change f32 summation order, so near-ties could flip; the response procedure
   is in P2's verification note.
2. All tests stay green; `cargo clippy`/`cargo fmt` clean.
3. No new dependencies (`std::thread`, `std::sync`, `std::arch` only).
4. The scalar code path remains as fallback (runtime dispatch), so the crate still builds and
   runs anywhere.

---

## P0 - Measurement infrastructure (no numerical change)

> Status: DONE. `scripts/bench.sh` (median of N greedy runs), kept microbenchmark
> (`tests/kernels_bench.rs`), LTO experiment RUN AND REJECTED: `lto = "fat"` made the
> dequant matvecs ~2x SLOWER (0.53-0.70 GB/s vs 1.33 GB/s on Q8_0) - full-crate LTO perturbs
> inlining/vectorization decisions in the hot loops. Cargo.toml stays without lto.

(original sketch below)
- `scripts/bench.sh`: runs `inferram generate` on a fixed prompt (`"The capital of France is"`,
  `--max-tokens 64 --temp 0`), parses the `tok/s` line from stderr, prints one summary line.
  Optional `--repeat N` (default 3, report median).
- Keep the microbenchmark as `tests/kernels_bench.rs` (informational `eprintln!` only, no
  assertions; runs with `cargo test --release --test kernels_bench -- --nocapture`).
- Experiment (measure, keep only if it helps): add `lto = "fat"` and `panic = "abort"` to
  `[profile.release]` in Cargo.toml.
- Introduce `INFERRAM_THREADS` env var parsing in P1 (documented here so bench runs can pin it).

## P1 - Thread pool (the big one; numerically bit-identical)

> Status: DONE. `src/pool.rs`: std-only spin workers (generation polling via an leaked-
> per-job immutable Job + acquire/release pointer publication; chunk claims via fetch_add;
> thread-local depth guard makes nesting sequential; INFERRAM_THREADS override; pool_size()
> exposed for thresholds). Parallelized: matvec_q/matvec_elem over output columns (>=512 KB
> work, 256 KB chunks - accumulation order untouched => BIT-IDENTICAL), MoE expert loop
> (per-expert contribution slots summed sequentially in top-k order), GDN head loop.
> Results: Q8_0 2048x4096 matvec 6.9 ms -> 1.28 ms (1.33 -> 6.98 GB/s); end-to-end decode
> 0.36 -> **2.3 tok/s** (8 threads; 4 threads 1.13). GDN head parallelism alone measured
> neutral (kept: consistent with plan, no regression). Parity: ALL PASS after the change
> (bit-identity held as designed). Race caught during development: a "done" flag meaning
> "queue exhausted" let the caller return while a straggler was inside the callback - fixed
> by counting COMPLETED chunks (caller waits for `chunks` completions).

New `src/pool.rs`, std-only, ~150 lines:

```rust
// Persistent pool, lazily initialized (OnceLock). Workers = available_parallelism(),
// overridable via INFERRAM_THREADS. Main thread participates in every job.
pub fn parallel_for(n: usize, chunk: usize, f: &(dyn Fn(usize, usize) + Sync));
// f(start, end) over half-open item ranges; workers claim chunks with
// AtomicUsize::fetch_add until exhausted.
```

Design points:
- Workers spin on an `AtomicUsize` job generation with `_mm_pause`-style spin
  (`std::hint::spin_loop`), falling back to `thread::yield_now` after ~10k spins; the job
  completion is an `AtomicBool` the last finisher sets. No condvars in the hot path.
- Nested `parallel_for` on a worker thread executes sequentially (thread-local depth guard)
  so a parallel matvec inside a parallel head loop can't deadlock or oversubscribe.
- Pool size 1 (or `INFERRAM_THREADS=1`) short-circuits to a direct sequential call.

Parallelize (all keep per-output-element accumulation order, so results are **bit-identical**):
1. `kernels::matvec_q` / `matvec_elem`: split **output columns** across threads. Each thread
   reads the shared `x` (read-only) and its contiguous column range. Chunk so each work unit
   is >= ~64 KB of weight bytes; below that, stay sequential (sync overhead ~2-5 us).
2. GDN recurrence: parallel over the 32 v-heads (`ssm_step` head loop; state slices are
   disjoint).
3. Full attention: parallel over the 16 q-heads (`attn_step`; KV reads shared, writes disjoint).
4. Leave sequential for now: rms norms (small), MoE expert loop (each expert's matvecs already
   parallelize via (1)), PLE, HC mix elementwise passes.

Expected: 4-6x -> **~1.5-2.5 tok/s**.

Verification: parity.sh, full test suite. Measure with bench.sh at INFERRAM_THREADS=1/2/4/8;
record scaling in the plan status notes.

## P2 - AVX2 + FMA kernels with runtime dispatch

> Status: DONE (core). `src/simd.rs`: once-per-process feature detection;
> `dot()` (8-wide FMA accumulators + scalar tail) and fused `q8_block_dot()`
> (i8 -> i32 -> f32 convert + FMA, no dequant materialisation). `kernels.rs`
> routes every block matvec through `column_dot()`: Q8_0 takes the fused path,
> all other block dtypes dequantise into scratch then use the vector dot.
> Results: Q8_0 2048x4096 microbench 6.98 -> **35.27 GB/s** (single thread);
> IQ4_XS 0.66 -> 0.97, Q5_K 1.15 -> 1.94 GB/s (scalar table dequant now dominates
> - that is P3 material). End-to-end decode 2.3 -> **~7.9 tok/s**. Parity: ALL
> PASS with the changed summation order (no near-tie flips on the prompt set).
> Remaining expert-path work folded into P3 below.

New module layout: keep `kernels.rs` public API, move implementations behind a dispatch:

```rust
// kernels.rs
fn init() { HAVE_AVX2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"); }
// each hot fn gets an avx2 variant under #[target_feature(enable = "avx2, fma")]
// (unsafe fn, no arch intrinsics outside those fns) and a scalar fallback.
```

Priority by weights-per-token:
1. **Q8_0 fused dequant+dot** (GDN projections 769 MB, HC mixers 343 MB, output head 515 MB,
   shared experts 128 MB - the majority). Per 32-value block: convert 32 i8 to f32
   (scalar unpack is cheap; the win is the vector FMA dot against the `x` segment), or compute
   `acc += scale * dot32_i8(x)` - prefer whichever benchmarks faster; both are acceptable
   numerically (see invariant 1).
2. **IQ4_XS, Q5_K, Q6_K** (routed experts, 560 MB+; per-block quantization differs by layer):
   keep the existing scalar block dequant into the scratch buffer (table lookups don't
   vectorize well yet), vectorize the **dot of scratch against `x`**. Measure the dequant/dot
   split afterwards; if dequant dominates, vectorized sub-block scale unpacking is P3 work.

Expected: 2-4x on the dequant-heavy kernels -> **~5-10 tok/s** combined with P1.

Verification note (parity): vector FMA changes summation order, so a greedy argmax near-tie
could flip a parity case. If `scripts/parity.sh` fails: dump both sides' logits at the
divergence position (`strata ... --dump-logits` vs `inferram forward --tokens <prefix> --topk 20`);
if the margin between top-1 and top-2 is below ~1e-3, document the flip as a numeric tie in
the plan status and proceed; a large margin means a real bug - fix before continuing.

## P3 - Follow-ups, ordered by measured headroom

> Post-P2 measurement says the routed-expert dequant (IQ4_XS/Q5_K/Q6_K scalar
> block dequantisation) is now the bottleneck: those shapes run at ~1-2 GB/s vs
> Q8_0's 35. So P3's first item is PROMOTED from optional to planned:
> 1. Vectorised IQ4_XS / Q5_K / Q6_K sub-block scale unpacking (the table
>    lookup stays scalar or becomes a gather).
> 2. HC mixers / output-head elementwise passes if profiles show them hot.
> Everything else in the original P3 list stays optional.

(original list)
- Vectorized IQ4_XS / Q5_K / Q6_K block dequant (6-bit scale unpack via shifts/masks;

- Vectorized IQ4_XS / Q5_K / Q6_K block dequant (6-bit scale unpack via shifts/masks;
  `kvalues_iq4nl` table stays a scalar gather or AVX-512 gather).
- AVX-512 variants (Zen 4 executes 512-bit as double-pumped 256: fewer instructions, modest
  gain; only where P2 profiling shows instruction-bound stretches).
- Scratch arena: reuse the per-step `Vec` allocations in `model.rs` (hundreds of small allocs
  per token; expected <5% - measure first).
- PLE row cache (16 rows/token from the engram file; only matters if PLE shows up in profiles).
- Prefill: same kernels apply; revisit only if time-to-first-token becomes the complaint.

## Out of scope

- Weight-resident redesign / INT8 weights / KV quantization (changes numerics and memory story).
- GPU backend (separate module per the prototype plan).
- Batched multi-sequence serving.

## Decisions (answered 2026-12)

1. **Thread count default**: all 8 cores; `INFERRAM_THREADS` overrides.
2. **Parity tie policy**: a documented near-tie flip (margin < ~1e-3, verified via logit
   dumps on both sides) counts as "parity maintained"; larger margins are bugs.
3. **Throughput target**: push as far as possible - treat 10-20 tok/s as the P1+P2 expectation
   and explore P3 (and report where the roofline actually bites) rather than stopping at the
   band.