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
(original P3 sketch below)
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
>
> Fix (2026-12-16, "CPU never drops after the first response"): the workers never slept -
> after 64 spins they called `thread::yield_now()` in a tight loop, and `sched_yield` returns
> immediately when nothing else is runnable, so one served request pinned every core for the
> life of the process (measured: 7 worker threads at 99.9% while idle). Workers now spin ~0.75
> ms, yield until ~2 ms, then PARK on a condvar; publication stores the job pointer and
> `notify_all`s under the same mutex, and a worker re-checks for work under that lock before
> waiting, so no publication can be missed (a 50 ms wait timeout is a safety net that re-parks
> instead of burning a spin cycle). Measured: idle pool = 0.00 cores; 100 parallel regions after
> 200 ms idle in 242 us; decode throughput unchanged (A/B on the same prompt: 4.97/5.36 tok/s
> before, 5.55/5.63 after). Guarded by `tests/pool_idle.rs` (per-thread CPU from
> /proc/self/task, filtered to `inferram-worker` so parallel test threads don't pollute it).
> Same change also fixed a genuine leak next to it: `moe_step` leaked its per-expert
> contribution scratch (Box::leak with only a re-borrow at the join, ~2.6 MB per token -
> gigabytes per minute in the server); it is reclaimed with Box::from_raw now. Measured server
> growth dropped from ~96 MB to ~5 MB per 48-token request. The remaining ~58 KB/token is the
> pool's leaked Job per submission (documented in pool.rs; freeing it needs deferred
> reclamation). `no_per_token_memory_leak` in tests/forward_real.rs guards the MoE path.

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
  (`std::hint::spin_loop`), yield briefly, then park on a condvar (see the 2026-12-16 fix
  above) - an idle process uses no CPU. The mutex guards sleep/wake only; chunk claiming
  stays lock-free.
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

> Status: PARTIAL. Built-in phase instrumentation (`INFERRAM_PHASES=1`, see
> `phase_report()`) located the post-P2 hot spots over 32 tokens: moe 2495 ms
> (54%), token_mixer 1228 ms (27%), output_head 309 ms, hc mixes ~440 ms.
> Implemented: AVX2 fast dequant for IQ4_XS / Q4_K / Q5_K in `simd.rs`
> (`dequant_block_fast`), wired into `column_dot` ahead of the scalar path.
> All three are BIT-IDENTICAL to the scalar kernels - proven by randomized
> block tests comparing f32 bit patterns - after catching two genuine SIMD
> traps en route: `_mm_cvtepu8_epi32`/`_mm_cvtepi8_epi16` take `__m128i` but
> convert only FOUR bytes (silently half-fill; the explicit unpack helpers
> `widen8_to_f32`/`widen8i_to_f32` replace them and are unit-tested), and
> `_mm_srli_epi16` shifts across 16-bit lanes so hi-nibble extraction needs
> mask-then-shift ordering. Microbench: IQ4_XS 0.97 -> 1.83, Q5_K 1.94 ->
> 2.18 GB/s (these 512-column shapes leave little threadable work; sync cost
> eats the rest). End-to-end: 7.9 -> **~8.8 tok/s**; moe phase 2495 -> 2042 ms.
>
> Discovery during parity re-check: Strata's adaptive expert cache is NOT
> bit-exact run to run (documented in its own help text; observed live - the
> CJK case alternated between two valid greedy sequences across invocations
> while inferram produced identical logits on every build including pre-perf
> commits, bisected with git checkout). `scripts/parity.sh` now re-runs a
> diverging reference up to RETRIES times before declaring failure, and the
> README documents it. A single reference PASS no longer proves much on its
> own; repeated agreement is the standard.
>
> Remaining candidates, in order of measured headroom: vectorised Q6_K
> dequant (only 8 tensors - low value), token_mixer's non-matvec parts
> (conv/recurrence loops - would need profiling inside ssm_step), scratch
> arena for the per-step Vec allocations, PLE row cache. The roofline math
> (~2.6 GB/token touched weights) caps this design around 20-25 tok/s even
> fully optimised; beyond that needs weight-resident layouts (out of scope).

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