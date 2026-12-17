# Inferram

A minimal CPU-only inference engine for **Qwen4-35B-A3B** (`qwen4exp` architecture), written from
scratch in Rust. Serves an OpenAI-compatible HTTP API with a small embedded web UI. Supports the
full model context (QSA sparse attention + f16 KV cache), AVX2 kernels, and a physical-core
thread pool: ~8.5 tok/s decode on the dev machine (Ryzen 7 7800X3D); batched prefill
(chunked forward, batched projections, parallel QSA selection + attention, SIMD
batched matmul kernels) runs a 2100-token prompt in ~111 s (~18.9 tok/s), ~2.8x
faster than the per-token path. See `dev/plans/` for the
milestone history and the performance plans.

## Model files

| File | Path (default) | Size |
|---|---|---|
| Trunk GGUF | `/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23.7 GB |
| Engram (PLE n-gram table) | `/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf` | 21.7 GB |

Weights stay on mmap; runtime peaks at ~3.1 GB RSS (fused dequant-on-read touches only active
weight slices). No f32 materialization, ever.

## Build

```sh
scripts/build.sh                        # CPU-only (default features)
cargo build --release --features nvidia  # CUDA backend compiled in
```

`scripts/build.sh` forwards its arguments to cargo, so `scripts/build.sh
--features nvidia` is the same as the `cargo` line above. Both variants write to
`target/release/inferram`, so the **last build wins** - a plain
`scripts/build.sh` after a feature build silently gives you a CPU-only binary
again. The script prints which backends the produced binary has. Building with
`--features nvidia` needs libclang (`apt install libclang-dev`) for the
`cuda-core` host runtime; the device kernels are prebuilt PTX embedded from
`nv-kernels/artifact/` (rebuild with `scripts/build-nv-kernels.sh <arch>`, see
that script) so the feature build itself needs no nvcc - only a CUDA driver at
runtime.

## Run the server

```sh
scripts/run.sh            # http://127.0.0.1:8080, weights above
# overrides:
HOST=0.0.0.0 PORT=9000 scripts/run.sh
WEIGHTS=/path/to/trunk.gguf ENGRAM=/path/to/engram.gguf scripts/run.sh
# GPU backend (needs the feature build above; pick a free GPU, the checked-in
# PTX targets sm_89):
CUDA_VISIBLE_DEVICES=1 scripts/run.sh --backend nvidia
```

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming + JSON),
`POST /v1/completions`. `GET /` serves the embedded chat UI. Non-standard but accepted request
fields: `top_k`, `chat_template_kwargs: {enable_thinking, reasoning_effort}`; `max_tokens` may
also be sent as `max_completion_tokens`. `tools` returns 501 (not wired yet). One request
generates at a time (single model state machine); one HTTP request per connection
(`Connection: close`).

Sampling defaults: greedy (`temperature: 0`), no top-k/p truncation unless requested. Nothing is
masked inside the sampler: the model stops by sampling its own end-of-turn token, and the
generation loop turns that into a stop. `finish_reason` is `stop` for a stop token or stop string,
`length` when the token budget or the context window cut the turn, and `error` when the engine
gave up mid-turn. `max_tokens` is clamped to the room the context window has left
(`ctx - prompt`), so a request for 16384 tokens against a 16384-token window ends at `length`
instead of walking off the end of the cache.

If generation fails (device out of memory, a backend limit, a worker panic) the stream says so:
an `{"error": {...}}` chunk, then a normal terminating chunk with `finish_reason: "error"` and
`[DONE]`, and the partial answer is kept. Non-streaming requests answer 200 with the partial
message, `finish_reason: "error"` and a top-level `error` object. A prompt that does not fit the
window is a 400. The embedded UI renders all of this; before that a failed turn just looked like
a short answer.

`INFERRAM_STATS=1` makes the server log VRAM, expert-cache, upload-pool and profile counters
after every request (this is what identifies a truncation as cache pressure vs. a model stop).

Response text handling:
- stop ids come from the artifact (`tokenizer.ggml.eos_token_id` = im_end 248046,
  `padding_token_id` = 248044) instead of being hardcoded
- control tokens are never part of the visible text (like llama.cpp's default detokenizer)
- the model's private reasoning is reported separately as `reasoning_content` (streamed as
  `delta.reasoning_content`), not inlined into `content`
- streaming is prefix-stable: a character that BPE splits across two tokens is held until it is
  whole, so deltas never contain a replacement character and never re-send earlier text
- `stop` strings never leak into the stream (the last `len(stop)-1` bytes are held back)
- each request resets the shared session: the client re-sends the whole conversation, so the
  prompt is replayed from position 0 rather than appended after the previous turn

## CLI tools

```sh
inferram gguf-info [--tensors] <file.gguf>          # parse + validate a GGUF
inferram gguf-debug <file.gguf> <key...>            # raw metadata values
inferram dq-blocks <file.gguf> <tensor> ...         # dump dequantized element ranges
inferram tokenize --weights T (--prompt P | --messages J [--tools J2]) [opts]
inferram forward --weights T [--engram E] [--backend cpu|nvidia] (--tokens IDS | --prompt P) [--ctx N] [--topk N]
inferram generate --weights T [--engram E] [--backend cpu|nvidia] (--prompt P | --tokens IDS | --messages J) \
    [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--quiet]
inferram serve --weights T [--engram E] [--backend cpu|nvidia] [--host H] [--port P] [--ctx N] [--model NAME]
```

`--backend` selects the compute backend (default `cpu`). The `nvidia` backend needs a
build with `--features nvidia` (pulls in NVIDIA's `cuda-core` runtime; requires libclang
to build): decode forward pass, VRAM residency for the non-expert weights, a byte-budgeted
LRU expert cache over the mmap with background prefill, the QSA indexer (device block
scoring, host cell selection) and device sessions. It is decode only - there is no batched
prefill, so feeding a long prompt costs one token each (~25 tok/s on an RTX 5070 Ti);
`session_bytes` must fit the VRAM free at session creation, and a `--ctx` that does not is
refused with both numbers in the message.

VRAM: the expert-cache budget is measured from what the driver reports **free** after the
context, the resident weights and the session exist, minus `--vram-reserve-mib` (default
512) and a fixed ~192 MiB overhead allowance (upload pool, in-flight prefill blobs, scratch).
One backend per process - there is no live backend switching.

`generate` prints `ids:` (the sampled stream, stop token excluded), `reasoning:` when the model
emitted a think block, `text:` (the answer) and a `finished: stop|length` line on stderr.

Context: default `--ctx 16384`, on both backends, up to `context_length` from the artifact
(1M positions) as far as VRAM allows. Full-attention layers use **QSA sparse attention**
(lightning indexer: blocks of 4 positions pooled/normed/roped, scored per indexer head,
top-2051 cells selected per step; below ~2051 cached cells the selection covers every cell,
i.e. dense attention exactly). On GPU the pooling and scoring run on device and the top-k
runs on the host through the same ordering code (`backend::qsa_select`), so the two backends
select the same cells. The KV cache stores **f16** (converted on read), halving the
long-context footprint; past the threshold the attention kernel reads selected rows through a
cell list instead of walking the cache. Caps beyond `context_length` are rejected at session
creation.

Performance knobs: `INFERRAM_THREADS=N` overrides the pool size (default: physical cores -
SMT siblings hurt this dequant-bound workload); `INFERRAM_PHASES=1` dumps per-phase forward
timings on `generate`. Idle pool workers park after ~2 ms (a server between requests uses no
CPU); wake-up costs a few microseconds.

## Parity vs the Strata reference

The parity standard is a **frozen golden file**: `tests/parity_golden.txt` holds greedy sequences
captured from the Strata reference binary (`engine-q4lite/strata`, qwen4 pack, `--greedy`,
`--max-new 8`) for the greeting/CJK/code prompt set, recorded when all three first matched
token-for-token - and re-verified unchanged after the f16-KV + QSA rework. A fourth case,
`longctx16k` (16384-token prompt, QSA selection actively pruning), was captured from the
reference after the QSA landed and matches token-for-token as well.

- `scripts/parity.sh` - no GPU needed: regenerates each case with `inferram generate --temp 0`
  and compares against the goldens (`STRATA_VERIFY=1` additionally re-runs the live reference,
advisory only). Long cases (prompt > 4096 tokens) run for tens of minutes at prototype
  prefill speeds and are opt-in: `INCLUDE_LONG=1 scripts/parity.sh`.
- `cargo test --test parity_golden` - same check as an integration test; skips when the model
  artifacts are absent. Long cases: `INFERRAM_INCLUDE_LONG=1`.

Why frozen instead of live? **Strata's adaptive expert cache is not bit-exact run to run** (its
own help text says so). Observed live: the CJK case alternated between two valid greedy
sequences across reference invocations while inferram stayed constant on every build. A single
live-reference run is therefore weak evidence; agreement with the golden is the standard.

Known caveats if you extend the prompt set:
- **Strata's adaptive expert cache is not bit-exact run to run** (its own help
  text says so; observed live). The same prompt can produce different valid
  greedy sequences across reference invocations. `parity.sh` re-runs a
  diverging case up to `RETRIES` times (default 3) before failing it.
- Strata's KV cache defaults to fp16; ours stores f16 too (verified not to flip any golden),
  but residual rounding differences can still flip near-ties.
- Strata prefills GDN chunked, we do it per token - same math, different rounding.
- Divergence investigation: run `strata ... --dump-logits` and compare against
  `inferram forward --tokens <prefix> --topk 20` on both sides; a top-1/top-2
  margin below ~1e-3 at the divergence position is a numeric tie, not a bug.

## Tests

```sh
cargo test                       # 90+ tests; artifact-dependent ones skip when files are absent
cargo test --release             # release: golden parity ~10 s, whole suite < 1 min
INFERRAM_RUN_FORWARD=1 cargo test --release --test forward_real   # runtime smoke (~3.1 GB RAM)
INFERRAM_LONG_CTX=1 cargo test --release --test long_ctx          # QSA smoke, 2100 tokens (~5 min)
```

Env overrides: `INFERRAM_GGUF`, `INFERRAM_ENGRAM`, `INFERRAM_GOLDEN`, `INFERRAM_THREADS`,
`INFERRAM_PHASES`, `INFERRAM_LONG_CTX`, `INFERRAM_LONG_TOKENS`, `INFERRAM_INCLUDE_LONG`,
`INFERRAM_STATS` (per-request backend counters in `generate` and in `serve`),
`INFERRAM_QSA_DUMP` (trace device selections to a file), `INFERRAM_NVIDIA_CROSSOVER` +
`INFERRAM_CROSSOVER_TOKENS` (the ~5 min CPU/GPU 2051-cell crossover comparison).
GPU probes (need a free card): `INFERRAM_NVIDIA_TEST=1 CUDA_VISIBLE_DEVICES=1 cargo test
--release --features nvidia --test nvidia_load -- --nocapture` (load + cache accounting),
`INFERRAM_VRAM_PROBE=1 ... -- nvidia_vram_wall` (where the driver actually refuses memory -
the numbers the cache budget is derived from).
Synthetic kernel probes (no model files needed): `cargo test --release --test qsa_bench`. 

## Layout

- `src/gguf.rs` - mmap GGUF v3 reader (this artifact family's type enum; width-lenient getters)
- `src/dequant.rs` - scalar dequantizers (bit-exact vs Strata's C++) + f16 conversions
- `src/pool.rs` - spin-wait thread pool (physical-core default, memoised sizing)
- `src/backend/mod.rs` - the `Backend`/`BackendSession` trait + `load()` factory; one backend
  per process, selected via `--backend`
- `src/backend/layout.rs` - shared tensor-presence/shape validation (both backends run it)
- `src/backend/cpu/` - the CPU backend: `model.rs` (weights/session/forward incl. QSA
  selection, `qsa_score_and_select`), `kernels.rs` (f32 primitives), `simd.rs` (runtime-dispatched
  AVX2 kernels), `gdn_wy.rs` (WY-form chunked GDN)
- `src/backend/nvidia/` - CUDA backend (cargo feature `nvidia`): `weights.rs` (resident
  VRAM upload + byte-budgeted LRU expert cache over the mmap, evict-and-retry under
  pressure), `expert_cache.rs` (pure LRU bookkeeping + stats), `session.rs` (device
  KV/GDN/indexer/PLE state), `device.rs` (context + compute/copy streams, free-VRAM
  measurement and the cache capacity rule), `forward.rs` (per-token decode graph).
  `forward.rs` also keeps the selection diagnostics (`INFERRAM_QSA_DUMP=<file>` traces
  per-step block scores and selected cells). Not on GPU yet: batched prefill, MTP.
- `src/arch.rs` - model config from GGUF metadata
- `src/tokenizer.rs`, `src/template.rs`, `src/unicode_tables.rs` - BPE tokenizer + chat template
  (`StreamEncoder` for prefix-stable streaming text, `AnswerStream` for the reasoning split)
- `src/sampler.rs` - SplitMix64 + greedy/top-k/top-p sampling, `sample_step` (stop rule)
- `src/server.rs`, `webui/index.html` - OpenAI-compatible server + chat UI
- `dev/plans/prototype-plan.md` - the full design document, milestone status, and verified reference facts
- `dev/plans/cpu-perf-plan.md` - the CPU performance optimization plan (measured baseline, P0-P3)
- `dev/plans/full-context-plan.md` - QSA/f16-KV full-context plan (C1-C5) + decision log
- `dev/plans/backend-gpu-plan.md` - the backend split plan + cuda-rust research findings

Design constraint: all compute sits behind the `Backend` trait, so a GPU backend can replace the
kernel layer without touching graph, sampling, or server code.