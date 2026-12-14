# Inferram

A minimal CPU-only inference engine for **Qwen4-35B-A3B** (`qwen4exp` architecture), written from
scratch in Rust. Serves an OpenAI-compatible HTTP API with a small embedded web UI. Prototype
stage: single-threaded scalar kernels (see `dev/plans/` for the milestone history, the
performance plan, and the
perf-phase backlog).

## Model files

| File | Path (default) | Size |
|---|---|---|
| Trunk GGUF | `/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23.7 GB |
| Engram (PLE n-gram table) | `/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf` | 21.7 GB |

Weights stay on mmap; runtime peaks at ~3.1 GB RSS (fused dequant-on-read touches only active
weight slices). No f32 materialization, ever.

## Build

```sh
scripts/build.sh          # or: cargo build --release
```

## Run the server

```sh
scripts/run.sh            # http://127.0.0.1:8080, weights above
# overrides:
HOST=0.0.0.0 PORT=9000 scripts/run.sh
WEIGHTS=/path/to/trunk.gguf ENGRAM=/path/to/engram.gguf scripts/run.sh
```

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming + JSON),
`POST /v1/completions`. `GET /` serves the embedded chat UI. Non-standard but accepted request
fields: `top_k`, `chat_template_kwargs: {enable_thinking, reasoning_effort}`. `tools` returns 501
(not wired yet). One request generates at a time (single model state machine); one HTTP request
per connection (`Connection: close`).

Sampling defaults: greedy (`temperature: 0`), no top-k/p truncation unless requested. Control
tokens are masked at sampling time; generation stops on im_end (248046) / pad (248044).

## CLI tools

```sh
inferram gguf-info [--tensors] <file.gguf>          # parse + validate a GGUF
inferram gguf-debug <file.gguf> <key...>            # raw metadata values
inferram dq-blocks <file.gguf> <tensor> ...         # dump dequantized element ranges
inferram tokenize --weights T (--prompt P | --messages J [--tools J2]) [opts]
inferram forward --weights T [--engram E] (--tokens IDS | --prompt P) [--ctx N] [--topk N]
inferram generate --weights T [--engram E] (--prompt P | --tokens IDS | --messages J) \
    [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--quiet]
inferram serve --weights T [--engram E] [--host H] [--port P] [--ctx N] [--model NAME]
```

Context cap is 2048 tokens: dense attention is exact within that window (QSA/indexer equivalence);
longer prompts are rejected with a clear error until the indexer lands.

## Parity vs the Strata reference

The parity standard is a **frozen golden file**: `tests/parity_golden.txt` holds greedy sequences
captured from the Strata reference binary (`engine-q4lite/strata`, qwen4 pack, `--greedy`,
`--max-new 8`) for the greeting/CJK/code prompt set, recorded when all three first matched
token-for-token.

- `scripts/parity.sh` - no GPU needed: regenerates each case with `inferram generate --temp 0`
  and compares against the goldens (`STRATA_VERIFY=1` additionally re-runs the live reference,
advisory only).
- `cargo test --test parity_golden` - same check as an integration test; skips when the model
  artifacts are absent.

Why frozen instead of live? **Strata's adaptive expert cache is not bit-exact run to run** (its
own help text says so). Observed live: the CJK case alternated between two valid greedy
sequences across reference invocations while inferram stayed constant on every build. A single
live-reference run is therefore weak evidence; agreement with the golden is the standard.

Known caveats if you extend the prompt set:
- **Strata's adaptive expert cache is not bit-exact run to run** (its own help
  text says so; observed live). The same prompt can produce different valid
  greedy sequences across reference invocations. `parity.sh` re-runs a
  diverging case up to `RETRIES` times (default 3) before failing it.
- Strata's KV cache defaults to fp16, ours is f32 - near-ties can flip.
- Strata prefills GDN chunked, we do it per token - same math, different rounding.
- Divergence investigation: run `strata ... --dump-logits` and compare against
  `inferram forward --tokens <prefix> --topk 20` on both sides; a top-1/top-2
  margin below ~1e-3 at the divergence position is a numeric tie, not a bug.

## Tests

```sh
cargo test                       # 46+ tests; artifact-dependent ones skip when files are absent
INFERRAM_RUN_FORWARD=1 cargo test --release --test forward_real   # runtime smoke (~3.1 GB RAM)
cargo test --test parity_golden                          # golden parity (~4 min, debug build)
```

Env overrides: `INFERRAM_GGUF`, `INFERRAM_ENGRAM`, `INFERRAM_GOLDEN`.

## Layout

- `src/gguf.rs` - mmap GGUF v3 reader (this artifact family's type enum; width-lenient getters)
- `src/dequant.rs` - scalar dequantizers, bit-exact vs Strata's C++ reference
- `src/arch.rs`, `src/kernels.rs`, `src/model.rs` - config, f32 primitives, weights/session/forward
- `src/tokenizer.rs`, `src/template.rs`, `src/unicode_tables.rs` - BPE tokenizer + chat template
- `src/sampler.rs` - SplitMix64 + greedy/top-k/top-p sampling
- `src/server.rs`, `webui/index.html` - OpenAI-compatible server + chat UI
- `dev/plans/prototype-plan.md` - the full design document, milestone status, and verified reference facts
- `dev/plans/cpu-perf-plan.md` - the CPU performance optimization plan (measured baseline, P0-P3)

Design constraint: compute stays in plain functions over slices so a GPU backend can replace the
kernel layer later without touching graph code.