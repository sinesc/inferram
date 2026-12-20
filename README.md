# Inferram

A minimal inference engine for **Qwen4-35B-A3B** (`qwen4exp` architecture), written from
scratch in Rust. It serves an OpenAI-compatible HTTP API with a small embedded web UI and
runs on CPU (AVX2) or on an NVIDIA GPU. Weights stay memory-mapped; the runtime footprint
stays low because only active weight slices are touched.

## Requirements

- **Rust** (stable, edition 2021) and `cargo` to build.
- A **CUDA driver** at runtime if you use the `nvidia` backend. The device kernels ship
  prebuilt as PTX (`nv-kernels/artifact/`), so building the GPU backend needs no `nvcc` -
  only [libclang](https://packages.ubuntu.com/search?keywords=libclang-dev) (`apt install
  libclang-dev`) for the host runtime.
- **cuBLAS** (optional, `nvidia` backend only): the GPU backend loads `libcublas` at
  runtime (`libcublas.so.13`, then `.so.12`, then plain `.so`) and uses it to accelerate
  prompt GEMMs (BF16 dense projections and the F32 router) when present; without it, the
  built-in kernels are used instead. It ships with the CUDA toolkit, or install just the
  runtime package from the NVIDIA apt repository (e.g. `libcublas-13-0` for CUDA 13 or
  `libcublas-12-9` for CUDA 12 on Ubuntu/Linux Mint). No rebuild is needed once the library
  is on the system. Set `INFERRAM_CUBLAS=0` to force the fallback
  (see [dev/doc/env-vars.md](dev/doc/env-vars.md)).
- The two model files below (a trunk GGUF and an engram GGUF).

## Build

```sh
scripts/build.sh                        # CPU-only (default)
scripts/build.sh --features nvidia      # CUDA backend compiled in
```

`scripts/build.sh` forwards its arguments to `cargo` and writes to `target/release/inferram`.
Both variants write to the same path, so the **last build wins** - a plain `scripts/build.sh`
after a feature build silently replaces the GPU binary with a CPU-only one. The script prints
which backends the produced binary has.

## Run the server

```sh
scripts/run.sh                          # http://127.0.0.1:8080
```

`scripts/run.sh` is a thin wrapper that passes the model paths and host/port to
`inferram serve`. For full control, call the binary directly:

```sh
target/release/inferram serve \
    --weights /path/to/trunk.gguf \
    --engram /path/to/engram.gguf \
    --host 127.0.0.1 --port 8080 --ctx 16384
```

Common arguments (see [doc/cli-arguments.md](doc/cli-arguments.md) for the full list):

| Argument | Default | Description |
|---|---|---|
| `--weights <file>` | *(required)* | Trunk GGUF file. |
| `--engram <file>` | none | Engram (PLE) GGUF; required for models with PLE layers. |
| `--host <H>` | `127.0.0.1` | Bind address (`0.0.0.0` for all interfaces). |
| `--port <P>` | `8080` | Bind port. |
| `--ctx <N>` | `16384` | Context window in positions. |
| `--backend cpu\|nvidia` | `cpu` | Compute backend. |
| `--threads <N>` | physical cores | Worker thread pool size. |
| `--model <NAME>` | `qwen4-35b-a3b-ud-q4_k_m` | Model name reported by the API. |

To run on a GPU, build with `--features nvidia` and pick a free GPU:

```sh
CUDA_VISIBLE_DEVICES=1 target/release/inferram serve --weights ... --backend nvidia
```

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming +
JSON), `POST /v1/completions`. `GET /` serves the embedded chat UI. Sampling defaults to
greedy (`temperature: 0`); one request generates at a time.

## Model files

| File | Description |
|---|---|
| Trunk GGUF | The Qwen4-35B-A3B model shards (e.g. an UD-Q4_K_M quantization). |
| Engram GGUF | The PLE n-gram table (`*-engram-*.gguf`). |

Point `--weights` / `--engram` at your copies. `scripts/run.sh` reads `WEIGHTS` and
`ENGRAM` environment variables for its defaults.

## Other commands

The binary also ships inspection and one-shot tools: `generate` (single-shot text
generation), `forward` (top-k logits of a forward pass), `tokenize` (encode to token ids),
and `gguf-info` / `gguf-debug` / `dq-blocks` (GGUF inspection). See
[doc/cli-arguments.md](doc/cli-arguments.md) for every argument of every command.

## Documentation

- [doc/cli-arguments.md](doc/cli-arguments.md) - all command-line arguments.
- [dev/doc/env-vars.md](dev/doc/env-vars.md) - environment variables (debugging, profiling,
  tests, advanced tuning).