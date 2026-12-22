# Environment variables

Inferram reads a small number of environment variables. They are **not** the
primary interface: ordinary user options (host, port, context, backend, threads,
model paths, ...) are command-line arguments - see [doc/cli-arguments.md](../../doc/cli-arguments.md).
The variables below exist for debugging, profiling, benchmarking and tests, plus
a few advanced NVIDIA tuning knobs.

`CUDA_VISIBLE_DEVICES` (a standard CUDA variable, not inferram-specific) selects
which GPU the `nvidia` backend uses, e.g. `CUDA_VISIBLE_DEVICES=1`.

## Debugging & profiling

| Variable | Effect |
|---|---|
| `INFERRAM_STATS=1` | Log VRAM, expert-cache, upload-pool and profile counters after every request (`serve`) / at the end of a run (`generate`). This is what tells a truncated answer (cache pressure, context exhausted) apart from a model that stopped on its own. |
| `INFERRAM_TPS_INTERVAL=<s>` | Print per-phase progress (`reading`/`thinking`/`writing`/`tool-call`: tokens and rate) to stderr every `<s>` seconds and once when a phase ends (`serve`). Unset/0 disables. |
| `INFERRAM_PHASES=1` | Dump per-phase forward timings on `generate`. |
| `INFERRAM_ATTN_PHASES=1` | Dump the attention breakdown on `generate`. |
| `INFERRAM_MOE_PHASES=1` | Dump the MoE breakdown on `generate`. |
| `INFERRAM_QSA_DUMP=<file>` | Trace device QSA selections (per-step block scores and selected cells) to a file. |
| `INFERRAM_GDN_WY=0` | Disable the WY-form chunked GDN path (falls back to the per-token path). Verification aid; the WY path is not bit-identical to per-token. |
| `INFERRAM_NVIDIA_GRAPH=0` | Disable CUDA graph capture/replay (eager control path). |
| `INFERRAM_KV_STAGE=0` | Disable host-backed KV old-block decode staging (read mapped host rows directly; A/B verification aid). |
| `INFERRAM_SPEC_TIMING=1` | Print per-round MTP draft/verify/commit timing and drafts on `generate`/`serve` (debug). |
| `INFERRAM_PREFILL_PROFILE=1` | Log per-chunk prefill phase timings (`ple`, `gdn`, `attn`, `moe`, ...) and select-regime QSA/attention splits (adds stream syncs; profiling aid). |
| `INFERRAM_MOE_CPU_DEBUG=1` | Log MoE CPU-share counts and timings. |
| `INFERRAM_CUBLAS=0` | Disable the dynamically loaded cuBLAS prompt GEMMs (BF16 dense projections and F32 router) and use the custom kernels (A/B and fallback aid). |
| `INFERRAM_S8_GEMV=0` | Force single-token packed dense projections back onto the split-K int8 MMA kernel (bit-exact with small-batch prefill; verification/test aid). Default uses the faster warp-split dp4a GEMV for projections with >= 1024 rows. |
| `INFERRAM_SEED=<N>` | Default RNG seed for `serve` (reproducibility hook; default `0`). A per-request `seed` field still overrides it. There is deliberately no `--seed` CLI flag. |
| `INFERRAM_NVIDIA_NOWAIT=1` | Skip the MoE wait budget in the expert cache (debug). |
| `INFERRAM_ARENA_HEADROOM_MIB=<N>` | Host-RAM headroom kept free by the expert host arena preflight (default 4096). Lower it to force the arena onto a roomy machine for A/B measurements; the user-facing knob is `--expert-host-arena`. |
| `INFERRAM_UPLOAD_WORKERS=<N>` | Expert upload worker threads (default 8, clamp 1..16). With the host arena the workers only issue pinned copies, so the ideal count depends on the PCIe link; A/B it here (GPU0 x16: waits 79 ms at 4 vs 37 ms at 8, identical at 16). |
| `INFERRAM_MOE_TILE_WIDTH=<32\|64\|128>` | Forces the device-planned prefill MoE TC tile width (debug/A-B override of the default rule avg = bt*n_used/n_expert: 128 when >=112, 64 when >=24, else 32). |
| `INFERRAM_GDN_WY=<0\|1>` | Sets the batched GDN prefill path: 0 forces the per-token recurrence kernel, default (unset/1) uses the WY prep + F16-tensor-core scan for chunks >=32 tokens (debug/A-B switch; short/verify windows always use the recurrence). |

## Performance tuning (advanced, nvidia backend)

These tune the prefill CPU-share path, which runs small non-resident MoE experts
on the CPU concurrently with the GPU wave. The default (`auto`) enables it only
when the host-to-device link is slow enough that it helps; most users never need
to touch these.

| Variable | Default | Effect |
|---|---|---|
| `INFERRAM_MOE_CPU_SHARE` | `auto` | `on`/`1`/`true` forces the CPU share on, `off`/`0`/`false` disables it. |
| `INFERRAM_MOE_CPU_SHARE_TOKENS` | `6` | Max expert size (tokens) eligible for the CPU share. |
| `INFERRAM_MOE_CPU_SHARE_EXPERTS` | `128` | Max number of experts handed to the CPU share per step. |

## Test hooks

| Variable | Effect |
|---|---|
| `INFERRAM_THREADS=<N>` | Override the worker thread pool size. The user-facing knob is `--threads`; this variable is kept as a hook for benchmarks/tests (e.g. `INFERRAM_THREADS=1` for single-threaded numbers). |
| `INFERRAM_GGUF=<path>` | Trunk GGUF path used by artifact-dependent tests. |
| `INFERRAM_ENGRAM=<path>` | Engram GGUF path used by artifact-dependent tests. |
| `INFERRAM_GOLDEN=<path>` | Golden-file path used by the tokenizer/parity golden tests. |
| `INFERRAM_DIFF_TEST=1` | Enable the dequant diff-test path. |

## Test-only variables

These gate optional/slow integration tests. They are read by `cargo test`
targets, not by the shipped binary.

| Variable | Effect |
|---|---|
| `INFERRAM_RUN_FORWARD=1` | Run the `forward_real` runtime smoke test (~3.1 GB RAM). |
| `INFERRAM_LONG_CTX=1` | Run the `long_ctx` QSA smoke test (2100-token prompt, ~5 min). |
| `INFERRAM_LONG_TOKENS=<N>` | Prompt length for `long_ctx` (e.g. `16384`). |
| `INFERRAM_INCLUDE_LONG=1` | Include long-context (>4096-token) cases in the parity golden test. |
| `INFERRAM_LONG_PREFILL=1` | Run the long-context (QSA selection) nvidia prefill case (~30-60 s). |
| `INFERRAM_LONG_PREFIX=1` | Run the long prefix-cache reuse nvidia test (2060-token prompt). |
| `INFERRAM_KV_STAGE_TEST=1` | Run the host-backed KV decode-staging match test (2200-token prompt). |
| `INFERRAM_NVIDIA_TEST=1` | Run the nvidia load + cache-accounting test (needs a free GPU). |
| `INFERRAM_VRAM_PROBE=1` | Run the VRAM-wall probe that finds where the driver refuses memory. |
| `INFERRAM_NVIDIA_CROSSOVER=1` | Run the ~5 min CPU/GPU 2051-cell crossover comparison. |
| `INFERRAM_CROSSOVER_TOKENS=<N>` | Tokens to generate for the crossover comparison. |