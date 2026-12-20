# Command-line arguments

`inferram` is a single binary with several subcommands. Run it with no arguments
for a usage summary, or `inferram <command>` for the command's own errors.

```sh
inferram <command> [arguments]
```

Commands: `serve`, `generate`, `forward`, `tokenize`, `gguf-info`, `gguf-debug`,
`dq-blocks`. The first three are the ones a user needs day to day; the rest are
inspection/debug aids.

## Common arguments

These are accepted by `forward`, `generate` and `serve`.

| Argument | Default | Description |
|---|---|---|
| `--weights <file.gguf>` | *(required)* | Trunk GGUF file (the model shards). |
| `--engram <file.gguf>` | none | Engram (PLE n-gram table) GGUF. Required when the model has PLE layers. |
| `--backend cpu\|nvidia` | `cpu` | Compute backend. `nvidia` needs a build with `--features nvidia` and a CUDA GPU. One backend per process. |
| `--ctx <N>` | `16384` | Context window in positions. Capped to what the backend/artifact allows (up to the model's `context_length`). On `nvidia`, when `--ctx` exceeds `--kv-resident` the full-context KV lives in pinned host RAM and only a sliding VRAM ring stays on the card, so large contexts no longer starve the expert cache; host RAM use is about 5.2 GiB int8 / 10.3 GiB fp16 at 512k and 10.3 / 20.6 GiB at 1M. |
| `--prefill-batch <N>` | 256 (cpu) / 2048 (nvidia; `scripts/run.sh` 4096) | Tokens per prefill chunk. Larger = more throughput, more memory: prefill scratch costs ~409 KiB/token and is taken from the expert-cache VRAM budget, so 4096 can cost ~100+ cache slots per layer compared with 512. |
| `--threads <N>` | physical cores | Size of the worker thread pool. The default (physical cores, SMT siblings counted once) is usually fastest; lower it to leave cores free. |
| `--vram-reserve-mib <N>` | `512` | *(nvidia)* MiB of VRAM left unallocated for the driver/other processes. |
| `--expert-profile <file>` | none | *(nvidia)* Routing-frequency profile that drives background expert prefill. A missing file on first run is normal, not an error. |
| `--expert-prefill on\|off` | `on` | *(nvidia)* Stream profile-ranked experts into VRAM on the copy stream during decode. |
| `--expert-host-arena auto\|off` | `auto` | *(nvidia)* Load every expert part into one stable pinned host allocation at model open (~19 GiB for this artifact family), so VRAM uploads are direct pinned copies that never touch the disk. `auto` enables it only when the arena fits host RAM (`MemAvailable` minus 4 GiB) and falls back to file-backed uploads otherwise. At session creation the expert cache is filled synchronously from the routing profile: top-ranked experts sit in protected slots that prompt/decode activity never evicts; prompts stream through a scratch tail. |
| `--kv-cache auto\|fp16\|int8` | `auto` | *(nvidia)* KV cache format. `auto` uses fp16 for device-only sessions (`--ctx <= --kv-resident`) and int8 for host-backed sessions (`--ctx > --kv-resident`). |
| `--kv-resident <N>` | `32768` | *(nvidia)* Number of most-recent KV cells kept in a VRAM ring per full-attention layer when the session is host-backed. Must be a power of two. Larger = fewer host KV reads, more VRAM. |

## serve

OpenAI-compatible HTTP server with an embedded chat UI at `/`.

```sh
inferram serve --weights <trunk.gguf> [--engram <engram.gguf>] [options]
```

| Argument | Default | Description |
|---|---|---|
| `--host <H>` | `127.0.0.1` | Address to bind. Use `0.0.0.0` to listen on all interfaces. |
| `--port <P>` | `8080` | Port to bind. |
| `--model <NAME>` | `qwen4-35b-a3b-ud-q4_k_m` | Model name reported by the API. |
| `--no-prefix-cache` | off | Disable the session prefix cache (each request replays the whole prompt from scratch instead of reusing a prior turn's state). |
| `--spec <N>` | `0` | *(nvidia, MTP)* Enable speculative decoding with `N` drafts per round (0..8; 0 disables). Loads the in-file `blk.40` MTP drafter (~0.6 GiB VRAM) and verifies every draft against the target model. |
| `--temp <T>` | `0.0` | Default temperature for requests that omit `temperature`. `0` = greedy. Must be `>= 0`. |
| `--top-k <K>` | `0` | Default top-k sampling; `0` disables. |
| `--top-p <P>` | `1.0` | Default top-p (nucleus) sampling; `1.0` disables. Must be in `[0, 1]`. |
| `--max-tokens <N>` | `32768` | Default completion budget when a request omits `max_tokens`/`max_completion_tokens` (clamped to the remaining context). Must be `>= 1`. |
| `--enable-thinking true\|false` | *(template default)* | Default thinking mode for chat requests (overridden by `chat_template_kwargs.enable_thinking`). |
| `--effort <LEVEL>` | *(template default)* | Default reasoning effort, one of `xhigh`/`high`/`low`/`off` (overridden by `chat_template_kwargs.reasoning_effort`). |
| `--preserve-thinking true\|false` | `true` | Default: keep prior thinking blocks in the conversation history (overridden by `chat_template_kwargs.preserve_thinking`). |

Plus all [common arguments](#common-arguments).

**Defaults and precedence:** the sampling and thinking arguments above set the
values used when a request does not send the corresponding field
(`temperature`, `top_k`, `top_p`, `max_tokens`, `chat_template_kwargs.*`); a
request that does send it overrides the default. Bad launch values are rejected
at startup (`--temp < 0`, `--top-p` outside `[0, 1]`, `--max-tokens 0`,
`--effort` not a known level, or an `--enable-thinking`/`--effort` conflict).
The RNG seed is not a launch flag: a request can send `seed`, and
`INFERRAM_SEED` (debug/test, see
[dev/doc/env-vars.md](../dev/doc/env-vars.md)) pins the server-wide default.

Endpoints: `GET /health`, `GET /v1/models`, `GET /v1/defaults` (the effective
launch defaults, used by the web UI), `POST /v1/chat/completions` (SSE
streaming + JSON), `POST /v1/completions`, and `GET /` for the chat UI.

## generate

One-shot text generation. Prints the sampled token ids, any reasoning, the
answer text, and a `finished: stop|length` line.

```sh
inferram generate --weights <trunk.gguf> (--prompt TEXT | --tokens IDS | --messages JSON) [options]
```

Input (exactly one):

| Argument | Description |
|---|---|
| `--prompt <TEXT>` | Plain-text prompt (encoded as-is). |
| `--tokens <IDS>` | Comma-separated token ids. |
| `--messages <JSON>` | Conversation as a JSON array of `{role, content}` messages, rendered with the chat template. |

Chat-template options (with `--messages`):

| Argument | Description |
|---|---|
| `--tools <JSON>` | Tools JSON array (tool/function definitions). |
| `--effort <LEVEL>` | Reasoning-effort hint passed to the template. |
| `--enable-thinking true\|false` | Force the thinking mode on/off. |
| `--no-gen-prompt` | Do not append the generation prompt. |
| `--preserve-thinking true\|false` | Keep prior thinking blocks in the history. |
| `--parse-special` | Treat special tokens in the content as tokens (no effect with `--prompt`). |

Sampling:

| Argument | Default | Description |
|---|---|---|
| `--max-tokens <N>` | `64` | Maximum tokens to generate (clamped to the remaining context). |
| `--temp <T>` | `0.0` | Temperature. `0` = greedy. |
| `--top-k <K>` | `0` | Top-k sampling; `0` disables. |
| `--top-p <P>` | `1.0` | Top-p (nucleus) sampling; `1.0` disables. |
| `--seed <S>` | `0` | RNG seed for reproducible sampling. |
| `--spec <N>` | `0` | *(nvidia, MTP)* Speculative drafts per round (0..8; 0 disables). See `serve`. |
| `--quiet` | off | Print only the answer text (suppress ids/reasoning/finish lines). |

Plus all [common arguments](#common-arguments).

## forward

Run a single forward pass and print the top-k logits of the last token. A
parity/debug aid.

```sh
inferram forward --weights <trunk.gguf> (--tokens IDS | --prompt TEXT) [options]
```

| Argument | Default | Description |
|---|---|---|
| `--tokens <IDS>` | | Comma-separated token ids (mutually exclusive with `--prompt`). |
| `--prompt <TEXT>` | | Plain-text prompt (mutually exclusive with `--tokens`). |
| `--topk <N>` | `10` | How many top logits to print. |

Plus all [common arguments](#common-arguments).

## tokenize

Encode a prompt or conversation to token ids without running the model.

```sh
inferram tokenize --weights <trunk.gguf> (--prompt TEXT | --messages JSON [--tools JSON]) [options]
```

| Argument | Description |
|---|---|
| `--weights <file.gguf>` | *(required)* GGUF file to read the tokenizer from. |
| `--prompt <TEXT>` | Plain-text prompt (exactly one of `--prompt`/`--messages`). |
| `--messages <JSON>` | Conversation JSON array (exactly one of `--prompt`/`--messages`). |
| `--tools <JSON>` | Tools JSON array (with `--messages`). |
| `--effort <LEVEL>` | Reasoning-effort hint. |
| `--enable-thinking true\|false` | Force the thinking mode on/off. |
| `--no-gen-prompt` | Do not append the generation prompt. |
| `--preserve-thinking true\|false` | Keep prior thinking blocks. |
| `--parse-special` | Treat special tokens in the content as tokens. |
| `--ids-only` | Print only the comma-separated token ids. |
| `--show-string` | Print the rendered prompt string. |

## gguf-info

Parse and validate GGUF file(s), print a summary.

```sh
inferram gguf-info [--tensors] <file.gguf> [more.gguf ...]
```

| Argument | Description |
|---|---|
| `--tensors` | List every tensor with its dtype. |
| `<file.gguf> ...` | One file, or two to cross-validate a trunk/engram shard pair. |

## gguf-debug

Print the raw parsed value of metadata keys.

```sh
inferram gguf-debug <file.gguf> <key> [key ...]
```

## dq-blocks

Dump raw bytes and dequantized f32 values of an element range of a tensor. A
debug/verification aid.

```sh
inferram dq-blocks <file.gguf> <tensor> <first_elem> <n_elems> <raw.bin> <f32.bin>
```