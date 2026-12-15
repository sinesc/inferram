# Inferram prototype plan - Qwen4-35B-A3B CPU inference engine

Goal: a minimal LLM inference engine written in Rust (plus shell scripts for build/run) that serves
OpenAI-compatible endpoints with a small embedded web UI, CPU-only, for the `Qwen4-35B-A3B` MoE model
(`qwen4exp` architecture). No Python in the repository (one-off comparison scripts outside the repo are
fine). Minimal crate dependencies. Structured so a GPU backend can be added later as a separate module.

Reference implementation for algorithms: `/workspaces/Projekte/Strata` (llama.cpp-based engine).
Key reference files:
- forward pass: `Strata/third_party/llama.cpp/src/models/qwen4exp.cpp` (arch internal name: `lnexp`)
- GDN recurrence: `Strata/third_party/llama.cpp/src/models/delta-net-base.cpp`
- dequant kernels: `Strata/engine/include/strata/artifact/dequant.hpp` + `engine/src/artifact/dequant.cpp`
- GGUF reader: `Strata/engine/include/strata/artifact/gguf_reader.hpp`
- merged-tensor split order: `Strata/terminal/tools/qwen4_split_gguf.py`
- parity reference binary: `Strata/engine-q4lite/strata generate --help` (prebuilt, GPU)

## 1. Model facts (verified against the artifacts)

Weights (GGUF v3, multi-shard):
- shard 0 (trunk): `/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
  (23.7 GB, 911 tensors, arch `qwen4exp`, `block_count` 41, `nextn_predict_layers` 1)
- shard 1 (engram/PLE table): `/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf`
  (21.7 GB, single tensor `per_layer_token_embd.weight` [128, 160003584] Q8_0)

Architecture constants (read from GGUF metadata at load; guard on `general.architecture == "qwen4exp"`):

| key | value |
| --- | --- |
| `embedding_length` (n_embd) | 2048 |
| `block_count` | 41 (trunk = blk.0..blk.39; blk.40 is the MTP block - IGNORED in the prototype) |
| `attention.head_count` / `head_count_kv` | 16 / 2 |
| `attention.key_length` / `value_length` | 256 / 256 |
| `rope.dimension_sections` / `freq_base` / `dimension_count` | [11,11,10,0] / 1e7 / 64 |
| `expert_count` / `expert_used_count` | 256 / 8 |
| `expert_feed_forward_length` / `expert_shared_feed_forward_length` | 512 / 512 |
| `ssm.conv_kernel` / `state_size` / `group_count` / `time_step_rank` / `inner_size` | 4 / 128 / 16 / 32 / 4096 |
| `hyper_connection.count` / `low_rank` | 4 / 256 (hc_dim = 8192) |
| `attention.indexer.head_count` / `key_length` / `top_k` | 4 / 128 / 2048 |
| `attention.recurrent_layers` | 30 SSM layers; full attention at i % 4 == 3 (i in 3,7,...,39) |
| `attention.compress_ratios` | 4 on every full-attention layer (QSA) |
| `ple.layers` / `ngram_size` / `heads_per_ngram` / `conv_kernel` | [1] / 3 / 8 / 4 |
| `ple.eos_token_id` / `image_token_id` | 248044 / 248056 |
| `embedding_length_per_layer_input` | 128 (PLE head dim; 16 heads x 128 = 2048) |
| `ple.layer_multipliers` / `head_offsets` / `head_vocab_sizes` | 3 / 16 / 16 entries (u64; see PLE below) |
| `attention.layer_norm_rms_epsilon` | 1e-6 |
| sampling defaults | top_k 20, top_p 0.95, temp 1.0 |
| tokenizer | gpt2 byte-level BPE, pre `qwen4`, vocab 248320, merges 247587, eos 248046, pad 248044 |

Tensor layout notes:
- GGUF column-major: dims [ne0, ne1, ...], ne0 contiguous. Example: expert gate tensor
  `blk.N.ffn_gate_exps.weight` is [2048, 512, 256] = per expert e a [n_embd, n_ff] matrix at element
  offset e*2048*512; `ffn_down_exps` is [512, 2048, 256].
- Quant types present in shard 0 (this repo's type enum, matches Strata's `gguf_type_name`):
  `0 F32, 1 F16, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 23 IQ4_XS, 30 BF16`.
  (NOTE: this differs from upstream llama.cpp's enum - e.g. Q8_0 is 8 here, not 6. Use the table above /
  Strata's `gguf_reader.hpp` as the source of truth.)
- Merged tensors in the published file must be split along the output dim (ne1), in this order:
  - `attn_qkv_gate.weight` [2048, 12288] -> `attn_qkv` (rows 0..8192) + `attn_gate` (rows 8192..12288),
    where 8192 = 2*state*group + inner = 2*128*16 + 4096, and 4096 = inner.
    Inside `attn_qkv`: q (2048 cols) | k (2048) | v (4096).
  - `ssm_beta_alpha.weight` [2048, 64] -> `ssm_beta` (cols 0..32) + `ssm_alpha` (cols 32..64),
    32 = inner/state.
  - `hc_{attn,ffn}_down_inject.weight` [8192, 260] -> `down` (cols 0..256) + `inject` (cols 256..260).
- Full-attention layers: `attn_q.weight` [2048, 8192] holds q and an output gate INTERLEAVED per head:
  per head h (256 dims each): [q_h (256) | gate_h (256)]. `attn_k`/`attn_v` [2048, 512],
  `attn_output` [4096, 2048].
- Norm gammas are already folded as (1 + w) by the converter: plain RMSNorm `y = rms(x) * w` everywhere.
- `output.weight` [2048, 248320] Q8_0 exists (use it; do not tie to `token_embd.weight` Q5_K).
- PLE tensors exist only on blk.1: `ple_key` [2048, 8192] BF16, `ple_value` [2048, 2048] BF16,
  `ple_norm_{key,query,conv}` [2048, 4] F32, `ple_conv1d` [4, 8192] F16.
- Indexer tensors (`indexer.{q,k}_proj`, norms) exist on all 11 attention blocks but are NOT loaded in
  the prototype (dense attention is exact up to 2051 cached tokens; we cap context at 2048 - see M4).

Special tokens (token_type != 1 in GGUF): 248044 `<|endoftext|>` (also pad + PLE EOS),
248045 `<|im_start|>`, 248046 `<|im_end|>` (tokenizer eos), 248058/59 tool_call, 248068/69 think,
plus vision/fim/audio/tts tokens and `[PAD2480xx]` filler up to vocab 248320.

Chat template: the GGUF embeds the full Qwen4 jinja template. Key behavior to replicate in Rust
(`src/template.rs`, hardcoded):
- Always emits a system line: `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n`
  (effort from `chat_template_kwargs.reasoning_effort` or `enable_thinking`, default `high`;
  `off` -> effort `off`).
- Roles: system/developer->system, user, assistant (`<think>{reasoning}</think>{content}`), tool.
- Generation prompt: `<|im_start|>assistant\n<think>` (plus `</think>` immediately when effort is off).
- Prototype: text-only. Reject `tools` with HTTP 501 and a clear error (template tools rendering deferred).

## 2. Repository layout

Single crate (binary), no workspace:

```
inferram/
  Cargo.toml            # deps: memmap2, serde_json, regex  (nothing else)
  README.md
  .gitignore            # /target
  prototype-plan.md
  scripts/
    build.sh            # cargo build --release
    run.sh              # serve with model paths (args passthrough)
    parity.sh           # compare against Strata reference (see section 6)
  webui/
    index.html          # single-file vanilla-JS chat UI (embedded via include_str!)
  src/
    main.rs             # CLI: serve | generate | tokenize
    gguf.rs             # mmap + header/metadata/tensor-dir parsing
    dequant.rs          # Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16, BF16 -> f32 (AVX2, scalar fallback)
    arch.rs             # qwen4exp metadata structs + load guards
    model.rs            # weight map, forward pass, caches (attn/GDN/PLE/MoE/HC as fns)
    kernels.rs          # f32 ops: matvec/GEMM, rmsnorm, rope, silu/sigmoid/softplus, top-k; thread pool
    tokenizer.rs        # byte-level BPE + qwen4 pre-tokenizer + special tokens
    template.rs         # Qwen4 chat template rendering
    sampler.rs          # temperature / top-k / top-p / greedy, seeded RNG (hand-rolled SplitMix64)
    server.rs           # HTTP/1.1 over std::net::TcpListener, OpenAI API, SSE, request queue
  tests/                # integration tests reading the real GGUF files (skipped if absent)
```

Dependency decision: exactly three direct crates - `memmap2` (file mmap), `serde_json` (OpenAI request/
response JSON; parse into `Value`, no derive), `regex` (the qwen4 pre-tokenizer pattern needs Unicode
classes `\p{L}\p{M}\p{N}`; hand-rolling that is not worth the risk). Everything else is hand-rolled:
HTTP server, BPE, sampler RNG, thread pool (std only), dequant/GEMV kernels (std::arch AVX2 +
runtime detection via `is_x86_feature_detected!`, scalar fallback).

## 3. Compute strategy

- Prototype dequantizes weights on the fly into f32 scratch and computes in f32 (decode is memory-bound,
  so dequant cost is acceptable). Fused quantized kernels are a later optimization.
- Thread pool: small fixed-size pool (std::thread + a job API: submit fn(ptr), split work by output rows,
  wait). Threads = physical cores (8 here). No rayon.
- One sequence at a time; requests are queued (single mutex around the model session). Every request is
  a fresh session (no prompt caching in the prototype).
- Prefill: process prompt in chunks of 512 tokens through the same per-token recurrences as decode
  (mathematically identical to Strata's chunked GDN path; slower but far simpler - optimize later).
  Logits are only computed for the final prompt position.

Expected performance on the target machine (Ryzen 7 7800X3D, 8 cores, AVX-512-capable, DDR5):
decode touches ~2.6B active params (~1.5-1.7 GB weights/token) -> roughly 12-25 tok/s;
prefill is compute-bound, target >= 100 tok/s. These are estimates, not commitments.

## 4. Components / milestones

### M1 - GGUF reader (`gguf.rs`)

> Status: DONE. 7 tests pass against the real files (4 synthetic unit + 3 integration).
> Note found while implementing: these files mix integer widths inside one array
> (`split.count`/`split.no` I16, `split.tensors.count` I32, `rope.dimension_sections` I32,
> `tokenizer.ggml.token_type` I32, `context_length` U32, `ple.layer_multipliers` U64,
> `recurrent_layers` Bool, `rope.freq_base` F64), so the getters are width-lenient while the
> parser keeps exact variants (see `gguf-debug`). Also: `data_start` is clamped to file size
> (header-only shard leniency), and the open-time extent check rejects truncated files.
- mmap the file; parse header (magic, version 3, tensor count, KV count), metadata KV, tensor directory.
- Metadata value types: 0 i8, 1 u8, 2 i16, 3 u16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array,
  10 u64, 11 i64, 12 f64. Strings: u64 length + bytes.
- **Arrays are `[elem_type u32][count u64]` and elements are stored WITHOUT per-element type prefix.**
  (Verified against the real files; getting this wrong desyncs the whole metadata section.)
- Tensor record: name, dims (u32 count + u64 each), type u32, data offset u64 (relative to data start).
- Multi-shard: the loader takes two explicit paths (`--weights` shard 0, `--engram` shard 1); verify
  `split.count == 2`, `split.tensors.count == 912`, and that shard 1 holds only `per_layer_token_embd.weight`.
- Expose: `tensor(name) -> TensorView { dims, type, ptr }` over the mmap; typed metadata getters for the
  `qwen4exp.*` keys in section 1.
- Tests: parse both real files; assert tensor counts (911 / 1), types present, and a few known dims.

### M2 - Dequant kernels (`dequant.rs`)

> Status: DONE. Scalar port of Strata's `dequant.hpp`, verified BIT-EXACT against the C++
> reference on 10 real-file ranges covering all 8 dtypes present (Q8_0, Q4_K, Q5_K, Q6_K,
> IQ4_XS, BF16, F16, F32), including non-zero tensor offsets (cross-check harness compiled
> from Strata's header with a shim for its gguf_reader include). 18 tests total, clippy clean.
> Deviations from the sketch below: (a) IQ4_XS is NOT the kgrid/iq3xxs style - it is a simple
> 136 B block (6-bit sub-block scales + `kvalues_iq4nl` table), ported directly;
> (b) AVX2 vectorization deferred to the perf phase - decode is memory-bound, scalar
> dequant-to-f32 is the right first target, fused/vector kernels come with M4/M7 profiling.
Port from Strata (`engine/include/strata/artifact/dequant.hpp`), adapting to the type enum above.
Block geometries (verified against Strata's `block_geometry`, which is checked against these artifacts):
`q8_0` 32 vals / 34 B, `q4_K` 256 / 144 B, `q5_K` 256 / 176 B, `q6_K` 256 / 210 B,
`iq4_xs` 256 / 136 B, plus `f16`/`bf16` -> f32.
- API: `dequant_row(type, src, dst_f32, n)` plus `dequant_matvec` helper that dequantizes a weight block
  and dots it with an f32 vector (decode path).
- AVX2 + FMA intrinsics with runtime detection; scalar fallback.
- IQ4_XS turned out simple (no kgrid): 136 B block = f16 d + 6-bit sub-block scales + `kvalues_iq4nl`.
  Port verbatim from Strata (done; bit-exact).
- Tests: dequant known blocks from the real files; check finite values and plausible scale ranges;
  end-to-end correctness is covered by M7 parity.

### M3 - Tokenizer (`tokenizer.rs`, `template.rs`)

> Status: DONE. All 15 `golden.json` cases match byte-exact (rendered string AND token ids,
> first run), plus a 28-string adversarial corpus round-trip (`decode(encode(s)) == s`, CJK /
> emoji / combining marks / control bytes / whitespace runs / literal control tags) and an
> anti-injection check; 24 tests total, clippy clean.
> `tokenizer.rs`: GPT-2 byte-level BPE; hand-written qwen35 pre-tokenizer scanner ported from
> Strata's `match_pre_at`; lowest-rank-first merges with leftmost tiebreak (linear scan for
> <= 64 symbols, min-heap beyond - the reference's HEAP_MIN split, same merge order);
> special literals are token_type 3 (matched only when `allow_special`) and 4 (always),
> longest-first. `template.rs`: port of Strata's `encoding_qwen4.py` segment encoder -
> messages -> `Vec<Segment { text, allow_special }>` -> ids; data segments can never inject
> control tokens; tool-result reordering, reasoning trim / `preserve_thinking`, and
> Python-json-compatible serialization (`json.dumps(..., ensure_ascii=False)` byte layout,
> via serde_json `preserve_order`). `unicode_tables.rs` is generated mechanically from
> Strata's `pack_bpe_unicode.inc` (verified range-identical).
> Deviations from the sketch below: (a) no `regex` crate - the pattern's `(?!\S)` lookahead is
> not expressible in it, so the splitter is hand-written (semantics checked against the C++
> reference branch by branch); (b) merges apply LOWEST-rank-first (the sketch's "highest-rank"
> was wrong - it is the classic BPE bug the reference documents); (c) specials are token_type
> 3/4, not `!= 1` (the 243 type-5 `[PADnnnnnn]` slots are NOT special); (d) `tools` is
> supported (rendered into the leading system turn), not an error; (e) the chat target is the
> segment protocol of the training encoder, not the GGUF's Jinja template - `golden.json`
> (tiktoken + `encoding_qwen4.py` ids) is the oracle, replacing the one-off pack-comparison
> script; (f) CLI is `tokenize --weights ... (--prompt | --messages JSON [--tools JSON])`
> with `--effort/--enable-thinking/--no-gen-prompt/--preserve-thinking/--parse-special`.
- Load `tokenizer.ggml.tokens` (248320 strings, byte-fallback alphabet with U+0120 for space) and
  `tokenizer.ggml.merges` (247587 "a b" pairs) from the GGUF; build vocab map (token string -> id) and
  merge-rank map.
- Pre-tokenizer pattern (from Strata's pack, source `LLAMA_VOCAB_PRE_TYPE_QWEN35`):
  `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  - compile with the `regex` crate.
- BPE within each segment (GPT-2 style: bytes -> alphabet chars, repeatedly apply highest-rank merge).
- Special tokens: ids whose `token_type != 1` are matched as literals FIRST (longest match wins) and
  never BPE-split; everything else is encoded normally.
- Chat template rendering per section 1 (text-only; `tools` -> error).
- CLI: `inferram tokenize --weights ... --prompt "..." [--chat]` prints token ids (used for parity).
- Parity check (one-off, outside repo): script that loads Strata's pack tokenizer
  (`Strata-data/packs/qwen4-35b-a3b-ud-q4_k_m/tokenizer/`) and compares ids for ~20 sample strings
  (incl. CJK, emoji, contractions, multi-line).

### M4 - Model forward pass (`arch.rs`, `model.rs`, `kernels.rs`)

> Status: DONE - code AND runtime verified (`INFERRAM_RUN_FORWARD=1` smoke test passes: prefill of
> 8 tokens gives finite logits, argmax a normal continuation token, decode step advances state;
> CLI end-to-end check: "The capital of France is" -> top-1 token ĠParis). RAM MEASURED at
> runtime: ~3.1 GB peak RSS, not the 46 GB this plan originally assumed - fused dequant-on-read
> keeps weights on the mmap and only touches active slices (~2.6 GB unique bytes per forward) +
> ~140 MB session state; f32 weights are never materialised. Speed: ~0.3 tok/s in a
> debug-scalar single-thread build (~3 s/token); threading + AVX come with the perf phase.
> 39 tests pass (28 lib unit incl. real-metadata arch parse, 3 structural integration on the
> real artifacts - tensor presence/shapes, engram PLE-range coverage, bad-input rejection -
> plus M1-M3 suites); clippy clean, fmt clean. Every operation was verified line-by-line
> against `qwen4exp.cpp`, `delta-net-base.cpp` and the ggml-cpu kernels: HC mix/combine,
> the GDN delta-rule recurrence, IMROPE's reduction to plain theta for text (all sections
> share the position), MoE gating (softmax over 256 -> top-8 -> renormalise with the
> 6.103515625e-5 clamp; `expert_weights_scale` defaults to 0 -> no scaling), the PLE n-gram
> hash with EOS cut and dilated causal conv, and the merged-tensor splits
> (`attn_qkv|gate`, `ssm_beta|alpha`, `hc_*_down|inject`) matching `qwen4_split_gguf.py`.
> Corrections/deviations vs the sketch below: (a) the recurrence line `sk_j = k_j * sum_i S[i,j]`
> was WRONG - the reference computes `sk_j = sum_i S[i,j] * k_i` with no outer `k_j` factor
> (verified in `build_delta_net_autoregressive` and the fused op kernel; fixed below);
> (b) tensor names: `blk.N.ssm_a` has no `.weight` suffix, and the final head uses
> `output_hc_down.weight` [8192, 256] (not merged with inject); (c) fused reference ops
> (gated_delta_net, dsv4_hc_pre/post) are expanded into the plain-op forms they implement;
> (d) recurrence dots accumulate in f32 where the fused kernel uses f64 sums - sub-ULP,
> absorbed by the M7 parity tolerance; (e) single-threaded (threads deferred to the perf
> phase); (f) KV cache is a flat array, no ring wrap - beyond the cap we reject with a
> clear error. New CLI: `forward --weights T [--engram E] (--tokens IDS | --prompt TEXT)
> [--ctx N] [--topk N]` prints top-k logits of the last token. Runtime smoke test is gated
> behind `INFERRAM_RUN_FORWARD=1` (`tests/forward_real.rs`, needs ~46 GB free); Strata
> logit parity stays an M7 step.

Load trunk tensors blk.0..39 (split merged tensors per section 1), `token_embd`, `output`,
`output_hc_{norm,up,down}`, blk.1 PLE tensors, and mmap the engram table lazily (gather rows on demand).

Per-token forward (batch size 1; prefill = same loop over prompt tokens):

1. `x = token_embd[row(tok)]` (f32, 2048); residual state `R` = 4 identical HC streams [2048, 4].
2. If layer == 1 (PLE): see step 2b.
3. HC mix (per layer, before token mixer and before MoE; `w_norm` [2048,4], `w_down` [8192,256],
   `w_up` [256,8192], `w_inject` [8192,4]):
   - `xn = rms_norm(R) * w_norm` (rms over the 2048 axis, per stream), viewed [8192]
   - `lo = silu((xn @ w_down) / 4)`; `gate = lo @ w_up`  [8192]
   - `mixed = mean_c( xn * sigmoid(gate) )` over the 4 streams -> [2048]
   - `inject = xn @ w_inject` -> [4]
4. Token mixer:
   - SSM layer (GDN, 30 layers): `qkv = mixed @ attn_qkv` [8192], `z = mixed @ attn_gate` [4096];
     `beta = sigmoid(mixed @ ssm_beta)` [32]; `alpha = softplus(mixed @ ssm_alpha + ssm_dt.bias) * ssm_a`
     [32]; causal depthwise conv1d (kernel 4) over [conv_hist(3) | qkv] channels (8192), then silu;
     split conv output into q [16 heads x 128], k [16 x 128], v [32 x 128]; L2-normalize q,k per head;
     repeat q,k heads x2 (16 -> 32); then the recurrence below; output = rmsnorm(out) * sigmoid(z-shaped
     gate) (`ssm_norm`), then `@ ssm_out` [4096 -> 2048].
   - Full-attention layer (10 layers): `qg = mixed @ attn_q` [8192] (q|gate interleaved per 256-dim head);
     `k = mixed @ attn_k`, `v = mixed @ attn_v` [512 each]; RMSNorm q,k per head
     (`attn_q_norm`/`attn_k_norm` [256]); partial RoPE on first 64 dims, sections 22/22/20
     (`rope_sections` [11,11,10,0], freq_base 1e7, NeoX-style; text positions identical across sections);
     causal GQA attention (2 KV heads, head_dim 256, scale 1/sqrt(256)) against the f32 KV cache;
     `out = (attn_out * sigmoid(gate_half)) @ attn_output`; RoPE/rotation details: verify against
     reference logits (see M7); no Hadamard rotation (reference leaves it unset by default).
5. HC combine: `w = 2 * sigmoid(inject / 4)`; `R_c += block_out * w_c` (per stream c).
6. HC mix again (ffn weights) -> MoE:
   - router: `logits = mixed @ ffn_gate_inp` [256]; `p = softmax(logits)`; top-8;
     **renormalize the 8 selected probs to sum 1** (Strata passes norm_w=true);
   - per selected expert: `silu(x @ gate_e) * (x @ up_e)` [512] then `@ down_e` [512 -> 2048],
     weighted sum; expert tensors indexed [ne0=2048/512, ne1, expert].
   - shared expert (always on): `sh = sigmoid(x @ ffn_gate_inp_shexp) * shexp_ffn(x)`; add.
7. HC combine (ffn). After layer 39: final HC mix with `output_hc_*` (no inject) -> `logits = x @ output`.

GDN recurrence (autoregressive form, mirrors Strata exactly; S = [128, 128, 32] state per layer,
q/k/v per head h with q,k broadcast from 16 to 32 heads, scale = 1/sqrt(128) applied to q):

```
S      *= exp(g_h)                      // g_h = gate[h], per-head scalar
sk_j    = sum_i S[i, j] * k_i           // contract state over first index (NO outer k_j)
d_j     = (v_j - sk_j) * beta_h
S[i, j] += k_i * d_j                    // rank-1 delta update
o_j     = sum_i S[i, j] * q_i           // output; permute to [S_v, H_v]
```

(Indices: i = S_v rows, j = S_v cols, both 128; h = value head 0..31. State layout in memory:
`S[i + j*128 + h*16384]`.)

2b. PLE (blk.1 only):
- Row hash (host-side integer math; u64 wrapping multiply/xor):
  for each of n in {2, 3}: `mixed = (t0 * m0) ^ (t1 * m1) ^ ... ^ (t_{n-1} * m_{n-1})` where
  `t0` = current token, `t1..` = predecessors (oldest-last ordering per Strata: `ctx[0]` = current);
  for each of the 8 heads g of that ngram: `row = mixed % vocab_size[h] + offset[h]` with
  `h = (n-2)*8 + g`. 16 rows per token total.
- **EOS cut propagates forward**: an EOS (248044) or missing predecessor at any position replaces that
  position AND every older one with EOS in the window; the token's own EOS does not cut its own context.
- Gather: dequant 16 Q8_0 rows (128 vals each, 136 B/row at `row * 136`) -> flatten heads slowest ->
  `emb` [2048].
- `key = grouped_rms(emb @ ple_key)`, `value = emb @ ple_value`, `query = grouped_rms(R @ ple_norm_query)`
  (grouped = rms over 2048 axis per stream, gamma [2048, 4]);
  `s = sum_axis(key * query) / sqrt(2048)`; `gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))`;
  `gated = broadcast(value) * gate` over streams; `gn = grouped_rms(gated, ple_norm_conv)`;
  causal depthwise conv (kernel 4, dilation 3, history 9 rows in cache) over `gn`, weights `ple_conv1d`
  [4, 8192] (F16 -> f32), then silu; `R += gated + conv_out`.

Caches (per session, reset per request):
- KV: per attention layer, f32 slots [2 KV heads x 256] K + V, ring of `ctx` (default 2048).
- GDN: per SSM layer state S [128*128*32 f32 = 2 MB] + conv history [3 x 8192 f32]. Total ~63 MB.
- PLE conv history [9 x 8192 f32]; token-id ring (last 2 tokens) for the PLE hash.
- Context cap: 2048. QSA (indexer top-k) is exactly equivalent to dense attention for <= 2051 cached
  tokens, so dense attention is bit-equivalent within the cap; beyond it, reject with a clear error until
  the indexer is implemented.

### M5 - Sampling + generation loop (`sampler.rs`, `main.rs generate`)

> Status: DONE. 40 tests pass (6 sampler unit incl. SplitMix64 reference sequence,
> greedy/masking/determinism/top-p), clippy clean, fmt clean. Live checks: greedy
> "The capital of France is" -> " Paris. The capital of France is not London. ..."
> (coherent); sampled --messages run (temp 0.7, top-k 20, top-p 0.9, seed 1234)
> produces a reasoning-prefixed completion and is deterministic per seed (prefix
> identical across runs). ~0.36 tok/s single-threaded scalar, ~3 GB RSS.
> Deviations from the sketch: (a) control tokens (ids 248044..=248076, pad) are
> MASKED at sampling time, so stop tokens can never be drawn - the user `stop`
> string feature is dropped for the prototype (server-level concern, M6); (b) no
> `--tokens` on generate (forward covers id-level input); (c) `serve` moves to M6
> as planned. `generate` accepts --prompt (plain text) or --messages JSON with
> --tools plus the tokenize options (--effort, --enable-thinking, --no-gen-prompt,
> --preserve-thinking) and sampling opts --max-tokens/--temp/--top-k/--top-p/--seed/--ctx.
- Greedy / temperature / top-k / top-p; seed via hand-rolled SplitMix64 (`--seed`); stop on
  248046 or 248044 (also user `stop` strings via decoded-text suffix check - prototype limitation).

> Fix (2026-12-16, "model cannot stop" report): the control-range mask above was wrong twice
> over. (1) With im_end un-samplable, a temperature > 0 request had NO stop path at all (the
> greedy argmax check only ran at temp <= 0), so it always ran to max_tokens and renormalised the
> distribution at exactly the points where the model wanted to end - which is where the garbage
> characters came from. (2) The top-p cut compared *unnormalised* exponentials (top one is always
> exactly 1.0) against a fraction of 1, so it truncated every request to one candidate: sampling
> silently degraded to greedy and temperature/top-k/top-p did nothing. Now: `sample()` bans
> nothing by id (only -inf logits), `sample_step()` owns the stop rule (greedy argmax or sampled
> id in `Tokenizer::stop_ids()`, read from artifact metadata instead of hardcoded), top-p cuts on
> cumulative probability, top-k keeps exactly k (stable sort, ties to the lower id). The M5 note
> "deterministic per seed" was really this bug - determinism still holds per seed, but different
> seeds now genuinely diverge. Covered by sampler unit tests (argmax ties/NaN, sample_step, RNG
> variety, nucleus prefix) and `tests/streaming_decode.rs`.
- `inferram generate --weights W --engram E --prompt P [--tokens ids] [--max-tokens N] [--temp T]
  [--seed S]` prints generated token ids + text (parity tool).
- `inferram serve --weights W --engram E [--host H] [--port P] [--threads N] [--ctx N]`.

### M6 - Server + web UI (`server.rs`, `webui/index.html`)

> Status: DONE. Live-verified end to end on the real model: `/health`, `/v1/models`,
> `GET /` (embedded UI, 9 KB), 404/405/400/501 error paths; non-streaming
> `/v1/chat/completions` (content + usage); SSE streaming with per-token flush,
> role chunk, final usage chunk and `data: [DONE]`; `/v1/completions` with string
> prompt and stop strings (truncation applies to the final text; already-streamed
> deltas are not retracted - documented prototype limitation).

> Fix (2026-12-16): three server-side bugs behind the run-on web UI.
> (1) The shared worker session was never reset, so every request was appended after the
> previous turn's tokens - the model literally saw the same user message twice ("it looks like
> you sent Hi twice") plus stale KV/SSM state. `generate_job` now calls `sess.reset()`.
> (2) Per-step text was produced by re-decoding the whole completion and diffing; byte-level BPE
> splits multi-byte characters across tokens, so a prefix decode contained a replacement
> character, the re-decode was no longer prefixed by it, and the fallback re-sent ALL text - the
> duplicated blocks in the transcript. `tokenizer::StreamEncoder` now emits only bytes that can
> no longer change (incomplete tails held, invalid bytes released lossily, control tokens dropped
> like llama.cpp's default detokenizer), so deltas are prefix-stable and never repeat.
> (3) `template::AnswerStream` routes the think block to `reasoning_content` (also streamed as
> `delta.reasoning_content`) instead of inlining tags into `content`; `finish_reason` is now
> `stop` vs `length` (was always `stop`), and `max_completion_tokens` is read from the right key
> (it used to resolve to 0 -> empty completion). Stop strings are held back at the tail so a
> match can no longer leak into the stream.
>
> Design: one worker
> thread owns the model + session; connection threads submit jobs over a channel
> and write deltas as they arrive, so generation serialises in arrival order.
> Deviations from the sketch: (a) keep-alive dropped (one request per connection,
> `Connection: close`) - simpler and enough for the UI; (b) `tools` returns 501
> (segment encoder supports it, request path not tested yet); (c) no `--threads` flag - threading
> is a perf-phase concern, the worker is single by design;
> (d) web UI verified in a real browser (Playwright Chromium from the imagagen
> venv): initial render, model name from /v1/models, streaming reply, multi-turn
> history ("And of Germany?" answered correctly), perf readout, controls -
> screenshot-checked, see below.
- Hand-rolled HTTP/1.1 over `std::net::TcpListener` + thread per connection; keep-alive;
  `Transfer-Encoding: chunked` for SSE streams; JSON errors in OpenAI envelope shape.
- Endpoints:
  - `GET /v1/models` -> `{"object":"list","data":[{"id":"qwen4-35b-a3b-ud-q4_k_m",...}]}`
  - `POST /v1/chat/completions` - fields: `messages`, `stream`, `temperature`, `top_p`, `top_k`
    (nonstandard but accepted), `max_tokens`, `stop`, `chat_template_kwargs`
    (`enable_thinking`, `reasoning_effort`); `tools` -> 501. Non-stream: full JSON reply with
    `usage` (token counts). Stream: SSE `data: {chunk}\n\n` ... `data: [DONE]\n\n`.
  - `POST /v1/completions` - raw prompt variant (same sampling), cheap to add.
  - `GET /health`, `GET /` -> embedded web UI (`include_str!`).
- Requests serialized through one queue (single model session); SSE flushes per token.
- Web UI: single HTML file, vanilla JS: chat transcript, system-prompt box, temperature/top-p/top-k/
  max-tokens inputs, thinking toggle, stream rendering (split `<think>`/`</think>` for display),
  stop button, token/s + latency readout. No build step, no external assets.

### M7 - Parity, scripts, docs

> Status: DONE. **All three parity cases (greeting, CJK, code) pass token-for-token** against
> `engine-q4lite/strata` greedy on the GPU reference (`ALL PARITY CASES PASS`). The reference CLI
> takes the flags directly (no `generate` subword) and needs the server config's arg set:
> `--native/--native-dense-gguf <trunk40>`, `--expert-profile`, `--expert-cache auto`, `--prefill
> 4096`, `--spec 2`, `--max-context 262144`, env `STRATA_ROUTE_TAIL_SKIP=0`; decode ran at ~62
> tok/s on the 5070 Ti. Added `--tokens IDS` back to `inferram generate` for id-level input.
> Script bugs caught en route: `\!` stays literal inside double quotes in POSIX sh (broke the
> engram path -> vacuous empty-vs-empty PASS until a non-empty guard was added); Strata's output
> line is `output  : IDS` so field 2 is the colon. Also delivered: `scripts/build.sh`,
> `scripts/run.sh`, README with build/run/parity/tests instructions.
- `scripts/parity.sh`: fixed prompt set (greeting, CJK, code, long-ish context); for each:
  1. `inferram tokenize` -> ids; 2. `Strata/engine-q4lite/strata generate --pack
  Strata-data/packs/qwen4-35b-a3b-ud-q4_k_m --tokens <ids> --ple-gguf <engram>` -> reference tokens;
  3. `inferram generate --tokens <ids> --temp 0` -> compare token-for-token.
  Acceptance: identical greedy tokens on the prompt set; investigate any divergence via top-logit diff
  (Strata serve also exposes logprobs for a deeper check).
- Known parity caveats to expect and document: Strata default KV is fp16 vs our f32 (tiny numeric diff);
  Strata uses chunked GDN prefill vs our per-token recurrence (same math, different rounding).
- `scripts/build.sh`, `scripts/run.sh`; README with build/run/parity instructions and the model paths.
- If `strata generate` does not fit GPU memory (2x16 GB here vs ~46 GB model), fall back to comparing via
  the Strata server config `strata-qwen4-q4_k_m.json` (expert cache offload), or document the limitation.

## 5. Resources and prerequisites

- Weights: 23.7 + 21.7 = 45.4 GB, mmap'd. Host has 62 GB RAM; ~50 GB must be free for the weights to
  stay in page cache, otherwise decode becomes disk-bound. (Currently only ~6 GB free in this container -
  free memory before the first run.) Fallback if RAM is tight: the IQ3_XXS trunk (17.2 GB) + same engram
  = ~39 GB total (needs IQ3_XXS dequant added - out of prototype scope, note in README).
- Runtime memory: ~0.5 GB (KV 82 MB at 2048 ctx, GDN states 63 MB, activations, dequant scratch).
- The engram table is gathered randomly (16 rows x 136 B per token); untouched rows never load.

## 6. Out of scope (prototype) / future work

- GPU backend: keep all compute in `kernels.rs`/`model.rs` as plain fns over slices so a CUDA/Vulkan
  backend can replace the kernel layer later without touching the graph code.
- QSA indexer (dense attention cap 2048 today), chunked GDN prefill, MTP block (blk.40) speculative
  decoding, multi-sequence batching, prompt/KV caching, vision (mmproj), tool calling, `stop` sequence
  handling beyond suffix match, AVX-512 kernels, fused quantized GEMV, `strata.ple.scale`/IQ4_NL engram
  variants, int8/fp8 KV.

## 7. Open questions

1. Dependencies: OK with `memmap2` + `serde_json` + `regex` as the only three crates? (Alternative:
   zero-dep beyond `memmap2` by hand-rolling a JSON parser and a Qwen4-specific pre-tokenizer scanner -
   more code, more risk.)
2. Parity reference: `strata generate` needs the GPUs (2x16 GB visible). Try it as-is first, or do you
   have a preferred reference setup?
3. Context cap 2048 for the prototype acceptable (QSA/indexer for longer contexts later)?
4. Model name advertised on `/v1/models`: `qwen4-35b-a3b-ud-q4_k_m` (matches Strata's config) OK?