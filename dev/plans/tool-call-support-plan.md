# Tool-call support

## Goal

Accept OpenAI `tools` on `/v1/chat/completions`, parse the model's tool-call
turn into structured `tool_calls` (streaming and non-streaming), report
`finish_reason: "tool_calls"`, and complete the round trip: the client echoes
the assistant message (with `tool_calls`) plus `tool` result messages and the
engine renders them back correctly.

## Current state

- **Prompt side is done.** `src/template.rs` renders the tools block, assistant
  `tool_calls` and tool-result messages (golden cases `tools`, `tool_round`,
  `tool_round_off_nothink` pass). `Message::from_value` already parses
  incoming `tool_calls` / `tool_call_id`, and `normalize_tools` /
  `normalize_arguments` handle the OpenAI and flat shapes.
- **Server rejects tools**: `src/server.rs` returns 501 for a non-empty
  `tools` array and calls `build_segments(&messages, None, &opts)`.
- **Generation side drops the wire format**: `template::AnswerStream` drops
  every special token except the think tags (via `StreamEncoder::push`), so
  the tool-call open/close tags vanish and the call body (`<function=...>`
  etc.) leaks into `content` as raw text. No structured tool calls exist
  anywhere yet.
- **Verified vocab facts**: the tool-call open/close tags are single type-3
  vocab tokens, ids 248058 (`template::TOOL_CALL_O`) and 248059
  (`template::TOOL_CALL_C`). Token-level interception therefore works; no
  partial-tag text can ever reach the stream.
- **Sampler needs no change**: the model ends its turn with im_end, already in
  `stop_ids()`. The tool-call tags are deliberately NOT stop tokens - parallel
  calls follow them.

## Wire format (what the model emits; the parse target)

Per call, after the think block and any preceding content, exactly as
`template::render_assistant` renders it and the goldens confirm:

```
TOOL_CALL_O
<function=NAME>
<parameter=KEY>
VALUE
</parameter>
<parameter=KEY2>
VALUE2
</parameter>
</function>
TOOL_CALL_C
```

One newline between each tag and the adjacent block; values may span multiple
lines. The reference parser is Strata's
`terminal/tests/data/qwen4/qwen4_detector.py` (`_CALL_RE`, `_ARG_RE`,
`_decode_value`); this plan ports its non-streaming behavior only.

## Design

### T1: `src/toolcall.rs` - body parser

```rust
pub struct ParsedCall {
    pub name: String,
    pub arguments: Value, // object; ordered via serde_json preserve_order
}

/// Parse one call body (the text between the open and close tags).
/// Returns None when the body carries no `<function=NAME>` header.
pub fn parse_call_body(body: &str) -> Option<ParsedCall>
```

Rules:
- Replace `\r\n` with `\n` first (tolerate CRLF).
- The first non-empty line must start with `<function=` and end with `>`;
  name = trimmed text between. Otherwise `None`.
- Then scan for `<parameter=` ... first `>` -> key (trimmed). The value is the
  text after that tag's newline up to the next `\n</parameter>` where the close
  tag starts a line (mirrors `_ARG_RE`). Values may contain anything except
  that terminator.
- Value decoding: `serde_json::from_str(value.trim())` on success, else the
  raw string (plain-JSON decision below; the detector's schema-aware port is
  deferred).
- Stop at `</function>` or end of input; trailing whitespace ignored. An empty
  parameter set yields an empty object.

### T2: `AnswerStream` becomes tool-aware (`src/template.rs`)

New fields: `tool_o: Option<u32>`, `tool_c: Option<u32>` (from
`tok.token_id(TOOL_CALL_O/C)`), `in_tool: bool`, `tool_body: String`,
`calls: Vec<toolcall::ParsedCall>`.

`push(id)` order of checks:
1. think open/close tags - as today.
2. `!in_think && Some(id) == tool_o` -> `in_tool = true`; return empty.
3. `in_tool && Some(id) == tool_c` -> `calls.push(parse_call_body(&tool_body)?)`
   (a `None` body is dropped, matching the reference's "no call" policy),
   `in_tool = false`, clear `tool_body`.
4. `in_tool` -> route the decoded piece into `tool_body` instead of
   reasoning/content.
5. otherwise as today.

Tags are only recognized when `!in_think`; a tool tag inside a think block
stays dropped as a special. New API:

```rust
pub fn take_calls(&mut self) -> Vec<ParsedCall>  // drain completed calls
pub fn in_tool(&self) -> bool                    // truncated-call detection
```

`content()` / `reasoning()` are unchanged - tool bodies never enter them, so
the server's stop-string watermark logic over `ans.content()` is untouched.
`finish()` unchanged, except: a call still open at end-of-stream is DISCARDED
(decision below; the reference logs a warning and emits nothing either).

### T3: Server request path (`src/server.rs`)

- Remove the 501 block.
- Parse `tools` from the body: `Option<Vec<Value>>`; every entry must be a
  JSON object (400 otherwise); hand it to `build_segments` in place of `None`.
- Parse `tool_choice` (chat endpoint only):
  - absent or `"auto"` -> render the tools block;
  - `"none"` -> render without tools (pass `None`);
  - anything else (`"required"`, `{"type": "function", ...}`) -> 400
    `tool_choice <x> is not supported; use "auto" or "none"`.
  `parallel_tool_calls` is accepted and ignored.
- `/v1/completions` is unchanged (no tools there).

### T4: Server response path

- New out variant `Out::ToolCall { call: ParsedCall }`; `Out::Finished` and
  `Out::Failed` gain `tool_calls: Vec<ParsedCall>`.
- `generate_job`: after each `ans.push(next)`, drain
  `ans.take_calls()` and send one `Out::ToolCall` per call. Track the count;
  at the end `finish = "tool_calls"` when at least one call completed (it
  takes precedence over stop/length - the turn ended with a call, im_end
  follows naturally).
  - Stop strings: unchanged clipping of content. Calls completed before the
    clip are still delivered; a call still open when the clip or the
    `max_tokens` cut lands is discarded (never closed).
  - Failed path keeps completed calls, consistent with keeping partial text.
- Streaming: on `Out::ToolCall` write one chunk (N = 0-based call counter for
  this response):

```json
{"delta": {"tool_calls": [{"index": N, "id": "call_N", "type": "function",
  "function": {"name": "NAME", "arguments": "<py_json(arguments)>"}]},
 "finish_reason": null}
```

  `arguments` is `template::py_json(&call.arguments)` - the OpenAI
  string-JSON contract, and byte-identical to what the template re-renders
  when the client echoes the call back. Ids `call_N` are deterministic; they
  only need uniqueness within a response (ids are never rendered back into
  prompts, only used by the client to pair tool results).
- Non-streaming: `message.tool_calls` = the same array; `message.content` =
  `null` when empty and calls exist, else the text; `reasoning_content` as
  today.

### T5: CLI `generate`

Same `AnswerStream` upgrade; after the existing `reasoning:` / `text:` lines,
print one `tool_call:` line per completed call: `<name> <py_json(arguments)>`.

### T6: Tests and verification

1. `toolcall.rs` unit tests (synthetic bodies): single and multiple calls,
   multi-line values, quoted-string values, JSON object/array values, empty
   parameter list, missing `</function>`, CRLF input, trailing whitespace,
   missing function header -> `None`.
2. Real-tokenizer stream test (`tests/tool_calls_stream.rs`, gated on GGUF
   presence like `tests/streaming_decode.rs`): build the golden `tool_round`
   assistant turn via `build_segments` (fixtures `call_fixture` /
   `tools_fixture` already exist in `tests/tokenizer_golden.rs`), tokenize the
   rendered turn with `allow_special`, feed the ids into `AnswerStream`, and
   assert reasoning == the fixture's reasoning, content == "", and two calls
   with the right names and argument values. Also assert
   `tok.token_id(TOOL_CALL_O) == Some(248058)` and the close tag's id - pins
   the single-token assumption that T2 relies on.
3. Round-trip test: parse the rendered turn (as in 2), rebuild an assistant
   `Message` from the parsed calls, `build_segments` again, and assert the
   re-rendered turn string equals the original byte-for-byte. This proves
   `parse(render(x))` re-renders identically, keeping multi-turn conversations
   stable.
4. Server unit tests in the existing `server::tests` style: `tool_choice`
   validation, tools body parsing, finish-reason selection.
5. Full suite + clippy + fmt; the default parity goldens (~5 min) must pass
   unchanged (prompt/sampler paths are untouched).
6. Live smoke (dev-time, GPU1, nvidia backend): `serve` with weights, curl a
   weather prompt with a `tools` array -> expect `finish_reason:
   "tool_calls"` and a parsed call; then a second request echoing the
   assistant message plus a tool result -> expect the final natural-language
   answer. ~100 tokens of decode at ~12 tok/s plus short prefills fit the
   5-minute budget.

## Decisions

- **One completed-call delta chunk** for streaming, not incremental argument
  fragments: valid OpenAI (clients concatenate `arguments` across chunks, and
  a single chunk is a valid degenerate stream) and far simpler; incremental
  argument streaming would need the detector's `parse_streaming_increment`
  state machine. Follow-up if needed.
- **Deterministic ids `call_N`** per response.
- **Plain-JSON argument decoding** (no schema port): well-formed models emit
  JSON-parseable values, and the client re-sends exactly what it received, so
  the round trip stays stable either way. The detector's schema-aware
  `_decode_value` is a drop-in follow-up if mistyped arguments show up.
- **Truncated calls are discarded**, not best-effort-parsed (max_tokens, stop
  string, or engine error mid-body).
- **`tool_choice` limited to auto/none**; `required` -> 400 (the engine has no
  constrained decoding to force a call).
- **Tool tags are parsed unconditionally**, even when no `tools` were sent -
  one code path; clients that sent no tools ignore the field. (Strata has a
  separate "undeclared tool calls" policy; not ported.)

## Out of scope

- Web UI tool rendering.
- The `tool_response` control tokens (ids 248066/248067): the template wraps
  tool results in `tool`-role turns instead (golden-verified); do not adopt
  them.
- Constrained / forced tool calls (grammars).
- Schema-aware argument decoding.

## Open questions

1. OK to ship v1 with completed-call streaming chunks instead of incremental
   argument deltas?
2. OK with `tool_choice: "required"` returning 400?
3. Should the CLI print parsed calls (T5), or stay text-only for now?