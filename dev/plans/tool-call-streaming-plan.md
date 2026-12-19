# Tool-call streaming

## Goal

Stream tool calls to streaming clients as the model writes them, instead of
emitting one chunk only when the call is complete. OpenAI-style deltas: a
start chunk carrying `id`/`type`/`name`, then `arguments` fragments appended
as tokens are decoded. Non-streaming responses, the prompt-side template and
the round-trip guarantees stay unchanged.

## Current state

- `template::AnswerStream` routes tool-call body pieces into `tool_body: String`
  and parses the whole body with `toolcall::parse_call_body` when the close tag
  arrives; completed calls surface via `take_calls()`. Nothing leaves the
  stream until the call closed.
- The server sends one `Out::ToolCall` per completed call and writes a single
  delta chunk with the full `arguments` string (`tool_call_json`).
- `AnswerStream::push` guarantees pieces are whole UTF-8 chars (the
  `StreamEncoder` holds back partial characters), so a body-text parser never
  sees split code points.
- Body wire format (unchanged): `<function=NAME>\n<parameter=KEY>\nVALUE...\n</parameter>\n...</function>`,
  values may span lines; stray lines ignored; duplicate keys: last wins;
  `decode_value`: JSON when `from_str(trim)` succeeds, else the raw string
  (raw, not trimmed).

## Design

### T1: `toolcall::StreamCallParser` - incremental body parser

New in `src/toolcall.rs`. It consumes the body text piece by piece (exactly
what `AnswerStream` would push into `tool_body`) and emits events; it keeps
the full body internally so the final parse still runs through
`parse_call_body` unchanged.

```rust
pub enum CallEvent {
    /// header line parsed: <function=NAME> complete
    Start { name: String },
    /// append this fragment to the call's arguments string
    Args { fragment: String },
}

pub struct StreamCallParser {
    body: String,             // full body text (for parse_call_body)
    events: Vec<CallEvent>,   // drain with take_events()
    state: PState,            // Header | Params | Value
    dead: bool,               // bad header: suppress events until begin()
    nparams: usize,           // emitted params, for the ", " separator
    // value streaming bookkeeping
    mode: Option<Mode>,       // Json | Str, decided at the first value word
    pending_ws: String,       // whitespace run not yet released
    close_buf: String,        // candidate "</parameter>" line chars
    word: String,             // first-word buffer while mode is undecided
    string_open: bool,        // an opening '"' was emitted, needs closing
}

impl StreamCallParser {
    pub fn begin(&mut self);                      // TOOL_CALL_O token
    pub fn feed(&mut self, piece: &str);          // one decoded text piece
    pub fn take_events(&mut self) -> Vec<CallEvent>;
    pub fn body(&self) -> &str;                   // accumulated body text
    pub fn close(&mut self);                      // TOOL_CALL_C token
    pub fn abort(&mut self);                      // generation cut mid-call
}
```

Emitted `Args` fragments concatenate to a JSON object string whose parsed
`Value` equals `parse_call_body(body).arguments`. The stream skeleton:

- Header line completes and starts with `<function=` + `>` ->
  `Start { name }` then `Args("{")`. A headerless body is `dead`: no events.
- Each parameter, at its `</parameter>` boundary, contributes
  `<sep>"key": ` before the value (`sep` = `""` / `", "`; key JSON-escaped),
  and the value text streams live between that prefix and the boundary.
- `</function>` line (or `close()` when the tag token arrives without the
  text line) -> `Args("}")`, flushing the string-mode closing quote first.

`feed` walks the piece char by char:

- **Header state**: accumulate to `\n`; first non-blank line decides
  `Start`/`dead` (same extraction as `parse_call_body`), then -> Params.
- **Params state**: scan whole lines; blank -> ignore; `</parameter>` stray ->
  ignore; `<parameter=KEY>` line with `>` -> enter Value (key held for the
  prefix); any other line -> ignored stray text; `</function>` line -> emit
  `Args("}")`, state Header-dead until `begin()`.
- **Value state** (char loop):
  - **Close-tag detection**: buffer chars incrementally in `close_buf` while
    the current line still plausibly matches `</parameter>` (a line the parser
    must not emit if it turns out to be the terminator); the moment a char
    breaks the match, flush `close_buf` (and `pending_ws`, see below) as
    value text and continue normally. When the line is exactly the close tag
    (up to surrounding whitespace): finish the parameter - release trailing
    `pending_ws` if mode is Str (raw strings keep trailing whitespace, like
    `decode_value`), emit the closing `"` if `string_open`, state Params.
  - **Mode decision at the first non-whitespace char** of the value:
    - `{ [ "` digit `-` -> JSON mode immediately.
    - `t f n` -> buffer the word until whitespace/`\n`; `true`/`false`/`null`
      -> JSON mode, else String mode (the buffered word is emitted escaped).
    - otherwise -> String mode.
    - At decision: emit `<sep>"key": ` plus `"` for String mode
      (`string_open = true`); flush `pending_ws` if String (decoded raw
      strings keep leading whitespace), drop it if JSON.
  - **After the mode is known**: JSON mode -> raw chars, whitespace runs held
    in `pending_ws` (dropped at the close tag, since the JSON value is
    trimmed). String mode -> JSON-string-escaped chars (reuse serde:
    `serde_json::to_string(&Value::String(s))` minus the outer quotes;
    non-ASCII passes through, matching `py_json`), whitespace runs kept.
  - Empty or all-whitespace value at the close tag (mode never decided) ->
    emit `""` as the value.

`abort()` (generation cut mid-body) closes what is closeable:
- no `dead`, no value open (cut between parameters, or nothing emitted) ->
  `Args("}")`; concat `{"a": 1}` parses.
- value open in Str mode -> release trailing `pending_ws`, close the quote,
  `Args("}")`; concat `{"k": "partial"}` parses.
- value open in JSON mode -> emit nothing (a partial raw JSON value like
  `{"a": [1,` cannot be repaired by appending `}`; the concat stays
  unparseable and clients discard the call - they must ignore `tool_calls`
  deltas unless `finish_reason == "tool_calls"` anyway, and the finish here
  is `length`/`error`).
- `dead` -> nothing.

The `"key": ` prefix is emitted atomically with the first value char, so
there is never a dangling prefix without any value text.

### T2: `AnswerStream` wiring (`src/template.rs`)

Replace `tool_body: String` with `tool_parser: toolcall::StreamCallParser`
and add `events` passthrough:

- `push` on `TOOL_CALL_O`: `tool_parser.begin()`.
- `push` on `TOOL_CALL_C` (in_tool): `parse_call_body(tool_parser.body())` ->
  `calls.push(...)`, `tool_parser.close()` (close flushes the `}` event only
  if the body's `</function>` line did not already emit it; the parsed call
  still comes from `parse_call_body`, unchanged).
- `in_tool` text piece: `tool_parser.feed(&piece)` (and keep it out of
  `content`/`reasoning` exactly as today).
- `finish()`: if `in_tool`, `tool_parser.abort()` after the encoder tail is
  fed (`feed(tail)` first).
- New API: `pub fn take_events(&mut self) -> Vec<toolcall::CallEvent>`
  (drain `tool_parser.take_events()`); `take_calls()`/`in_tool()` unchanged.

### T3: Server event plumbing (`src/server.rs`)

Replace `Out::ToolCall` with:

```rust
ToolCallStart { index: usize, name: String },
ToolCallArgs { index: usize, fragment: String },
```

`generate_job`: after each `ans.push(next)` (and once after `ans.finish()`),
drain `ans.take_events()`; keep a `started` counter; `Start` ->
`Out::ToolCallStart { index: started }`, `started += 1`; `Args` ->
`Out::ToolCallArgs` with the current index. Completed-call tracking
(`take_calls` -> `calls`, `finish = "tool_calls"`) is unchanged.

Streaming writer:

- `ToolCallStart` chunk:
  `{"delta": {"tool_calls": [{"index": N, "id": "call_N", "type": "function",
  "function": {"name": NAME, "arguments": ""}}]}, "finish_reason": null}`
- `ToolCallArgs` chunk:
  `{"delta": {"tool_calls": [{"index": N, "function": {"arguments": FRAG}}]},
  "finish_reason": null}`

Factor both into small helpers (`tool_start_json`, `tool_args_json`) so they
are unit-testable next to `tool_call_json`. The non-streaming branch ignores
both event variants (`Ok(Out::ToolCallStart { .. }) | Ok(Out::ToolCallArgs { .. })
=> continue`); its `message.tool_calls` construction from completed calls is
untouched. `Out::ToolCall` and the old single-chunk writer are removed.

### T4: CLI (`src/main.rs`)

Unchanged: `generate` prints completed `tool_call:` lines at the end (it
buffer-prints text too - no streaming there today).

### T5: Tests

1. `toolcall.rs` parser unit tests:
   - Replay every existing `parse_call_body` test body through
     `begin/feed/close` (feed in 1-char pieces and in ragged pieces), and
     assert `serde_json::from_str(concat)` of the `Args` fragments equals
     `parse_call_body(body).arguments`, with `Start` carrying the right name.
   - Explicit cases: multi-line string with quotes/newlines/unicode (escape
     correctness), JSON object/array values with internal spaces, `true` vs
     `nullish` (word boundary heuristic), blank-line-leading string value,
     empty value, duplicate keys, stray text lines, two calls in one stream
     (`begin/close` cycles), headerless body -> no events.
   - `abort` cases: cut mid-string value, cut between parameters, cut with
     nothing emitted -> the concat parses as valid JSON; cut mid-JSON-mode
     value -> assert the stream is left unclosed (no repairable JSON, per
     Decision 4).
2. Extend `tests/tool_calls_stream.rs` (GGUF-gated, existing file): in the
   streamed-turn test also collect `take_events()`; assert the Start names
   and that each call's concatenated fragments parse to the fixture
   arguments. Existing round-trip test unchanged.
3. Server unit tests: `tool_start_json` / `tool_args_json` shapes (mirror the
   existing `tool_call_json_shape` test style).
4. Full suite + clippy + fmt. The parity goldens are untouched (prompt path
   unchanged); GGUF-gated tests skip without weights, so the suite stays
   within the 5-minute budget. Optional live smoke on GPU1 if the user wants
   end-to-end verification of chunk ordering.

## Decisions

1. **Live argument fragments, value-equality (not byte-identity)**: the
   concatenated streamed `arguments` parses to the same JSON object as the
   completed call, but is not byte-identical to `py_json(...)` (the model's
   own JSON whitespace is passed through). Round-trip stays stable because
   `normalize_arguments` re-parses whatever the client echoes back. The
   non-streaming response keeps exact `py_json` bytes.
2. **First-word heuristic for JSON vs string values**: values that start like
   JSON (`{ [ " -` digit `true/false/null`) stream raw; everything else
   streams as an escaped JSON string. A pathological value that starts JSON-ish
   but fails `from_str` (e.g. `123abc`) yields invalid streamed JSON; the
   non-streaming `tool_calls` list is still correct. Accepted.
3. **The final parse still goes through `parse_call_body`**: the streaming
   parser never replaces the completed-call path, so `finish_reason`, ids and
   the round-trip properties are exactly as shipped.
4. **Partial calls are visible on truncation** (max_tokens/stop/error mid
   body): fragments already sent cannot be retracted. `abort` closes the
   object when it can (between-parameter and string-value cuts yield valid
   partial JSON; a mid-JSON-mode value cannot be repaired and is left
   unparseable). Clients must ignore `tool_calls` deltas unless
   `finish_reason == "tool_calls"`. `finish_reason` remains
   `"length"`/`"error"` and the final `tool_calls` list keeps only completed
   calls, as today.
5. **Ids stay `call_N`**, N = call *start* order in a stream. In the rare
   truncated-turn case the non-streaming list's positional ids can shift
   relative to the stream; acceptable (ids only pair tool results client-side).
6. **No `parse_streaming_increment` port**: the whole event surface is ~60
   lines of state machine over the existing line-based format.

## Out of scope

- Web UI tool-call rendering (still untouched).
- CLI streaming of calls (T4).
- Constrained decoding / forced calls.

## Open questions

1. Decision 1 (Value-equal streamed args, not byte-identical to `py_json`) -
   OK? The byte-identical alternative is one whole-parameter chunk per
   `</parameter>` (no live value streaming).
2. Decision 4 (partial call visible in the stream on truncation) - OK, or
   should the stream suppress everything until the call closes (i.e. today's
   behaviour) for truncated calls only? That requires holding fragments in
   the server and flushing them only at completion - doable but adds a second
   path.
