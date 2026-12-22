# Tool-call streaming in the webui

Goal: streamed tool calls (`delta.tool_calls` SSE chunks, already emitted by the
server) become visible live in the transcript: a tool block appears at call
start with the function name, then its argument JSON appends fragment by
fragment while generating, and the block is completed with the tool output
once the round executes.

## Server SSE contract (already implemented, do not change)

- Call start chunk: `choices[0].delta.tool_calls = [{ index, id: "call_N", type: "function", function: { name, arguments: "" } }]`.
- Argument chunk: `[{ index, function: { arguments: "<fragment>" } }]` (fragments concatenate to valid JSON only when `finish_reason == "tool_calls"`; on other finish reasons the deltas must be ignored).
- The webui already accumulates these into `calls = new Map()` in
  `streamRequest()` (`webui/index.html`); rendering currently happens only
  after the round, in `send()` via `renderToolCall()`.

## Changes (all in `webui/index.html`)

### 1. Live tool block helpers

Add next to `renderToolCall()` (keep `renderToolCall()` unchanged - it is used
for history replay on reload):

```js
// Live-streaming tool block: created at call start, args append as they
// stream, finalized with the tool output when the round executes.
function liveToolBlock(name) {
  const d = document.createElement("div");
  d.className = "tool";
  d.dataset.streaming = "1";
  d.textContent = "tool " + name + " ...";
  transcript.appendChild(d);
  transcript.scrollTop = transcript.scrollHeight;
  return d;
}
function updateToolArgs(el, name, args) {
  el.textContent = "tool " + name + " " + args;
  transcript.scrollTop = transcript.scrollHeight;
}
function finishTool(slot, out) { // slot: { name, args, el }
  if (!slot.el) { renderToolCall(slot.name, slot.args, out); return; }
  delete slot.el.dataset.streaming;
  const shown = out.length > 400 ? out.slice(0, 400) + "..." : out;
  slot.el.textContent = "tool " + slot.name + " " + slot.args + "\n-> " + shown;
}
```

### 2. `streamRequest()` - render while streaming

- Slot objects gain `el`: `slot = { id: "", name: "", args: "", el: null }`.
- In the `delta.tool_calls` loop:
  - when `c.function?.name` first arrives, create `slot.el = liveToolBlock(c.function.name)`;
  - after appending `c.function.arguments`, if `slot.el` exists call
    `updateToolArgs(slot.el, slot.name, slot.args)`.
- Wrap the read loop so an abort (or any thrown error) removes partial blocks:

```js
try {
  while (true) { /* existing read/parse loop */ }
} catch (e) {
  for (const s of calls.values()) s.el?.remove();
  throw e;
}
```

- Before returning, if `finish !== "tool_calls"` the calls are discarded (as
  today): remove their live blocks too, so nothing stale stays visible:

```js
if (finish !== "tool_calls")
  for (const s of calls.values()) s.el?.remove();
```

### 3. `send()` - finalize blocks with tool results

Replace `renderToolCall(p.c.name, p.c.args, out);` with `finishTool(p.c, out);`.
Calls whose arguments failed to parse keep their live block and show the
existing `error: invalid tool arguments (...)` string as the `-> output` line.
`p.c.el` is carried through `r.calls` (the Map slots are the same objects), so
no plumbing changes are needed.

### 4. Persistence

No changes: persisted history stores completed calls only; `renderHistory()`
replays finished blocks via `renderToolCall()`. A reload after an abort shows
no partial tool blocks (consistent with today).

## Edge cases

- Truncated/interrupted generation (`finish_reason != "tool_calls"`): streamed
  blocks are removed, matching the server-side discard semantics.
- Multiple parallel calls: blocks keyed by `index`, created in start order.
- Pure tool-call rounds: the round's assistant bubble is dropped as today;
  tool blocks sit in chronological order.
- Per-fragment `textContent` updates are cheap; no throttling needed.

## Verification

- Playwright (headless, `python3 -m http.server`, imagagen venv): stub
  `window.fetch` to return a `ReadableStream` of SSE chunks
  (start chunk, several arg fragments, `finish_reason: "tool_calls"`, `[DONE]`),
  call `streamRequest()` directly and assert:
  - a `.tool` block exists with `data-streaming` while chunks are consumed,
    its text growing with arg fragments;
  - returned `calls` slot still references the element; after `finishTool(slot, "out")`
    the text contains `-> out` and `data-streaming` is gone;
  - a stream finishing with `finish_reason: "stop"` leaves no `.tool` block;
  - aborting mid-stream leaves no `.tool` block.
- Stub fetch for a full `send()` round: response 1 = streamed `ls` tool call,
  response 2 = plain answer; assert block finalized with the tool output and
  history contains assistant tool_calls + tool messages.
- Optional live smoke against the real server (GPU1) with a call that produces
  long arguments (e.g. `write` with big content).
