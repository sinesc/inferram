# Webui tool-call live formatting plan

Goal: replace the raw-JSON display in streaming tool blocks with a
human-readable view that renders while argument tokens arrive, e.g.

```
Writing notes/todo.md
# Title
first line arriving as it streams...
```

```
Reading notes/todo…        (path still incomplete)
```

Scope: `webui/index.html` only. The server already streams argument
fragments (`delta.tool_calls`); nothing changes server-side.

## Design

Arguments arrive as partial JSON, so `JSON.parse` is unavailable until the
call completes. Use a tolerant scanner that decodes top-level string fields
as far as the text allows. All VFS tool fields are strings, so supporting
top-level string values is sufficient.

### 1. Partial-JSON helpers (add next to `liveToolBlock`, ~line 493)

```js
// Scan a JSON string body starting after the opening quote.
// Returns { raw, done, next }; done=false when the closing quote has not
// arrived yet (raw is everything decoded so far).
function scanStr(s, from) {
  let k = from;
  while (k < s.length) {
    if (s[k] === "\\") { k += 2; continue; }
    if (s[k] === '"') return { raw: s.slice(from, k), done: true, next: k + 1 };
    k++;
  }
  return { raw: s.slice(from, k), done: false, next: s.length };
}

// Decode JSON escape sequences; a trailing incomplete escape is dropped.
function unescStr(s) {
  let out = "";
  for (let k = 0; k < s.length; k++) {
    const c = s[k];
    if (c !== "\\") { out += c; continue; }
    const n = s[k + 1];
    if (n === "n") { out += "\n"; k++; }
    else if (n === "t") { out += "\t"; k++; }
    else if (n === "r") { out += "\r"; k++; }
    else if (n === '"' || n === "\\" || n === "/") { out += n; k++; }
    else if (n === "u" && k + 6 <= s.length) {
      out += String.fromCharCode(parseInt(s.slice(k + 2, k + 6), 16)); k += 5;
    } else break; // incomplete escape at the end
  }
  return out;
}

// Tolerant parse of a partial top-level JSON object with string values.
// Returns { path: { value, done }, content: { value, done }, ... }.
// Stops at the first field that cannot be parsed yet (never throws).
function parsePartialArgs(s) {
  const f = {};
  let i = s.indexOf("{");
  if (i < 0) return f;
  i++;
  while (i < s.length) {
    while (i < s.length && /[\s,]/.test(s[i])) i++;
    if (i >= s.length || s[i] === "}") return f;
    if (s[i] !== '"') return f;                 // non-string value: stop
    const key = scanStr(s, i + 1);
    if (!key.done) return f;
    i = key.next;
    while (i < s.length && /[\s:]/.test(s[i])) i++;
    if (i >= s.length || s[i] !== '"') return f; // value not started yet
    const val = scanStr(s, i + 1);
    f[key.raw] = { value: unescStr(val.raw), done: val.done };
    if (!val.done) return f;
    i = val.next;
  }
  return f;
}
```

Note: keys are only matched structurally (top-level, in order), so a
`"path"` literal inside streamed `content` cannot be mistaken for the
`path` field.

### 2. Formatter (header + optional body per tool)

```js
const BODY_CAP = 1200;
function capBody(b) { return b.length > BODY_CAP ? "…" + b.slice(-BODY_CAP) : b; }

// Pretty header; null for unknown tools (raw-JSON fallback).
function toolHeader(name, f) {
  const p = (k) => f[k] ? f[k].value + (f[k].done ? "" : "…") : "…";
  switch (name) {
    case "ls":    return "Listing " + (f.path ? p("path") : "(root)");
    case "mkdir": return "Creating directory " + p("path");
    case "rmdir": return "Removing directory " + p("path");
    case "rm":    return "Deleting " + p("path");
    case "mv":    return "Moving " + p("source") + " to " + p("destination");
    case "read":  return "Reading " + p("path");
    case "write": return "Writing " + p("path");
    case "edit":  return "Editing " + p("path");
  }
  return null;
}

// Body text shown under the header (file content for write, replacement
// text for edit). Old text of an edit is not shown.
function toolBody(name, f) {
  if (name === "write" && f.content) return f.content.value + (f.content.done ? "" : "…");
  if (name === "edit" && f.new_text) return f.new_text.value + (f.new_text.done ? "" : "…");
  return "";
}
```

- Incomplete fields get a trailing `…` (e.g. `Reading notes/todo…`).
- Long bodies show the LAST 1200 chars (tail = freshest content for a
  streaming write), prefixed with `…`.

### 3. Wire into the live blocks

`liveToolBlock(name)` initial text: `name + "…"` instead of
`tool NAME ...`.

`updateToolArgs(el, name, args)`:

```js
function updateToolArgs(el, name, args) {
  const f = parsePartialArgs(args);
  const header = toolHeader(name, f);
  if (header === null) el.textContent = "tool " + name + " " + args; // fallback
  else {
    const body = toolBody(name, f);
    el.textContent = header + (body ? "\n" + capBody(body) : "");
  }
  transcript.scrollTop = transcript.scrollHeight;
}
```

`finishTool(slot, out)` final text (pretty, keeps the streamed body):

```js
const f = parsePartialArgs(slot.args);
const header = toolHeader(slot.name, f);
const shown = out.length > 400 ? out.slice(0, 400) + "..." : out;
const body = header === null ? slot.args : capBody(toolBody(slot.name, f));
slot.el.textContent = (header === null ? "tool " + slot.name + " " + slot.args
                                       : header + (body ? "\n" + body : ""))
                    + "\n-> " + shown;
```

`renderToolCall(name, args, out)` (used for replayed history and
non-streamed calls) applies the same formatting via
`parsePartialArgs(args)`; raw-JSON fallback if header is null. Keeps live,
final, and replay views consistent.

## Edge cases

- Unknown tool name or unparsable args -> raw `tool NAME {json}` fallback
  (current behavior).
- Truncated calls are already removed by existing cleanup; formatting does
  not change that.
- `ls` with omitted path renders `Listing (root)` once args parse to `{}`.
- Streamed content containing `"` or `\` sequences must not break the
  scanner (covered by tests below).

## Verification (Playwright, reuse stub-fetch recipe)

1. `write` args streamed in fragments splitting mid-escape
   (`{"path":"notes/a.md","content":"# T\nline1…` cut inside `\n` escape):
   mid-stream block shows `Writing notes/a.md` header and body growing
   without stray backslashes; `…` markers while incomplete.
2. `read` with path split mid-fragment: header shows `Reading notes/tod…`.
3. Final block after tool execution: header + capped body + `-> output`.
4. Long content (> 1200 chars): body shows tail, prefixed `…`.
5. Unknown tool name: raw fallback preserved.
6. Reload: `renderHistory()` replay renders the pretty form.
7. Existing streaming tests (growth, removal on non-tool_calls finish, abort
   cleanup) still pass.

## Open questions

1. Final/completed blocks: keep the pretty form (drop the raw JSON line
   entirely)? Plan assumes yes; raw JSON stays only as fallback.
2. Long streamed bodies: tail (last 1200 chars) vs. head - plan assumes
   tail. Say if you prefer head or full content.
3. `edit`: show only the replacement text (`new_text`), not `old_text`?
   Plan assumes yes.
