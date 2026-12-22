# webui: virtual filesystem + agent tools

## Goal

Give the bundled web UI (`webui/index.html`) a browser-side virtual filesystem
(VFS) that persists in `localStorage`, expose it to the model as eight agent
tools (`ls`, `mv`, `rm`, `mkdir`, `rmdir`, `read`, `write`, `edit`) via an
OpenAI-`tools` agent loop, and add sidebar upload (button + drag&drop),
download (multi-file) controls and a read-only file tree.

All changes are client-side in `webui/index.html`. **No Rust code changes**:
the server already supports OpenAI `tools` end-to-end (shipped). Note:
`webui/index.html` is embedded with `include_str!` in `src/server.rs`, so every
webui change needs a `cargo build` + server restart to take effect.

## Current state (verified)

- `webui/index.html` is a single-file chat UI (~300 lines): system/temp/top-p/
  top-k/max-tokens/thinking controls seeded from `GET /v1/defaults`, one-shot
  streaming `POST /v1/chat/completions`, transcript rendering with think
  blocks, stop button. It reads only `delta.content` /
  `delta.reasoning_content` and ignores `delta.tool_calls`.
- Server tool-call streaming wire format (`src/server.rs`,
  `tool_start_json`/`tool_args_json`; unit-tested):
  - start chunk: `delta.tool_calls: [{index, id: "call_N", type: "function",
    function: {name, arguments: ""}}]`
  - fragment chunks: `delta.tool_calls: [{index, function: {arguments:
    "<fragment>"}}]` (no id/name; clients merge by `index`)
  - terminating chunk: empty `delta`, `finish_reason: "tool_calls"`.
  - **Clients must ignore `tool_calls` deltas unless the stream ends with
    `finish_reason == "tool_calls"`** (calls truncated mid-stream are discarded
    server-side and their fragments may be unparseable JSON).
- Round trip is supported (`src/template.rs`): echo the assistant message with
  `tool_calls` (`[{id, type, function: {name, arguments}}]`, `arguments` =
  string-JSON is accepted and re-parsed) followed by `role: "tool"` messages
  with `tool_call_id` + string `content`; `reorder_tool_results` matches tool
  results to calls by `tool_call_id`, so result order may differ.
  `content: null` on an assistant message parses as empty text.
  Goldens: `tool_round`, `tool_round_off_nothink`.
- `Message::from_value` parses `reasoning_content` on assistant messages; the
  webui already echoes it back when thinking is on.

## Design decisions (resolved)

1. **No server changes.** Tools are sent by the webui with every chat request
   (no `tool_choice`; server default "auto"); tool execution happens entirely
   in the browser.
2. **Storage**: one `localStorage` key `inferram.vfs.v1`, JSON
   `{version: 1, nodes: {<path>: node}}` with a flat path->node map (easy
   subtree moves, trivial persistence). Text files store UTF-8 strings; binary
   files store base64 with an `encoding` flag.
3. **Reserved dirs** `/uploads` and `/tmp` always exist at the root. They
   cannot be deleted, renamed over, or replaced by `mkdir`. They are excluded
   from download.
4. **Reserved-dir access rules for the agent** (explicit):
   - `/tmp`: fully agent-writable scratch (all ops allowed inside).
   - `/uploads`: user-owned. The agent may `ls`, `read`, `rm`/`mv`-out entries
     inside it, but `write`, `mkdir`, `rmdir` and `mv` **targeting a path
     inside `/uploads`** are rejected with a clear error. Files only become
     part of the downloadable project tree by being moved out of `/uploads`.
   - Helper: `inUploads(p) = p === "/uploads" || p.startsWith("/uploads/")`.
   - The client-side upload importer writes directly into `/uploads` via an
     internal admin path (`fsWriteAdmin`), bypassing rule 4 (user action, not
     a tool call).
5. **`rm` deletes files only; `rmdir` deletes empty directories only.** No
   recursive delete - deliberate data-loss guard.
6. **`mv` errors when the destination exists** (no silent overwrite). Moving a
   directory moves its whole subtree.
7. **`write` auto-creates missing parent directories** (agent-friendly;
   `mkdir` remains for empty dirs / explicit structure).
8. **`edit` requires `old_text` to match exactly once** - error if not found
   or if it matches multiple locations. Text files only.
9. **Agent loop cap**: at most 8 tool rounds per user message; the Stop button
   aborts mid-loop and discards the whole turn's history (matches today's
   abort semantics: nothing is pushed to history). VFS mutations from already
   completed rounds are NOT rolled back (no transactions) - accepted.
10. **Tool calls are committed only when `finish_reason == "tool_calls"`**;
    argument fragments are buffered per `index` meanwhile.
11. **Download**: prefer the File System Access API (`showDirectoryPicker`,
    Chromium) for a real multi-file download; otherwise fall back to a
    hand-rolled **STORE (uncompressed) zip** - no external library.
12. **Limits**: 4 MiB per file; `localStorage` quota errors are surfaced in
    the transcript (no auto-eviction). Typical origin quota is ~5 MiB, so this
    is a demo-scale filesystem by design.
13. The sidebar shows a **read-only file tree** so the user can see the VFS
    state; it refreshes after every tool execution, upload and import. A small
    `#file-status` line in the Files section reports upload/download/quota
    results (errors tinted red) instead of spamming the transcript.
14. **System prompt is always augmented**: when building messages, append to
    the system content (or emit a standalone system message if the user set
    none): "You manage a virtual filesystem via the ls/read/write/edit/mv/rm/
    mkdir/rmdir tools. /uploads holds files the user uploaded (you may move
    them out, but not write into it); /tmp is your scratch space. /uploads and
    /tmp are excluded from the user's download."

## Implementation

Everything goes into `webui/index.html` (same `<script>` section, new sections
below the existing chat code).

### 1. VFS core

```js
const VFS_KEY = "inferram.vfs.v1";
const RESERVED = ["/uploads", "/tmp"];
const MAX_FILE = 4 * 1024 * 1024;
const inUploads = p => p === "/uploads" || p.startsWith("/uploads/");

function freshVfs() {
  return { version: 1, nodes: {
    "/": { type: "dir" }, "/uploads": { type: "dir" }, "/tmp": { type: "dir" } } };
}
function loadVfs() {
  try {
    const v = JSON.parse(localStorage.getItem(VFS_KEY));
    if (v && v.version === 1 && v.nodes && v.nodes["/"]) return v;
  } catch (e) { /* corrupt -> fresh */ }
  return freshVfs();
}
function saveVfs() {
  try { localStorage.setItem(VFS_KEY, JSON.stringify(vfs)); }
  catch (e) { fileStatus("filesystem storage is full - remove files to free space", true); }
}
let vfs = loadVfs();

function normPath(p) {
  if (typeof p !== "string" || !p.startsWith("/")) throw new Error("path must start with '/'");
  const parts = p.split("/").filter(s => s && s !== ".");
  if (parts.some(s => s === "..")) throw new Error("path may not contain '..'");
  return "/" + parts.join("/");
}
function isReserved(p) { return RESERVED.includes(p); }
```

Operations (each throws `Error` on failure; all normalize via `normPath`):

- `fsMkdir(p)` - error if `p` exists or is reserved; error if `p` is inside
  `/uploads`; parent must exist or be creatable (auto-create parents like
  `write`).
- `fsWrite(p, content, encoding)` - reject `p` reserved or inside `/uploads`;
  reject > 4 MiB (byte size: UTF-8 length via `new Blob([s]).size`, base64
  decoded length); auto-create missing parent dirs (error if an ancestor is a
  file); set node `{type:"file", content, encoding: encoding||"utf8", size, mtime}`.
- `fsWriteAdmin(p, content, encoding)` - same size checks, skips the
  `/uploads` rejection; used only by the upload importer.
- `fsRead(p)` - error if missing / not a file / binary
  (`"binary file (N bytes)"`); otherwise return the text.
- `fsLs(p)` - error if missing; file -> one line `"<path> (file, N bytes)"`;
  dir -> direct children sorted, `"d name/"` / `"f name (N bytes)"`, one per
  line, `"(empty)"` when none. Allowed everywhere, incl. `/uploads`, `/tmp`.
- `fsMv(src, dst)` - error if `src` missing, either path reserved, `dst` is
  inside `/uploads`, or `dst` exists; error if `dst` is inside `src`'s subtree
  (`dst === src` or `dst.startsWith(src + "/")`). Move subtree by rewriting
  every key `k === src || k.startsWith(src + "/")` to `dst + k.slice(src.length)`.
- `fsRm(p)` - error if missing / reserved / not a file. Allowed inside
  `/uploads` (agent may clean up uploads).
- `fsRmdir(p)` - error if missing / reserved / not a dir / non-empty (any key
  `startsWith(p + "/")`). Error if `p` is inside `/uploads` (no dirs live
  there; user-only space).
- `fsEdit(p, oldText, newText)` - text files only; `indexOf(oldText)` must hit
  exactly once (second `indexOf` from `i+1` must be -1); splice, recompute
  `size`, save. Error if `p` is inside `/uploads`.

Base64 helpers for binary uploads:

```js
function b64encode(buf) { let s = ""; const C = 0x8000;
  for (let i = 0; i < buf.length; i += C) s += String.fromCharCode.apply(null, buf.subarray(i, i + C));
  return btoa(s); }
function b64decode(s) { const bin = atob(s); const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }
```

### 2. Tool definitions

Send `tools: TOOLS` in every `/v1/chat/completions` request. Compact schemas;
descriptions carry the semantics from the decisions above:

```js
const TOOLS = [
  { type: "function", function: { name: "ls",
    description: "List the direct children of a directory, one per line.",
    parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "mkdir",
    description: "Create a directory. Missing parents are created.",
    parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "rmdir",
    description: "Remove an EMPTY directory.",
    parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "rm",
    description: "Remove a file (not a directory).",
    parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "mv",
    description: "Move/rename a file or directory (with its contents). Fails if destination exists. Files in /uploads can be moved out to make them part of the project tree; you cannot move things into /uploads.",
    parameters: { type: "object", properties: { source: { type: "string" }, destination: { type: "string" } }, required: ["source", "destination"] } } },
  { type: "function", function: { name: "read",
    description: "Read a text file's content. Binary files return an error.",
    parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "write",
    description: "Write (create/overwrite) a text file. Missing parent directories are created. /uploads is read-only for you; use /tmp for scratch.",
    parameters: { type: "object", properties: { path: { type: "string" }, content: { type: "string" } }, required: ["path", "content"] } } },
  { type: "function", function: { name: "edit",
    description: "Replace text in a file. old_text must occur exactly once.",
    parameters: { type: "object", properties: { path: { type: "string" }, old_text: { type: "string" }, new_text: { type: "string" } }, required: ["path", "old_text", "new_text"] } } },
];
```

### 3. Tool executor

`execTool(name, argsObject) -> string` - dispatch table over the `fs*`
functions; returns `"ok"` for mutations and the content for `read`/`ls`.
Errors are caught by the caller and turned into `"error: <message>"` strings
so the model can react; unknown tool -> `"error: unknown tool <name>"`.

### 4. Agent loop (`send()` refactor)

Split the current fetch/SSE loop into `streamRequest(messages)` returning
`{content, reasoning, finish, calls}`:

- Same SSE parsing as today, plus per-chunk accumulation:

```js
const calls = new Map(); // index -> {id, name, args}
const tc = choice?.delta?.tool_calls;
if (Array.isArray(tc)) for (const c of tc) {
  let slot = calls.get(c.index);
  if (!slot) { slot = { id: "", name: "", args: "" }; calls.set(c.index, slot); }
  if (c.id) slot.id = c.id;
  if (c.function?.name) slot.name = c.function.name;
  if (c.function?.arguments) slot.args += c.function.arguments;
}
```

- Commit rule: `calls` is returned only when `finish === "tool_calls"`,
  sorted by numeric `index`; otherwise `[]`.
- `reqBody` gains `tools: TOOLS`.
- System message construction follows decision 14.

Loop in `send()`:

```js
const MAX_TOOL_ROUNDS = 8;
async function send() {
  const text = promptEl.value.trim();
  if (!text || generating) return;
  promptEl.value = "";
  addMsg("user", text);
  history.push({ role: "user", content: text });
  const messages = buildMessages();           // system (+ VFS note) + history
  const bodyEl = addMsg("assistant", "");
  setBusy(true);
  controller = new AbortController();
  try {
    for (let round = 0; ; round++) {
      const r = await streamRequest(messages);
      renderAssistant(bodyEl, r.content, r.reasoning, r.error);
      if (r.finish !== "tool_calls" || r.calls.length === 0) {
        const am = { role: "assistant", content: r.content };
        if (r.reasoning) am.reasoning_content = r.reasoning;
        messages.push(am);
        break;
      }
      if (round >= MAX_TOOL_ROUNDS) {
        errorBlock(bodyEl, "tool round limit reached");
        break; // keep what we have, no further requests
      }
      const am = { role: "assistant", content: r.content || null };
      if (r.reasoning) am.reasoning_content = r.reasoning;
      am.tool_calls = r.calls.map(c => ({ id: c.id, type: "function",
        function: { name: c.name, arguments: c.args } }));
      messages.push(am);
      for (const c of r.calls) {
        let out;
        try { out = execTool(c.name, JSON.parse(c.args || "{}")); }
        catch (e) { out = "error: " + e.message; }
        renderToolCall(c.name, c.args, out);   // dimmed transcript block
        messages.push({ role: "tool", tool_call_id: c.id, content: out });
      }
      renderAssistant(bodyEl, "", "", null);   // reset for next round's turn
    }
    history = messages.filter(m => m.role !== "system"); // sync on success
  } catch (e) {
    if (e.name !== "AbortError") errorBlock(bodyEl, e.message);
    // abort or mid-loop failure: history unchanged for this turn (as today)
  } finally {
    setBusy(false);
    controller = null;
    renderTree();
  }
}
```

Notes:

- `buildMessages()` = system message (user's, plus the VFS note per decision
  14) + `history`.
- On abort the whole turn is discarded from history (user message excepted, as
  today); completed rounds' VFS mutations stay (decision 9).
- Perf stat keeps updating per streamed chunk as today.
- `renderToolCall` appends a dimmed block (CSS class `.tool`, reusing the
  `.think` styling pattern) to the transcript: `tool ls {"path":"/"}` and its
  result, truncated to ~400 chars in the display; full result goes to the model.

### 5. Sidebar: Files section (upload + download + tree)

HTML added inside `#sidebar` after Settings:

```html
<h2>Files</h2>
<div id="dropzone">
  <button id="upload-btn" type="button">Upload</button>
  <input id="upload-input" type="file" multiple hidden>
  <span class="hint">or drop files here</span>
</div>
<button id="download-btn" type="button">Download</button>
<div id="file-status" class="hint"></div>
<div id="file-tree"></div>
```

- `fileStatus(msg, isError)` sets `#file-status` text (red tint on error).
- **Upload button**: click -> hidden `#upload-input.click()`; `change` ->
  `importFiles(input.files)`; reset `input.value = ""` afterwards so the same
  file can be re-uploaded.
- **Drag&drop**: `dragover`/`dragenter` on `#dropzone` -> `preventDefault()` +
  highlight class; `drop` -> `preventDefault()` + `importFiles(e.dataTransfer.files)`.
  Also `preventDefault` on window-level `dragover`/`drop` so a stray drop
  outside the zone never navigates the page. Directory drops are not supported
  (files only).
- `importFiles(fileList)`: for each file - reject > 4 MiB with a status note;
  read `arrayBuffer()`; try UTF-8 decode
  (`new TextDecoder("utf-8", {fatal: true})`) and keep the text variant only if
  re-encoding round-trips to the same byte length, else store base64;
  destination `/uploads/<name>` with auto-rename on collision
  (`name (2).ext`, `(3).ext`, ...), via `fsWriteAdmin`; then `saveVfs()` once
  and `renderTree()`.
- **File tree**: recursive render of `vfs.nodes` (all paths incl. `/uploads`
  and `/tmp`), dirs before files, indented `<div>`s, read-only. Called after
  every tool round, upload, download and on load.
- **Download button** -> `downloadAll()`:

```js
async function downloadAll() {
  const entries = [];
  for (const [p, n] of Object.entries(vfs.nodes)) {
    if (p === "/" || p === "/uploads" || p === "/tmp"
        || p.startsWith("/uploads/") || p.startsWith("/tmp/")) continue;
    if (n.type === "dir") entries.push({ name: p.slice(1) + "/", data: new Uint8Array(0) });
    else entries.push({ name: p.slice(1),
      data: n.encoding === "base64" ? b64decode(n.content) : new TextEncoder().encode(n.content) });
  }
  if (entries.length === 0) { fileStatus("nothing to download (project tree is empty)", true); return; }
  if (window.showDirectoryPicker) {
    const dir = await window.showDirectoryPicker({ mode: "readwrite" });
    for (const e of entries) await writeEntry(dir, e); // recursive: split name on "/", getDirectoryHandle(dir, part, {create:true}) for dirs
  } else {
    const url = URL.createObjectURL(zipStore(entries));
    const a = Object.assign(document.createElement("a"), { href: url, download: "inferram-files.zip" });
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }
}
```

- **Test hook**: expose `window.vfsTools = { exec: execTool, vfs: () => vfs,
  zipStore }` for DevTools/Playwright-driven verification (no model needed).

### 6. Zip writer (STORE, uncompressed)

No data descriptors, no zip64, no compression - fine well below the limits
(the localStorage quota caps total size anyway). UTF-8 name flag (bit 11) set.

```js
const CRC_TABLE = (() => { const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) { let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c; } return t; })();
function crc32(u8) { let c = 0xFFFFFFFF;
  for (let i = 0; i < u8.length; i++) c = CRC_TABLE[(c ^ u8[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0; }

function zipStore(entries) { // entries: [{name, data: Uint8Array}]
  const enc = new TextEncoder();
  const parts = [], central = [];
  let offset = 0;
  const now = new Date();
  const dosTime = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
  const dosDate = ((Math.max(1980, now.getFullYear()) - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  for (const e of entries) {
    const name = enc.encode(e.name), data = e.data, crc = crc32(data);
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true);
    lh.setUint16(6, 0x0800, true);            // UTF-8 names
    lh.setUint16(8, 0, true);                 // method 0 = STORE
    lh.setUint16(10, dosTime, true); lh.setUint16(12, dosDate, true);
    lh.setUint32(14, crc, true);
    lh.setUint32(18, data.length, true); lh.setUint32(22, data.length, true);
    lh.setUint16(26, name.length, true);
    parts.push(new Uint8Array(lh.buffer), name, data);
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true);
    ch.setUint16(4, 20, true); ch.setUint16(6, 20, true);
    ch.setUint16(8, 0x0800, true);
    ch.setUint16(12, dosTime, true); ch.setUint16(14, dosDate, true);
    ch.setUint32(16, crc, true);
    ch.setUint32(20, data.length, true); ch.setUint32(24, data.length, true);
    ch.setUint16(28, name.length, true);
    ch.setUint32(42, offset, true);
    central.push(new Uint8Array(ch.buffer), name);
    offset += 30 + name.length + data.length;
  }
  const centralSize = central.reduce((s, c) => s + c.length, 0);
  const eocd = new DataView(new ArrayBuffer(22));
  eocd.setUint32(0, 0x06054b50, true);
  eocd.setUint16(8, entries.length, true); eocd.setUint16(10, entries.length, true);
  eocd.setUint32(12, centralSize, true); eocd.setUint32(16, offset, true);
  return new Blob([...parts, ...central, new Uint8Array(eocd.buffer)], { type: "application/zip" });
}
```

### 7. CSS

Small additions only: `#dropzone` (dashed border, highlight on dragover),
`.hint` (dim, `#file-status`), `#file-tree` (monospace 12px, indented rows),
`.tool` (dimmed tool-call/result block reusing the `.think` styling pattern).

## Verification

Keep each check under ~5 minutes.

1. **Static (no model, no GPU)**: `python3 -m http.server 8099 --directory
   webui` (the `/v1/*` fetches fail silently - already caught). Drive the page
   with Playwright/Chromium (see global memory "Xvfb and taking screenshots")
   and exercise the VFS through the `window.vfsTools` hook via
   `page.evaluate`:
   - Upload 2 files via `set_input_files` -> tree shows `/uploads/<name>`;
     reload the page -> persists (localStorage).
   - `vfsTools.exec("write", {path:"/notes/a.txt", content:"hi"})`, `edit`
     (unique match ok; second occurrence -> error), `ls /`, `mv`, `rm`,
     `mkdir`, `rmdir` non-empty -> error.
   - Rule-4 guards: `write`/`mkdir` into `/uploads` -> error; `mv` target
     inside `/uploads` -> error; `mv /uploads/x /x` -> ok; `rm /uploads/x` -> ok.
   - Upload a small binary (PNG) -> stored base64, `read` ->
     "binary file (N bytes)".
   - Zip: `zipStore` on a fixture, write bytes to disk, validate with Python
     `zipfile` (names + contents round-trip, `/uploads` and `/tmp` absent);
     also `unzip -l`/`unzip -t`.
   - Quota: fill past `MAX_FILE` -> rejection error, VFS stays usable.
2. **`cargo build`** - confirms the `include_str!` still compiles; no Rust
   logic changed, so no goldens/test-suite run is needed beyond the build.
3. **Live smoke** (dev-time, GPU1, nvidia backend, port e.g. 8092):
   - Start `serve` with weights; open `http://127.0.0.1:8092/` with Playwright.
     Uncheck "thinking" and set max tokens low for speed.
   - Upload a small text file -> tree shows `/uploads/<name>`.
   - Prompt: *"List the files in /uploads, then write their content to
     /summary.txt and tell me what you did."* Expect: tool rounds `ls` then
     `write`, final answer, tree shows `/summary.txt`;
     `localStorage.getItem("inferram.vfs.v1")` contains it.
   - Reload -> tree still shows the files.
4. Optional UI screenshot via Playwright/Xvfb (see "Xvfb and taking
   screenshots" global memory).

## Files changed

- `webui/index.html` only (VFS core, tools, agent loop, Files sidebar, zip).
- `dev/plans/webui-vfs-plan.md` (this plan, committed together).

## Deliberate non-goals

- No recursive delete; `rm`/`rmdir` are strict (data-loss guard).
- No interactive file editing or preview in the tree (read-only display).
- No multi-tab sync - last save wins; two tabs can clobber each other.
- No compression or zip64 in the fallback zip; STORE only.
- No directory drag&drop (files only).
- Binary files are storable (base64) but `read`/`edit` refuse them; the model
  is text-only anyway.
- The tools block adds ~1-2k prompt tokens per request; accepted.

## Commit

Single commit together with the implementation, e.g. "Added virtual filesystem
and agent file tools to the web UI".
