# Server progress status (reading / thinking / writing / tool-call)

## Goal

When `INFERRAM_TPS_INTERVAL` is set to a positive number of seconds, the server prints
a progress line to stderr while a request is being served:

- while prefilling the prompt: `reading: <n>/<total> tokens, <k> token/s`
  (`total` = prompt tokens NOT served from the prefix cache)
- while the model is in its think block: `thinking: <n>/<max-tokens> tokens, <k> token/s`
- while the model is writing the answer: `writing: <n>/<max-tokens> tokens, <k> token/s`
- while the model is writing a tool call: `tool-call: <n>/<max-tokens> tokens, <k> token/s`

`<n>` = tokens produced in the current phase so far, `<k>` = phase tokens /
phase elapsed seconds (one decimal). Lines are printed:

1. once every `INFERRAM_TPS_INTERVAL` seconds while a phase is active, and
2. once when a phase finishes (either it ends and another begins, or the job ends).

`INFERRAM_TPS_INTERVAL=0` (default), unset, or unparseable disables everything,
including the finish lines. Output goes to stderr (server log), never into
the HTTP response.

## Current state

- `src/server.rs::generate_job` (worker thread): one `model.forward(sess,
  &ids[reuse..])` prefill call (whole uncached prompt at once, no progress
  visibility), then a per-token decode loop. `reuse` = tokens already in the
  session from the prefix cache.
- `template::AnswerStream` tracks `in_think` (private) and `in_tool` (already
  exposed via `pub fn in_tool()`); `push(id)` flips them on the open/close
  control tokens, so the phase is unambiguous right after each push.
- Job exit paths in `generate_job`: stop token, stop string, `max_tokens`,
  prefill `forward` error, mid-generation `forward` error, plus two early
  `reuse_prefix`/prefill-error returns before generation starts.
- `INFERRAM_STATS` is read from the env in `run()`; other `INFERRAM_*` vars
  are read where used (debug/test-only per doc policy - this one is too).

## Design

All changes in `src/server.rs` plus one accessor in `src/template.rs`.

### T1: env knob

```rust
/// INFERRAM_TPS_INTERVAL: status interval in seconds; 0/unset/invalid disables.
fn status_interval() -> Option<f64> {
    std::env::var("INFERRAM_TPS_INTERVAL").ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| *v > 0.0)
}
```

Read once per job at the top of `generate_job` (cheap, no plumbing through
`ServerConfig`/`Job`, and tests can set the env var per process).

### T2: `AnswerStream::in_think()` accessor

```rust
/// True while inside a think block (reasoning phase).
pub fn in_think(&self) -> bool {
    self.in_think
}
```

`in_tool()` already exists. Phase of one generated token, evaluated after
`ans.push(next)`:

```rust
fn phase_of(ans: &template::AnswerStream) -> Phase {
    if ans.in_think() { Phase::Thinking }
    else if ans.in_tool() { Phase::ToolCall }
    else { Phase::Writing }
}
```

Control tokens that carry no text (think open/close, tool tags) count toward
the phase they land in; acceptable and keeps the counter simple.

### T3: `Progress` printer (in `src/server.rs`)

```rust
#[derive(Clone, Copy, PartialEq)]
enum Phase { Reading, Thinking, Writing, ToolCall }

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Phase::Reading => "reading",
            Phase::Thinking => "thinking",
            Phase::Writing => "writing",
            Phase::ToolCall => "tool-call",
        }
    }
}

struct Progress {
    interval: Option<f64>,   // None = disabled
    phase: Phase,
    n: usize,                // tokens in the current phase
    total: usize,            // uncached prompt len (Reading) or max_tokens
    start: std::time::Instant, // current phase start
    last: std::time::Instant,  // last print (periodic + phase-finish)
    finalized: bool,         // current phase's finish line already printed
}

impl Progress {
    fn new(interval: Option<f64>, phase: Phase, total: usize) -> Self { ... }

    /// Periodic line, if the interval elapsed. Silent once the phase is
    /// finalized (e.g. after prefill, while the first decode step runs).
    fn tick(&mut self) {
        if self.interval.is_none() || self.finalized { return; }
        if self.last.elapsed().as_secs_f64() >= self.interval.unwrap() {
            self.print();
            self.last = std::time::Instant::now();
        }
    }

    /// Force the finish line for the current phase (phase finished / job
    /// finished). Idempotent per phase via `finalized`. A phase that produced
    /// no tokens (e.g. the tool-close tag flipping straight to "writing" at
    /// the end of a call) prints nothing.
    fn finish_phase(&mut self) {
        if self.interval.is_some() && !self.finalized {
            if self.n > 0 { self.print(); }
            self.finalized = true;
        }
    }

    fn print(&self) {
        let el = self.start.elapsed().as_secs_f64().max(1e-6);
        let k = self.n as f64 / el;
        eprintln!("{}: {}/{} tokens, {:.1} token/s",
            self.phase.label(), self.n, self.total, k);
    }

    /// Switch phase: prints the outgoing phase (its final line), resets
    /// counters/timers. `total` follows the new phase (max_tokens for
    /// generation phases).
    fn enter(&mut self, phase: Phase, total: usize) {
        if self.interval.is_none() || phase == self.phase { return; }
        // final line of the outgoing phase, unless it was already printed
        // (prefill finish in T4 sets `finalized`, so reading prints once)
        self.finish_phase();
        self.phase = phase;
        self.n = 0;
        self.total = total;
        self.start = std::time::Instant::now();
        self.last = self.start;
        self.finalized = false;
    }
}
```

Disabled (`interval == None`): every method is a no-op except the counters
are never touched - `generate_job` skips the chunked-prefill path entirely
(T4), so behavior is byte-identical to today.

### T4: chunked prefill when enabled

Prefill is one `forward` call today, so there is nothing to report mid-call.
When the status is enabled, forward the uncached prompt in `prefill_batch()`
chunks (the size the backends already use internally, so cost is unchanged)
and update the counter after each chunk:

```rust
let mut prog = Progress::new(interval, Phase::Reading, ids.len() - reuse);
let mut logits = if interval.is_some() {
    let mut last_logits = Vec::new();
    for (i, part) in ids[reuse..].chunks(model.prefill_batch()).enumerate() {
        // periodic line between chunks only; the final chunk must not
        // double-print with the finish_phase() below
        if i > 0 { prog.tick(); }
        out_logits = match model.forward(sess, part) {
            Ok(l) => l,
            Err(e) => { /* existing error path: reset + Out::Failed, no status line */ }
        };
        prog.n += part.len();
    }
    prog.finish_phase();   // "reading: total/total tokens, k token/s"
    out_logits
} else {
    match model.forward(sess, &ids[reuse..]) { ... existing ... }
};
```

The two early error returns before generation (reuse error, prefill error)
print nothing - a failed read is not a finished phase.

### Consequences of chunked prefill (only when the status is enabled)

Both backends already split the prompt into `prefill_batch()`-sized chunks
inside a single `forward` call (cpu: `Model::forward` chunk loop; nvidia:
`forward_chunk` loop with `chunk = self.batch.min(ps.bt)`), so feeding the
same chunk size from outside changes the *work done*, not its shape:

- **Extra output projections**: every `forward` call runs the vocab-sized
  output projection once on its last chunk's hidden state
  (`matvec_q` on cpu, equivalent on nvidia). Chunked mode therefore pays one
  extra projection per chunk (intermediate ones are discarded). For a
  4k-token prompt at `prefill_batch=512` that is 7 extra projections -
  small next to the transformer work, but nonzero. This is the main cost.
- **Per-call overhead**: scratch/pbatch take-put, session bookkeeping and
  cap/vocab validation run per `forward` call instead of once. Negligible.
- **Numerics**: the cpu `forward_chunk` keeps every per-position operation
  (GDN recurrence, PLE conv, QSA selection, attention) in per-token order, so
  state advances identically regardless of chunk boundaries - bit-identical
  to the single-call path. Nvidia re-chunks each call to its internal
  `min(self.batch, ps.bt)`, so passing `prefill_batch()`-sized chunks lands
  on the same boundaries it would have chosen anyway. Prefix-cache recording
  (`prefix_after_forward`) and `save_prompt_checkpoint` are unaffected.
- **Last chunk of size 1** (nvidia): falls back to the per-token path, which
  is exactly what decode uses anyway.
- **Disabled (`INFERRAM_TPS_INTERVAL` unset/0)**: the single-call path is
  kept, so default behavior and performance are untouched.

### T5: generation loop integration

After `ans.push(next)` and before the delta send:

```rust
prog.n += 1;
prog.enter(phase_of(&ans), p.max_tokens);
prog.tick();
```

(`enter` is a no-op while the phase is unchanged; the first generation step
enters Thinking when `start_in_think`, else Writing.)

Final line for the active phase on every normal exit, just before the
`Out::Finished` send:

```rust
prog.finish_phase();
```

And on the mid-generation `forward` error path (partial answer kept): call
`prog.finish_phase()` before `Out::Failed` as well.

Exit-path checklist:

| exit | status line? |
|---|---|
| reuse_prefix error (before prefill) | no |
| prefill forward error | no |
| prefill done (enabled) | yes - reading final |
| stop token / stop string / max_tokens | yes - active phase final |
| mid-generation forward error | yes - active phase final (partial) |
| disabled | nothing anywhere |

## Docs

- `dev/doc/env-vars.md`: new row -
  `| INFERRAM_TPS_INTERVAL=<s> | Print per-phase progress (reading/thinking/writing/tool-call: tokens, rate) to stderr every <s> seconds and at each phase end (serve). 0/unset disables. |`
- `src/server.rs` module header: mention `INFERRAM_TPS_INTERVAL` next to `INFERRAM_STATS`.

## Tests

- Unit: `Phase::label` mapping; `Progress` periodic predicate and format via
  a tiny fake (construct with a pre-elapsed `last`/`start` is not possible
  with `Instant`, so test the pure parts: label, the `enter` phase-equality
  no-op, and the formatted line through a `format_status(phase, n, total, k)`
  helper that `print` delegates to).
- Live smoke (GPU1, nvidia, small prompt + a tools request to hit the
  tool-call phase): start `serve` with `INFERRAM_TPS_INTERVAL=0.2`, send one chat
  request with `tools`, grep the server stderr for `reading:`, `writing:`/
  `tool-call:` lines and a final line per phase; then repeat with
  `INFERRAM_TPS_INTERVAL=0` and assert no such lines. Reuse the existing live-smoke
  pattern (server on a spare port, stopped afterwards).

## Out of scope

- No CLI flag (env-only, per request; matches the debug/test env-var policy).
- No change to `generate` (CLI) output.
- No response-stream/usage changes.