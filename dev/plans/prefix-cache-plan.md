# Prefix cache for the server session

## Goal

Reuse the model state for the common token prefix of consecutive server requests so
agentic chat loops do not re-prefill the whole conversation on every turn.
An agentic client re-sends the growing history each turn: the new prompt contains
almost all of the previous prompt as an exact token prefix, yet the server currently
calls `sess.reset()` before every request and prefills the full history again.
The delay therefore grows with the conversation instead of being proportional to the
new tool result / assistant turn.

Scope: one server session, one conversation at a time (the server already serializes
requests on one worker thread and owns one `BackendSession`). Multiple saved
conversations or branching prefix trees are not implemented in this pass, but the
prefix-cache data and snapshot format stay conversation-local and separable so a
later multi-conversation store can swap/replace them without changing backend
forward or snapshot code (see "Extensibility" below).

## Current state and the state that cannot be truncated

`src/server.rs::generate_job` does `sess.reset()` then `model.forward(sess, &ids)`.
The KV cache is append-only, but the model also carries recurrent state:

Truncatable in place by fixing the position (old data beyond the prefix is ignored
and overwritten as the new suffix is written):

- `kv` K/V f16 caches: indexed by position; attention reads only `[0, pos)`.
- `indexer.keys`: raw keys per position; same reasoning.
- `indexer.blocks`: full pooled blocks `[0, pos / ratio)` are valid; a partial tail
  block is recomputed before use, and a full block that is overwritten while replaying
  a suffix is recomputed when it completes. No explicit clear is needed.

Must be snapshotted and restored (not derivable from position alone):

- `ssm[..].state` and `ssm[..].conv` for every recurrent/GDN layer.
- `ple_hist` (PLE conv history).
- `ple_toks` is reconstructible from the token history (`last ple_ngram - 1` tokens),
  so it does not need snapshot storage.

For Qwen4-35B-A3B the snapshot is one contiguous f32 payload:

```
30 recurrent layers * (ssm_state_elems 524288 + conv 24576) + ple_hist 73728
= 16,539,648 f32 = 66,158,592 bytes = 63.1 MiB
```

A checkpoint stores only this payload plus its position and ring slot metadata.
It does not copy KV/indexer caches and costs no VRAM: snapshot buffers live in host
memory (plain `Vec<f32>` slots allocated when the cache is enabled).

## Design

### 1. Shared prefix-cache module: `src/backend/prefix.rs`

New backend-agnostic module used by both CPU and NVIDIA sessions. `Arch` and
`Backend` traits allow this module to live at `src/backend/prefix.rs`.

```rust
pub const PREFIX_CHECKPOINT_STRIDE: usize = 512;
pub const PREFIX_PROMPT_SLOTS: usize = 4;
pub const PREFIX_ROLLING_SLOTS: usize = 8;

/// Number of f32 values in one recurrent/PLE state snapshot.
/// Layout (same on CPU and NVIDIA):
///   for each recurrent layer in ascending layer order:
///       ssm state [ssm_state_elems], then conv [(ssm_conv_kernel - 1) * ssm_conv_channels]
///   then ple_hist [(ple_conv_kernel - 1) * ple_ngram * hc_dim] (0 without PLE)
pub fn state_elems(a: &Arch) -> usize { ... }

pub fn common_prefix_len(history: &[u32], prompt: &[u32]) -> usize {
    history.iter().zip(prompt).take_while(|(a, b)| a == b).count()
}

pub struct SnapshotSlot {
    pub pos: usize,
    pub used: bool,
    pub data: Vec<f32>,
}

#[derive(Default)]
pub struct PrefixStats {
    pub requests: u64,
    pub reused_tokens: u64,
    pub replayed_tokens: u64,
    pub saved_prompt: u64,
    pub saved_rolling: u64,
    pub restored: u64,
    pub fallback_resets: u64,
}

pub struct PrefixCache {
    pub history: Vec<u32>,       // every token position currently in the session
    pub slots: Vec<SnapshotSlot>,// PREFIX_PROMPT_SLOTS + PREFIX_ROLLING_SLOTS
    prompt_ring: Vec<usize>,     // slot indices, newest last
    rolling_ring: Vec<usize>,    // slot indices, newest last
    last_rolling_pos: usize,
    pub stats: PrefixStats,
}

impl PrefixCache {
    /// Allocate all slots up front (host RAM only), sized from
    /// `state_elems(&arch)`. Returns None if allocation fails.
    pub fn new(state_elems: usize) -> Option<Self>;

    pub fn record_tokens(&mut self, tokens: &[u32]);
    pub fn due_rolling(&self, pos: usize) -> bool {
        pos >= self.last_rolling_pos + PREFIX_CHECKPOINT_STRIDE
    }

    /// Reserve/reuse a ring slot (evicting the oldest entry of that ring), but do
    /// not mark it used until the backend has filled `slot_data_mut(idx)` and
    /// called `commit(idx, pos)`.
    pub fn reserve(&mut self, prompt: bool, pos: usize) -> usize;
    pub fn slot_data_mut(&mut self, idx: usize) -> &mut [f32];
    pub fn commit(&mut self, idx: usize, pos: usize, prompt: bool);

    /// Largest used checkpoint position <= target, preferring a newer position
    /// and (on ties) a prompt checkpoint over a rolling checkpoint.
    pub fn best_le(&self, target: usize) -> Option<(usize, usize)> {
        // returns (slot index, checkpoint position)
    }

    /// Truncate history and record accounting after a restore.
    pub fn rewind_history(&mut self, new_len: usize);
}
```

Unit tests in this module cover `common_prefix_len`, `state_elems` (using the real
`Arch` parsing test data when the artifact is present or synthetic fields), ring
eviction order, `best_le`, and reserve/commit metadata.

### 2. Trait API changes: `src/backend/mod.rs`

Add session-side prefix controls and a backend-side `reuse_prefix`. The backend
method receives `&self` so it can call its own forward path to replay the bounded
suffix after restoring a checkpoint.

```rust
pub trait BackendSession: std::any::Any + Send {
    fn reset(&mut self);

    /// Allocate the host snapshot rings and start recording token history.
    /// Called once by the server worker after `new_session`; the default is a
    /// no-op so CLI paths and tests keep the old behavior and zero overhead.
    fn enable_prefix_cache(&mut self) {}

    /// Save the current position as a prompt-boundary checkpoint (called by the
    /// server immediately after the prompt prefill succeeds). Failures disable
    /// the cache and log; they never fail the request.
    fn save_prompt_checkpoint(&mut self) {}

    /// One line for INFERRAM_STATS, or None without prefix cache.
    fn prefix_stats(&self) -> Option<String> { None }
}

pub trait Backend: Send + Sync {
    // ... existing methods ...

    /// Restore `sess` to the longest prefix of `tokens` already processed in the
    /// session's token history and return its length k (always k < tokens.len(),
    /// so the caller still forwards at least one token to get logits).
    /// Default (no prefix cache): reset and return 0.
    fn reuse_prefix(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<usize> {
        sess.reset();
        Ok(0)
    }
}
```

`reserve`/`commit` split exists because a backend must borrow its own state buffers
and the prefix buffer mutably at the same time; the backend splits its struct
(`let Self { prefix, ssm, ple_hist, .. } = self`) and fills `slot_data_mut` directly.

### 3. Checkpoint policy and restore algorithm

Two small rings in each session's `Option<PrefixCache>` (created by
`enable_prefix_cache`, default disabled):

- **Prompt ring (4 slots):** saved by `save_prompt_checkpoint()` after each prompt
  prefill. This is the exact checkpoint needed by normal agentic append: the old
  chat prompt ends with the assistant generation header, which is also the prefix
  of the newly rendered assistant message, so the next request's common prefix is
  at least the old prompt length.
- **Rolling ring (8 slots):** saved automatically after a forward chunk or decode
  token when `pos - last_rolling_pos >= PREFIX_CHECKPOINT_STRIDE` (512). Covers
  rewinds inside a long prompt or inside previously generated tokens and bounds
  replay to roughly 512 tokens (plus a chunk boundary). Also limits replay when
  clients echo reasoning/content that matches the rendered assistant turn.
- Total host memory at defaults: 12 * 63.1 MiB = ~757 MiB. The rolling ring is
  reused, so memory does not grow with conversation length or context size.

### Extensibility to multiple conversations

The prefix cache is a self-contained value (`PrefixCache`) owning only
conversation-specific data: token history, checkpoint positions and host snapshot
slots. It has no process-global state and the backend forward paths only append to
`session.prefix` and capture/restore the fixed snapshot payload format.

A later multi-conversation server needs only:
- a conversation id/key on the request and a map of saved conversation histories
  and checkpoint metadata (or separate `PrefixCache` values);
- swapping the selected conversation's `PrefixCache` into/out of the single
  `BackendSession` (state is already restored by token position); and
- a conversation-scoped switch around `reuse_prefix`/`forward`/checkpoint spans.

No change to KV/indexer truncation, recurrent snapshot layout, or backend
checkpoint-capture code is needed for that step. Keeping `PrefixCache` independent
of `ServerConfig` and of the worker loop is required so it can be moved or keyed
later.

Checkpoint capture happens only at settled state boundaries:
- CPU: after each `Model::forward_chunk` (or after `forward_token` for a 1-token chunk).
- NVIDIA: after each `prefill::forward_chunk` / `forward_token` in
  `NvidiaBackend::forward`, after the stream work for that chunk/token has completed
  (a checkpoint D2H copy must be ordered after the state updates; synchronize the
  compute stream before/after the snapshot copies).
- `history` is appended only after a forward call/chunk succeeds, so a failed
  forward never leaves history ahead of state. The server resets the session on
  any error (see section 5).

Restore algorithm in the backend's `reuse_prefix` (both backends share the logic
through helper functions in `prefix.rs`):

```rust
fn reuse_prefix(&self, sess: &mut dyn BackendSession, prompt: &[u32]) -> R<usize> {
    let Some(s) = downcast_session_mut(sess) else { return Ok(0); };
    let Some(cache) = s.prefix.as_mut() else {
        sess.reset();
        return Ok(0);
    };
    cache.stats.requests += 1;
    let lcp = common_prefix_len(&cache.history, prompt);
    // leave the last prompt token to forward so the caller always gets logits
    let target = lcp.min(prompt.len().saturating_sub(1));
    if target == 0 {
        reset_state_and_prefix_metadata(s); // clear state/history/rings, keep cache config
        return Ok(0);
    }
    if target == cache.history.len() && target == s.pos {
        // Current state is already exactly at the requested prefix.
        cache.stats.reused_tokens += target as u64;
        return Ok(target);
    }
    let Some((slot, ckpt_pos)) = cache.best_le(target) else {
        cache.stats.fallback_resets += 1;
        reset_state_and_prefix_metadata(s);
        return Ok(0);
    };
    let replay: Vec<u32> = cache.history[ckpt_pos..target].to_vec();
    s.restore_checkpoint(&cache.slots[slot].data)?; // sets s.pos = ckpt_pos,
        // restores ssm/renders ple_hist, rebuilds ple_toks from history[..ckpt_pos]
    cache.rewind_history(ckpt_pos);
    cache.stats.restored += 1;
    if !replay.is_empty() {
        cache.stats.replayed_tokens += replay.len() as u64;
        self.forward(sess, &replay)?; // appends replay to history/checkpoints;
        // returned logits are ignored
    }
    cache.stats.reused_tokens += target as u64;
    Ok(target)
}
```

Notes:
- `replay` is always old history tokens `[ckpt_pos, target)`; by definition they
  equal the new prompt's prefix, so replaying them restores the exact state at
  `target` without touching the new prompt's diverging suffix.
- If no checkpoint is at or before `target`, fall back to a full reset and return
  0; the server forwards the whole prompt. This is correct, just slower.
- `reset()` (and the fallback reset) clears state, `history` and all checkpoint
  metadata, but keeps the prefix-cache allocation/config enabled (so a later
  request can checkpoint again).
- `target == lcp` with `lcp == history.len()` and current state at that position
  is the common case where the previous session's full token sequence is a prefix
  of the new request (for example a completions client that appends to the old
  prompt); it reuses instantly without even reading a snapshot.
- The final prompt token is deliberately re-forwarded (cap `target` to
  `prompt.len() - 1`) because prefix checkpoints do not store logits.

### 4. Backend state capture/restore

#### CPU (`src/backend/cpu/model.rs::Session`)

Add `pub prefix: Option<PrefixCache>` to `Session` (default None). `reset()` clears
state, history and checkpoint metadata but keeps the allocated cache/config enabled.

```rust
fn capture_recurrent_state(&self, out: &mut [f32]) {
    let mut o = 0;
    for l in &self.ssm {
        out[o..o + l.state.len()].copy_from_slice(&l.state);
        o += l.state.len();
        out[o..o + l.conv.len()].copy_from_slice(&l.conv);
        o += l.conv.len();
    }
    out[o..o + self.ple_hist.len()].copy_from_slice(&self.ple_hist);
    o += self.ple_hist.len();
    debug_assert_eq!(o, out.len());
}

fn restore_recurrent_state(&mut self, src: &[f32]) {
    // reverse of capture into state/conv/ple_hist
}
```

- `restore_checkpoint` copies `src` back, sets `pos = ckpt_pos`, and rebuilds
  `ple_toks` from `history[max(0, pos - (n_ngram - 1))..pos]`. KV and indexer
  caches are untouched (truncated logically by `pos`).
- `Model::forward` chunk loop: after each `forward_chunk` succeeds, append that
  chunk's tokens to `history`; if `cache.due_rolling(pos)`, snapshot into a
  rolling slot via `capture_recurrent_state`.
- `enable_prefix_cache` allocates `PrefixCache::new(&arch)` (on None log and stay
  disabled); `save_prompt_checkpoint` always snapshots into the prompt ring if
  enabled; `prefix_stats` formats the shared stats.

#### NVIDIA (`src/backend/nvidia/session.rs` and `mod.rs`/`forward.rs`/`prefill.rs`)

Add `pub prefix: Option<PrefixCache>` to `NvSession`.

- Capture snapshot:
  1. `gpu.stream.synchronize()` (ensure all state kernels for the position are done).
  2. Copy each `sess.ssm` state/conv `DeviceBuffer<f32>` and `sess.ple_hist` into
     the reserved host slot with synchronous D2H copies
     (`cuda_core::memory::memcpy_dtoh_sync` into the f32 slice; equivalent to the
     same copy order as the CPU layout).
- Restore snapshot:
  1. Copy the f32 slice back into each device buffer with synchronous H2D copies
     (`memcpy_htod_sync`, or async on the compute stream followed by
     `stream.synchronize()`).
  2. Set `pos = ckpt_pos`; rebuild `ple_toks` from `history`; leave kv/indexer
     untouched.
- `NvidiaBackend::forward` (in `src/backend/nvidia/mod.rs`) is the single place
  both paths advance state:
  - batched prefill loop: after each successful `prefill::forward_chunk`, append
    that chunk's tokens to history and call `maybe_rolling_checkpoint(sess)`;
  - decode loop: after each successful `fwd.forward_token`, append `[tok]` and
    call `maybe_rolling_checkpoint(sess)`.
  - `NvidiaBackend::reuse_prefix` downcasts to `NvSession`, does the shared
    selection/restore, and replays the bounded suffix by calling its own
    `forward` (or the internal equivalent) on `replay`.
- Graphs: dense and segment decode graphs read `pos`/`tok` from the device
  `state` buffer and are state-driven; keep them across rewind. Verify by testing
  rewind into the dense regime, across the 2051-cell select boundary, and back to
  an earlier position with graphs enabled. If any captured kernel has a baked
  position, drop the cached graphs on restore (`dense_graph = None;
  segment_graphs.clear();`), but do not clear them on ordinary reset.
- QSA/indexer: after a rewind to `L` not a multiple of ratio, stale full-block
  rows beyond `L/ratio` and the stale partial tail row are overwritten when the
  suffix completes/recomputes them. No extra clearing is required; the validation
  tests explicitly cover non-multiple-of-4 rewinds with a changed suffix.
- Expert cache/routing profile: expert residency is independent of token position
  and stays valid. `NvWeights` token sequence numbers stay monotonic across
  rewinds (the device log/doorbell protocol only requires monotonic `seq`), so no
  reset is needed. Routing-profile counters may double-count replayed tokens; they
  are heuristic only and need no rollback.

### 5. Server integration: `src/server.rs`

Worker startup:

```rust
let mut sess = match model.new_session(cfg.ctx) { ... };
if std::env::var("INFERRAM_PREFIX_CACHE").ok().as_deref() != Some("0") {
    sess.enable_prefix_cache();
}
```

`generate_job` prompt prefill (replacing `sess.reset()`):

```rust
let reuse = match model.reuse_prefix(sess, &ids) {
    Ok(k) => k,
    Err(e) => {
        sess.reset();
        let _ = out.send(Out::Failed { message: e.to_string(), /* ... */ });
        return;
    }
};
let mut logits = match model.forward(sess, &ids[reuse..]) {
    Ok(l) => l,
    Err(e) => {
        sess.reset();
        let _ = out.send(Out::Failed { /* ... */ });
        return;
    }
};
sess.save_prompt_checkpoint();
```

- Any decode-step `model.forward` error keeps the existing partial-answer
  behavior but also calls `sess.reset()` before returning, so the next request
  never reuses a partially advanced/inconsistent session.
- In the worker `catch_unwind` panic handler, call `sess.reset()` after reporting
  the panic. This preserves the old "next job resets it" safety guarantee.
- If `reuse_prefix` returns 0 (prefix cache disabled, no match, no usable
  checkpoint, or fallback reset), forward the full prompt as before.
- `INFERRAM_STATS=1` prints `sess.prefix_stats()` after each request, for example:
  `prefix: reused 12345 / 12600 prompt tokens (98.0%) | replayed 0 | checkpoints 3 prompt / 2 rolling | restores 1 | fallbacks 0`.
- Add `INFERRAM_PREFIX_CACHE=0` to disable the feature (old behavior and zero
  snapshot memory), useful for A/B tests and debugging.

## Validation and performance checks

All tests must stay within the project's ~5 minute budget; long real-model tests
are opt-in by environment variable like the existing `INFERRAM_*` tests.

1. **Unit tests (`src/backend/prefix.rs`)**: LCP, ring eviction and metadata,
   `best_le` preference, reserve/commit, history truncation, `state_elems` matches
   the real arch layout if artifacts are present.
2. **CPU real-model test (`tests/prefix_cache.rs`, gated `INFERRAM_RUN_FORWARD=1`)**:
   - load the model, enable prefix cache, forward prompt `P`, save prompt
     checkpoint; forward generated tokens `G`;
   - compare against a fresh session forwarding the whole new sequence `P + Q`
     (where `P` is a prefix, `Q` differs from `G`):
     assert `reuse_prefix` returns at least `|P|`, the suffix forward produces
     bit-identical logits on CPU, and `sess.pos` matches;
   - add a case where the match diverges inside `G` and inside a position not
     divisible by the QSA ratio (for example +1/+2/+3 tokens after a block
     boundary) and a case where no checkpoint is at/before the match (forces the
     fallback reset).
3. **NVIDIA tests**:
   - fast dense-path test in `tests/nvidia_forward.rs` (gated
     `INFERRAM_NVIDIA_TEST=1`): short prompt, enable prefix cache, verify
     reusing after a prompt checkpoint, reusing after a rolling checkpoint, and
     comparing logits/greedy argmax to a fresh session; also exercise a rewind
     with graphs enabled and verify graph launches continue.
   - opt-in long-context test (`INFERRAM_LONG_PREFIX=1`, ~2100-token sequence,
     one model load): crosses the 2051-cell QSA select boundary, rewinds to a
     non-multiple-of-4 prefix with a changed suffix, and checks greedy tokens
     against a fresh session (use the existing prefill tolerance/greedy gate).
   - run the existing `nvidia_forward`, `nvidia_prefill`, `nvidia_kernels`
     suites (serialized on one GPU) to confirm no regression in decode/prefill
     state handling.
4. **Server smoke / live A/B on GPU1**:
   - start `HOST=127.0.0.1 PORT=18080 scripts/run.sh --backend nvidia --ctx 131072`
     with `INFERRAM_STATS=1`;
   - send a chat request with `tools`, echo the returned assistant/tool turn plus
     a tool result in a second request; verify the stats line reports the prefix
     reuse (about the previous prompt length) and the second prompt prefill time
     drops from a full-history prefill;
   - run the same two requests with `INFERRAM_PREFIX_CACHE=0` and confirm greedy
     output (and streaming/tool_calls shaping) matches for a short generation;
   - verify the first request has zero checkpoint restore cost and that an
     unrelated follow-up conversation resets cleanly.
5. **Checks**: `cargo fmt --check`, `cargo clippy --all-targets` both feature
   sets, existing lib tests, and short parity goldens unchanged (CLI does not
   enable the server prefix cache; server behavior with `INFERRAM_PREFIX_CACHE=0`
   must be identical to today).

Expected result: agentic requests reuse the previous prompt prefix (including
all cached KV/indexer rows) and prefill only the new tool result / assistant
delta; the restore cost is one host copy of ~63 MiB (~2 ms on GPU0, ~10-20 ms on
GPU1) plus at most ~512 replay tokens when a rolling checkpoint is needed.

## Decisions

- Single-session prefix reuse is sufficient for this pass; `PrefixCache` stays
  self-contained and swappable so multi-conversation support can be added later
  without changing the backend snapshot/forward design.
- Recurrent snapshot payload stays full f32 for exact restoration; no f16
  compression in this pass.
- Host RAM cost defaults to ~757 MiB (4 prompt + 8 rolling snapshots), confirmed
  acceptable. Constants live in `src/backend/prefix.rs`; make them easy to tune.
- Always leave at least one prompt token to forward so logits are produced
  normally; do not cache logits.
- Prefix cache is enabled only by the server worker (not CLI `generate`/`forward`),
  and `INFERRAM_PREFIX_CACHE=0` restores the old reset-per-request behavior.
