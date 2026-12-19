# Decode CUDA graphs (P10e)

## Goal and scope

Replace the ~1,670 per-kernel launches of one dense decode token with one captured
CUDA graph per session. Prefill stays on the batched eager path. Long-context
decode (`n_cached > dense_limit`) stays on the existing eager path in this phase:
the host QSA cell selection is an eager point, so those tokens continue to work
exactly as today. A later phase can cut that path into segment graphs using the
same primitives.

Current warm decode baseline on this machine (2026-12-19, HEAD `416c4a8`, 250 greedy
tokens, `/tmp/prof.bin`):

| | GPU0 RTX 5070 Ti | GPU1 RTX 4060 Ti |
| --- | --- | --- |
| wall | 10.2 ms/token (98.3 tok/s) | 27.4 ms/token (36.6 tok/s) |
| host issue | 6.87 ms | 17.85 ms |
| host wait | 2.65 ms | 7.96 ms |
| Strata decode | 6.9 ms (143.9 tok/s) | 18.0 ms (55.4 tok/s) |

Host issue/backpressure is a large part of both gaps. Graph replay replaces the
per-kernel launch loop (and its LOOKAHEAD service interleaving) with one
`cuGraphLaunch`; demand-miss service still runs in `wait_token` exactly as it does
now while the graph's `moe_wait` nodes spin.

Everything a graph touches must have a constant address for the life of the
session. The P10c device slot table, P10d device-side `moe_wait`, non-default
compute stream, and per-session `Scratch` already satisfy that. The remaining
dynamic values inside a token are the token id, position, sequence number, and
log head base; moving those to a device-resident state buffer is the main change.

## 1. Device state buffer

Add to `Scratch` (`src/backend/nvidia/forward.rs`):

```rust
pub const DS_TOK: usize = 0;
pub const DS_POS: usize = 1;
pub const DS_SEQ: usize = 2;
pub const DS_HEAD_BASE: usize = 3;
pub const DS_WORDS: usize = 8;

pub struct Scratch {
    // ...
    state: DeviceBuffer<u32>,              // zeroed(8)
    state_pinned: PinnedHostBuffer<u32>,   // zeroed(8)
    emb_host: PinnedHostBuffer<f32>,       // replaces Vec<f32>, sized a.ple_embd
}
```

`emb_host` must become pinned because both the eager and graph paths copy it
asynchronously to `scratch.emb`. `state_pinned` is written on the host and copied
to `state` with one 32-byte async H2D on the compute stream before every token
(eager or graph). No device buffer allocation or free happens per token.

At the start of every token, after `weights.begin_token()` has produced `seq` and
`token_head_base()` is known:

```rust
let st = s.state_pinned.as_mut_slice();
st[DS_TOK] = tok;
st[DS_POS] = sess.pos as u32;
st[DS_SEQ] = seq;
st[DS_HEAD_BASE] = weights.token_head_base();
unsafe {
    cuda_core::memory::memcpy_htod_async(
        s.state.cu_deviceptr(),
        s.state_pinned.as_ptr() as *const _,
        DS_WORDS * 4,
        gpu.stream.cu_stream(),
    )
}
.map_err(|e| ModelError(format!("state h2d: {e:?}")))?;
```

The H2D is stream-ordered before the following kernels or graph launch, so no
event is needed.

## 2. Kernels that read state

These kernels are decode-only (prefill uses the separate `*_batch` kernels and
`head_logits_from_row`). Change their signatures to take `state: &[u32]` and read
the value from it; update their launchers and every test/bench call site.

| Kernel (`nv-kernels/src/lib.rs`) | Change |
| --- | --- |
| `q5k_dequant_row` | drop `row_off_blocks`; guard `row = state[DS_TOK] * n_blocks` against `w.len() / 176`; otherwise unchanged |
| `qk_prep` | drop `pos`; `pos = state[DS_POS]`; arithmetic unchanged |
| `kv_append` | drop `pos`; `pos = state[DS_POS]`; guard `pos < kv_k.len() / (n_kv * head_dim)` |
| `rope` | drop `pos`; `pos = state[DS_POS]` |
| `attend_dense` | keep `cells` and `n_cells`; when `cells.len() == 0` use `n_cells = state[DS_POS] + 1`; guard `n_cells <= MAX_CELLS` and against `kv_k`/`kv_v` length; selected path still uses the passed `n_cells` |
| `moe_router_topk` | drop `head_value`; compute `head = state[DS_HEAD_BASE] + layer + 1`; everything else unchanged |

`mark_done` stays scalar: it is launched eagerly after the graph, not captured.
`indexer_pool` and `indexer_score` keep their current signatures: `indexer_pool`
is shared with batched prefill and the eager select path.

Add two small decode kernels:

```rust
/// Copy this position's raw indexer key into the session cache without a
/// position-dependent device pointer in the launch arguments.
#[kernel]
pub fn indexer_key_store_state(
    keys: &mut [f32], idx_k: &[f32], state: &[u32], dim: u32,
) {
    let pos = state[DS_POS] as usize;
    let d = dim as usize;
    if d == 0 || pos >= keys.len() / d { return; }
    let tid = thread::index_1d().get();
    if tid < d { keys[pos * d + tid] = idx_k[tid]; }
}

/// State-guarded indexer block pooling. `tail == 0` pools the block that
/// completes at `n = pos + 1`; `tail != 0` pools the partial tail block once
/// selection is active (`n > width`). Both are no-ops when their condition does
/// not hold. Arithmetic is identical to `indexer_pool`.
#[kernel]
pub fn indexer_pool_state(
    keys: &[f32], k_norm: &[f32], blocks: &mut [f32], state: &[u32],
    ratio: u32, width: u32, tail: u32, dim: u32,
    eps: f32, theta_scale: f32, n_rot: u32,
) {
    let n = state[DS_POS] + 1;
    if ratio == 0 { return; }
    let (blk, start, end) = if tail == 0 {
        if !n.is_multiple_of(ratio) { return; }
        let blk = (n / ratio - 1) as usize;
        let start = blk * ratio as usize;
        (blk, start, start + ratio as usize)
    } else {
        if n <= width || n.is_multiple_of(ratio) { return; }
        let blk = (n / ratio) as usize;
        let start = blk * ratio as usize;
        (blk, start, n as usize)
    };
    let d = dim as usize;
    if d == 0 || end > keys.len() / d || (blk + 1) * d > blocks.len() { return; }
    // same 256-thread body as indexer_pool into blocks[blk*d..(blk+1)*d],
    // rope_pos = start; call a shared #[device] helper if the compiler allows
    // SharedArray in it, otherwise duplicate the ~35-line body here.
}
```

`indexer_pool_state` with `tail == 0` is launched unconditionally once per QSA
layer in the dense graph (one tiny block; returns immediately when the position
does not complete a block). The `tail` mode and `width` argument are already in
this signature so the later QSA-segment follow-up only adds launches, not kernel
changes. The eager dense path may keep the existing conditional `indexer_pool`
launch to avoid adding no-op launches there.

Rebuild the checked-in PTX after the kernel changes:

```sh
PATH=/usr/local/cuda-13.2/bin:$PATH CUDA_TOOLKIT_PATH=/usr/local/cuda-13.2 \
  scripts/build-nv-kernels.sh sm_89
```

## 3. PLE split and core refactor

`ple_step` does both host and device work. Split it in
`src/backend/nvidia/forward.rs`:

- `ple_host_prepare(a, w, s, sess, tok)`: compute `ple_rows_hash`, call
  `w.ple_rows(&rows, &mut s.emb_host)`, then push `tok` into `sess.ple_toks`
  (same ring update as today).
- `ple_kernels(gpu, k, w, s)`: the existing `memcpy_htod_async(emb <- emb_host)`
  followed by the PLE probability kernels (`bf16_gemv`, norms, `ple_gate`,
  `ple_conv`). Uses pinned `emb_host`.

The eager path calls `ple_host_prepare` then `ple_kernels` at the PLE layer. The
graph path calls `ple_host_prepare` before graph launch and the captured graph
contains only `ple_kernels`; the `emb` H2D is enqueued on the compute stream
before `cuGraphLaunch` in both paths.

Refactor `forward_token` so the layer sequence can be enqueued by two entry
points: the existing eager orchestration (`LOOKAHEAD`, `service`, QSA select) and
a capture pass. Add a `StepMode { Eager, CaptureDense }` parameter to the layer
loop / `attn_step`. Under `Eager`, `attn_step` keeps the current conditional
`indexer_pool` and the QSA `select` branch (with the state-aware kernels for
`qk_prep`/`kv_append`/`rope`/`attend_dense`). Under `CaptureDense`,
`attn_step` uses `indexer_key_store_state` and always launches
`indexer_pool_state` with `tail = 0`; hitting the `select` branch is an error
(capture only runs when `pos + 1 <= dense_limit`). The graph capture pass must
enqueue only device work: no `begin_token`, no state/emb H2Ds, no PLE host work,
no `service`, no `LOOKAHEAD`, no `wait_event`, no logits/status D2H, no
`mark_done`. Capture only runs when `pos + 1 <= dense_limit`, so the host-side
`select` branch is never captured.

`dense_limit(arch)` is the minimum over full-attention layers of
`indexer_top_k + ratio - 1` when `ratio > 0`, else `MAX_DENSE_CELLS`; for this
model it is 2051. `pos + 1 <= dense_limit` uses the graph path; larger positions
use the existing eager token path. The eager select path also writes the state
buffer before its kernels so the state-aware `qk_prep`/`kv_append`/`rope`/
`attend_dense` work unchanged there.

## 4. Graph object and capture

New file `src/backend/nvidia/graph.rs` (add `#[cfg(feature = "nvidia")] pub mod
graph;` in `mod.rs` without disturbing the attribute on the next module):

```rust
pub struct TokenGraph {
    ctx: Arc<CudaContext>,
    stream: Arc<Stream>,
    exec: cuda_bindings::CUgraphExec,
}

impl TokenGraph {
    pub fn capture(gpu: &Gpu, build: impl FnOnce() -> R<()>) -> R<Self> {
        let cs = gpu.stream.cu_stream();
        let r = unsafe {
            cuda_bindings::cuStreamBeginCapture_v2(
                cs,
                cuda_bindings::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        if r != cuda_bindings::cudaError_enum_CUDA_SUCCESS {
            return Err(ModelError(format!("graph begin capture: {r}")));
        }
        let build_r = build();
        let mut graph: cuda_bindings::CUgraph = std::ptr::null_mut();
        let end_r = unsafe { cuda_bindings::cuStreamEndCapture(cs, &mut graph) };
        if end_r != cuda_bindings::cudaError_enum_CUDA_SUCCESS {
            if !graph.is_null() {
                unsafe { cuda_bindings::cuGraphDestroy(graph) };
            }
            return Err(ModelError(format!(
                "graph end capture: {end_r} (build: {:?})", build_r.err()
            )));
        }
        if let Err(e) = build_r {
            unsafe { cuda_bindings::cuGraphDestroy(graph) };
            return Err(e);
        }
        let mut exec: cuda_bindings::CUgraphExec = std::ptr::null_mut();
        let ri = unsafe { cuda_bindings::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        if ri != cuda_bindings::cudaError_enum_CUDA_SUCCESS {
            unsafe { cuda_bindings::cuGraphDestroy(graph) };
            return Err(ModelError(format!("graph instantiate: {ri}")));
        }
        // instantiated exec owns the nodes; the graph handle is no longer needed
        unsafe { cuda_bindings::cuGraphDestroy(graph) };
        let ru = unsafe { cuda_bindings::cuGraphUpload(exec, cs) };
        if ru != cuda_bindings::cudaError_enum_CUDA_SUCCESS {
            unsafe { cuda_bindings::cuGraphExecDestroy(exec) };
            return Err(ModelError(format!("graph upload: {ru}")));
        }
        Ok(TokenGraph { ctx: gpu.ctx.clone(), stream: gpu.stream.clone(), exec })
    }
    pub fn launch(&self, cs: cuda_bindings::CUstream) -> R<()> { /* cuGraphLaunch */ }
}
impl Drop for TokenGraph {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let _ = self.stream.synchronize(); // never destroy an executing graph
        unsafe { cuda_bindings::cuGraphExecDestroy(self.exec) };
    }
}
```

`TokenGraph` lives in `NvSession` (`dense_graph: Option<TokenGraph>`,
`segment_graphs: Vec<TokenGraph>`, `graph_disabled: bool`) because captured nodes
reference that session's KV/SSM/indexer/`Scratch` addresses. The dense graph is
one graph covering layers `0..n_layer`; capture is expressed as a layer-body
enqueue helper (`enqueue_token_body` for dense, `enqueue_segment_body` for the
select regime) so both paths share the same step helpers without a new graph
abstraction. Both fields are destroyed before the session's device buffers.
`NvSession::reset` memsets the same buffers and keeps the graphs valid.
Implement an explicit `Drop for NvSession` that drops all graphs before the
session's device buffers (do not rely on field declaration order).

Capture trigger in the token path:

1. If `INFERRAM_NVIDIA_GRAPH` is set to `0`, or `sess.graph_disabled`, or
   `sess.pos + 1 > dense_limit`, run the eager path (the segment follow-up below
   replaces only the `pos + 1 > dense_limit` branch).
2. If `sess.graphs` is empty, synchronize the compute stream, then capture the
   dense range `0..n_layer` plus `hc_mix_final` and the output `q8_gemv` into
   `scratch.logits` (token id/position values are irrelevant during capture; use
   the current `pos` to assert the dense branch). Logits/status D2H and
   `mark_done` stay outside the graph (section 5). On capture error: print one
   warning, set `sess.graph_disabled = true`, and run the eager path for this
   token. Capture failure must never leave the stream in capture mode (handled by
   `TokenGraph::capture`).
3. Store the vector and increment a `graph_launches` counter in `NvWeights` for
   stats/tests.

The copy stream is intentionally not captured: upload workers continue to run
independently on `gpu.copy_stream`. Nothing in the dense capture path waits on a
copy-stream event, so no cross-stream capture is involved. No `DeviceBuffer`
alloc/free and no `Drop` reaching cuda-core allocation happens during capture or
replay.

## 5. Replay path

In `forward_token`, when using the graph (`pos + 1 <= dense_limit`, enabled,
captured):

1. Validate `tok < vocab` and `sess.pos < sess.cap` as today.
2. `let seq = weights.begin_token();` reset the log/pins/stop flag; `seq` and
   `weights.token_head_base()` are now known.
3. `ple_host_prepare(...)` on the host, then write `state_pinned` (`tok`, `pos`,
   `seq`, `head_base`) and issue the state H2D and `emb` H2D on the compute
   stream.
4. Launch the one-element dense vector: `sess.graphs[0].launch(gpu.stream.cu_stream())`
   (the segment follow-up loops over this vector with host boundary work).
5. Enqueue the tail eagerly, outside the graph: logits D2H to
   `weights.logits_pinned`, status D2H to `weights.status_pinned`,
   `kernels.mark_done(gpu, weights.shared_done(), seq)`.
6. `weights.wait_token(seq)` runs the existing service loop: it drains the router
   log, posts demand uploads, publishes finished prefills; `moe_wait` nodes inside
   the graph spin on the doorbells. No LOOKAHEAD loop is needed because the host
   is not inside per-kernel launches; a graph launch returns before the device
   executes the nodes.
7. Increment `sess.pos`, check `wait_status` exactly as the eager path does
   (including `INFERRAM_NVIDIA_NOWAIT`), copy logits from pinned staging, call
   `profile_end_token`, return.

Stats: keep `t_issue` around host prep + H2D enqueue + graph launch, `t_wait`
around `wait_token`, `t_total` around the whole token; add `graph tokens: N` to
the `INFERRAM_STATS` decode lines so tests and benchmarks can prove the path ran.

## 6. Eager path compatibility

Keep the existing `forward_token` orchestration as `forward_token_eager` and use
it for:

- `INFERRAM_NVIDIA_GRAPH=0` and capture failures;
- `sess.pos + 1 > dense_limit` (long-context QSA selection);
- `--prefill-batch 1`/any single-token path only if graph is disabled.

In the eager path, after `begin_token` write the state buffer and issue its H2D
before the first kernel; use the split `ple_host_prepare`/`ple_kernels`; keep the
LOOKAHEAD loop and `service` calls. QSA selection still calls `wait_event`
(which services the cache) and uses `indexer_pool` with host-computed args.
Numerics must be unchanged in both paths: the graph contains the same kernel
sequence with the same arguments/order, only the scalar tok/pos/head-base values
come from `state`.

## 7. Follow-up phase: QSA select-regime segment graphs (implemented)

Once the dense graph and the state-aware kernels pass their gates, enabling
segment graphs for the QSA select regime (`pos + 1 > dense_limit`) is additive.
The pieces the first implementation deliberately provides are: the device state
buffer, state-aware `qk_prep`/`kv_append`/`rope`/`attend_dense`/router, the
`indexer_key_store_state` and `indexer_pool_state` kernels (both block and tail
modes), `TokenGraph` stored as a vector, and a layer-range capture helper.

For this artifact every attention layer with `ratio > 0` has the same selection
width (2051), so there is one dense/select threshold; if an artifact ever has
different widths, disable graphs and use the eager path (assert or check in
`NvWeights::load`). The follow-up adds:

1. `indexer_score_state(blocks, q_idx, scores, state, ratio, n_heads, dim)`:
   compute `nb = (state[DS_POS] + 1).div_ceil(ratio)` and skip threads `t >= nb`;
   launcher launches a fixed grid of `score_slots.div_ceil(256)` blocks. Keep the
   existing `indexer_score` for prefill/eager.
2. Capture one graph per segment on the first select-regime token, after a
   compute-stream sync. Segment `i` is captured with `capture_layers(start,
   end, BoundaryAtQsa)`: it starts at the previous boundary and ends after the
   next QSA layer's indexer chain, q/k/v projections, `qk_prep` and `kv_append`
   (including the QSA layer's `bf16_gemv` q_proj, `rms_norm`, state `rope`,
   `indexer_pool_state(tail=0)` and `(tail=1)`, `indexer_score_state`). The final
   segment starts after the last selection and ends with `hc_mix_final` + output
   `q8_gemv` into `scratch.logits`.
3. Select-regime replay per token:
   - Launch segment 0 (state/emb H2Ds first as in section 5).
   - For each QSA boundary: `memcpy_dtoh_async` the `nb_blocks * 4` score bytes
     into `scratch.scores_pinned` (host knows `nb_blocks`), `scores_event.record`
     on the compute stream, `weights.wait_event(&scores_event)` (this services
     the expert cache while the GPU finishes the segment), run the existing host
     `qsa_select::cells_from_blocks` + pinned copy, enqueue the cells H2D
     (`width * 4` bytes, fixed per layer), then launch the next segment graph.
   - After the last segment enqueue logits/status D2H, `mark_done` and
     `wait_token` exactly as in section 5.

The segment kernel nodes stay graph-only: score D2H, cells H2D and event records
are eager stream operations between graph launches (same-stream FIFO ordering),
so no memcpy node has to be captured and the dynamic score-copy length is known
on the host. Each segment's captured graph has fixed node args; cells are read
from the same fixed `scratch.cells` buffer that the host rewrites. `wait_event`
and `wait_token` keep the decode thread servicing misses; there is no gap where
the device can spin in `moe_wait` while the host is not serving.

Gates specific to the follow-up: existing `qsa_crossover_matches_cpu` (graph ->
segment transition at 2051) token-exact, parity on both cards with
`INFERRAM_NVIDIA_GRAPH=1`, and a same-session A/B against `INFERRAM_NVIDIA_GRAPH=0`
on a >2051-token decode. Segment launch count is 11 per token for this model,
versus ~1670 kernel launches today.

Implemented in the follow-up commit: `indexer_score_state` added and PTX
regenerated; `capture_select_graphs` captures one graph per layer range in
`NvSession.segment_graphs`; `forward_token_segmented` launches them in sequence
with eager score D2H + event wait (which services expert uploads), the existing
host `qsa_select`, cells H2D, then the next graph. New fast test
`nvidia_forward::segment_graphs_match_eager_at_crossover` forces two sessions to
pos 2051 (one eager, one graph) and checks four tokens across all block/tail
residues: bit-exact logits (`max|dlogit| 0.000e0`) on both cards. Measured
A/B on a 2060-token prompt + 32 decode tokens (warm profile):
GPU0 74.4/77.1 -> 77.9/77.2 tok/s (neutral to slightly faster);
GPU1 45.9/46.0 -> 47.4/47.5 tok/s (+3.1%). The select regime remains bound by
the 10 host QSA waits/synchronization per token; the segment boundary after
projections keeps the code simple and parity-safe, but a 3-segment split that
launches projections before waiting for scores would recover the overlap the
eager path gets.

## 8. Tests and gates

Kernel/unit:
- Update every call site of `q5k_dequant_row`, `qk_prep`, `kv_append`, `rope`,
  `attend_dense`, `moe_router_topk` in `tests/nvidia_kernels.rs` and
  `tests/nvidia_bench.rs` to pass a state `DeviceBuffer` populated with the same
  tok/pos/head-base values they used as scalars.
- Add a test for `indexer_pool_state`: no-op when `(pos + 1) % ratio != 0`, block
  mode bit-equal to `indexer_pool` on completed blocks, and tail-mode no-op
  before `width` / active past `width`; add a test for `indexer_key_store_state`
  at two positions.
- Existing `graph_capture_replays_bit_exact` stays; add a test in
  `tests/nvidia_kernels.rs` that captures a multi-kernel sequence including
  `moe_router_topk` with the state buffer and verifies replay reads updated
  state values.

Integration:
- `tests/nvidia_forward.rs`: `forward_matches_cpu` (8-step lockstep) and
  `tiny_cache_lockstep_matches_cpu` (cap 12, demand misses and evictions inside a
  token) must pass with the graph path active; assert `graph_launches > 0` after
  the run via `nv.weights()`/counter so the test cannot silently fall back to
  eager. Run the same tests with `INFERRAM_NVIDIA_GRAPH=0` as the eager control.
- `tests/nvidia_prefill.rs`: existing batched-vs-per-token test must pass; it
  exercises capture after a batched prefill.
- `tests/nvidia_load.rs` and `tests/nvidia_kernels.rs` as before.
- `BACKEND=nvidia scripts/parity.sh` token-exact on GPU0 and GPU1 with
  `INFERRAM_NVIDIA_GRAPH=1` (default) and with `INFERRAM_NVIDIA_GRAPH=0`.
- Long-context transition: existing opt-in crossover test
  (`INFERRAM_NVIDIA_CROSSOVER=1`, ~5 min) must show token-exact agreement across
  the 2051-cell boundary, proving graph dense -> eager select handoff.

Build/bench gates:
- `cargo fmt`; `cargo clippy --all-targets -- -D warnings` and
  `--features nvidia`; `cargo test --release --lib`; rebuild PTX with the
  command in section 2 and commit the artifact.
- Same-session alternating A/B (3 runs per arm, alternating `INFERRAM_NVIDIA_GRAPH=0`
  and `1`), GPU0 and GPU1, 250 greedy tokens on the natural prompt with
  `/tmp/prof.bin`, plus `scripts/util.sh` util/memory util. Report absolute
  numbers separately from the ratio. Target: no regression in eager, and graph
  path reduces host issue substantially (baseline 6.87 ms GPU0 / 17.85 ms GPU1),
  narrowing the Strata gap (~10.2 -> <8 ms GPU0, ~27.4 -> <22 ms GPU1 expected;
  only measured values are quoted in the commit).
- Keep the plan and implementation in the same commit; do not update this plan
  after that commit except for explicit fixes.

## 9. Risks and mitigations

- **Capture with pending work**: synchronize the compute stream before
  `cuStreamBeginCapture_v2`; capture only on `gpu.stream`; never call `service` or
  a blocking host path during capture.
- **Dynamic indices under unchecked indexing**: state-derived positions cannot
  be validated by host launchers; add explicit kernel guards as listed in
  section 2 (and run `compute-sanitizer --tool memcheck` on `nvidia_kernels`).
- **Host-visible buffer lifetime**: `state_pinned`/`emb_host` are written before
  H2D and not modified again until `wait_token` returns; session `Drop`
  synchronizes the stream before destroying the graph and freeing buffers.
- **moe_wait inside a graph**: the graph returns control immediately; the host
  enters `wait_token` and services the log. `stop_token()` writes mapped host
  memory and still releases a spinning `moe_wait`; budget expiry still sets
  status 0 and fails the token. `INFERRAM_NVIDIA_NOWAIT` skips those nodes at
  capture time (the env value is fixed for the process).
- **Long context / QSA**: graph is used only while `pos + 1 <= dense_limit`; the
  eager path remains the correctness fallback and the crossover test covers the
  handoff.
