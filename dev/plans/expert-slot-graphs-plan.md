# P10: stop deciding residency inside the layer (slot table, device-side wait, graphs)

## Why (rewritten after P10a measured it - my first version of this section was wrong)

P10a added `scripts/util.sh` (100 ms `nvidia-smi` sampling restricted to the decode
window) and per-token host-phase timers, and the result **refutes the premise this
plan was written from**. An earlier reading of "~60% utilised, so ~40% idle" came from
1 Hz sampling over the whole process, which included model load and the prompt pass;
at 100 ms over the decode window the cards are:

| steady decode, warm profile | GPU0 (5070 Ti) | GPU1 (4060 Ti) |
|---|---|---|
| wall per token | 23.0 ms (43.2 tok/s) | 40.4 ms (24.8 tok/s) |
| gpu util mean / median / p90 | **91.3 / 92 / 94%** | **96.8 / 96 / 99%** |
| memory util | 30.5% | 35.7% |
| power / SM clock | 153 W / 2866 MHz | 90 W / 2778 MHz |
| host: sel sync (waiting on the GPU) | 16.09 ms | 34.65 ms |
| host: logits fetch | 1.73 ms | 3.85 ms |
| host: upload wait | 2.56 ms | 3.25 ms |
| host: launch + issue remainder | 2.59 ms | 2.72 ms |

So decode is **GPU-bound, not host-bound**: idle is only ~2 ms/token on GPU0 and
~1.2 ms on GPU1, and the large `sel sync` figure is healthy backpressure (the host
has run ahead of the device and is waiting for it), not a stall to remove. `launch +
issue ~2.6 ms/token` is what CUDA graphs could reclaim at most.

What the numbers *do* show is a **kernel efficiency gap**: the device is busy 91-97%
of the time while its memory subsystem runs at 30-36%. GPU0 spends ~21 ms/token in
kernels against a ~5 ms bandwidth roofline (2.2 GB/token at 448 GB/s); the busy time is
absorbing memory *latency*, not moving bytes. lm_head is the counter-example that
proves it is fixable: after P8 it runs at 256 GB/s, 89% of GPU1's bandwidth, while
`moe_gateup_silu_q4k` and `gdn_recurrence` are nowhere near that.

Consequences for this plan, in priority order:

- **P10c (per-layer slabs + device-resolved table) keeps its value**, but for two
  reasons other than idle: it removes the ~2.6-3.3 ms/token demand wait and the 41
  per-layer table uploads, and it is the *prerequisite for batched prefill* (P11, the
  ~107x gap). It also deletes `BlobPool`, `make_room`, `recycle` and the OOM retry.
- **P10d (device-side wait) and P10e (graphs) are de-scoped to "later"**: their ceiling
  is now measured at roughly 2-5 ms/token (~10-20%), not the 40% originally assumed.
  The spikes in P10b are still worth running, since they are cheap and both features
  depend on them.
- A **kernel-efficiency phase now outranks P10d/P10e**: closing even half of the
  30-36%-of-bandwidth gap is worth more than removing all remaining host stalls.

The three original motivation bullets, with what P10a showed about each:

- 41 per-layer host round-trips (`moe_step` waits `sel_event` for the router's 8 ids,
  then writes 24 device pointers per layer and issues a 192-byte H2D). Real, but the
  wait is mostly the host catching up with a busy GPU; the avoidable part is the upload.
- 1672 kernel launches/token: measured `launch + issue ~2.6 ms/token`, so graphs are
  worth at most that.
- ~2.6-3.3 ms/token of genuine demand waits: the actual idle, and what P10c/d remove.

Calibration against Strata on this exact model (its ceiling run on GPU1): `expert
cache 93.9% hit (+2.6% of the routed experts over PCIe)`, 5309 experts / 9.73 GiB.
Inferram measures 93.9% hit, 5118 blobs / 9599 MiB. **The cache policy and the byte
volume are already the same**; what is left is when the host is in the loop.

Strata ships the mechanism this plan proposes, which is why the design below follows
it (`engine/src/q4lite/`): `q4_moe.cu:325,409` resolves expert addresses from a
device table indexed by expert id (`slab_ptrs[layer_base + idx[p]]`, `if (!slab)
continue;`), and `q4_specmoeoff.cu:149` waits on the device for a value the host
will supply:

The structural cause is that the expert pointers for a layer are only knowable to
the host, and the host only knows the routing after a device-to-host sync. Fix:
make the *device* resolve `expert id -> address`, and make residency publication
a stream operation, so nothing inside a layer needs the host. That also removes
the last obstacle to CUDA graphs, which P5d had to reject for this reason.

## Design

### 1. Per-layer slabs with exact stride

Replace per-blob `DeviceBuffer` allocation with three slabs per MoE layer:

```
gate_slab[l] : n_slots[l] x geom.gate.1 bytes     (contiguous, allocated once)
up_slab[l]   : n_slots[l] x geom.up.1 bytes
down_slab[l] : n_slots[l] x geom.down.1 bytes
addr(l, slot, part) = slab_base[l][part] + slot * part_bytes[l][part]
```

Per-layer stride (not one global stride) is required: Q4_K gate is 589 824 B,
Q5_K 720 896 B, Q6_K down 860 160 B, IQ4_XS 557 056 B, so a uniform stride would
waste ~21% of the cache. With exact per-layer stride the capacity in slots is
unchanged. Slot 0 of every layer is reserved as a never-used "invalid" address so
that a zero table entry cannot alias a real expert.

`LruCache` becomes per-layer and count-based (keys are expert ids), because its
bytes are now homogeneous within a layer; P6's priority ordering carries over
unchanged. Total slots across layers are sized from the existing
`cache_capacity` accounting, and `device.rs`'s `PENDING_HEADROOM_BYTES` role is
taken over by the slab itself (an upload always has a home, so the OOM-retry path
in `load_expert` and `make_room` go away).

### 2. Device-resolved pointer table

One device array, allocated at load, never reallocated:

```
slot_ptr: [u64; n_layer * n_expert * 3]          // 41 x 256 x 3 = 252 KiB
slot_ptr[(layer * n_expert + expert) * 3 + part]
```

Written by the host only at *publication* and *invalidation*, both ordered on the
copy stream, so the compute stream never has to be interrupted.

**Publication must use copy-engine writes only (an H2D or
`cuStreamWriteValue32`), never a kernel launch.** A publishing kernel would have to
be scheduled on SMs, and if the waiting kernels occupy them, it can never start -
a self-deadlock. Copy-engine operations need no SM, which is what makes the
doorbell-after-payload pattern safe here. Both writes are also stream-ordered
behind the blob copies of the same slot, so a reader that sees the doorbell sees
the payload; and because a slot's weight lines were never read by an earlier
kernel on this card, the per-kernel L1 invalidation at launch boundaries covers the
reuse case.

"Two copy-engine operations per publication, both on `gpu.copy_stream`, both
stream-ordered behind that slot's three blob copies:

```rust
// 1. payload: the three addresses for this (layer, expert)
let vals = [gate_addr, up_addr, down_addr];
memcpy_htod_async(slot_ptr_ptr + idx * 24, pinned_slot.as_ptr(), 24, copy_stream)?;
// 2. doorbell: a stream write-value, which carries the ordering an acquire load
//    needs (an ordinary DMA store cannot)
cuStreamWriteValue32_v2(copy_stream, seq_ptr + idx * 4, 1, CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER)
```

Eviction reverses it, and must close the door before the bytes go away:

```rust
cuStreamWriteValue32_v2(copy_stream, seq_ptr + idx * 4, 0, 0);      // waiters stop seeing it
// the slab slot may only be re-uploaded after the compute stream is fenced,
// because a kernel that passed the doorbell can still be reading the weights -
// same event idiom as today's `recycle`, and `awaiting` prevents re-publishing
// the slot out from under a waiter.
```

The fused kernels take `sel` (which the router already produced in device memory)
and index the table themselves:

```rust
#[kernel]
pub fn moe_gateup_silu_q4k(table: &[u64], sel: &[u32], x: &[f32], act: &mut [f32], n_expert: u32) {
    let expert = blk / BPE;                        // 0..7, the selection index
    let eid = sel[layer as usize * 8 + expert] as usize;
    let tbase = (layer as usize * n_expert as usize + eid) * 3;
    let w = unsafe { core::slice::from_raw_parts(table[tbase] as *const u8, BLOB) };
    ...
}
```

Consequences: `expert_table` is no longer written per token, `table_pinned`/
`tvals`/`PENDING upload` in `moe_step` disappear, and the kernel *arguments* become
constant across tokens - which is exactly what graph capture needs (arguments
fixed, table contents dynamic).

### 3. Device-side residency wait (a dedicated one-block kernel)

A miss can no longer be handled by the host pausing, so the waiting moves to the
device. Each (layer, expert) gets a 4-byte sequence flag next to its three pointer
entries; `seq == 0` means not resident, and the flag is what the kernel spins on
(the pointers themselves are plain payload, because a DMA store cannot express the
release ordering an acquire load needs).

The wait does **not** go inside the fused gemv kernels. Strata launches a separate
`<<<1, 32>>>` kernel (`k_specmoeoff_doorbell_wait`) whose only job is to wait, and
that shape is strictly better: it occupies one warp instead of 2048 blocks, it keeps
the compute kernels free of a polling path they must branch around, and it is a
single node in a captured graph. So:

```rust
/// One block, first thread: wait until every expert this layer selected has a
/// published doorbell, or the budget/stop flag releases us.
#[kernel]
pub fn moe_wait(seq: &[DeviceAtomicU32], sel: &[u32], stop: &[DeviceAtomicU32],
                layer: u32, want: u32, budget: u32, n_expert: u32, status: &mut [u32]) {
    if thread::index_1d().get() != 0 { return; }
    let mut spins = 0u32;
    loop {
        let mut missing = 0u32;
        for k in 0..8u32 {
            let eid = sel[(layer * 8 + k) as usize] as usize;
            if seq[(layer * n_expert + eid) as usize].load(AtomicOrdering::Acquire) < want {
                missing += 1;
            }
        }
        if missing == 0 { status[layer] = 1; return; }                  // proceed
        if stop[0].load(AtomicOrdering::Relaxed) != 0 { status[layer] = 2; return; }
        spins += 1;
        if spins > budget { status[layer] = 0; return; }                 // bug, not slow
        unsafe { cuda_device::barrier::nanosleep(200) };
    }
}
```

and the launcher enqueues `moe_wait` on the compute stream immediately before that
layer's gateup kernel. Verified available in cuda-oxide: `cuda_device::atomic::{
DeviceAtomicU32, DeviceAtomicU64, SystemAtomicU32, BlockAtomicU32, AtomicOrdering}`
(`.load/.store/.fetch_add` with explicit ordering; the toolchain's own
`examples/safe_atomics` runs a CAS spin loop and `examples/hashmap` probes an
`&[DeviceAtomicU64]` table from a kernel) and `cuda_device::barrier::nanosleep`,
which lowers to `nanosleep.u32`.

`status` is read once per token with the logits fetch (no extra sync). `status == 0`
means the wait budget expired, which can only happen if a job was lost; the host then
fails the request with an explicit error rather than continuing with unread experts.
`stop` is the cooperative release, written by the host on session abort or shutdown
(the equivalent of Strata's `stop_flag`), so a request can be cancelled while a layer
is waiting.

The host learns about misses without a per-layer sync: the **router kernel**
(`moe_router_topk`, which already has the 8 ids) checks the table and appends
`(layer, expert)` to a fixed-size device miss log plus a counter. The decode
thread polls that log *asynchronously* - an 8-byte DtoH on the copy stream during
the token, overlapping compute - and posts urgent jobs, which land in slots and
flip the flags that the waiting kernels are reading.

Debug switch, learned the hard way by Strata: an opt-in `INFERRAM_NVIDIA_NOWAIT`
that makes `moe_wait` trust the ring and return immediately (their
`STRATA_DOORBELL_NOCHECK`). Their eager path stopped publishing the payload, so
`doorbell_wait_payload` spun to a 2 s timeout and **both of their in-engine profilers
became unusable** ("verify: layer 0 rang but its payload never arrived whole"), which
blocked their whole perf-targeting effort. A bypass switch keeps `parity.sh` and
lockstep runnable while the wait path is being developed, and makes a stuck-wait bug
an obvious hang rather than a mysterious slowdown.

Safety rules, all required:

- A slot with waiters must not be evictable: maintain `awaiting[slot]` from the
  miss log and skip those slots in eviction (otherwise a waiter spins on a slot
  that gets re-published for a different expert).
- The spin is bounded (`budget` chosen so a timeout means a lost job, not a slow but
  normal upload), and `moe_wait` is the only thing that spins.
- The wait must not be optimised away: the flag load has to reach PTX as an actual
  acquire load inside the loop (P10b(1) is precisely the test for this), and the
  publication ordering comes from the stream-ordered write-value doorbell, not from
  the payload copy.

### 4. CUDA graph capture

Once no launch argument depends on a host-visible value inside a token, one graph
per decode token becomes legal. cuda-core 0.5.1 exposes capture but no graph
instantiate/launch, so this uses the raw driver through
`cuda_core::sys::cuda_bindings` (verified present: `cuStreamBeginCapture_v2`,
`cuStreamEndCapture`, `cuGraphInstantiateWithFlags`, `cuGraphUpload`,
`cuGraphLaunch`, `cuGraphDestroy`, `cuGraphExecDestroy`):

Call them the same way `weights.rs` already calls
`cuda_bindings::cuMemHostAlloc` through `cuda_core::sys::cuda_bindings`; these
signatures were read out of the generated bindings, so they are exact:

```rust
unsafe { cuda_bindings::cuStreamBeginCapture_v2(cs, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
// ... the existing launch sequence, unmodified ...
let mut graph: CUgraph = core::ptr::null_mut();
unsafe { cuda_bindings::cuStreamEndCapture(cs, &mut graph) };
let mut exec: CUgraphExec = core::ptr::null_mut();
unsafe { cuda_bindings::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };  // c_ulonglong flags
unsafe { cuda_bindings::cuGraphUpload(exec, stream) };   // pay instantiation once
// per token: cuGraphLaunch(exec, stream);  teardown: cuGraphExecDestroy, cuGraphDestroy
```

Capture happens once for the first decode token (shape is identical for every
later decode token: batch 1, fixed scratch in `Scratch`, fixed `sel`, fixed table).
Prefill stays eager. `sel` must
then exist for all layers at once, not the current single reused buffer: allocate
`sel_all: [u32; n_layer * 8]` in `Scratch` and have the router write its layer's
slice (`sel_all[layer*8..]`), which the fused kernels index. If capture of the whole
token proves awkward, capture per-layer segments between the eager points; the win
is mostly in the launch cost either way. Everything the graph touches must be preallocated: `Scratch` already
is, and `service_prefetch` must not allocate device buffers during capture (it
does not: slabs are static after this change).

## Steps, each independently valuable, each gated

**P10a - Attribution without CUPTI (small, do first).** Extend the existing
`INFERRAM_STATS` accounting with per-token host-phase timers using `Instant`:
sel-sync wait, launch-issue time, demand wait, and the token total, plus a max/
min so burstiness is visible. Add `scripts/util.sh`: run a fixed decode while
sampling `nvidia-smi utilization.gpu,power.draw,clocks.sm` at 100 ms and report
the decode-window mean/median/p90, so busy-vs-idle is measured by the same signal
the user sees in nvtop rather than by summing CUPTI durations (which are inflated
at ~1672 launches/token). *Gate:* a table of where the ~40% idle sits. If the
sel-sync share turns out to be small, stop after P10c and re-evaluate priorities.

**P10b - Three capability spikes in `nv-kernels`. DONE, all three positive.**
1. `moe_wait` as above, tested two ways: (a) launch it with a large budget, then
   publish the doorbell from the copy stream while it runs and assert it completes
   with `status == 1` (proves the loop polls and that a copy-engine write is
   observed); (b) never publish with a small budget and assert it returns
   `status == 0` (proves the bound and that the compiler keeps the loop).
2. Stream memops: query `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V2` on both
   cards (`cuStreamWriteValue32_v2`/`cuStreamWaitValue32_v2` are present in the
   bindings). Write-value is preferred for publication (no pinned staging, no
   copy-engine read). Note `cuStreamWaitValue32` cannot express the *wait* itself,
   because the address to wait on is device-side data - only the kernel can wait.
3. Graph capture of the current launch sequence, on a small segment (one attention
   layer), in `tests/nvidia_kernels.rs`: capture with `cuStreamBeginCapture_v2`,
   replay, compare logits bit-for-bit against the eager sequence. This de-risks P10e
   independently of everything else and may already show the launch-cost win.
Results, on both cards (`tests/nvidia_kernels.rs`, 14 tests pass):

1. **The atomic wait works and survives codegen.** `spike_wait` (a bounded
   acquire-load spin with `nanosleep` backoff) lowers to exactly what is needed -
   `ld.acquire.gpu.b32` inside the loop, `nanosleep.u32`, both exits intact - and
   `spike_wait_observes_cross_stream_publication` proves a kernel already spinning on
   the compute stream sees a value published from the copy stream.
   `spike_wait_budget_escapes_when_nothing_publishes` proves the escape path returns in
   0.44 ms rather than hanging.
2. **Stream memops are supported**: `cuStreamWriteValue32_v2` publishes a device word
   that a later kernel reads correctly. The attribute to query is enumerator **95**
   (`..._CAN_USE_STREAM_MEM_OPS_V2`), which these bindings do not name; the V1
   enumerator 92 is deprecated and reports 0 even on a card that supports it. The
   bindings expose `CUdevice_attribute` as a u32, so 95 can be passed directly.
3. **Graph capture works, but only after a fix this spike found**: `Gpu::new` had been
   using `ctx.default_stream()` (stream zero), and `cuStreamBeginCapture` rejects it
   with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` (900). `device.rs` now creates a real
   non-blocking stream (`ctx.new_stream()`), which is what `fork()` already used for
   the copy stream. `graph_capture_replays_bit_exact` then captures a `q8_gemv` launch,
   instantiates, uploads, replays into a cleared buffer and compares against the eager
   result - **bit-exact** ✓. Throughput is unchanged by the switch (GPU0
   42.34/43.04/43.01 -> 42.39/42.81/43.00; GPU1 25.35/25.40/25.47 ->
   25.10/25.44/25.70, same session alternating), parity is token-exact on both cards,
   and lockstep still matches.

Two test lessons worth keeping: an async H2D published from a *stack* local is a
dangling source the moment the scope ends (that is what broke first, and it only
appeared once the compute stream stopped being the legacy default one - the legacy
stream's implicit synchronisation had been hiding it), and a spin-budget test must be
generous because the suite runs in parallel; at 40 ms the publication intermittently
queued behind 13 other tests' work.

**P10c - Slabs + device-resolved table (the core, keeps today's sync).** Implement
sections 1 and 2. The host still syncs per layer, but only to observe routing for
the profile and to check misses against a host-side residency bitmap; it no longer
writes pointers per token. Expected: GPU0 +5-8% (41 H2D/token and the pinned
staging work removed), and the code becomes simpler (`make_room`,
`recycle`, `BlobPool`, the OOM retry and `PENDING_HEADROOM_BYTES` all go away).
*Gate:* lockstep token-exact, `parity.sh` on both cards, then A/B.

**P10c result (implemented).** What changed and what it measured:

- `weights.rs`: `BlobPool`, `make_room`, `release`, `release_buf`, `recycle`,
  `load_expert`/`ALLOC_RETRIES`, `PENDING_MAX_BLOBS`, `ExpertBlob` are all gone.
  A `LayerSlab` per MoE layer holds `slots + 1` slots of exact per-layer stride
  (slot 0 reserved), `Layer { slab, lru: LruCache<u32, u32>, free, inflight }` does
  the bookkeeping, and `slot_table: DeviceBuffer<u64>` (41 x 256 x 3, allocated
  once at load) is the device-resolved array the kernels read.
- `uploader.rs`: a `Job` carries `dst: [u64; 3]` slab addresses plus the entry
  address; the worker copies straight into the slab slot and then publishes the
  entry with six `cuStreamWriteValue32_v2` ops (a 24-byte stream write does not
  exist; the default flag carries the ordering fence). `Outcome` is just the
  completion event; there is no owned buffer any more.
- `forward.rs`: `expert_resident(layer, &sel_ids)` replaces `expert_blobs`; the
  per-layer table H2D and `table_pinned` staging are gone, and the five fused
  kernels take `sel` + `n_expert` and resolve the expert id themselves.
- eviction: `post_expert` reserves a slot (free list, else `evict_coldest`), fences
  the compute stream, clears the old expert's table entry and only then lets the
  copy stream reuse the bytes. `LruCache` evictions now return `(key, value)` so
  the key can be invalidated. `set_slot_capacity` shrinks the logical count.
- `device.rs`: `POOL_HEADROOM_BYTES` / `PENDING_HEADROOM_BYTES` are gone;
  `CACHE_OVERHEAD_BYTES` is just the scratch headroom.

Measured, same-session alternating A/B against `12dace0`:

| case | before | after | gain |
|---|---|---|---|
| GPU0 warm 250-token | 42.54 / 42.95 / 42.38 | 43.06 / 43.20 / 42.69 | **+1.2%** |
| GPU0 cold 64-token | 41.42 / 41.36 / 41.24 | 42.01 / 41.80 / 41.27 | **+1.0%** |
| GPU1 warm 250-token | 25.72 / 25.73 / 25.70 | 25.74 / 25.73 / 25.71 | neutral |

The +5-8% this step was estimated at was optimistic: the 41 per-layer table H2Ds
were only 192 bytes each and the publish path never dominated. What did move is the
decode host split (GPU0, per token): upload wait 2.56 -> 2.43 ms and launch+issue
2.59 -> 2.43 ms, i.e. ~0.3 ms of 23 ms. The real payoffs are structural: the cache
is now 149 slots/layer on GPU0, a hit writes nothing at all, the code lost ~120
lines of OOM/retry/pool machinery, and the kernels' arguments no longer change per
token - which is what P10e needs.

Two side notes from the run. `free now` right after the allocation reads ~584 MiB
because the slab now takes essentially all the headroom in one go, which is
expected. And evictions are no longer zero on the benchmark (122 over 250 tokens):
a uniform 149 slots per layer is less adaptable than a global byte budget, since a
layer whose distinct set exceeds 149 evicts while others sit under-filled. A
usage-proportional slot split (from the profile) is the obvious follow-up if this
ever matters - the miss cost is currently ~0.5%.

**P10d - Device-side wait + async miss servicing. DONE.** The per-layer
`sel_event.synchronize()` is gone: a decode token has **no host sync at all** until
the token-complete marker. What replaced it:

- `device.rs::MappedHost`: pinned host memory mapped into the device address space
  (`cuMemHostAlloc` + `DEVICEMAP`). The kernels address it with system-scope
  atomics, the decode thread with `AtomicU32` - so the host polls with a plain load
  and the device sees a host word with no CUDA call, copy or event. This is the
  observation channel: the routing log, the token-complete marker, and the
  cooperative stop flag (which is the one thing that *needs* mapped memory: the
  host has to write it while the compute stream is blocked in the very kernel
  reading it, which a stream write cannot do).
- Router (`moe_router_topk`): writes this layer's ids into the shared `sel_all`
  array, reads the 8 doorbells to build the per-layer miss mask, writes the
  host-visible log entry `(layer, mask, ids[..k])`, then `threadfence_system()`
  and a release store of `head = base + layer + 1`. The host polls `head` with an
  acquire load and drains entries as they appear.
- `moe_wait`: a dedicated one-block kernel between the shared-expert gemvs and the
  fused routed gemvs. Fast path is one load of the router's mask (93.9% of layers
  are all-hit); slow path spins on the `DeviceAtomicU32` doorbells with
  `nanosleep(200)`, polls the mapped stop flag every 64 spins, exits 1 (proceed) /
  0 (budget, ~12 s) / 2 (stopped). `INFERRAM_NVIDIA_NOWAIT` skips the launch.
- Doorbell: one device word per (layer, expert), rung by the upload worker with
  `cuStreamWriteValue32_v2` (default flag = fence) after the copies and the entry
  writes, cleared by an eviction before the slot is reused. A kernel that acquires
  the bell sees the payload; no compute-stream wait is involved.
- Eviction needs **no compute-stream fence**: `Pins` (from the token's drained log)
  forbids evicting any id the layer selected, and forbids *any* eviction from a
  layer whose router may still be running (`layer >= head`); earlier tokens have
  completed and no later token has launched, so nothing can be reading the victim.
- Service loop: the decode thread launches the token, then `service()` drains the
  log (profile + demand uploads), publishes finished uploads (`take_ready`, only
  once the copy event has cleared - a cache hit never needs cross-stream ordering)
  and lets prefill top up free slots (paced 200 us). Misses are posted as soon as
  their log entry is visible; the device spins in `moe_wait` until the upload lands.
- Token end: logits + the per-layer wait status go to pinned staging on the compute
  stream, then `mark_done` publishes the token sequence into mapped memory; the
  decode thread waits for that word and reads the staging directly (no event query,
  no blocking D2H). Any layer status != 1 is a hard error: the fused gemvs now skip
  a null slot entry (Strata's `if (!slab) continue`), so a failed wait yields
  skipped experts instead of a CUDA fault, and the logits are never returned.

Deviation from the plan: `profile_record` did **not** move to device counters. The
log entry already has to carry the 8 ids for the eviction pins, so the host records
them as before (`record` + `end_token` measured 0.56 us/token); a 42 KB device
counter fold plus its D2H would have cost more (~13 us) for nothing.

Two bugs the gates caught, both worth keeping in mind:

1. **Eager launch deadlocks against `moe_wait`.** The first version kept the whole
   token queued up front. A token is ~1700 launches, the driver's command buffer
   holds ~1000, so the decode thread parked inside `cuLaunchKernel` at layer 28 -
   while the device sat in layer 1's `moe_wait` waiting for a miss that same
   thread had to post. The symptom was a hung test with a busy-looking card and no
   power draw (a spinning warp counts as 100% GPU utilisation in nvidia-smi).
   Fix: `LOOKAHEAD_LAYERS = 8` - the host never launches a layer more than 8
   layers ahead of what the device has routed (`layers_logged()`), and services the
   cache in between. General rule: the decode thread must never be able to block
   inside a launch while the device could be waiting.
2. **`publish` evicted pinned experts when the logical cap was below the slab.**
   Found by the miss-injection test (cap 12 vs 147 slab slots): the free list stays
   large, so `post_expert` always took a free slot and `lru.insert` then evicted by
   priority - ignoring the pins - which cleared a doorbell the token needed
   (wrong logits, then a hang to the budget). Fix: `Layer::room()` (logical cap
   minus `lru.len()` minus `inflight`) is what decides when to evict, plus a guard
   in `publish`.

Measured, same-session alternating A/B against P10c (`f951e44`):

| case | P10c | P10d | delta |
|---|---|---|---|
| GPU0 warm 250-token | 43.13 / 42.87 / 43.29 | 42.97 / 42.74 / 42.94 | -0.4% |
| GPU1 warm 250-token | 25.03 / 25.68 / 25.66 | 25.32 / 25.31 / 25.27 | neutral |
| GPU0 cold 64-token | 39.29 / 41.04 | 40.77 / 41.15 | neutral |

**Neutral, not the +10-20% this plan predicted.** `scripts/util.sh` explains it:
GPU0 utilisation went 91.8% -> 94.8% (the spin counts as busy) while wall time
stayed at ~23 ms/token. The host round-trip was never the cost. What is left is
*exposed upload latency*: `INFERRAM_NVIDIA_NOWAIT=1` (skip `moe_wait`) runs the same
250 tokens in **20.4 ms/token** instead of 23.0, i.e. **2.6 ms/token of explicit
wait** for ~20 misses/token (93.9% hit rate) at ~150-250 us each (1.8 MiB pread
from the page cache ~180 us + ~72 us PCIe). The old per-layer sync was hiding that
wait behind launches; removing it just moved the same wait into `moe_wait`. So the
next lever is not host serialisation - it is either fewer expose-worthy misses, a
cheaper upload, or kernels that are faster than the wait (the kernel-efficiency
pass), and the 41 extra launches + router publication cost ~0.3-0.4 ms/token that
P10e's graph would reclaim.

Side effects worth noting: the decode thread now busy-spins in the service loop
(~1 core for the token; `user` time 6.8 s for a 7.3 s run). That is the price of
sub-microsecond miss detection; a lower-power wait (`cuStreamWaitValue32` on the
mapped head + stream sync, or a nanosleep cadence) is an option if a server ever
cares. And the `sel_event`/`sel_pinned` async D2H machinery is gone entirely.

*Gate:* `nvidia_kernels` (16 tests: `MappedHost` both directions, `moe_wait`'s
four exits, router publication/mask), `nvidia_load`, `nvidia_forward` lockstep
token-exact (max|dlogit| 2e-4), the new `tiny_cache_lockstep_matches_cpu`
miss-injection test (cap 12: 1542 misses / 1062 evictions inside 9 tokens,
token-exact), and `parity.sh` token-exact on GPU0 and GPU1.

**P10e - Graph capture.** Section 4, whole token, prefill left eager.
*Gate:* parity + lockstep (graphs must not change numerics - the kernels are
identical), then A/B; keep it behind `INFERRAM_NVIDIA_GRAPH=1` if capture turns
out fragile on one card.

## Expected effect (corrected twice by measurement)

| | GPU0 | GPU1 |
|---|---|---|
| today (P9) | 43.0 tok/s, 91.8% busy | 25.7 |
| P10c measured | 43.0 (+1.2%) | 25.7 |
| P10d measured | 42.9 (-0.4%, neutral) | 25.3 (neutral) |
| P10d with `INFERRAM_NVIDIA_NOWAIT` | 49.0 (the wait's share) | - |

The P10d estimate (50-55) was wrong for the same reason the original 60%-busy
premise was: P10a's attribution had already shown the host was not the bottleneck,
so removing the host syncs only moves the exposed upload wait into `moe_wait`. What
actually limits decode now is the exposed miss latency (~2.6 ms/token on GPU0) and
the kernels' 30-36% of bandwidth. Host-side work left to reclaim is ~0.4 ms/token
(41 `moe_wait` launches + publication), which P10e would take.

## Validation standard (unchanged, applies to every step)

`cargo fmt`; clippy `-D warnings` default and `--features nvidia`; `cargo test
--release --lib`; GPU tests `nvidia_kernels` / `nvidia_forward` (13-step lockstep,
token-exact, max|dlogit| <= 2e-4) / `nvidia_load`; `BACKEND=nvidia
scripts/parity.sh` token-exact on GPU0 **and** GPU1; throughput by same-session
alternating A/B only (cross-session absolutes drift 10-20%). PTX regenerated via
`PATH=/usr/local/cuda-13.2/bin:$PATH CUDA_TOOLKIT_PATH=/usr/local/cuda-13.2
scripts/build-nv-kernels.sh sm_89` and the artifact checked in.

## Two corrections from this scoping pass

1. **P9's 8.3 ms/token was essentially all the linear scan, not the ranking.** The P9
   plan and commit credit the scan and the rank rebuild together, measured as one
   number. Ranking alone costs 61 us, so `RANK_REFRESH_TOKENS = 32` is a
   targeting-stability choice rather than a perf fix, and can drop toward 4-8 once
   P10a confirms it (measure, do not assume).
2. **`--prefill-batch` is silently ignored by the nvidia backend** (`set_prefill_batch`
   is a no-op); it should warn until batching exists. See the tracker's P11 note for the
   measurement: 58 tok/s prefill on GPU0 against Strata's 6229 (~107x), ~71 s for a
   4K-token prompt. Deferred by decision, and still the largest user-visible gap.

## Risks

1. **Atomic wait loops in cuda-oxide** - the types and `nanosleep` exist in the
   toolchain's examples, but the exact API shape (free functions vs methods, which
   orderings are accepted, whether `nanosleep` is exposed) is unverified; P10b(1)
   answers it cheaply.
   Fallback: keep the per-layer sync (P10c only) and take the launch-cost win
   through graphs of the non-MoE segments (attention, HC, norms), which need no
   residency wait, and/or by shrinking the sync: with a persistent table the host
   no longer needs `sel` to build pointers, so the per-layer wait can drop its
   payload to a single residency bit per layer.
2. **Spin waste** is bounded by construction now that the wait is its own 1-block
   kernel instead of a branch inside 2048 gemv blocks; the router still pre-announces
   misses, so the host usually has the copy in flight before `moe_wait` runs.
3. **Ordering on eviction**: dropping a resident expert is three ordered steps -
   clear the doorbell, then the pointers, then (only after the compute-stream event
   that fences readers of that slab slot) reuse the bytes. Skipping the fence is how
   a kernel ends up reading freed memory, and `awaiting` (from the miss log) is what
   keeps a slot with a waiter out of the eviction candidate set entirely.
4. **Graph + dynamic scratch**: capture fixes addresses. Everything a token touches
   must come from `Scratch` (it does today) and the QSA/session buffers must be
   allocated per session, never per token.
5. **Numerics**: none of this is allowed to change results. Publication ordering
   changes when bytes arrive, never what is computed. Lockstep + goldens on both
   cards is the gate at every step.

## Decisions taken (were open questions)

1. **Bounded device-side wait: accepted.** Strata ships exactly this - a `__nanosleep`
   spin on a doorbell sequence in a dedicated `<<<1, 32>>>` kernel, released
   cooperatively by a `stop_flag` (`q4_specmoeoff.cu:149`) - and their documented end
   state is the same target: "100% VRAM resident: zero-doorbell graph"
   (`docs/A770_SPEED_SPEC.md:290`). "Guarantee residency instead" is not available on a
   16 GB card holding an 18.5 GB expert set, so the wait stays a tail path, not a
   common path.
2. **Profile folding: N = 1**, for the measured reason in step P10d.
3. **Batched prefill: deferred** to its own phase (P11 in the tracker). It does not
   affect decode and needs batched kernel shapes rather than the residency/launch work
   here - but P10c's device-resolved table is what a batched MoE kernel needs to index
   per-row experts without host help, so this plan is a prerequisite, not a competitor.