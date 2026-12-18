# P10: stop deciding residency inside the layer (slot table, device-side wait, graphs)

## Why

After P9 (`upload-thread-plan.md`) decode is no longer blocked in pageable copies,
but GPU0 still runs at ~60% utilisation during decode (nvidia-smi, steady
250-token run; p90 ~90%, so the work is bursty) at 23.2 ms/token against a
~5 ms bandwidth roofline (2.2 GB/token at 448 GB/s). The remaining stalls are
serialisation, not bandwidth:

- 41 per-layer host round-trips: `moe_step` waits `sel_event` to read the router's
  8 expert ids, then writes 24 device pointers per layer into `expert_table` and
  issues a 192-byte H2D. `cuEventSynchronize` measured 40 calls / ~3 ms per token
  under CUPTI (inflated, but the count is exact).
- 1672 kernel launches/token of host issue cost.
- ~2.6 ms/token waiting on genuine demand misses.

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

### 3. Device-side residency wait

A miss can no longer be handled by the host pausing, so the waiting moves to the
device. Each (layer, expert) gets a 4-byte sequence flag next to its three pointer
entries; `seq == 0` means not resident, and the flag is what the kernel spins on
(the pointers themselves are plain payload, because a DMA store cannot express the
release ordering an acquire load needs).

cuda-oxide has typed device atomics with orderings (`cuda_device::atomic::{
DeviceAtomicU32, DeviceAtomicU64, BlockAtomicU32, AtomicOrdering}`; the toolchain
ships `examples/atomics`, `examples/safe_atomics` and - closest to this exact
pattern - `crates/rustc-codegen-cuda/examples/hashmap`, which probes an
`&[DeviceAtomicU64]` table from a kernel), and PTX `nanosleep.u32` is available for
backoff. So the wait is expressed as an acquire load of a per-(layer, expert)
sequence flag rather than a raw volatile read:

```rust
// table: &[DeviceAtomicU64], seq: &[DeviceAtomicU32]  (both copy-engine written)
let idx = layer as usize * n_expert as usize + eid;
let mut spins = 0u32;
while seq[idx].load(AtomicOrdering::Acquire) == 0 {
    unsafe { cuda_device::thread::nanosleep(200) };   // backoff, exact path per P10b
    spins += 1;
    if spins > SPIN_LIMIT {
        fatal.fetch_or(1u64 << layer, AtomicOrdering::Release);
        return;                                       // never read an invalid pointer
    }
}
let w = unsafe { core::slice::from_raw_parts(table[idx * 3].load(Acquire) as *const u8, BLOB) };
```

The host learns about misses without a per-layer sync: the **router kernel**
(`moe_router_topk`, which already has the 8 ids) checks the table and appends
`(layer, expert)` to a fixed-size device miss log plus a counter. The decode
thread polls that log *asynchronously* - an 8-byte DtoH on the copy stream during
the token, overlapping compute - and posts urgent jobs, which land in slots and
flip the flags that the waiting kernels are reading.

Safety rules, all required:

- A slot with waiters must not be evictable: maintain `awaiting[slot]` from the
  miss log and skip those slots in eviction (otherwise a waiter spins on a slot
  that gets re-published for a different expert).
- The spin is bounded (`SPIN_LIMIT` chosen so a timeout means a bug, e.g. 200 ms of
  backoff, not a slow-but-normal upload). On timeout the kernel sets a fatal flag and the host fails
  the request with an explicit error; it must never produce numbers from an
  invalid pointer. A timeout is a bug, not a fallback.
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

**P10b - Three capability spikes in `nv-kernels` (gates sections 3 and 4).**
1. `wait_ready(flag: &[DeviceAtomicU32], seq: &[DeviceAtomicU64], out: &mut [u32])`
   kernel: confirm the atomic load/store API shape in a *bounded* loop with
   `nanosleep` backoff lowers to PTX that actually polls (no hoisting out of the
   loop, no elimination), and that the kernel observes a value the host wrote with
   `cuStreamWriteValue32` on the copy stream after a delay. Test with a thread that
   publishes 50 ms later and assert completion, plus a second test that never
   publishes and asserts the bounded escape path sets `fatal`.
2. Stream memops: query `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V2` on both
   cards (`cuStreamWriteValue32_v2`/`cuStreamWaitValue32_v2` are present in the
   bindings). Write-value is preferred for publication (no pinned staging, no
   copy-engine read). Note `cuStreamWaitValue32` cannot express the *wait* itself,
   because the address to wait on is device-side data - only the kernel can wait.
3. Graph capture of the current launch sequence, on a small segment (one attention
   layer), in `tests/nvidia_kernels.rs`: capture with `cuStreamBeginCapture_v2`,
   replay, compare logits bit-for-bit against the eager sequence. This de-risks P10e
   independently of everything else and may already show the launch-cost win.
*Gate:* all three answered with tests in `tests/nvidia_kernels.rs`. If (1) fails,
P10d is dropped and the plan stops after P10c; if (3) fails, P10e is dropped.

**P10c - Slabs + device-resolved table (the core, keeps today's sync).** Implement
sections 1 and 2. The host still syncs per layer, but only to observe routing for
the profile and to check misses against a host-side residency bitmap; it no longer
writes pointers per token. Expected: GPU0 +5-8% (41 H2D/token and the pinned
staging work removed), and the code becomes simpler (`make_room`,
`recycle`, `BlobPool`, the OOM retry and `PENDING_HEADROOM_BYTES` all go away).
*Gate:* lockstep token-exact, `parity.sh` on both cards, then A/B.

**P10d - Device-side wait + async miss servicing.** Sections 3. The per-layer
`sel_event.synchronize()` leaves the decode path entirely; `profile_record` moves
to device counters folded into the profile once per token (the decay logic in
`profile.rs` stays, fed from a 41 x 256 counter buffer instead of host calls).
*Gate:* parity on both cards (this is where a silent ordering bug would show up),
A/B, and a deliberate miss-injection test (tiny cache, force waits, confirm
identical output and no timeout).

**P10e - Graph capture.** Section 4, whole token, prefill left eager.
*Gate:* parity + lockstep (graphs must not change numerics - the kernels are
identical), then A/B; keep it behind `INFERRAM_NVIDIA_GRAPH=1` if capture turns
out fragile on one card.

## Expected effect, stated as estimates

| | GPU0 | GPU1 |
|---|---|---|
| today (P9) | 43.0 tok/s, ~60% util | 21.2 tok/s |
| after P10c | ~45-47 | ~21.5 (kernels dominate there) |
| after P10d | ~50-55 | ~23-25 |
| after P10e | ~55-65 | ~24-27 |

P10d/P10e mainly remove host time, so they help the card with the faster link
more; GPU1's floor is kernels (29.8 ms/token measured) plus its 12 ms/token of
inevitable first-touch streaming, which is a kernel-and-bytes problem, not this one.

## Validation standard (unchanged, applies to every step)

`cargo fmt`; clippy `-D warnings` default and `--features nvidia`; `cargo test
--release --lib`; GPU tests `nvidia_kernels` / `nvidia_forward` (13-step lockstep,
token-exact, max|dlogit| <= 2e-4) / `nvidia_load`; `BACKEND=nvidia
scripts/parity.sh` token-exact on GPU0 **and** GPU1; throughput by same-session
alternating A/B only (cross-session absolutes drift 10-20%). PTX regenerated via
`PATH=/usr/local/cuda-13.2/bin:$PATH CUDA_TOOLKIT_PATH=/usr/local/cuda-13.2
scripts/build-nv-kernels.sh sm_89` and the artifact checked in.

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
2. **Spin waste**: waiting blocks occupy SMs. Mitigated by the miss rate (6.1% of
   uses) and by the router pre-announcing misses so the host usually has the copy
   in flight before the gemv arrives.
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

## Questions for the user

1. Is a bounded-spin wait acceptable at all, or would you rather never have a
   kernel wait on the host (in which case P10d changes to "prefill must guarantee
   residency", which needs a bigger cache and therefore a smaller quant on 16 GB
   cards)?
2. Should the profile keep being fed per token, or is folding device-side counters
   every N tokens enough? (Cheaper host path, slightly coarser ranking.)
3. Prefill stays eager and un-graphed: fine, or do you want prefill batching folded
   into this arc?