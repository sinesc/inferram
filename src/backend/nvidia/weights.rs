//! Weight placement for the nvidia backend: resident tensors, per-layer expert
//! slabs, and the residency bookkeeping the asynchronous decode path (P10d)
//! drives.
//!
//! The model does not fit in VRAM (23.7 GB trunk + 21.7 GB engram vs 16 GB), so
//! placement follows Strata's tiered design:
//!
//! - every non-expert tensor is uploaded to VRAM once at load (raw quantized
//!   bytes; ~5 GB for this artifact family);
//! - each MoE layer owns three contiguous expert slabs (`LayerSlab`: gate, up,
//!   down) cut at the layer's own stride, and a per-layer count-based LRU decides
//!   which expert id lives in which slot. One `slot_table` array
//!   (`n_layer x n_expert x 3` device addresses) and one `doorbell` array
//!   (`n_layer x n_expert` flags) are allocated at load and never reallocated: the
//!   fused MoE kernels resolve expert id -> pointer through them, so a cache hit
//!   needs no host work and the kernel arguments are the same every token;
//! - the engram/PLE table stays a sparse CPU mmap (only ~136-byte rows are
//!   touched per token).
//!
//! P10d moved residency out of the host's critical path: the decode thread
//! launches a token and then services the cache while the device runs it. The
//! router publishes each layer's selection and miss mask into a host-visible log
//! in mapped pinned memory (`MappedHost`), `moe_wait` spins on the device
//! doorbells until the misses have landed, and upload workers ring the doorbell on
//! the copy stream after the bytes and the slot-table entry. Evictions respect the
//! `Pins` of the token in flight (see `pins_for`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cuda_core::{DeviceBuffer, PinnedHostBuffer};

use crate::backend::nvidia::arena::{ArenaSpec, HostArena, TensorSpan};
use crate::backend::nvidia::uploader;

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::backend::layout;
use crate::backend::nvidia::device::{Gpu, MappedHost};
use crate::backend::nvidia::expert_cache::{CacheStats, LruCache};
use crate::backend::nvidia::forward;
use crate::backend::nvidia::mtp;
use crate::backend::nvidia::profile::ExpertProfile;
use crate::backend::R;
use crate::gguf::GgufFile;

/// One MoE layer's expert storage: three contiguous slabs, `slots + 1` slots each.
///
/// Slot 0 is reserved and never handed out, so a zero slot-table entry (what an
/// unpublished or invalidated expert has) never aliases a real expert's bytes: it
/// stays a null pointer and fails loudly instead of silently reading a neighbour's
/// weights.
///
/// Per-layer stride (not one stride for all layers) is forced by Unsloth Dynamic:
/// in this artifact the expert format varies by layer (Q4_K 144 B and Q5_K 176 B
/// per 256 elements, Q6_K 210 B, IQ4_XS 136 B), so a shared stride would waste
/// ~21% of the cache on padding.
struct LayerSlab {
    gate: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    down: DeviceBuffer<u8>,
    strides: [usize; 3],
    /// usable slots (the buffers hold `slots + 1`: slot 0 is the reserved one)
    slots: usize,
}

impl LayerSlab {
    /// Device addresses of one slot's gate/up/down slices.
    fn addr(&self, slot: usize) -> [u64; 3] {
        [
            self.gate.cu_deviceptr() + (slot * self.strides[0]) as u64,
            self.up.cu_deviceptr() + (slot * self.strides[1]) as u64,
            self.down.cu_deviceptr() + (slot * self.strides[2]) as u64,
        ]
    }
}

/// Per-layer cache bookkeeping. Keys are expert ids and values are slab slot
/// indices: a layer's slab makes every entry the same size, so the capacity is a
/// count of slots rather than a byte budget.
///
/// The slab is partitioned (strata-parity plan P11 phase 1.2): slots
/// `1..=prot_n` are the *protected* prefix held for the top-ranked profile
/// experts and are never evicted by prompt or decode activity; slots
/// `prot_n+1..=slots` are the *scratch* tail that prompt waves and demand
/// misses stream through. `prot_n == 0` (no profile, or an explicit resize)
/// degrades to the old single pool.
struct Layer {
    slab: LayerSlab,
    lru: LruCache<u32, u32>,
    /// free slots in the protected region (slots 1..=prot_n)
    free_prot: Vec<u32>,
    /// free slots in the scratch region (slots prot_n+1..=slots)
    free_scratch: Vec<u32>,
    /// number of protected slots (slots 1..=prot_n belong to the profile)
    prot_n: usize,
    /// expert -> slot reserved by an upload whose outcome has not been published
    inflight: HashMap<u32, u32>,
}

/// Return a slab slot to the free list of the pool its index belongs to.
fn put_free(l: &mut Layer, slot: u32) {
    if (slot as usize) <= l.prot_n {
        l.free_prot.push(slot);
    } else {
        l.free_scratch.push(slot);
    }
}

impl Layer {
    /// Logical capacity left in one pool: the pool's slot count minus resident
    /// and in-flight entries of that pool. The slab may be bigger than the
    /// logical cap (`set_slot_capacity` shrinks the cap without moving the
    /// allocation), so the free list alone cannot decide when to evict.
    /// Counting `inflight` here is what guarantees `publish` never has to
    /// evict - and thus never evicts an expert the token in flight pinned.
    fn pool_room(&self, prot: bool) -> usize {
        let resident = if prot {
            self.lru.prot_len()
        } else {
            self.lru.len() - self.lru.prot_len()
        };
        let infl_prot = self
            .inflight
            .keys()
            .filter(|e| self.lru.is_protected(e))
            .count();
        let (cap, infl) = if prot {
            (self.prot_n, infl_prot)
        } else {
            // the logical cap covers both pools; scratch gets whatever the
            // protected prefix does not (`set_slot_capacity` can shrink it
            // below the physical slab)
            (
                self.lru.cap_bytes().saturating_sub(self.prot_n),
                self.inflight.len() - infl_prot,
            )
        };
        cap.saturating_sub(resident + infl)
    }
}

/// Words in the host-visible shared block (P10d's observation channel).
///
/// The router writes one `LOG_WORDS` entry per layer - `(layer, missed_mask,
/// ids[..k])` - into words `SH_LOG + layer * LOG_WORDS`, then publishes
/// `SH_HEAD = token_base + layer + 1` with a system-scope release store. The decode
/// thread polls `SH_HEAD` and reads the entries it covers, which is how it learns
/// of misses without a per-layer sync. `SH_STOP` is the host's cooperative cancel
/// for `moe_wait`, and `SH_DONE` is the token-complete marker the decode thread
/// waits for instead of a CUDA event.
const MAX_USED: usize = 16;
/// Maximum tokens in one asynchronous verify window whose routing entries can
/// coexist in the shared log.
pub const MAX_ROUTE_BATCH: usize = 9;
/// Upper bound on experts pinned for one layer by a batch (T * n_expert_used).
const MAX_PIN_IDS: usize = MAX_USED * MAX_ROUTE_BATCH;
const LOG_WORDS: usize = 2 + MAX_USED;
const SH_HEAD: usize = 0;
const SH_STOP: usize = 1;
const SH_DONE: usize = 2;
const SH_LOG: usize = 4;

/// Spins `moe_wait` may spend before giving up on an upload. One spin is a
/// nanosleep(200) plus a few loads (~125 ns measured), so this is ~12 s: a cold
/// first token reads its 8 experts per layer from disk, which measured 560 ms on
/// the slowest layer here, so the bound has to sit far above a slow *normal*
/// upload - a lost job is a bug or an I/O error, never normal operation.
/// Wall-clock timeout for a decode token's expert wait, in microseconds.
/// `moe_wait` reads `%globaltimer`, so this bounds how long the GPU can sit in
/// the spin kernel even if the host disappears (a killed process then waits at
/// most this long for context teardown instead of minutes).
const MOE_WAIT_TIMEOUT_US: u32 = 2_000_000;

/// Host address of the live `NvWeights` shared stop word, for the signal
/// handler in `nvidia::install_signal_cleanup`.
static ACTIVE_STOP_WORD: AtomicUsize = AtomicUsize::new(0);

/// Async-signal-safe cooperative cancel for the active model: sets the mapped
/// stop flag every `moe_wait`/`moe_wait_batch` polls, so a running device wait
/// exits promptly instead of blocking context teardown.
pub fn cancel_active_token() {
    let p = ACTIVE_STOP_WORD.load(Ordering::Relaxed);
    if p != 0 {
        let w = unsafe { &*(p as *const AtomicU32) };
        w.store(1, Ordering::Release);
    }
}

/// Upper bound on the experts one layer selects (the router log entry size and
/// the fused kernels' geometry both depend on it; this artifact family uses 8).
pub const MAX_EXPERTS_USED: usize = MAX_USED;

/// Which experts of one layer eviction must not touch.
///
/// A kernel of the token in flight reads the slot-table entry of every expert the
/// token selected, and `moe_wait` may be spinning on its doorbell right now. So:
/// - no token in flight: everything is evictable, nothing is pinned;
/// - token in flight, layer already routed (its log entry was seen): everything is
///   evictable except the ids it selected;
/// - token in flight, layer not routed yet: nothing may be evicted, because its
///   router may be running and about to read the doorbells.
///
/// This rule is what lets `post_expert` reuse a slot with no compute-stream fence:
/// no kernel of the current token can be reading the victim (and earlier tokens
/// have completed, since decode is one token at a time).
#[derive(Clone, Copy)]
struct Pins {
    may_evict: bool,
    ids: [u32; MAX_PIN_IDS],
    n: usize,
}

/// What the device's routing for the token in flight says so far.
struct PinState {
    /// a token's kernels are queued or running
    in_token: bool,
    /// layers whose log entry has been consumed (layers `0..head` are routable)
    head: usize,
    sel: Vec<Vec<u32>>,
    missed: Vec<u32>,
    /// Prefill wave currently being made resident for this layer: its experts
    /// must not be evicted by another post in the same wave.
    wave_layer: Option<u32>,
    wave_ids: Vec<u32>,
}

impl PinState {
    fn new(n_layer: usize, _n_used: usize) -> Self {
        PinState {
            in_token: false,
            head: 0,
            sel: vec![Vec::new(); n_layer],
            missed: vec![0; n_layer],
            wave_layer: None,
            wave_ids: Vec::new(),
        }
    }

    fn pins_for(&self, layer: usize) -> Pins {
        if !self.in_token {
            Pins {
                may_evict: true,
                ids: [0; MAX_PIN_IDS],
                n: 0,
            }
        } else if layer < self.head {
            let mut ids = [0u32; MAX_PIN_IDS];
            let src = &self.sel[layer];
            let n = src.len().min(MAX_PIN_IDS);
            ids[..n].copy_from_slice(&src[..n]);
            Pins {
                may_evict: true,
                ids,
                n,
            }
        } else {
            Pins {
                may_evict: false,
                ids: [0; MAX_PIN_IDS],
                n: 0,
            }
        }
    }

    fn wave_for(&self, layer: usize) -> &[u32] {
        if self.wave_layer == Some(layer as u32) {
            &self.wave_ids
        } else {
            &[]
        }
    }
}

/// Result of `NvWeights::post_expert`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Post {
    /// a job was submitted, or the expert was already queued/in flight
    Posted,
    /// already resident
    Resident,
    /// prefill candidate not worth a slot (too cold, or no room)
    NotAdmitted,
    /// prefill candidate blocked because its layer's selection is not known yet
    /// (the token in flight may still route to it): worth retrying later
    PinBlocked,
}

/// The whole expert cache: one slab + LRU per MoE layer, plus the uniform slot
/// count they were sized to.
struct CacheState {
    layers: Vec<Option<Layer>>,
    /// usable slots per layer (0 until `resize_cache` allocates the slabs)
    slots: usize,
}

fn slot_unit(_: &u32) -> usize {
    1
}

/// Relative routing score (0..1 vs the hottest expert of the layer) ->
/// eviction priority. Relative scores stay comparable across decay epochs;
/// raw decayed scores would make an old untouched entry look hotter than a
/// newly hot one.
fn prio_of(relative_score: f32) -> u64 {
    (relative_score.clamp(0.0, 1.0) * 1_000_000.0) as u64
}

/// One `u64` per (layer, expert, part) in the device slot table: the gate, up and
/// down base addresses of the slot that expert currently lives in. The fused MoE
/// kernels dereference it directly, so a cache hit needs no host work at all.
fn blob_bytes_geom(g: &ExpertGeom) -> usize {
    g.gate.1 + g.up.1 + g.down.1
}

/// Bytes one `warm_up` call may queue: enough to cover the queue depth the headroom
/// allows, so a run starts with the workers already streaming at link speed.
const PREFILL_QUEUE_MAX_BUDGET: usize = 128 * 1024 * 1024;
/// Tokens between ranked-target rebuilds (see `service_prefetch_inner`).
const RANK_REFRESH_TOKENS: u64 = 32;
/// Minimum interval between prefill queue-fill passes, microseconds. The decode
/// thread sits in the service loop for the whole token, so the fill work (which
/// is the only service step that can do real work) is paced rather than run on
/// every poll.
const PREFETCH_FILL_INTERVAL_US: u64 = 200;
/// Bytes the decode thread may queue per service pass.
pub const PREFETCH_CALL_BUDGET: usize = 64 * 1024 * 1024;
/// Background jobs the uploader may have queued or in flight at once. A demand
/// copy shares the one copy stream with them, so a deep speculative backlog
/// would put the token behind the prefetch it is waiting on: this bounds the
/// worst-case extra wait to the copies of this many blobs.
const PREFETCH_INFLIGHT_MAX: usize = 8;

/// Per-layer byte geometry of the stacked expert tensors: (slice base, bytes
/// per expert). Bases are 0 - each expert's slice starts at its index within
/// the tensor's data.
struct ExpertGeom {
    gate: (usize, usize),
    up: (usize, usize),
    down: (usize, usize),
    // Absolute file offset of expert 0's slice for (gate, up, down). The upload
    // threads `pread` from here. Precomputed on purpose: `GgufFile::tensor` is a
    // linear scan of the tensor index, and looking each name up per blob (plus a
    // `format!` per tensor) measured 8.7 ms/token on the decode thread, which is
    // exactly the cost P9 moved off it in the first place.
    off: [u64; 3],
    // per-tensor GGUF dtype ids (this artifact family's enum: 12 = Q4_K,
    // 13 = Q5_K, 14 = Q6_K, 23 = IQ4_XS); Unsloth Dynamic quant varies the
    // expert format per layer, so the kernels must dispatch on these
    gate_dtype: u32,
    up_dtype: u32,
    down_dtype: u32,
}

const EXPERT_TENSORS: [(&str, usize); 3] = [
    ("ffn_gate_exps.weight", 0),
    ("ffn_up_exps.weight", 1),
    ("ffn_down_exps.weight", 2),
];

/// Packed int8 dense projection: row-major signed bytes padded to a multiple of
/// 64 columns, plus one f16 scale per 32-column block per row.
pub struct PackedDense {
    pub rows: usize,
    pub k: usize,
    pub k_pad: usize,
    pub nb: usize,
    pub q: DeviceBuffer<u8>,
    pub ws: DeviceBuffer<u16>,
}

pub struct NvWeights {
    pub arch: Arch,
    pub gpu: Arc<Gpu>,
    /// rope theta decay per pair: powf(freq_base, -2/n_dims) in f32
    pub theta_scale: f32,
    /// the mapping the resident tensors were read from; kept alive because
    /// `resident`/`resident_f32` were built from its slices and the upload threads
    /// address experts by file offset derived from it (see `expert_geom`)
    #[allow(dead_code)]
    trunk: GgufFile,
    /// kept alive; row fetching for PLE is P2/P3 work
    #[allow(dead_code)]
    engram: Option<GgufFile>,
    /// resident (non-expert) tensors, raw quantized bytes
    resident: HashMap<String, DeviceBuffer<u8>>,
    /// packed int8 dense projections (phase 3); replaces their Q8_0 resident copy
    packed: HashMap<String, PackedDense>,
    /// F32 tensors (norms, router) as f32 buffers, plus the dequantized +
    /// transposed conv weights ([kern][ch] layout the kernels expect)
    resident_f32: HashMap<String, DeviceBuffer<f32>>,
    pub resident_bytes: usize,
    /// per-layer expert slice geometry, parallel to arch layers
    expert_geom: Vec<Option<ExpertGeom>>,
    /// per-layer slabs + residency bookkeeping (allocated by `resize_cache`)
    cache: Mutex<CacheState>,
    /// device slot table: [n_layer][n_expert][3] base addresses, published on the
    /// copy stream when an expert lands in a slot and cleared when it leaves
    slot_table: DeviceBuffer<u64>,
    /// device doorbell: one word per (layer, expert), set to 1 by the upload
    /// worker after the entry is written and cleared by an eviction. The router
    /// reads it to build a layer's miss mask, and `moe_wait` spins on it.
    doorbell: DeviceBuffer<u32>,
    /// host-visible shared block (mapped pinned memory): routing log, log head,
    /// stop flag, token-complete marker
    shared: MappedHost,
    /// the token in flight's routing, as far as the decode thread has consumed it
    pins: Mutex<PinState>,
    /// log entries already drained this token (lock-free fast path)
    log_seen: AtomicU32,
    /// token sequence number (also the value `mark_done` publishes)
    token_seq: AtomicU32,
    /// number of decode tokens launched via a captured graph (diagnostics/tests)
    graph_launches: AtomicU64,
    /// base of the current token's log-head values in the monotonic entry space
    token_base: AtomicU32,
    /// next unused log-head value (entries, not tokens)
    head_next: AtomicU32,
    /// tokens in the current async routing batch (1 for decode)
    batch_t: AtomicU32,
    /// `INFERRAM_NVIDIA_NOWAIT` debug bypass for `moe_wait`
    nowait: u32,
    /// expert wait timeout in microseconds (see `moe_wait`)
    wait_timeout_us: u32,
    /// pinned staging the token's logits and wait status are copied into before
    /// the done marker; the decode thread reads them straight after it
    logits_pinned: PinnedHostBuffer<f32>,
    status_pinned: PinnedHostBuffer<u32>,
    /// decayed routing frequencies: what the cache should be holding
    profile: Mutex<ExpertProfile>,
    /// background expert prefill on/off (--expert-prefill)
    prefetch: std::sync::atomic::AtomicBool,
    /// uploads the background prefill had to abandon (VRAM/driver errors); it
    /// never fails a token, so the count is the only visible trace
    prefetch_fails: std::sync::atomic::AtomicU64,
    /// host-time accounting for INFERRAM_STATS, ns: where the decode thread's time
    /// goes between the first launch of a token and the logits it returns.
    /// `t_issue` is the launch loop, `t_wait` the service loop waiting for the
    /// token-done marker (of which `t_service` is the part spent serving the
    /// cache), `t_qsa` is a long-context QSA score wait, `t_total` the whole token.
    t_issue: AtomicU64,
    t_service: AtomicU64,
    t_wait: AtomicU64,
    t_qsa: AtomicU64,
    // batched prefill counters (stats line; zero during decode-only runs)
    pf_chunks: AtomicU64,
    pf_tokens: AtomicU64,
    pf_upload_ns: AtomicU64,
    pf_upload_blobs: AtomicU64,
    pf_waves: AtomicU64,
    t_total: AtomicU64,
    /// wall time of the last prefill queue-fill pass (microseconds since epoch)
    last_fill_us: AtomicU64,
    /// split of `service_prefetch`: publishing finished uploads vs queueing new ones
    t_publish: AtomicU64,
    t_fill: AtomicU64,
    /// how often the ranked target list was rebuilt (it is not cheap)
    n_rank: AtomicU64,
    rank_epoch: AtomicU64,
    /// upload-thread job failures seen at the last stats read
    up_fails: AtomicU64,
    t_prefetch: AtomicU64,
    pub tokens: AtomicU64,
    /// prefetch targets in ranked order, most wanted first
    targets: Mutex<VecDeque<(u32, u32)>>,
    /// moves expert bytes: arena or file -> device, off the decode thread
    up: uploader::Uploader,
    /// persistent host expert arena (P11 phase 1.1). Declared AFTER `up` so
    /// the uploader's workers are stopped and joined before the arena buffer
    /// they read from is dropped.
    arena: Option<HostArena>,
    /// arena load time in ms (diagnostics)
    arena_load_ms: f64,
    /// protected/scratch pool hit counters (INFERRAM_STATS)
    hit_prot: AtomicU64,
    miss_prot: AtomicU64,
    hit_scratch: AtomicU64,
    miss_scratch: AtomicU64,
    /// MTP drafter weights when `--spec` requested them
    pub mtp: Option<mtp::MtpWeights>,
}

impl NvWeights {
    pub fn load(
        trunk_path: &Path,
        engram_path: Option<&Path>,
        reserve_mib: usize,
        load_mtp: bool,
        expert_host_arena: bool,
    ) -> R<Self> {
        let gpu = Arc::new(Gpu::new(0, reserve_mib)?);
        let trunk = GgufFile::open(trunk_path).map_err(|e| ModelError(e.to_string()))?;
        let arch = Arch::from_gguf(&trunk).map_err(|e| ModelError(e.0))?;
        let engram = match engram_path {
            Some(p) => Some(GgufFile::open(p).map_err(|e| ModelError(e.to_string()))?),
            None => {
                if !arch.ple_layers.is_empty() {
                    return Err(ModelError(format!(
                        "architecture has PLE layers {:?} but no engram file was given",
                        arch.ple_layers
                    )));
                }
                None
            }
        };
        // shared structural validation (same list the CPU backend runs)
        layout::validate_layout(&trunk, engram.as_ref(), &arch)?;

        // The attention kernel's shared-memory score array and the cell buffer are
        // sized forward::MAX_DENSE_CELLS, which must cover the artifact's selection
        // width (top_k + ratio - 1). Checking it here turns "new artifact needs a
        // wider kernel" into a load error instead of a mid-generation failure.
        if arch.compress_ratios.iter().any(|&r| r > 0) {
            let ratio_max = arch.compress_ratios.iter().copied().max().unwrap_or(1);
            let width = arch.indexer_top_k + ratio_max.saturating_sub(1);
            if width > forward::MAX_DENSE_CELLS {
                return Err(ModelError(format!(
                    "QSA selection width {width} (top_k {} + ratio {ratio_max} - 1) exceeds the kernel bound {}; this build cannot serve the artifact",
                    arch.indexer_top_k, forward::MAX_DENSE_CELLS
                )));
            }
            if arch.indexer_dim == 0 || arch.indexer_n_heads == 0 || arch.indexer_dim > 128 {
                return Err(ModelError(format!(
                    "unsupported indexer shape (dim {}, heads {})",
                    arch.indexer_dim, arch.indexer_n_heads
                )));
            }
        }

        let mut resident = HashMap::new();
        let mut packed = HashMap::new();
        let mut resident_f32 = HashMap::new();
        let mut resident_bytes = 0usize;
        let mut expert_geom = Vec::with_capacity(arch.n_layer);

        for il in 0..arch.n_layer {
            let prefix = format!("blk.{il}.");
            let mut geom = None;
            for info in trunk.tensors() {
                if !info.name.starts_with(&prefix) {
                    continue;
                }
                let suffix = &info.name[prefix.len()..];
                let slot = EXPERT_TENSORS.iter().position(|(n, _)| *n == suffix);
                let byte_size = info.byte_size().ok_or_else(|| {
                    ModelError(format!("tensor {}: unknown dtype geometry", info.name))
                })? as usize;
                match slot {
                    Some(s) => {
                        if !byte_size.is_multiple_of(arch.n_expert) {
                            return Err(ModelError(format!(
                                "tensor {}: {byte_size} bytes not divisible by {} experts",
                                info.name, arch.n_expert
                            )));
                        }
                        let slice = (0, byte_size / arch.n_expert);
                        // expert 0 starts at the tensor's own data offset
                        let (foff, _) = trunk
                            .tensor_file_range(info, 0, slice.1 as u64)
                            .map_err(|e| ModelError(e.to_string()))?;
                        let g = geom.get_or_insert(ExpertGeom {
                            gate: (0, 0),
                            up: (0, 0),
                            down: (0, 0),
                            off: [0; 3],
                            gate_dtype: 0,
                            up_dtype: 0,
                            down_dtype: 0,
                        });
                        match s {
                            0 => {
                                g.gate = slice;
                                g.off[0] = foff;
                                g.gate_dtype = info.dtype;
                            }
                            1 => {
                                g.up = slice;
                                g.off[1] = foff;
                                g.up_dtype = info.dtype;
                            }
                            _ => {
                                g.down = slice;
                                g.off[2] = foff;
                                g.down_dtype = info.dtype;
                            }
                        }
                    }
                    None => {
                        resident_bytes += Self::upload_resident(
                            &trunk,
                            &gpu,
                            info,
                            &mut resident,
                            &mut packed,
                            &mut resident_f32,
                        )?;
                    }
                }
            }
            expert_geom.push(geom);
        }

        // non-layer tensors the forward needs: embedding, output head, output HC
        for name in [
            "token_embd.weight",
            "output.weight",
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
        ] {
            if let Some(info) = trunk.tensor(name) {
                resident_bytes += Self::upload_resident(
                    &trunk,
                    &gpu,
                    info,
                    &mut resident,
                    &mut packed,
                    &mut resident_f32,
                )?;
            }
        }

        // MTP drafter block (`blk.<n_layer>`, blk.40): draft-only weights. The
        // dense projections are requantized to Q8_0 so the existing Q8 kernels
        // serve the drafter; routed experts stay raw Q5_K and are all resident.
        let mut mtp_weights: Option<mtp::MtpWeights> = None;
        if load_mtp {
            if arch.n_mtp != 1 {
                return Err(ModelError(format!(
                    "--spec needs exactly one MTP block, artifact has {}",
                    arch.n_mtp
                )));
            }
            let b = format!("blk.{}.", arch.n_layer);
            let requant = [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "hc_attn_down_inject.weight",
                "hc_attn_up.weight",
                "hc_ffn_down_inject.weight",
                "hc_ffn_up.weight",
                "nextn.hc_head_down.weight",
                "nextn.hc_head_up.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ];
            for info in trunk.tensors() {
                if !info.name.starts_with(&b) {
                    continue;
                }
                let suffix = &info.name[b.len()..];
                if suffix.starts_with("indexer.") {
                    continue;
                }
                if EXPERT_TENSORS.iter().any(|(n, _)| *n == suffix) {
                    resident_bytes += Self::upload_resident(
                        &trunk,
                        &gpu,
                        info,
                        &mut resident,
                        &mut packed,
                        &mut resident_f32,
                    )?;
                    continue;
                }
                if suffix == "nextn.eh_proj.weight" {
                    let byte_size = info.byte_size().ok_or_else(|| {
                        ModelError(format!("tensor {}: unknown dtype geometry", info.name))
                    })? as usize;
                    let data = trunk
                        .tensor_data_range(info, 0, byte_size as u64)
                        .map_err(|e| ModelError(e.to_string()))?;
                    let (emb, hid) = mtp::split_eh_proj_q8_0(data, info.dtype, arch.n_embd)?;
                    let emb_name = format!("{b}nextn.fc_embedding.weight");
                    let hid_name = format!("{b}nextn.fc_hidden.weight");
                    let emb_p = Self::pack_q8_0(&gpu, &emb, arch.n_embd, arch.n_embd)?;
                    let hid_p = Self::pack_q8_0(&gpu, &hid, arch.n_embd, arch.n_embd)?;
                    resident_bytes += emb_p.q.len() + emb_p.ws.len() * 2;
                    resident_bytes += hid_p.q.len() + hid_p.ws.len() * 2;
                    packed.insert(emb_name, emb_p);
                    packed.insert(hid_name, hid_p);
                    continue;
                }
                if requant.contains(&suffix) {
                    if info.dims.len() != 2 {
                        return Err(ModelError(format!(
                            "tensor {}: expected 2-D dense matrix, dims {:?}",
                            info.name, info.dims
                        )));
                    }
                    let cols = info.dims[0] as usize;
                    let rows = info.dims[1] as usize;
                    let byte_size = info.byte_size().ok_or_else(|| {
                        ModelError(format!("tensor {}: unknown dtype geometry", info.name))
                    })? as usize;
                    let data = trunk
                        .tensor_data_range(info, 0, byte_size as u64)
                        .map_err(|e| ModelError(e.to_string()))?;
                    let q8 = mtp::requant_tensor_q8_0(data, info.dtype, rows, cols)?;
                    let pk = Self::pack_q8_0(&gpu, &q8, cols, rows)?;
                    resident_bytes += pk.q.len() + pk.ws.len() * 2;
                    packed.insert(info.name.clone(), pk);
                    continue;
                }
                resident_bytes += Self::upload_resident(
                    &trunk,
                    &gpu,
                    info,
                    &mut resident,
                    &mut packed,
                    &mut resident_f32,
                )?;
            }
            let gate_name = format!("{b}ffn_gate_exps.weight");
            let up_name = format!("{b}ffn_up_exps.weight");
            let down_name = format!("{b}ffn_down_exps.weight");
            let n_exp = arch.n_expert;
            let expect_stride = 512 * 8 * 176usize; // 512x2048 Q5_K
            let gate = resident
                .get(&gate_name)
                .ok_or_else(|| ModelError(format!("MTP tensor {gate_name} missing")))?;
            let up = resident
                .get(&up_name)
                .ok_or_else(|| ModelError(format!("MTP tensor {up_name} missing")))?;
            let down = resident
                .get(&down_name)
                .ok_or_else(|| ModelError(format!("MTP tensor {down_name} missing")))?;
            if gate.len() != n_exp * expect_stride
                || up.len() != n_exp * expect_stride
                || down.len() != n_exp * expect_stride
            {
                return Err(ModelError(
                    "MTP routed experts are not 256 x Q5_K 512x2048".into(),
                ));
            }
            let mut table = vec![0u64; n_exp * 3];
            for e in 0..n_exp {
                let off = (e * expect_stride) as u64;
                table[e * 3] = gate.cu_deviceptr() + off;
                table[e * 3 + 1] = up.cu_deviceptr() + off;
                table[e * 3 + 2] = down.cu_deviceptr() + off;
            }
            let table_buf = DeviceBuffer::from_host(&gpu.stream, table.as_slice())
                .map_err(|e| ModelError(format!("MTP expert table upload: {e:?}")))?;
            eprintln!(
                "nvidia: MTP drafter loaded ({} dense/raw tensors, {} resident experts)",
                requant.len() + 3,
                n_exp
            );
            mtp_weights = Some(mtp::MtpWeights {
                table: table_buf,
                n_expert: n_exp,
            });
        }

        let prof_dims = (arch.n_layer, arch.n_expert);
        // The expert cache is not sized here: the per-layer slabs are allocated by
        // `resize_cache` once a session exists and the driver can say how much VRAM
        // is actually left (a session costs ~0.5 GiB, which has to come out of the
        // cache budget before the slabs are carved). Until then the cache has no
        // slots and only the slot table exists.
        let slot_table = DeviceBuffer::<u64>::zeroed(&gpu.stream, prof_dims.0 * prof_dims.1 * 3)
            .map_err(|e| ModelError(format!("slot table alloc: {e:?}")))?;
        let doorbell = DeviceBuffer::<u32>::zeroed(&gpu.stream, prof_dims.0 * prof_dims.1)
            .map_err(|e| ModelError(format!("doorbell alloc: {e:?}")))?;
        let shared =
            MappedHost::zeroed(&gpu.ctx, SH_LOG + prof_dims.0 * MAX_ROUTE_BATCH * LOG_WORDS)?;
        let cache = Mutex::new(CacheState {
            layers: (0..prof_dims.0).map(|_| None).collect(),
            slots: 0,
        });
        // The pinned ring slot has to hold the largest single expert tensor of any
        // layer, so size it from the geometry rather than a constant: Unsloth
        // Dynamic varies the expert format per layer (Q4_K/Q5_K/Q6_K/IQ4_XS).
        // P11 phase 1.1: persistent host expert arena. One stable allocation
        // holding every expert part, so an upload is a single copy from a
        // fixed source address instead of a per-miss pread through the page
        // cache. Enabled when it fits host RAM; the file-backed uploader
        // stays the fallback.
        let mut arena: Option<HostArena> = None;
        let mut arena_load_ms = 0.0f64;
        if expert_host_arena {
            // Debug knob (dev/doc/env-vars.md): shrink the 4 GiB preflight
            // headroom for A/B measurements on roomy machines.
            let headroom_mib: usize = std::env::var("INFERRAM_ARENA_HEADROOM_MIB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4096);
            let spec = ArenaSpec {
                n_expert: arch.n_expert,
                layers: expert_geom
                    .iter()
                    .map(|g| match g {
                        Some(g) => [
                            TensorSpan {
                                file_off: g.off[0],
                                per_expert: g.gate.1,
                            },
                            TensorSpan {
                                file_off: g.off[1],
                                per_expert: g.up.1,
                            },
                            TensorSpan {
                                file_off: g.off[2],
                                per_expert: g.down.1,
                            },
                        ],
                        None => [TensorSpan::default(); 3],
                    })
                    .collect(),
            };
            if spec.fits_host_ram(headroom_mib * 1024 * 1024) {
                match HostArena::load(trunk_path, &spec) {
                    Ok((a, ms)) => {
                        arena_load_ms = ms;
                        eprintln!(
                            "nvidia: expert host arena {:.1} GiB {} in {:.0} ms",
                            a.bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                            if a.registered() {
                                "pinned"
                            } else {
                                "pageable (register failed)"
                            },
                            ms
                        );
                        arena = Some(a);
                    }
                    Err(e) => eprintln!(
                        "nvidia: expert host arena unavailable ({e}); using file-backed uploads"
                    ),
                }
            } else {
                eprintln!(
                    "nvidia: expert host arena skipped: {:.1} GiB does not fit host RAM minus {} MiB headroom (file-backed uploads; --expert-host-arena off silences this)",
                    spec.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                    headroom_mib
                );
            }
        }
        let slot = expert_geom
            .iter()
            .flatten()
            .map(|g| g.gate.1.max(g.up.1).max(g.down.1))
            .max()
            .unwrap_or(0)
            .div_ceil(64 * 1024)
            * (64 * 1024);
        let up = uploader::Uploader::start(
            Arc::new(uploader::Ctx::new(gpu.clone(), trunk.path())?),
            slot.max(64 * 1024),
        )?;

        let theta_scale = (arch.rope_freq_base as f32).powf(-2.0 / arch.rope_dim_count as f32);
        let n_expert_used = arch.n_expert_used;
        let n_vocab = arch.vocab;
        let logits_pinned_buf = PinnedHostBuffer::zeroed(&gpu.ctx, n_vocab)
            .map_err(|e| ModelError(format!("logits staging: {e:?}")))?;
        let status_pinned_buf = PinnedHostBuffer::zeroed(&gpu.ctx, prof_dims.0)
            .map_err(|e| ModelError(format!("status staging: {e:?}")))?;
        let weights = NvWeights {
            arch,
            gpu,
            theta_scale,
            trunk,
            engram,
            resident,
            packed,
            resident_f32,
            resident_bytes,
            expert_geom,
            cache,
            slot_table,
            doorbell,
            shared,
            pins: Mutex::new(PinState::new(prof_dims.0, n_expert_used)),
            log_seen: AtomicU32::new(0),
            token_seq: AtomicU32::new(0),
            graph_launches: AtomicU64::new(0),
            token_base: AtomicU32::new(0),
            head_next: AtomicU32::new(0),
            batch_t: AtomicU32::new(1),
            nowait: u32::from(std::env::var("INFERRAM_NVIDIA_NOWAIT").ok().as_deref() == Some("1")),
            wait_timeout_us: MOE_WAIT_TIMEOUT_US,
            logits_pinned: logits_pinned_buf,
            status_pinned: status_pinned_buf,
            profile: Mutex::new(ExpertProfile::new(prof_dims.0, prof_dims.1)),
            prefetch: std::sync::atomic::AtomicBool::new(true),
            prefetch_fails: std::sync::atomic::AtomicU64::new(0),
            last_fill_us: AtomicU64::new(0),
            t_publish: AtomicU64::new(0),
            t_fill: AtomicU64::new(0),
            n_rank: AtomicU64::new(0),
            t_issue: AtomicU64::new(0),
            t_service: AtomicU64::new(0),
            t_wait: AtomicU64::new(0),
            t_qsa: AtomicU64::new(0),
            pf_chunks: AtomicU64::new(0),
            pf_tokens: AtomicU64::new(0),
            pf_upload_ns: AtomicU64::new(0),
            pf_upload_blobs: AtomicU64::new(0),
            pf_waves: AtomicU64::new(0),
            t_total: AtomicU64::new(0),
            rank_epoch: AtomicU64::new(0),
            up_fails: AtomicU64::new(0),
            t_prefetch: AtomicU64::new(0),
            tokens: AtomicU64::new(0),
            targets: Mutex::new(VecDeque::new()),
            up,
            arena,
            arena_load_ms,
            hit_prot: AtomicU64::new(0),
            miss_prot: AtomicU64::new(0),
            hit_scratch: AtomicU64::new(0),
            miss_scratch: AtomicU64::new(0),
            mtp: mtp_weights,
        };
        ACTIVE_STOP_WORD.store(
            weights
                .shared
                .host_word_addr(crate::backend::nvidia::weights::SH_STOP),
            Ordering::Relaxed,
        );
        Ok(weights)
    }

    /// Address of the 24-byte slot-table entry for one (layer, expert).
    fn table_entry(&self, layer: u32, expert: u32) -> u64 {
        self.slot_table.cu_deviceptr()
            + (((layer as usize * self.arch.n_expert + expert as usize) * 3) * 8) as u64
    }

    /// The device slot table the fused MoE kernels dereference: one `u64` base
    /// address per (layer, expert, part). It lives in the weights, not in the
    /// per-forward scratch, so its addresses are constant for the life of the
    /// model - which is also what a captured graph needs.
    pub fn slot_table(&self) -> &DeviceBuffer<u64> {
        &self.slot_table
    }

    /// Device doorbell array (`n_layer * n_expert` words, 1 = published).
    pub fn doorbell(&self) -> &DeviceBuffer<u32> {
        &self.doorbell
    }

    /// The host-visible shared block.
    pub fn shared(&self) -> &MappedHost {
        &self.shared
    }

    /// `(device address, words)` of one layer's routing-log entry.
    pub fn shared_log(&self, layer: usize) -> (u64, usize) {
        self.shared
            .dev_slice(SH_LOG + layer * LOG_WORDS, 2 + self.arch.n_expert_used)
    }

    /// `(device address, words)` of the whole routing log (all batch slots).
    pub fn shared_log_all(&self) -> (u64, usize) {
        self.shared
            .dev_slice(SH_LOG, self.arch.n_layer * MAX_ROUTE_BATCH * LOG_WORDS)
    }

    /// `(device address, words)` of the shared log head.
    pub fn shared_head(&self) -> (u64, usize) {
        self.shared.dev_slice(SH_HEAD, 1)
    }

    /// `(device address, words)` of the shared cooperative stop flag.
    pub fn shared_stop(&self) -> (u64, usize) {
        self.shared.dev_slice(SH_STOP, 1)
    }

    /// `(device address, words)` of the shared token-done marker.
    pub fn shared_done(&self) -> (u64, usize) {
        self.shared.dev_slice(SH_DONE, 1)
    }

    /// Pinned staging for a token's logits D2H.
    pub fn logits_pinned(&self) -> &PinnedHostBuffer<f32> {
        &self.logits_pinned
    }

    /// Pinned staging for a token's `moe_wait` status words.
    pub fn status_pinned(&self) -> &PinnedHostBuffer<u32> {
        &self.status_pinned
    }

    /// Wall-clock timeout for `moe_wait`/`moe_wait_batch`, in microseconds.
    pub fn wait_timeout_us(&self) -> u32 {
        self.wait_timeout_us
    }

    /// Non-zero when `INFERRAM_NVIDIA_NOWAIT` is set: the decode path then skips
    /// launching `moe_wait` (a debug bypass for a suspected wait bug).
    pub fn wait_bypass(&self) -> u32 {
        self.nowait
    }

    /// Bytes one slot costs across every MoE layer at once (Unsloth Dynamic makes
    /// this differ per layer, so the slab count is sized from the sum).
    fn per_slot_bytes(&self) -> usize {
        self.expert_geom
            .iter()
            .flatten()
            .map(blob_bytes_geom)
            .sum::<usize>()
            .max(1)
    }

    /// Is this expert resident right now (no upload, no counters, no recency)?
    fn is_resident(&self, layer: u32, expert: u32) -> bool {
        self.cache
            .lock()
            .unwrap()
            .layers
            .get(layer as usize)
            .and_then(|l| l.as_ref())
            .is_some_and(|l| l.lru.peek(&expert).is_some())
    }

    /// Give a reserved slot back after a failed upload.
    fn release_inflight(&self, layer: u32, expert: u32) {
        let mut st = self.cache.lock().unwrap();
        if let Some(l) = st.layers.get_mut(layer as usize).and_then(|l| l.as_mut()) {
            if let Some(slot) = l.inflight.remove(&expert) {
                put_free(l, slot);
            }
        }
    }

    /// Unpublish one expert: drop its doorbell, then clear its slot-table entry,
    /// both on the copy stream (the doorbell first, so a waiter never observes a
    /// live bell over a cleared entry). Everything this thread does on the copy
    /// stream afterwards - the upload that reuses the slot - is ordered behind
    /// both.
    ///
    /// No compute-stream fence is needed, and that is a consequence of `Pins`: the
    /// victim is never an expert the token in flight selected, so no queued kernel
    /// of this token reads its bytes; earlier tokens have completed (decode runs
    /// one token at a time); and no later token has been launched. The next token's
    /// router will see the cleared doorbell and treat it as a miss, which is the
    /// correct answer for a slot that is being reused.
    fn invalidate(&self, layer: u32, expert: u32) -> R<()> {
        let bell = self.doorbell_word(layer, expert);
        uploader::write_u32(&self.gpu.copy_stream, bell, 0)?;
        uploader::write_entry(&self.gpu.copy_stream, self.table_entry(layer, expert), None)
    }

    /// Device address of one (layer, expert) doorbell word.
    fn doorbell_word(&self, layer: u32, expert: u32) -> u64 {
        self.doorbell.cu_deviceptr()
            + ((layer as usize * self.arch.n_expert + expert as usize) * 4) as u64
    }

    /// Reserve a slab slot for one expert and queue its upload, unless it is
    /// already resident or already on its way. `urgent` is the demand path (a token
    /// is waiting, so it may evict anything and jumps the queue); otherwise the
    /// prefetch rule applies and an entry that cannot out-rank the coldest resident
    /// is not worth a slot.
    ///
    /// The slot is reserved *here*, before the job is posted, so an upload never
    /// allocates and no two uploads can target the same slot.
    fn post_expert(&self, layer: u32, expert: u32, urgent: bool) -> R<Post> {
        let li = layer as usize;
        let geom = self
            .expert_geom
            .get(li)
            .and_then(|g| g.as_ref())
            .ok_or_else(|| ModelError(format!("layer {layer}: no expert geometry")))?;
        if expert as usize >= self.arch.n_expert {
            return Err(ModelError(format!("expert {expert} out of range")));
        }
        // Source ranges for the worker; computed before the lock so the cache
        // critical section stays tiny. With the host arena the parts are
        // stable pinned pointers; without it they are file offsets.
        let per = [geom.gate.1, geom.up.1, geom.down.1];
        for (&plen, &poff) in per.iter().zip(geom.off.iter()) {
            if plen == 0 || poff == 0 {
                return Err(ModelError(format!(
                    "layer {layer}: incomplete expert geometry"
                )));
            }
        }
        let idx = li * self.arch.n_expert + expert as usize;
        let mut src = [0usize; 3];
        let mut off = [0u64; 3];
        if let Some(a) = self.arena.as_ref() {
            if per.iter().enumerate().all(|(i, &p)| a.src(idx, i).1 == p) {
                for (i, s) in src.iter_mut().enumerate() {
                    *s = a.src(idx, i).0 as usize;
                }
            } else {
                // arena geometry mismatch (should not happen): fall back
                for (i, o) in off.iter_mut().enumerate() {
                    *o = geom.off[i] + expert as u64 * per[i] as u64;
                }
            }
        } else {
            // the tensors are stacked along the expert axis, so a blob's slice is a
            // fixed stride from a precomputed base (bounds were checked at load)
            for (i, o) in off.iter_mut().enumerate() {
                *o = geom.off[i] + expert as u64 * per[i] as u64;
            }
        }
        let prio = self.profile_prio(li, expert as usize);
        let (pins, wave) = {
            let p = self.pins.lock().unwrap();
            (p.pins_for(li), p.wave_for(li).to_vec())
        };
        let n_used = self.arch.n_expert_used;

        let mut st = self.cache.lock().unwrap();
        let Some(l) = st.layers[li].as_mut() else {
            return Err(ModelError(format!(
                "layer {layer}: expert cache is not allocated (no session?)"
            )));
        };
        if l.lru.peek(&expert).is_some() {
            return Ok(Post::Resident);
        }
        if l.inflight.contains_key(&expert) {
            drop(st);
            if urgent {
                self.up.promote((layer, expert));
            }
            return Ok(Post::Posted);
        }
        // Pool choice: profile-protected experts live in the protected slot
        // prefix, everything else streams through the scratch tail. Demand
        // misses evict only within their own pool; protected entries are
        // never handed to a scratch expert and prompt waves never evict a
        // protected resident.
        let is_prot = l.lru.is_protected(&expert);
        let room = l.pool_room(is_prot);
        let free_empty = if is_prot {
            l.free_prot.is_empty()
        } else {
            l.free_scratch.is_empty()
        };
        // Background prefill must leave the next routing room to land in:
        // keep `n_used` slots of scratch room, and once the headroom is at
        // that floor replace the coldest scratch resident instead - but never
        // one the token in flight selected. The protected pool fills by
        // design, so its floor is 0.
        let floor = if is_prot { 0 } else { n_used };
        let evict = if urgent {
            room == 0 || free_empty
        } else if room <= floor {
            if !pins.may_evict {
                return Ok(Post::PinBlocked);
            }
            let cold = if is_prot {
                l.lru.coldest_protected_except(&pins.ids[..pins.n])
            } else {
                l.lru.coldest_unprotected_except(&pins.ids[..pins.n], &wave)
            };
            match cold {
                Some(c) if prio > c => true,
                _ => return Ok(Post::NotAdmitted),
            }
        } else {
            free_empty
        };
        let slot = if evict {
            if !pins.may_evict {
                return Ok(Post::PinBlocked);
            }
            let evicted = if is_prot {
                l.lru.evict_coldest_protected(1, &pins.ids[..pins.n])
            } else {
                l.lru
                    .evict_coldest_unprotected(1, &pins.ids[..pins.n], &wave)
            };
            match evicted.into_iter().next() {
                Some((old_expert, old_slot)) => {
                    self.invalidate(layer, old_expert)?;
                    old_slot
                }
                None => {
                    return if urgent {
                        Err(ModelError(format!(
                            "layer {layer}: no evictable {} expert slot ({} of {} resident, all pinned by the token in flight)",
                            if is_prot { "protected" } else { "scratch" },
                            l.lru.len(),
                            l.slab.slots
                        )))
                    } else {
                        Ok(Post::NotAdmitted)
                    };
                }
            }
        } else if is_prot {
            l.free_prot.pop().expect("free protected slot")
        } else {
            l.free_scratch.pop().expect("free scratch slot")
        };
        let dst = l.slab.addr(slot as usize);
        l.inflight.insert(expert, slot);
        drop(st);
        self.up.submit(uploader::Job {
            key: (layer, expert),
            src,
            len: per,
            off,
            dst,
            entry: self.table_entry(layer, expert),
            doorbell: self.doorbell_word(layer, expert),
            urgent,
        });
        Ok(Post::Posted)
    }

    /// Move a finished upload from `inflight` into the resident set.
    fn publish(&self, layer: u32, expert: u32, prio: u64) -> R<()> {
        let (pins, wave) = {
            let p = self.pins.lock().unwrap();
            (
                p.pins_for(layer as usize),
                p.wave_for(layer as usize).to_vec(),
            )
        };
        let mut st = self.cache.lock().unwrap();
        let Some(l) = st.layers.get_mut(layer as usize).and_then(|l| l.as_mut()) else {
            return Ok(());
        };
        let Some(slot) = l.inflight.remove(&expert) else {
            return Ok(());
        };
        // `post_expert` reserved a slot within the logical capacity, so this insert
        // does not evict - unless the capacity shrank while the upload was running
        let evicted = l.lru.insert(expert, slot, prio);
        for (old_expert, old_slot) in evicted {
            if pins.ids[..pins.n].contains(&old_expert) || wave.contains(&old_expert) {
                // unreachable by construction: the token or prefill wave still
                // needs this expert, and its slot has been handed to someone else
                return Err(ModelError(format!(
                    "layer {layer}: publish evicted pinned expert {old_expert}"
                )));
            }
            put_free(l, old_slot);
            self.invalidate(layer, old_expert)?;
        }
        Ok(())
    }

    /// Wait for one expert to be resident and published, uploading it if the
    /// prefetch has not already brought it in.
    fn wait_expert(&self, layer: u32, expert: u32) -> R<()> {
        let prio = self.profile_prio(layer as usize, expert as usize);
        let mut hit = false;
        {
            let mut st = self.cache.lock().unwrap();
            let li = layer as usize;
            let Some(l) = st.layers[li].as_mut() else {
                return Err(ModelError(format!(
                    "layer {layer}: expert cache is not allocated (no session?)"
                )));
            };
            // one lookup per selection: hit refreshes recency, miss counts once
            if l.lru.get(&expert, prio).is_some() {
                hit = true;
            } else if !l.inflight.contains_key(&expert) {
                drop(st);
                self.post_expert(layer, expert, true)?;
            }
        }
        self.pool_hit(layer as usize, expert, hit);
        if hit {
            return Ok(());
        }
        let got = self.up.wait_for((layer, expert));
        let ev = match got {
            Ok(ev) => ev,
            Err(e) => {
                self.release_inflight(layer, expert);
                return Err(e);
            }
        };
        // the kernels get raw device pointers out of the table (bypassing
        // cuda-core's lease tracking), so the compute stream must be ordered
        // after the copies *and* their slot-table publication
        self.gpu
            .stream
            .wait(&ev)
            .map_err(|e| ModelError(format!("stream wait: {e:?}")))?;
        self.publish(layer, expert, prio)
    }

    /// Read-only residency probe (no recency, counters, or upload).
    pub(crate) fn expert_is_resident(&self, layer: u32, expert: u32) -> bool {
        self.is_resident(layer, expert)
    }

    /// Start a prefill wave: pin every expert in `experts` against eviction,
    /// then queue all misses. Pinned wave members stay protected until
    /// `expert_resident_end`. Posting in reverse offsets the uploader's urgent
    /// `push_front` so sub-wave 0 is queued first.
    pub(crate) fn expert_resident_begin(&self, layer: u32, experts: &[u32]) -> R<()> {
        {
            let mut p = self.pins.lock().unwrap();
            p.wave_layer = Some(layer);
            p.wave_ids.clear();
            p.wave_ids.extend_from_slice(experts);
        }
        let res = (|| -> R<()> {
            for &e in experts.iter().rev() {
                self.post_expert(layer, e, true)?;
            }
            Ok(())
        })();
        if res.is_err() {
            self.expert_resident_end(layer);
        }
        res
    }

    /// Wait for and publish `experts` (a prefix/subset of the active wave).
    pub(crate) fn expert_resident_wait(&self, layer: u32, experts: &[u32]) -> R<()> {
        for &e in experts {
            self.wait_expert(layer, e)?;
        }
        Ok(())
    }

    /// Clear the wave pin even if a wait failed.
    pub(crate) fn expert_resident_end(&self, layer: u32) {
        let mut p = self.pins.lock().unwrap();
        if p.wave_layer == Some(layer) {
            p.wave_layer = None;
            p.wave_ids.clear();
        }
    }

    /// Blocking demand load: used by tests and tools outside the decode loop.
    /// The decode path never calls this - it posts misses asynchronously and lets
    /// `moe_wait` spin on the doorbell.
    pub fn expert_resident(&self, layer: u32, experts: &[u32]) -> R<()> {
        self.expert_resident_begin(layer, experts)?;
        let res = self.expert_resident_wait(layer, experts);
        self.expert_resident_end(layer);
        res
    }

    /// How many distinct experts a prefill wave can make resident in this
    /// layer at once: the *scratch* partition minus scratch uploads already
    /// in flight. Protected slots are never wave room (P11 phase 1.2), so a
    /// prompt streams its experts through the scratch tail only.
    pub fn layer_batch_slots(&self, layer: u32) -> usize {
        let st = self.cache.lock().unwrap();
        match st.layers.get(layer as usize).and_then(|l| l.as_ref()) {
            Some(l) => {
                let infl_prot = l.inflight.keys().filter(|e| l.lru.is_protected(e)).count();
                l.lru
                    .cap_bytes()
                    .saturating_sub(l.prot_n)
                    .saturating_sub(l.inflight.len() - infl_prot)
            }
            None => 0,
        }
    }

    /// (gate, up, down) GGUF dtype ids for a layer's expert tensors.
    pub fn expert_dtypes(&self, layer: u32) -> R<(u32, u32, u32)> {
        let g = self
            .expert_geom
            .get(layer as usize)
            .and_then(|g| g.as_ref())
            .ok_or_else(|| ModelError(format!("layer {layer}: no expert geometry")))?;
        Ok((g.gate_dtype, g.up_dtype, g.down_dtype))
    }

    /// (gate, up, down) byte sizes of one expert of a layer.
    pub fn expert_bytes(&self, layer: u32) -> R<(usize, usize, usize)> {
        let g = self
            .expert_geom
            .get(layer as usize)
            .and_then(|g| g.as_ref())
            .ok_or_else(|| ModelError(format!("layer {layer}: no expert geometry")))?;
        Ok((g.gate.1, g.up.1, g.down.1))
    }

    /// Host mmap slices of one expert's (gate, up, down) weights, for the
    /// prefill CPU share path. The slices borrow the trunk mapping held by
    /// `NvWeights` and stay valid for its lifetime.
    pub fn host_expert_slices(&self, layer: usize, expert: usize) -> R<(&[u8], &[u8], &[u8])> {
        let g = self
            .expert_geom
            .get(layer)
            .and_then(|g| g.as_ref())
            .ok_or_else(|| ModelError(format!("layer {layer}: no expert geometry")))?;
        let gate = self
            .trunk
            .file_range(g.off[0] + (expert * g.gate.1) as u64, g.gate.1)
            .map_err(|e| ModelError(e.to_string()))?;
        let up = self
            .trunk
            .file_range(g.off[1] + (expert * g.up.1) as u64, g.up.1)
            .map_err(|e| ModelError(e.to_string()))?;
        let down = self
            .trunk
            .file_range(g.off[2] + (expert * g.down.1) as u64, g.down.1)
            .map_err(|e| ModelError(e.to_string()))?;
        Ok((gate, up, down))
    }

    /// Allocate the per-layer expert slabs against the VRAM that is free right now
    /// (free minus the reserve and the scratch allowance, minus `extra_reserved`)
    /// and size the per-layer caches to the slots that fit.
    ///
    /// Called from `new_session`, after the session buffers exist, so the
    /// measurement includes them - the same rule the old byte-budgeted cache used,
    /// except that the budget now has to be turned into a *fixed* allocation.
    ///
    /// The slabs are allocated once for the life of the process; a later call is a
    /// no-op. Use `set_slot_capacity` to shrink the logical capacity explicitly.
    pub fn resize_cache(&self, extra_reserved: usize) -> R<()> {
        let cap = match self.gpu.cache_capacity_bytes() {
            Ok(c) => crate::backend::nvidia::device::cache_capacity(c, extra_reserved),
            Err(_) => self
                .gpu
                .budget_bytes
                .saturating_sub(self.resident_bytes + extra_reserved),
        };
        let per_slot = self.per_slot_bytes();
        // one extra slot per layer is the reserved slot 0 (never handed out)
        let want = (cap / per_slot).saturating_sub(1);
        // The slabs are one fixed allocation for the life of the process, and they
        // were sized *around* the session. A later call must not re-measure: free
        // VRAM now excludes our own slab, so it would conclude the budget collapsed
        // and shrink the cache to nothing.
        if self.cache.lock().unwrap().slots > 0 {
            return Ok(());
        }
        if want == 0 {
            return Err(ModelError(format!(
                "expert cache: {cap} bytes of VRAM free for a slot of {per_slot} bytes across {} layers - nothing to allocate (raise --vram-reserve-mib headroom by lowering it, or free VRAM)",
                self.expert_geom.iter().flatten().count()
            )));
        }
        // Protected/scratch partition (P11 phase 1.2). The scratch tail is a
        // quarter of the slab clamped to 16..40 (Strata's prompt-streaming
        // window), never below one routing's worth, and capped so at least
        // `n_used + 8` slots stay protected whenever the slab can spare them.
        let n_used = self.arch.n_expert_used;
        let scratch_target = if want <= n_used + 8 {
            want
        } else {
            (want / 8).clamp(8, 16).max(n_used).min(want - (n_used + 8))
        };
        let prot_target = want - scratch_target;
        // Protected ids: the top-ranked profile experts of each layer. A
        // layer with no recorded usage protects nothing, and the protected
        // slot count shrinks to the ids it actually has - an empty profile
        // must not strand slots that nothing can fill.
        let profile = self.profile.lock().unwrap();
        let mut layers: Vec<Option<Layer>> = Vec::with_capacity(self.expert_geom.len());
        for (li, g) in self.expert_geom.iter().enumerate() {
            let Some(g) = g else {
                layers.push(None);
                continue;
            };
            let prot_ids: Vec<u32> = profile
                .ranked(li)
                .iter()
                .take(prot_target)
                .filter(|&&e| profile.score(li, e) > 0.0)
                .map(|&e| e as u32)
                .collect();
            let prot_n = prot_ids.len();
            let strides = [g.gate.1, g.up.1, g.down.1];
            let n = want + 1; // slot 0 is reserved
            let alloc = |bytes: usize| -> R<DeviceBuffer<u8>> {
                // SAFETY: a slab slot is read only after a slot-table entry points
                // at it and the copy that published it has completed (the
                // publication write and the copies share the copy stream); nothing
                // reads it before. Stream-ordered on the copy stream, which is
                // where every upload writes.
                unsafe { DeviceBuffer::uninitialized_async(&self.gpu.copy_stream, bytes) }
                    .map_err(|e| ModelError(format!("expert slab layer {li}: {e:?}")))
            };
            let slab = LayerSlab {
                gate: alloc(n * strides[0])?,
                up: alloc(n * strides[1])?,
                down: alloc(n * strides[2])?,
                strides,
                slots: want,
            };
            let mut lru = LruCache::new(want, slot_unit);
            lru.set_protected(prot_ids);
            layers.push(Some(Layer {
                slab,
                lru,
                free_prot: (1..=prot_n as u32).rev().collect(),
                free_scratch: ((prot_n + 1) as u32..=want as u32).rev().collect(),
                prot_n,
                inflight: HashMap::new(),
            }));
        }
        drop(profile);
        let mut st = self.cache.lock().unwrap();
        st.layers = layers;
        st.slots = want;
        Ok(())
    }

    /// Shrink the per-layer logical capacity to `want` slots (the slab allocation
    /// itself is fixed), floored at one routing's worth of experts. Evicted
    /// experts lose their doorbell and slot-table entry, cleared on the copy
    /// stream; call this outside a token (no kernel may be reading the victims).
    ///
    /// This is the *explicit cache resize* of the partition policy: protection
    /// is cleared and the whole capacity becomes scratch, because the slot
    /// layout (slots 1..=prot_n) no longer holds after the shrink.
    pub fn set_slot_capacity(&self, want: usize) -> R<()> {
        // a layer must be able to hold every expert one routing selects at once:
        // below that the token would have nowhere to put the ids it pins
        let want = if want > 0 {
            want.max(self.arch.n_expert_used)
        } else {
            0
        };
        let mut evicted: Vec<(u32, u32)> = Vec::new();
        {
            let mut st = self.cache.lock().unwrap();
            let cap = want.min(st.slots);
            for (li, l) in st.layers.iter_mut().enumerate() {
                let Some(l) = l.as_mut() else { continue };
                l.lru.clear_protection();
                l.prot_n = 0;
                for (e, _slot) in l.lru.set_capacity(cap) {
                    evicted.push((li as u32, e));
                }
                // rebuild the scratch free list from the slots no resident or
                // in-flight entry holds
                let held: HashSet<u32> = l
                    .lru
                    .keys()
                    .iter()
                    .filter_map(|k| l.lru.peek(k).copied())
                    .chain(l.inflight.values().copied())
                    .collect();
                l.free_scratch = (1..=cap as u32)
                    .filter(|s| !held.contains(s))
                    .rev()
                    .collect();
                l.free_prot.clear();
            }
        }
        for (li, e) in evicted {
            self.invalidate(li, e)?;
        }
        Ok(())
    }

    /// Advance the routing profile by `n` tokens without a per-token step:
    /// used at the START of a batched prefill chunk so the decay passes happen
    /// before the chunk's selections are recorded (the decode path interleaves
    /// record and decay per token). Recording a whole chunk first and decaying
    /// it at the end left every prefill-loaded cache entry with a stale,
    /// ~3x-inflated stored priority relative to decode-time prefetches, which
    /// made the post-prefill decode's background prefetch ineffective (-13%).
    pub fn profile_begin_chunk(&self, n: u32) {
        {
            let mut p = self.pins.lock().unwrap();
            p.in_token = false;
            p.head = 0;
        }
        {
            let mut pr = self.profile.lock().unwrap();
            // Prefill chunks route many tokens at once; decaying once per
            // token would wipe the loaded profile within a single chunk.
            if n > 0 {
                pr.end_token();
            }
        }
        self.refresh_resident_priorities();
        self.tokens.fetch_add(n as u64, Ordering::Relaxed);
    }

    /// Record one token's routed experts for a layer (batched so the lock is
    /// taken once per layer, not once per expert).
    pub fn profile_record(&self, layer: usize, experts: &[u32]) {
        let mut p = self.profile.lock().unwrap();
        for &e in experts {
            p.record(layer, e as usize);
        }
    }

    /// Record a layer's routing from the device planner's per-expert counts
    /// (equivalent to recording each selection in `sel`).
    pub fn profile_record_counts(&self, layer: usize, counts: &[u32]) {
        let mut p = self.profile.lock().unwrap();
        for (e, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                p.record(layer, e);
            }
        }
    }

    /// Close a token: slide the decay window and drop the eviction pins, since no
    /// kernel of the finished token is in flight any more.
    pub fn profile_end_token(&self) {
        {
            let mut p = self.pins.lock().unwrap();
            p.in_token = false;
            p.head = 0;
        }
        self.profile.lock().unwrap().end_token();
        self.refresh_resident_priorities();
        self.tokens.fetch_add(1, Ordering::Relaxed);
    }

    /// Re-score every resident expert from the current profile so a stale
    /// priority stored before later decay/usage does not pin a cold expert
    /// above a newly hot one. Relative scores are invariant under uniform
    /// decay, but a layer's maximum moves as new experts fire, so refresh at
    /// token boundaries (hot layers stay ranked above cold ones).
    fn refresh_resident_priorities(&self) {
        let profile = self.profile.lock().unwrap();
        let mut st = self.cache.lock().unwrap();
        for (li, l) in st.layers.iter_mut().enumerate() {
            let Some(l) = l.as_mut() else { continue };
            if l.lru.is_empty() {
                continue;
            }
            l.lru
                .rescore(|&e| prio_of(profile.relative_score(li, e as usize)));
        }
    }

    pub fn profile_score(&self, layer: usize, expert: usize) -> f32 {
        self.profile.lock().unwrap().score(layer, expert)
    }

    /// Eviction priority for a cache entry, from its routing frequency
    /// relative to the hottest expert of the same layer.
    fn profile_prio(&self, layer: usize, expert: usize) -> u64 {
        let p = self.profile.lock().unwrap();
        prio_of(p.relative_score(layer, expert))
    }

    /// Mean gate+up+down bytes of one expert blob (Unsloth Dynamic varies the
    /// quant per layer, so this averages what geometry exists).
    fn avg_blob_bytes(&self) -> usize {
        let (sum, n) = self
            .expert_geom
            .iter()
            .flatten()
            .fold((0usize, 0usize), |a, g| {
                (a.0 + g.gate.1 + g.up.1 + g.down.1, a.1 + 1)
            });
        sum.checked_div(n).unwrap_or(1).max(1)
    }

    /// Rebuild the prefetch target list from the current ranking: the top
    /// `capacity / n_layer` experts of each layer, interleaved by rank so no
    /// layer fills the cache at another's expense. An expert is only a target
    /// when it has been seen enough to be worth a slot, and never when nothing
    /// is known yet (a cold start must not spend the link guessing).
    fn rank_targets(&self) -> VecDeque<(u32, u32)> {
        let mut out = VecDeque::new();
        // every layer has the same logical capacity
        let per_layer = self.logical_cap().max(1);
        let p = self.profile.lock().unwrap();
        if p.uses() == 0 {
            return out;
        }
        let mut rounds: Vec<Vec<usize>> = (0..p.n_layer()).map(|l| p.ranked(l)).collect();
        drop(p);
        for rank in 0..per_layer {
            for (l, order) in rounds.iter_mut().enumerate() {
                let Some(&e) = order.get(rank) else { continue };
                // Never-seen experts are not targets: with no evidence they are
                // as likely to be cold as hot, and a cold start must not spend
                // the link guessing. Anything seen is worth a *free* slot - the
                // admission rule in `post_expert` already refuses one that would
                // displace a hotter resident.
                if self.profile_score(l, e) <= 0.0 {
                    continue;
                }
                // Already resident is not a target. Skipping it *here* rather than in
                // the queueing loop is the point: a list of mostly-resident experts
                // drains without queueing anything, which made every later token
                // re-rank the profile from scratch.
                if self.is_resident(l as u32, e as u32) {
                    continue;
                }
                out.push_back((l as u32, e as u32));
            }
        }
        out
    }

    /// Microseconds since process start, for pacing the service loop.
    fn now_us() -> u64 {
        static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64
    }

    // ---- P10d: the asynchronous decode service loop ---------------------------

    /// Open a decode token and return its sequence number.
    ///
    /// Resets the log cursor and the cooperative stop flag and marks a token as in
    /// flight, so eviction respects the pins of whatever the device routes next.
    /// Must be called with the compute stream idle: the previous token's done
    /// marker was observed (decode runs one token at a time).
    pub fn begin_token(&self) -> u32 {
        self.begin_token_batch(1)
    }

    /// Open an async routing batch of `t` tokens (decode uses `t = 1`; verify
    /// windows use the window length). Each layer's T log entries are published
    /// together after the layer's router kernel.
    pub fn begin_token_batch(&self, t: u32) -> u32 {
        let t = t.max(1);
        let seq = self.token_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let entries = self.arch.n_layer as u32 * t;
        let base = self.head_next.fetch_add(entries, Ordering::Relaxed);
        self.token_base.store(base, Ordering::Relaxed);
        self.batch_t.store(t, Ordering::Relaxed);
        self.log_seen.store(0, Ordering::Relaxed);
        {
            let mut p = self.pins.lock().unwrap();
            p.in_token = true;
            p.head = 0;
        }
        self.shared.store(SH_STOP, 0);
        std::sync::atomic::fence(Ordering::SeqCst);
        seq
    }

    /// Drop the routing pins once an async batch has completed.
    pub fn end_batch_pins(&self) {
        let mut p = self.pins.lock().unwrap();
        p.in_token = false;
        p.head = 0;
    }

    /// Base value of this token's log-head counter (see `begin_token`).
    pub fn token_head_base(&self) -> u32 {
        self.token_base.load(Ordering::Relaxed)
    }

    /// How many layers the device's routers have published for the token in
    /// flight. The launch loop paces itself against this so the host never parks
    /// in a kernel launch while the device is waiting on an upload.
    pub fn layers_logged(&self) -> usize {
        let base = self.token_base.load(Ordering::Relaxed);
        let t = self.batch_t.load(Ordering::Relaxed).max(1);
        let entries = self
            .shared
            .load(SH_HEAD)
            .wrapping_sub(base)
            .min(self.arch.n_layer as u32 * t);
        (entries / t) as usize
    }

    /// Cooperative cancel: every `moe_wait` spinning on the compute stream sees
    /// this and exits with status 2, and the queued kernels run with the affected
    /// experts skipped. Safe to call from any thread at any time.
    pub fn stop_token(&self) {
        self.shared.store(SH_STOP, 1);
    }

    /// One service pass on the decode thread: consume the routing log the device
    /// has written (feed the profile, post demand uploads) and - paced - publish
    /// finished uploads and queue background prefill. Never blocks on the device.
    pub fn service(&self) -> R<()> {
        let t0 = Instant::now();
        let r = self.service_inner();
        self.t_service
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    fn service_inner(&self) -> R<()> {
        self.drain_log()?;
        // publishing and queueing are paced: the service loop runs every couple
        // of microseconds while a token is in flight, and the log drain is the
        // only part that has to be immediate
        let now = Self::now_us();
        let last = self.last_fill_us.load(Ordering::Relaxed);
        if now.wrapping_sub(last) < PREFETCH_FILL_INTERVAL_US {
            return Ok(());
        }
        self.last_fill_us.store(now, Ordering::Relaxed);
        self.publish_ready()?;
        if self.prefill_enabled() {
            let _tf = Instant::now();
            let r = self.prefetch_pass(PREFETCH_CALL_BUDGET, PREFETCH_INFLIGHT_MAX);
            self.t_fill
                .fetch_add(_tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
            r?;
        }
        Ok(())
    }

    /// Demand-only service pass for verify windows: drain routing log and
    /// publish finished uploads, but do not queue background prefetch work that
    /// would compete with the window's own misses.
    pub fn service_demand(&self) -> R<()> {
        self.drain_log()?;
        self.publish_ready()
    }

    /// Service demand uploads until `seq`'s done marker is published.
    pub fn wait_token_demand(&self, seq: u32) -> R<()> {
        let t0 = Instant::now();
        let r = self.wait_token_demand_inner(seq);
        self.t_wait
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    fn wait_token_demand_inner(&self, seq: u32) -> R<()> {
        let mut spins = 0u32;
        let mut seen_head = 0u32;
        let mut seen_done = self.up.finished();
        loop {
            if self.shared.load(SH_DONE) == seq {
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            let head = self.shared.load(SH_HEAD);
            let done = self.up.finished();
            if head != seen_head || done != seen_done || spins & 63 == 0 {
                seen_head = head;
                seen_done = done;
                if let Err(e) = self.service_demand() {
                    self.stop_token();
                    self.await_done(seq);
                    return Err(e);
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Turn finished uploads into cache entries. Only an entry whose copy event
    /// has cleared is published, which is what keeps a cache hit free of
    /// cross-stream ordering; an entry becomes visible to the *device* earlier, at
    /// the moment the worker rings its doorbell.
    fn publish_ready(&self) -> R<()> {
        let t0 = Instant::now();
        let mut fail = Ok(());
        for (l, e, urgent, res) in self.up.take_ready() {
            match res {
                Ok(_ev) => {
                    let prio = self.profile_prio(l as usize, e as usize);
                    self.publish(l, e, prio)?;
                }
                Err(err) => {
                    self.release_inflight(l, e);
                    if urgent {
                        // a token is waiting on this expert: release its waiters
                        // and hand the error up
                        self.stop_token();
                        fail = Err(ModelError(format!(
                            "expert upload failed for layer {l} expert {e}: {err}"
                        )));
                        break;
                    }
                    // A prefill upload that fails is not worth a token: count it,
                    // and on the first failure stop being optimistic so the demand
                    // path (which has to report its misses) is the only one queueing.
                    let n = self.prefetch_fails.fetch_add(1, Ordering::Relaxed);
                    if n == 0 {
                        eprintln!(
                            "nvidia: background expert prefill disabled itself after a failed upload ({err}); the demand path still loads experts on request"
                        );
                        self.set_prefill_enabled(false);
                    }
                }
            }
        }
        self.t_publish
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        fail
    }

    /// Consume the layers the device's routers have logged since the last pass:
    /// feed the routing profile, refresh recency, and post the misses.
    ///
    /// The head word lives in mapped host memory, so an empty pass is two loads and
    /// no lock.
    fn drain_log(&self) -> R<()> {
        let n_layer = self.arch.n_layer;
        let batch = self.batch_t.load(Ordering::Relaxed).max(1) as usize;
        let base = self.token_base.load(Ordering::Relaxed);
        let head = self.shared.load(SH_HEAD);
        let logged = head.wrapping_sub(base).min((n_layer * batch) as u32) as usize;
        if logged == self.log_seen.load(Ordering::Relaxed) as usize {
            return Ok(());
        }
        let n_used = self.arch.n_expert_used;
        let logged_layers = logged / batch;
        loop {
            let li = { self.pins.lock().unwrap().head };
            if li >= logged_layers {
                break;
            }
            let mut per_tok: Vec<(Vec<u32>, u32)> = Vec::with_capacity(batch);
            let mut all_ids: Vec<u32> = Vec::with_capacity(batch * n_used);
            for t in 0..batch {
                let entry = SH_LOG + (li * batch + t) * LOG_WORDS;
                let mask = self.shared.get(entry + 1);
                let mut ids = Vec::with_capacity(n_used);
                for q in 0..n_used {
                    ids.push(self.shared.get(entry + 2 + q));
                }
                all_ids.extend_from_slice(&ids);
                per_tok.push((ids, mask));
            }
            {
                let mut p = self.pins.lock().unwrap();
                p.sel[li] = all_ids;
                p.missed[li] = per_tok.iter().map(|(_, m)| *m).fold(0, |a, b| a | b);
                p.head = li + 1;
            }
            for (ids, mask) in per_tok {
                self.profile_record(li, &ids);
                for (q, &id) in ids.iter().enumerate() {
                    self.touch(li, id);
                    if (mask >> q) & 1 != 0 {
                        match self.post_expert(li as u32, id, true)? {
                            Post::Posted | Post::Resident => {}
                            other => {
                                return Err(ModelError(format!(
                                    "layer {li} expert {id}: demand upload refused ({other:?})"
                                )))
                            }
                        }
                    }
                }
            }
        }
        self.log_seen.store(logged as u32, Ordering::Relaxed);
        Ok(())
    }

    /// Record one selection inside the token in flight: count the hit/miss and
    /// refresh the entry's recency and priority (the same bookkeeping `get` did on
    /// the synchronous path).
    fn touch(&self, layer: usize, expert: u32) {
        let prio = self.profile_prio(layer, expert as usize);
        let mut got = false;
        {
            let mut st = self.cache.lock().unwrap();
            if let Some(l) = st.layers.get_mut(layer).and_then(|l| l.as_mut()) {
                got = l.lru.get(&expert, prio).is_some();
            }
        }
        self.pool_hit(layer, expert, got);
    }

    /// Count a lookup against the protected or scratch pool it belongs to
    /// (INFERRAM_STATS: the exit gates read protected residency separately
    /// from prompt-streamed scratch traffic).
    fn pool_hit(&self, layer: usize, expert: u32, got: bool) {
        let prot = self
            .cache
            .lock()
            .unwrap()
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .is_some_and(|l| l.lru.is_protected(&expert));
        let c = match (prot, got) {
            (true, true) => &self.hit_prot,
            (true, false) => &self.miss_prot,
            (false, true) => &self.hit_scratch,
            (false, false) => &self.miss_scratch,
        };
        c.fetch_add(1, Ordering::Relaxed);
    }

    /// Service the cache until the device publishes this token's done marker.
    ///
    /// This is the decode thread's whole job while a token runs: answer the
    /// routers' misses. The marker lives in mapped host memory, so a poll costs a
    /// load - no event query, no copy, no stream sync.
    pub fn wait_token(&self, seq: u32) -> R<()> {
        let t0 = Instant::now();
        let r = self.wait_token_inner(seq);
        self.t_wait
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    fn wait_token_inner(&self, seq: u32) -> R<()> {
        let mut spins = 0u32;
        let mut seen_head = 0u32;
        let mut seen_done = self.up.finished();
        loop {
            if self.shared.load(SH_DONE) == seq {
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            let head = self.shared.load(SH_HEAD);
            let done = self.up.finished();
            if head != seen_head || done != seen_done || spins & 63 == 0 {
                seen_head = head;
                seen_done = done;
                if let Err(e) = self.service() {
                    // release the waiters and let the queued kernels drain before
                    // reporting, so the next request does not inherit a busy stream
                    self.stop_token();
                    self.await_done(seq);
                    return Err(e);
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Bounded spin for the done marker after an abort, so the stream finishes.
    fn await_done(&self, seq: u32) {
        let t0 = Instant::now();
        while self.shared.load(SH_DONE) != seq {
            if t0.elapsed() > std::time::Duration::from_secs(2) {
                return;
            }
            std::hint::spin_loop();
        }
    }

    /// Service the cache until a compute-stream event reports completion. Needed
    /// only by the long-context QSA path, whose cell selection runs on the host in
    /// the middle of the layer sequence; the decode path never waits on an event.
    pub fn wait_event(&self, ev: &cuda_core::CudaEvent) -> R<()> {
        let t0 = Instant::now();
        loop {
            if ev
                .query()
                .map_err(|e| ModelError(format!("event query: {e:?}")))?
            {
                break;
            }
            if let Err(e) = self.service() {
                self.stop_token();
                return Err(e);
            }
            std::hint::spin_loop();
        }
        self.t_qsa
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Publish finished uploads and queue ranked prefill targets, unpaced. Used by
    /// `warm_up` at session start.
    pub fn service_prefetch(&self, budget: usize) -> R<()> {
        let _t = Instant::now();
        let r = self
            .publish_ready()
            .and_then(|_| self.prefetch_pass(budget, PREFETCH_INFLIGHT_MAX))
            .map(|_| ());
        self.t_prefetch
            .fetch_add(_t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    /// Queue the profile's ranked experts, most wanted first, within `budget`.
    /// Returns how many blobs were actually queued this call.
    fn prefetch_pass(&self, budget: usize, max_inflight: usize) -> R<usize> {
        // 1. refresh the target list when it drains. Rebuilding it ranks every
        // layer's experts, so it is throttled: the profile decays per token but its
        // *order* barely moves.
        let toks = self.tokens.load(Ordering::Relaxed);
        // The first build must not wait for tokens to pass: `warm_up` runs at
        // session start with a loaded profile and has to fill the cache before
        // the first token pays for its misses.
        if self.targets.lock().unwrap().is_empty()
            && (self.n_rank.load(Ordering::Relaxed) == 0
                || toks - self.rank_epoch.load(Ordering::Relaxed) >= RANK_REFRESH_TOKENS)
        {
            self.rank_epoch.store(toks, Ordering::Relaxed);
            self.n_rank.fetch_add(1, Ordering::Relaxed);
            let t = self.rank_targets();
            *self.targets.lock().unwrap() = t;
        }
        // 2. queue ranked targets within this call's byte budget. Queueing is cheap
        // on this thread - a mutex push and a signal - so the budget bounds how much
        // work one call takes on, not how long it blocks: the workers do the reads
        // and the copies.
        let blob = self.avg_blob_bytes();
        let mut issued = 0usize;
        let mut blocked: Vec<(u32, u32)> = Vec::new();
        let mut tries = 0usize;
        while issued + blob <= budget
            && tries < 256
            && self.up.prefetch_outstanding() < max_inflight
        {
            tries += 1;
            let Some(key) = self.targets.lock().unwrap().pop_front() else {
                break;
            };
            match self.post_expert(key.0, key.1, false)? {
                Post::Posted => issued += blob,
                Post::Resident => {}
                Post::PinBlocked => blocked.push(key),
                Post::NotAdmitted => break,
            }
        }
        if !blocked.is_empty() {
            // candidates whose layer the token in flight has not routed yet: put
            // them back at the front so they are considered again once the layer
            // is routable (or after the token)
            let mut t = self.targets.lock().unwrap();
            for key in blocked.into_iter().rev() {
                t.push_front(key);
            }
        }
        Ok(issued)
    }

    /// Drop every queued prefetch (used when the pool/cache is about to be
    /// re-sized, e.g. a new session shrinking the cache budget).
    pub fn clear_prefetch(&self) {
        // Demand jobs stay (a token is waiting on them); their outcomes are adopted
        // by the next `service_prefetch` if they arrive after the shrink. Dropped
        // *queued* jobs were never started, so their reserved slots go back to the
        // free list (a running job keeps its slot until its outcome arrives).
        let dropped = self.up.cancel_prefill();
        if !dropped.is_empty() {
            let mut st = self.cache.lock().unwrap();
            for (l, e) in dropped {
                if let Some(layer) = st.layers.get_mut(l as usize).and_then(|x| x.as_mut()) {
                    if let Some(slot) = layer.inflight.remove(&e) {
                        put_free(layer, slot);
                    }
                }
            }
        }
        self.targets.lock().unwrap().clear();
    }

    /// Queue the profile's top-ranked experts, used once at run start so the first
    /// tokens are not paid for by 85 first-touch demand misses each (the cold 32
    /// -token case in the P9 diagnosis). Bounded by the same prefill rules as the
    /// steady-state path, so a card that cannot hold them simply queues less.
    pub fn warm_up(&self) {
        if !self.prefill_enabled() {
            return;
        }
        let _ = self.service_prefetch(PREFILL_QUEUE_MAX_BUDGET);
    }

    /// Fill the cache synchronously before serving (P11 phase 1.2): queue the
    /// profile-ranked experts (protected prefix first, then scratch), publish
    /// finished uploads, and repeat until nothing is outstanding or `timeout`
    /// expires. With the host arena this is ~0.2-0.5 s (pure pinned copies);
    /// the file-backed fallback is slower but still removes the first-token
    /// demand-miss cliff. Returns the elapsed ms.
    pub fn warm_up_blocking(&self, timeout: std::time::Duration) -> f64 {
        // Warm-up runs with no token in flight; allow a deeper queue than the
        // steady-state pacing bound.
        const WARM_INFLIGHT_MAX: usize = 64;
        let t0 = Instant::now();
        if self.prefill_enabled() {
            while t0.elapsed() < timeout {
                if let Err(e) = self.publish_ready() {
                    eprintln!("nvidia: warm-up publish failed: {e}");
                    break;
                }
                let issued = match self.prefetch_pass(PREFILL_QUEUE_MAX_BUDGET, WARM_INFLIGHT_MAX) {
                    Ok(n) => n,
                    Err(e) => {
                        eprintln!("nvidia: warm-up queue failed: {e}");
                        break;
                    }
                };
                if issued == 0 && self.up.queued() == 0 && self.up.prefetch_outstanding() == 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            // Adopt anything still in flight so the caller sees it resident.
            while (self.up.queued() > 0 || self.up.prefetch_outstanding() > 0)
                && t0.elapsed() < timeout
            {
                if self.publish_ready().is_err() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let (resident, inflight) = self.cache_entries();
        let (pr, pt, _sr, _st) = self.policy_stats();
        eprintln!(
            "nvidia: expert warm-up: {resident} entries resident ({pr}/{pt} protected slots) in {ms:.0} ms"
        );
        let _ = inflight;
        ms
    }

    pub fn prefill_enabled(&self) -> bool {
        self.prefetch.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn set_prefill_enabled(&self, on: bool) {
        self.prefetch
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// This layer's experts, most wanted first.
    pub fn profile_ranked(&self, layer: usize) -> Vec<usize> {
        self.profile.lock().unwrap().ranked(layer)
    }

    /// Expected hit fraction per layer if the cache held `slots` experts per
    /// layer, plus how much of the expert set that is - the numbers the
    /// prefill/prefetch sizing decisions are read from.
    pub fn profile_report(&self) -> String {
        let p = self.profile.lock().unwrap();
        let per_layer = self.logical_cap().max(1);
        let slots = per_layer * p.n_layer().max(1);
        let used = p.used_experts();
        let cov = p.mean_coverage(per_layer);
        let cov_full = p.mean_coverage(p.n_expert());
        format!(
            "profile: {} uses, {} distinct experts, cache {} slots (~{} per layer): coverage {:.3} at that size, {:.3} if all {} were resident",
            p.uses(),
            used,
            slots,
            per_layer,
            cov,
            cov_full,
            p.n_layer() * p.n_expert()
        )
    }

    pub fn load_expert_profile(&self, path: &Path) -> R<()> {
        let bytes = std::fs::read(path)
            .map_err(|e| ModelError(format!("read expert profile {}: {e}", path.display())))?;
        let n_layer = self.expert_geom.len();
        let loaded = ExpertProfile::from_bytes(&bytes, n_layer, self.arch.n_expert)?;
        *self.profile.lock().unwrap() = loaded;
        Ok(())
    }

    pub fn save_expert_profile(&self, path: &Path) -> R<()> {
        let bytes = self.profile.lock().unwrap().to_bytes();
        std::fs::write(path, &bytes)
            .map_err(|e| ModelError(format!("write expert profile {}: {e}", path.display())))?;
        Ok(())
    }

    /// (worker busy ms, jobs completed, MiB staged from file, MiB copied from
    /// the arena, arena jobs, file jobs, tokens). The worker-side numbers
    /// belong to the upload threads: time spent there is time the decode
    /// thread is free to launch kernels.
    pub fn host_timing(&self) -> (f64, u64, u64, u64, u64, u64, u64) {
        let (file_mib, arena_mib, busy, done, fails, ajobs, fjobs) = self.up.stats();
        self.up_fails.store(fails, Ordering::Relaxed);
        (
            busy,
            done,
            file_mib,
            arena_mib,
            ajobs,
            fjobs,
            self.tokens.load(Ordering::Relaxed),
        )
    }

    /// (bytes, pinned?, load ms) of the host expert arena, None when off.
    pub fn arena_info(&self) -> Option<(usize, bool, f64)> {
        self.arena
            .as_ref()
            .map(|a| (a.bytes(), a.registered(), self.arena_load_ms))
    }

    /// (protected resident, protected slots, scratch resident, scratch slots)
    /// summed over the layers.
    pub fn policy_stats(&self) -> (usize, usize, usize, usize) {
        let st = self.cache.lock().unwrap();
        let (mut pr, mut pt, mut sr, mut sc) = (0usize, 0usize, 0usize, 0usize);
        for l in st.layers.iter().flatten() {
            pr += l.lru.prot_len();
            pt += l.prot_n;
            sr += l.lru.len() - l.lru.prot_len();
            sc += l.lru.cap_bytes().saturating_sub(l.prot_n);
        }
        (pr, pt, sr, sc)
    }

    /// (protected hits, protected misses, scratch hits, scratch misses).
    pub fn pool_hit_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.hit_prot.load(Ordering::Relaxed),
            self.miss_prot.load(Ordering::Relaxed),
            self.hit_scratch.load(Ordering::Relaxed),
            self.miss_scratch.load(Ordering::Relaxed),
        )
    }

    pub fn rank_rebuilds(&self) -> u64 {
        self.n_rank.load(Ordering::Relaxed)
    }

    /// (publish ms/token, fill ms/token) split of the decode thread's service work.
    pub fn prefill_split(&self, toks: u64) -> (f64, f64) {
        (
            self.t_publish.load(Ordering::Relaxed) as f64 / 1e6 / toks.max(1) as f64,
            self.t_fill.load(Ordering::Relaxed) as f64 / 1e6 / toks.max(1) as f64,
        )
    }

    /// Total host time spent in the unpaced prefetch service (warm-up), ms.
    pub fn prefetch_ms(&self) -> f64 {
        self.t_prefetch.load(Ordering::Relaxed) as f64 / 1e6
    }

    /// Host-phase accumulators, written from the decode step (ns).
    pub fn graph_add(&self) {
        self.graph_launches.fetch_add(1, Ordering::Relaxed);
    }
    pub fn graph_launches(&self) -> u64 {
        self.graph_launches.load(Ordering::Relaxed)
    }

    pub fn t_issue_add(&self, ns: u64) {
        self.t_issue.fetch_add(ns, Ordering::Relaxed);
    }
    pub fn t_total_add(&self, ns: u64) {
        self.t_total.fetch_add(ns, Ordering::Relaxed);
    }

    /// Batched prefill counters (chunks, tokens, expert-upload wait ns, blobs
    /// made resident, residency waves).
    pub fn prefill_add(&self, chunks: u64, tokens: u64, upload_ns: u64, blobs: u64, waves: u64) {
        self.pf_chunks.fetch_add(chunks, Ordering::Relaxed);
        self.pf_tokens.fetch_add(tokens, Ordering::Relaxed);
        self.pf_upload_ns.fetch_add(upload_ns, Ordering::Relaxed);
        self.pf_upload_blobs.fetch_add(blobs, Ordering::Relaxed);
        self.pf_waves.fetch_add(waves, Ordering::Relaxed);
    }

    /// (chunks, tokens, upload ms, blobs, waves) for the prefill stats line.
    pub fn prefill_stats(&self) -> (u64, u64, f64, u64, u64) {
        (
            self.pf_chunks.load(Ordering::Relaxed),
            self.pf_tokens.load(Ordering::Relaxed),
            self.pf_upload_ns.load(Ordering::Relaxed) as f64 / 1e6,
            self.pf_upload_blobs.load(Ordering::Relaxed),
            self.pf_waves.load(Ordering::Relaxed),
        )
    }

    /// (token span, issue, service, wait, qsa) totals in ms for INFERRAM_STATS.
    /// Divide by `tokens` for ms/token.
    pub fn phase_timing(&self) -> (f64, f64, f64, f64, f64) {
        (
            self.t_total.load(Ordering::Relaxed) as f64 / 1e6,
            self.t_issue.load(Ordering::Relaxed) as f64 / 1e6,
            self.t_service.load(Ordering::Relaxed) as f64 / 1e6,
            self.t_wait.load(Ordering::Relaxed) as f64 / 1e6,
            self.t_qsa.load(Ordering::Relaxed) as f64 / 1e6,
        )
    }

    /// Queue depth right now, for the stats line.
    pub fn upload_queued(&self) -> usize {
        self.up.queued()
    }

    /// Upload-thread job failures, which is how a prefill disables itself.
    pub fn up_fails_report(&self) -> u64 {
        self.up_fails.load(Ordering::Relaxed)
    }

    pub fn cache_stats(&self) -> CacheStats {
        let st = self.cache.lock().unwrap();
        let mut out = CacheStats::default();
        for l in st.layers.iter().flatten() {
            let s = l.lru.stats();
            out.hits += s.hits;
            out.misses += s.misses;
            out.evictions += s.evictions;
            out.evicted_bytes += s.evicted_bytes;
        }
        out
    }

    /// Bytes held by resident experts.
    pub fn cache_used(&self) -> usize {
        let st = self.cache.lock().unwrap();
        let mut used = 0usize;
        for (li, l) in st.layers.iter().enumerate() {
            if let (Some(l), Some(g)) = (l, self.expert_geom.get(li).and_then(|g| g.as_ref())) {
                used += l.lru.len() * blob_bytes_geom(g);
            }
        }
        used
    }

    /// Byte ceiling the expert cache is currently allowed to occupy: the logical
    /// per-layer slot count times what a slot costs in every layer.
    pub fn cache_cap(&self) -> usize {
        let st = self.cache.lock().unwrap();
        let mut cap = 0usize;
        for (li, l) in st.layers.iter().enumerate() {
            if let (Some(l), Some(g)) = (l, self.expert_geom.get(li).and_then(|g| g.as_ref())) {
                cap += l.lru.cap_bytes() * blob_bytes_geom(g);
            }
        }
        cap
    }

    /// Usable slots per layer (0 until the slabs are allocated).
    pub fn cache_slots(&self) -> usize {
        self.cache.lock().unwrap().slots
    }

    /// Logical slot capacity per layer (what the cache is allowed to hold; equal
    /// to `cache_slots()` unless a test shrank it with `set_slot_capacity`).
    pub(crate) fn logical_cap(&self) -> usize {
        let st = self.cache.lock().unwrap();
        st.layers
            .iter()
            .flatten()
            .next()
            .map(|l| l.lru.cap_bytes())
            .unwrap_or(st.slots)
    }

    /// Entries currently resident or reserved for an upload, for diagnostics.
    pub fn cache_entries(&self) -> (usize, usize) {
        let st = self.cache.lock().unwrap();
        let mut resident = 0usize;
        let mut inflight = 0usize;
        for l in st.layers.iter().flatten() {
            resident += l.lru.len();
            inflight += l.inflight.len();
        }
        (resident, inflight)
    }

    /// Uploads the background prefill abandoned (it never fails a token).
    pub fn prefetch_failures(&self) -> u64 {
        self.prefetch_fails
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn resident(&self, name: &str) -> R<&DeviceBuffer<u8>> {
        self.resident
            .get(name)
            .ok_or_else(|| ModelError(format!("tensor {name} not resident")))
    }

    pub fn packed(&self, name: &str) -> R<&PackedDense> {
        self.packed
            .get(name)
            .ok_or_else(|| ModelError(format!("tensor {name} not packed")))
    }

    /// Gather + dequantize PLE embedding rows (Q8_0, 128 elements = 4 blocks
    /// of 34 bytes = 136 bytes per row) from the CPU-mmap engram table into
    /// `emb` (ple_n_heads * 128 floats).
    pub fn ple_rows(&self, rows: &[u32], emb: &mut [f32]) -> R<()> {
        let e = self
            .engram
            .as_ref()
            .ok_or_else(|| ModelError("PLE without engram".to_string()))?;
        let t = e
            .tensor("per_layer_token_embd.weight")
            .ok_or_else(|| ModelError("engram: per_layer_token_embd.weight missing".into()))?;
        let per_layer = emb.len() / rows.len();
        // full tensor bytes (mmap, lazy) - same as the CPU ple_step gather
        let data = e
            .tensor_data_range(t, 0, t.byte_size().unwrap_or(0))
            .map_err(|ev| ModelError(ev.to_string()))?;
        for (h, &row) in rows.iter().enumerate() {
            crate::backend::cpu::kernels::dequant_row(
                t.dtype,
                data,
                row as usize,
                &mut emb[h * per_layer..(h + 1) * per_layer],
            )
            .map_err(|ev| ModelError(format!("ple row {row}: {ev}")))?;
        }
        Ok(())
    }

    pub fn resident_f32(&self, name: &str) -> R<&DeviceBuffer<f32>> {
        self.resident_f32
            .get(name)
            .ok_or_else(|| ModelError(format!("tensor {name} not resident as f32")))
    }

    /// Upload one non-expert tensor: F32 goes up as an f32 buffer, the conv
    /// weights are dequantized + transposed to [kern][ch] f32, everything
    /// else stays raw bytes. Returns the bytes accounted.
    fn upload_resident(
        trunk: &GgufFile,
        gpu: &Gpu,
        info: &crate::gguf::TensorInfo,
        resident: &mut HashMap<String, DeviceBuffer<u8>>,
        packed: &mut HashMap<String, PackedDense>,
        resident_f32: &mut HashMap<String, DeviceBuffer<f32>>,
    ) -> R<usize> {
        let byte_size = info
            .byte_size()
            .ok_or_else(|| ModelError(format!("tensor {}: unknown dtype geometry", info.name)))?
            as usize;
        let data = trunk
            .tensor_data_range(info, 0, byte_size as u64)
            .map_err(|e| ModelError(e.to_string()))?;
        if info.name.ends_with("ssm_conv1d.weight") || info.name.ends_with("ple_conv1d.weight") {
            // conv weights (F16 or F32): dequantize, then transpose the file's
            // [k fastest] layout (element (k, c) at k + c*kern) to [kern][ch]
            // row-major - what the gdn_conv / ple_conv kernels index. The name
            // check must come first: ssm_conv1d is F32 in this artifact, so a
            // dtype-first dispatch would upload it untransposed.
            let esize = if info.dtype == 0 { 4 } else { 2 };
            let n_elems = byte_size / esize;
            let mut flat = vec![0.0f32; n_elems];
            crate::dequant::dequant_tensor(info.dtype, data, &mut flat)
                .map_err(|e| ModelError(e.to_string()))?;
            let kern = info.dims[0] as usize;
            let ch = info.dims[1] as usize;
            let mut t = vec![0.0f32; kern * ch];
            for c in 0..ch {
                for k in 0..kern {
                    t[k * ch + c] = flat[k + c * kern];
                }
            }
            let buf = DeviceBuffer::from_host(&gpu.stream, &t)
                .map_err(|e| ModelError(format!("upload {}: {e:?}", info.name)))?;
            resident_f32.insert(info.name.clone(), buf);
        } else if info.dtype == 0 {
            // F32: little-endian on both x86 and the GPU, so the bytes are f32
            let v = cuda_core::bytemuck::cast_slice::<u8, f32>(data);
            let buf = DeviceBuffer::from_host(&gpu.stream, v)
                .map_err(|e| ModelError(format!("upload {}: {e:?}", info.name)))?;
            resident_f32.insert(info.name.clone(), buf);
        } else if info.dtype == 8 && info.name != "output.weight" && info.dims.len() == 2 {
            let cols = info.dims[0] as usize;
            let rows = info.dims[1] as usize;
            let pk = Self::pack_q8_0(gpu, data, cols, rows)?;
            let nbytes = pk.q.len() + pk.ws.len() * 2;
            packed.insert(info.name.clone(), pk);
            return Ok(nbytes);
        } else {
            let buf = DeviceBuffer::from_host(&gpu.stream, data)
                .map_err(|e| ModelError(format!("upload {}: {e:?}", info.name)))?;
            resident.insert(info.name.clone(), buf);
        }
        Ok(byte_size)
    }

    /// Convert Q8_0 raw bytes (rows x cols, row-major) into packed int8 + f16
    /// scales. The int8 payload is copied verbatim; scales move to a dense
    /// row-major u16 array; rows are padded to a multiple of 64 columns.
    fn pack_q8_0(gpu: &Gpu, data: &[u8], cols: usize, rows: usize) -> R<PackedDense> {
        if cols == 0 || rows == 0 || !cols.is_multiple_of(32) {
            return Err(ModelError(format!(
                "pack_q8_0: bad shape rows={rows} cols={cols}"
            )));
        }
        let nb = cols / 32;
        let need = rows * nb * 34;
        if data.len() < need {
            return Err(ModelError(format!(
                "pack_q8_0: need {need} bytes, have {}",
                data.len()
            )));
        }
        let k_pad = cols.next_multiple_of(64);
        let row_groups = rows.div_ceil(16);
        // MMA-fragment layout: per (16-row tile, K32 block) 32 lanes x 16 bytes
        // in tc_load_a order [r0 low word, r1 low word, r0 high word, r1 high word].
        let mut q = vec![0u8; row_groups * nb * 512];
        let mut ws = vec![0u16; rows * nb];
        for r in 0..rows {
            let rsrc = r * nb * 34;
            let tile = r / 16;
            let local = r % 16;
            let group = local % 8;
            let high_row = if local >= 8 { 1usize } else { 0 };
            for b in 0..nb {
                let o = rsrc + b * 34;
                ws[r * nb + b] = u16::from_le_bytes([data[o], data[o + 1]]);
                let raw = &data[o + 2..o + 34];
                for tig in 0..4 {
                    let lane = group * 4 + tig;
                    let base = ((tile * nb + b) * 32 + lane) * 16;
                    let lo = high_row * 4;
                    q[base + lo..base + lo + 4].copy_from_slice(&raw[tig * 4..tig * 4 + 4]);
                    let hi = (2 + high_row) * 4;
                    q[base + hi..base + hi + 4]
                        .copy_from_slice(&raw[16 + tig * 4..16 + tig * 4 + 4]);
                }
            }
        }
        let q_buf = DeviceBuffer::from_host(&gpu.stream, &q)
            .map_err(|e| ModelError(format!("packed q upload: {e:?}")))?;
        let ws_buf = DeviceBuffer::from_host(&gpu.stream, &ws)
            .map_err(|e| ModelError(format!("packed scale upload: {e:?}")))?;
        Ok(PackedDense {
            rows,
            k: cols,
            k_pad,
            nb,
            q: q_buf,
            ws: ws_buf,
        })
    }
}
