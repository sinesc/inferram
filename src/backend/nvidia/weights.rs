//! Weight placement for the nvidia backend (P1: load + residency + expert
//! cache; kernels come in P2).
//!
//! The model does not fit in VRAM (23.7 GB trunk + 21.7 GB engram vs 16 GB),
//! so placement follows Strata's tiered design in its simplest useful form:
//!
//! - every non-expert tensor is uploaded to VRAM once at load (raw quantized
//!   bytes; ~5 GB for this artifact family);
//! - the three stacked expert tensors per layer (`ffn_{gate,up,down}_exps`,
//!   expert axis outermost => one contiguous byte slice per expert) stay on
//!   the mmap and are pulled into a byte-budgeted LRU VRAM cache on demand;
//! - the engram/PLE table stays a sparse CPU mmap (only ~136-byte rows are
//!   touched per token); fetching rows is P2/P3 work.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cuda_core::{CudaEvent, DeviceBuffer};

use crate::backend::nvidia::uploader;

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::backend::layout;
use crate::backend::nvidia::device::{self, Gpu};
use crate::backend::nvidia::expert_cache::{CacheStats, LruCache};
use crate::backend::nvidia::forward;
use crate::backend::nvidia::profile::ExpertProfile;
use crate::backend::R;
use crate::gguf::GgufFile;

/// One routed expert's quantized bytes: gate + up (IQ4_XS in UD-Q4_K_M) and
/// down (Q5_K), each a contiguous slice of its stacked tensor. Kept in an
/// `Arc` so cache hits are cheap to hand out.
pub struct ExpertBlob {
    pub gate: DeviceBuffer<u8>,
    pub up: DeviceBuffer<u8>,
    pub down: DeviceBuffer<u8>,
}

fn blob_bytes(b: &ExpertBlob) -> usize {
    b.gate.num_bytes() + b.up.num_bytes() + b.down.num_bytes()
}

fn blob_bytes_arc(b: &Arc<ExpertBlob>) -> usize {
    blob_bytes(b)
}

/// Reusable VRAM buffers for expert uploads, bucketed by byte length.
///
/// Uploading a blob through `DeviceBuffer::from_host_async_*` allocates one
/// buffer per tensor (~120 allocations/token with this cache's miss rate) and
/// frees them again on eviction. Measured on a 1.81 MiB blob, taking the
/// allocation out of the path costs 0.91 -> 0.65 ms per blob on a x2 PCIe
/// link and 0.42 -> 0.12 ms on a x16 link, so the churn sits directly on the
/// copy stream's critical path.
///
/// An evicted blob is not necessarily idle: the expert pointer table holds raw
/// device pointers, so kernels queued on the compute stream can still read
/// the bytes after the cache drops them. Each pooled buffer therefore carries
/// an event recorded on the compute stream at recycle time, and the copy
/// stream waits on it before the buffer is refilled.
/// An expert uploaded ahead of demand, not yet visible to the cache: it is
/// published once its copy has completed, which is what keeps the compute
/// stream from ever waiting on a prefetch.
/// Routing score -> eviction priority bucket. Coarse (4 units per use) so
/// ordinary EMA wobble does not reshuffle the eviction order every token.
fn prio_of(score: f32) -> u64 {
    (score.clamp(0.0, 1e6) * 4.0) as u64
}

/// A recycled upload buffer plus the compute-stream event its reuse must
/// wait for (`None` for a buffer that nothing has read yet).
pub type PooledBuf = (DeviceBuffer<u8>, Option<Arc<CudaEvent>>);

pub struct BlobPool {
    free: HashMap<usize, Vec<PooledBuf>>,
    held_bytes: usize,
    reuses: u64,
    pub(crate) allocs: u64,
    drops: u64,
}

/// Pool counters for diagnostics: buffers reused from the pool, freshly
/// allocated, and refused by a full pool (freed instead).
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    pub reuses: u64,
    pub allocs: u64,
    pub drops: u64,
    pub held_bytes: usize,
}

/// Per-length cap and total VRAM cap for recycled buffers, so pooling cannot
/// silently grow the footprint (the expert cache's byte budget stays the
/// accounting authority; this is a small bounded reserve on top of it).
const POOL_PER_LEN: usize = 12;
pub const POOL_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Attempts to make room for one expert upload before the request fails.
const ALLOC_RETRIES: usize = 3;
/// Blobs released per attempt. One blob is ~1.8 MiB, so a round frees ~14 MiB
/// against the ~1.8 MiB the upload needs: the retry is meant to succeed on the
/// first attempt, the extra rounds only cover a card that is already tight.
const EVICT_PER_RETRY: usize = 8;
/// Largest expert blob in this artifact family: Q5_K gate + Q5_K up + Q6_K down
/// for a [512, 2048] expert (2.19 MiB).
const MAX_BLOB_BYTES: usize = 720_896 * 2 + 860_160;
/// Bytes one `warm_up` call may queue: enough to cover the queue depth the headroom
/// allows, so a run starts with the workers already streaming at link speed.
const PREFILL_QUEUE_MAX_BUDGET: usize = 128 * 1024 * 1024;
/// Tokens between ranked-target rebuilds (see `service_prefetch_inner`).
const RANK_REFRESH_TOKENS: u64 = 32;
/// Ceiling on background prefill uploads in flight, derived from the headroom the
/// cache leaves for them. Their VRAM is not in the cache's accounting until they
/// are published, so an unbounded queue would be an unaccounted footprint.
const PENDING_MAX_BLOBS: usize =
    crate::backend::nvidia::device::PENDING_HEADROOM_BYTES / MAX_BLOB_BYTES;

/// The headroom the expert cache leaves behind must really cover what the upload
/// pool and the in-flight prefill queue can hold. If it does not, the accounting
/// lies and the card runs dry mid-generation - which is exactly how long GPU
/// answers used to get cut off with CUDA_ERROR_OUT_OF_MEMORY. Checked at compile
/// time so the invariant cannot rot with the constants.
const _: () = assert!(POOL_MAX_BYTES <= crate::backend::nvidia::device::POOL_HEADROOM_BYTES);
const _: () = assert!(
    PENDING_MAX_BLOBS * MAX_BLOB_BYTES <= crate::backend::nvidia::device::PENDING_HEADROOM_BYTES
);
// the derived queue size must not silently collapse to something useless
const _: () = assert!(PENDING_MAX_BLOBS >= 8);

/// Did this error come from the driver being out of memory (worth making room
/// and retrying) rather than from a bug?
fn is_out_of_memory(e: &ModelError) -> bool {
    let s = e.0.to_lowercase();
    s.contains("out of memory") || s.contains("out_of_memory") || s.contains("insufficient")
}

impl BlobPool {
    fn new() -> Self {
        BlobPool {
            free: HashMap::new(),
            held_bytes: 0,
            reuses: 0,
            allocs: 0,
            drops: 0,
        }
    }

    /// Reuse a buffer of exactly `len` bytes, if one is free.
    pub fn take(&mut self, len: usize) -> Option<PooledBuf> {
        let hit = self.free.get_mut(&len)?.pop()?;
        self.held_bytes -= len;
        self.reuses += 1;
        Some(hit)
    }

    /// Hand every recycled upload buffer back to the driver. Only the pressure
    /// path calls this: pooling exists to avoid re-allocating, but under an
    /// out-of-memory the held bytes are the cheapest room to make.
    fn drain(&mut self) -> Vec<PooledBuf> {
        let mut out = Vec::new();
        for v in self.free.values_mut() {
            out.append(v);
        }
        self.held_bytes = 0;
        self.drops += out.len() as u64;
        out
    }

    /// Return a buffer; `false` means the pool is full and the caller should
    /// let it free.
    fn give(&mut self, buf: DeviceBuffer<u8>, ev: Option<Arc<CudaEvent>>) -> bool {
        let len = buf.len();
        if len == 0 || self.held_bytes + len > POOL_MAX_BYTES {
            self.drops += 1;
            return false;
        }
        let v = self.free.entry(len).or_default();
        if v.len() >= POOL_PER_LEN {
            self.drops += 1;
            return false;
        }
        v.push((buf, ev));
        self.held_bytes += len;
        true
    }
}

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
    /// F32 tensors (norms, router) as f32 buffers, plus the dequantized +
    /// transposed conv weights ([kern][ch] layout the kernels expect)
    resident_f32: HashMap<String, DeviceBuffer<f32>>,
    pub resident_bytes: usize,
    /// per-layer expert slice geometry, parallel to arch layers
    expert_geom: Vec<Option<ExpertGeom>>,
    cache: Mutex<LruCache<(u32, u32), Arc<ExpertBlob>>>,
    /// recycled expert upload buffers (see `BlobPool`)
    pool: Arc<Mutex<BlobPool>>,
    /// decayed routing frequencies: what the cache should be holding
    profile: Mutex<ExpertProfile>,
    /// background expert prefill on/off (--expert-prefill)
    prefetch: std::sync::atomic::AtomicBool,
    /// uploads the background prefill had to abandon (VRAM/driver errors); it
    /// never fails a token, so the count is the only visible trace
    prefetch_fails: std::sync::atomic::AtomicU64,
    /// host-time accounting for INFERRAM_STATS: the decode loop is host-bound
    /// whenever these add up to more than the kernel time, so they are the first
    /// numbers to look at when GPU utilisation is below 100%.
    t_wait: AtomicU64,
    /// split of `service_prefetch`: publishing finished uploads vs queueing new ones
    t_publish: AtomicU64,
    t_fill: AtomicU64,
    /// how often the ranked target list was rebuilt (it is not cheap)
    n_rank: AtomicU64,
    /// P10a per-token host phases, ns: what the decode thread is doing between the
    /// first launch of a token and the logits it returns. `host_issue` is derived as
    /// the token span minus the waits, i.e. launch and stream-booking cost.
    t_sel: AtomicU64,
    t_scores: AtomicU64,
    t_out: AtomicU64,
    t_token: AtomicU64,
    rank_epoch: AtomicU64,
    /// upload-thread job failures seen at the last stats read
    up_fails: AtomicU64,
    t_prefetch: AtomicU64,
    pub tokens: AtomicU64,
    /// prefetch targets in ranked order, most wanted first
    targets: Mutex<VecDeque<(u32, u32)>>,
    /// moves expert bytes: file -> pinned staging -> device, off the decode thread
    up: uploader::Uploader,
}

impl NvWeights {
    pub fn load(trunk_path: &Path, engram_path: Option<&Path>, reserve_mib: usize) -> R<Self> {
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
                resident_bytes +=
                    Self::upload_resident(&trunk, &gpu, info, &mut resident, &mut resident_f32)?;
            }
        }

        let prof_dims = (arch.n_layer, arch.n_expert);
        // Size the expert cache from the memory the driver reports free AFTER
        // the context exists and the resident weights are uploaded. Sizing it
        // from `total - reserve` (the old rule) double-spent the ~700 MiB of
        // CUDA context/module overhead, so the cache grew past the card and the
        // first upload after that failed with CUDA_ERROR_OUT_OF_MEMORY - which
        // killed the running request and every one that followed.
        let cache_cap = match gpu.cache_capacity_bytes() {
            Ok(c) => c,
            Err(_) => gpu.budget_bytes.saturating_sub(resident_bytes),
        };
        let cache = Mutex::new(LruCache::new(cache_cap, blob_bytes_arc));
        let pool = Arc::new(Mutex::new(BlobPool::new()));
        // The pinned ring slot has to hold the largest single expert tensor of any
        // layer, so size it from the geometry rather than a constant: Unsloth
        // Dynamic varies the expert format per layer (Q4_K/Q5_K/Q6_K/IQ4_XS).
        let slot = expert_geom
            .iter()
            .flatten()
            .map(|g| g.gate.1.max(g.up.1).max(g.down.1))
            .max()
            .unwrap_or(0)
            .div_ceil(64 * 1024)
            * (64 * 1024);
        let up = uploader::Uploader::start(
            Arc::new(uploader::Ctx::new(gpu.clone(), pool.clone(), trunk.path())?),
            slot.max(64 * 1024),
        )?;

        let theta_scale = (arch.rope_freq_base as f32).powf(-2.0 / arch.rope_dim_count as f32);
        Ok(NvWeights {
            arch,
            gpu,
            theta_scale,
            trunk,
            engram,
            resident,
            resident_f32,
            resident_bytes,
            expert_geom,
            cache,
            pool,
            profile: Mutex::new(ExpertProfile::new(prof_dims.0, prof_dims.1)),
            prefetch: std::sync::atomic::AtomicBool::new(true),
            prefetch_fails: std::sync::atomic::AtomicU64::new(0),
            t_wait: AtomicU64::new(0),
            t_publish: AtomicU64::new(0),
            t_fill: AtomicU64::new(0),
            n_rank: AtomicU64::new(0),
            t_sel: AtomicU64::new(0),
            t_scores: AtomicU64::new(0),
            t_out: AtomicU64::new(0),
            t_token: AtomicU64::new(0),
            rank_epoch: AtomicU64::new(0),
            up_fails: AtomicU64::new(0),
            t_prefetch: AtomicU64::new(0),
            tokens: AtomicU64::new(0),
            targets: Mutex::new(VecDeque::new()),
            up,
        })
    }

    /// Fetch one expert's blob into the VRAM cache (H2D on the copy stream,
    /// compute stream waits on an event so later kernels see the data).
    pub fn expert_blob(&self, layer: u32, expert: u32) -> R<Arc<ExpertBlob>> {
        let geom = self
            .expert_geom
            .get(layer as usize)
            .and_then(|g| g.as_ref())
            .ok_or_else(|| ModelError(format!("layer {layer}: no expert geometry")))?;
        if expert as usize >= self.arch.n_expert {
            return Err(ModelError(format!("expert {expert} out of range")));
        }
        let key = (layer, expert);
        let prio = self.profile_prio(layer as usize, expert as usize);
        if let Some(blob) = self.cache.lock().unwrap().get(&key, prio) {
            return Ok(blob.clone());
        }
        let blob = self.load_expert(layer, expert, geom)?;
        let evicted = {
            let mut cache = self.cache.lock().unwrap();
            // another caller may have loaded it while our H2D was in flight
            if let Some(existing) = cache.peek(&key) {
                let existing = existing.clone();
                drop(cache);
                // our upload is redundant; the buffers go back to the pool
                self.recycle(vec![blob])?;
                return Ok(existing);
            }
            cache.insert(key, blob.clone(), prio)
        };
        self.recycle(evicted)?;
        Ok(blob)
    }

    /// Cache hit only: no upload, no wait. Lets a caller decide what to post in bulk.
    /// Uses `peek`, not `get`, so it neither reorders the cache nor double-counts a
    /// lookup - `expert_blob` does the real access right after.
    fn cache_hit(&self, layer: u32, expert: u32) -> Option<Arc<ExpertBlob>> {
        self.cache.lock().unwrap().peek(&(layer, expert)).cloned()
    }

    /// Resolve a whole layer's selected experts. Every miss is posted to the upload
    /// threads *first*, so they are fetched in parallel, and only then does the
    /// decode thread collect them one by one. Resolving them one at a time made each
    /// MoE layer eight sequential ~250 us waits on the thread that also has to launch
    /// the kernels; the second pass is a no-op for anything prefill already brought in
    /// (`submit` refuses a key that is already promised, `load_expert` adopts whatever
    /// arrives).
    pub fn expert_blobs(&self, layer: u32, experts: &[u32]) -> R<Vec<Arc<ExpertBlob>>> {
        let Some(geom) = self
            .expert_geom
            .get(layer as usize)
            .and_then(|g| g.as_ref())
        else {
            return Err(ModelError(format!("layer {layer}: no expert geometry")));
        };
        if experts.len() > 1 {
            for &e in experts {
                if self.cache_hit(layer, e).is_some() {
                    continue;
                }
                if let Ok(job) = self.expert_job(layer, e, geom, true) {
                    self.up.submit(job);
                }
            }
        }
        let mut out = Vec::with_capacity(experts.len());
        for &e in experts {
            out.push(self.expert_blob(layer, e)?);
        }
        Ok(out)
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

    /// Describe one expert's three tensors as file ranges for the upload threads.
    /// The offsets come from the mmap index (bounds-checked there), but the worker
    /// reads them with `pread` on its own descriptor so no mmap pointer has to
    /// outlive a thread it was handed to.
    fn expert_job(
        &self,
        layer: u32,
        expert: u32,
        geom: &ExpertGeom,
        urgent: bool,
    ) -> R<uploader::Job> {
        let per = [geom.gate.1, geom.up.1, geom.down.1];
        let mut parts: [(u64, usize); 3] = [(0, 0); 3];
        for i in 0..3 {
            if per[i] == 0 || geom.off[i] == 0 {
                return Err(ModelError(format!(
                    "layer {layer}: incomplete expert geometry"
                )));
            }
            // the tensors are stacked along the expert axis, so a blob's slice is a
            // fixed stride from a precomputed base (bounds were checked at load)
            parts[i] = (geom.off[i] + expert as u64 * per[i] as u64, per[i]);
        }
        Ok(uploader::Job {
            key: (layer, expert),
            parts,
            urgent,
        })
    }

    /// Demand fetch: upload, then make the compute stream wait for the bytes.
    /// The expert gemv kernels launch on gpu.stream and read these buffers via
    /// raw cuLaunchKernel, which bypasses cuda-core's lease tracking, so the
    /// wait must be explicit or they race the copy-stream uploads.
    ///
    /// An upload can still fail when the cache already occupies the card,
    /// because `LruCache::insert` only evicts a value that exists: the bytes for
    /// the new blob have to come from somewhere. So release the coldest blobs and
    /// retry, and hold the cap to the size that demonstrably fits - otherwise one
    /// out-of-memory turns into a permanently broken backend (every later request
    /// fails at its first miss with no way back).
    fn load_expert(&self, layer: u32, expert: u32, geom: &ExpertGeom) -> R<Arc<ExpertBlob>> {
        let mut last: Option<ModelError> = None;
        for attempt in 0..ALLOC_RETRIES.max(1) {
            // Posting costs a mutex push and a condvar signal. The pageable copy
            // that used to happen here (~250 us per blob, on the thread that also
            // has to launch ~1700 kernels) now runs on an upload thread, so this
            // wait only covers bytes nothing queued earlier - a genuine demand
            // miss - and a prefill that is already in flight is simply adopted.
            let _sent = self.up.submit(self.expert_job(layer, expert, geom, true)?);
            let t0 = Instant::now();
            let got = self.up.wait_for((layer, expert));
            self.t_wait
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            match got {
                Ok((blob, ev)) => {
                    self.gpu
                        .stream
                        .wait(&ev)
                        .map_err(|e| ModelError(format!("stream wait: {e:?}")))?;
                    return Ok(blob);
                }
                Err(e) => {
                    if attempt + 1 >= ALLOC_RETRIES || !is_out_of_memory(&e) {
                        return Err(e);
                    }
                    let freed = self.make_room(EVICT_PER_RETRY * (attempt + 1));
                    if freed == 0 {
                        return Err(e);
                    }
                    // the configured cap proved unreachable; keep it where the
                    // cache actually stands instead of re-growing into the wall
                    let used = self.cache_used();
                    self.cache.lock().unwrap().set_capacity(used);
                    eprintln!(
                        "nvidia: expert upload out of memory, released {} MiB of cold experts (cache cap now {} MiB)",
                        freed / (1024 * 1024),
                        used / (1024 * 1024)
                    );
                    last = Some(e);
                }
            }
        }
        Err(last.expect("the retry loop sets an error before falling out"))
    }

    /// Force `n` coldest blobs out of the cache and hand their bytes to the
    /// driver, starting with the recycled upload buffers (they cost nothing to
    /// give up). Returns the bytes released (0 when nothing was left to evict).
    fn make_room(&self, n: usize) -> usize {
        let mut bytes = 0usize;
        let drained = { self.pool.lock().unwrap().drain() };
        for (buf, ev) in drained {
            let len = buf.num_bytes();
            if !self.release_buf(buf, ev) {
                continue;
            }
            bytes += len;
        }
        let evicted = self.cache.lock().unwrap().evict_coldest(n);
        bytes + self.release(evicted)
    }

    /// Release one recycled buffer, honouring the event that fences the compute
    /// work still reading it.
    fn release_buf(&self, buf: DeviceBuffer<u8>, ev: Option<Arc<CudaEvent>>) -> bool {
        if let Some(ev) = ev {
            if self.gpu.copy_stream.wait(&ev).is_err() {
                return false;
            }
        }
        // SAFETY: the pooled event was recorded on the compute stream after every
        // kernel this thread had queued, so waiting on it orders the pending raw
        // launches before the free that `drop_async` puts on the copy stream.
        unsafe { buf.drop_async(&self.gpu.copy_stream) }.is_ok()
    }

    /// Give evicted blobs back to the driver instead of pooling them - under
    /// memory pressure a free list is the opposite of what is needed.
    ///
    /// Ordering matches the pool's rule (see the module docs): the expert pointer
    /// table holds raw device pointers, so compute already queued on the compute
    /// stream may still be reading these bytes. Fence it with an event, make the
    /// copy stream wait on that event, then enqueue stream-ordered frees.
    fn release(&self, evicted: Vec<Arc<ExpertBlob>>) -> usize {
        if evicted.is_empty() {
            return 0;
        }
        let Ok(ev) = self.gpu.stream.record_event(None) else {
            return 0;
        };
        if self.gpu.copy_stream.wait(&ev).is_err() {
            return 0;
        }
        let mut bytes = 0usize;
        for blob in evicted {
            let Ok(blob) = Arc::try_unwrap(blob) else {
                continue;
            };
            let n = blob_bytes(&blob);
            // SAFETY: the event wait above orders every pending compute read
            // before the copy stream, which is the stream these frees go on; the
            // buffers were allocated on it (see `take_buf`).
            let mut ok = true;
            ok &= unsafe { blob.gate.drop_async(&self.gpu.copy_stream) }.is_ok();
            ok &= unsafe { blob.up.drop_async(&self.gpu.copy_stream) }.is_ok();
            ok &= unsafe { blob.down.drop_async(&self.gpu.copy_stream) }.is_ok();
            if ok {
                bytes += n;
            }
        }
        bytes
    }

    /// Hand evicted blobs' buffers back to the pool. `Arc::try_unwrap` only
    /// succeeds when the cache held the last host reference, so anything
    /// still borrowed is left to free on its own.
    fn recycle(&self, evicted: Vec<Arc<ExpertBlob>>) -> R<()> {
        if evicted.is_empty() {
            return Ok(());
        }
        // One event covers the batch: recording it on the compute stream
        // after every kernel this thread has queued captures exactly the
        // work that could still be reading the evicted bytes.
        let ev = Arc::new(
            self.gpu
                .stream
                .record_event(None)
                .map_err(|e| ModelError(format!("recycle event: {e:?}")))?,
        );
        let mut pool = self.pool.lock().unwrap();
        for blob in evicted {
            let Ok(blob) = Arc::try_unwrap(blob) else {
                continue;
            };
            for buf in [blob.gate, blob.up, blob.down] {
                // buffers the pool is full for simply drop and free
                let _ = pool.give(buf, Some(ev.clone()));
            }
        }
        Ok(())
    }

    /// Re-measure free VRAM and re-size the expert cache to what is left after
    /// the reserve, the pool/scratch allowance and `extra_reserved` (bytes the
    /// caller wants held back for something else). Called after anything large is
    /// allocated - the resident upload, then the device session - and by the
    /// out-of-memory path in `load_expert`. `release` says what to do with the
    /// blobs that no longer fit: pool them (normal shrink) or hand the bytes to
    /// the driver (pressure).
    pub fn resize_cache(&self, extra_reserved: usize, release: bool) {
        let cap = match self.gpu.cache_capacity_bytes() {
            Ok(c) => crate::backend::nvidia::device::cache_capacity(c, extra_reserved),
            Err(_) => self
                .gpu
                .budget_bytes
                .saturating_sub(self.resident_bytes + extra_reserved),
        };
        // in-flight prefetches were sized against the old budget; dropping them
        // keeps the reservation honest (the demand path reloads if needed)
        self.clear_prefetch();
        let evicted = self.cache.lock().unwrap().set_capacity(cap);
        if evicted.is_empty() {
            return;
        }
        if release {
            self.release(evicted);
        } else if let Err(e) = self.recycle(evicted) {
            eprintln!("nvidia: cache shrink recycle: {e}");
        }
    }

    /// Record one token's routed experts for a layer (batched so the lock is
    /// taken once per layer, not once per expert).
    pub fn profile_record(&self, layer: usize, experts: &[u32]) {
        let mut p = self.profile.lock().unwrap();
        for &e in experts {
            p.record(layer, e as usize);
        }
    }

    /// Close a token so the decay window slides.
    pub fn profile_end_token(&self) {
        self.profile.lock().unwrap().end_token();
        self.tokens.fetch_add(1, Ordering::Relaxed);
    }

    pub fn profile_score(&self, layer: usize, expert: usize) -> f32 {
        self.profile.lock().unwrap().score(layer, expert)
    }

    /// Eviction priority for a cache entry, from its routing frequency.
    fn profile_prio(&self, layer: usize, expert: usize) -> u64 {
        prio_of(self.profile_score(layer, expert))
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
        let blob = self.avg_blob_bytes();
        let cap_slots = self.cache.lock().unwrap().cap_bytes() / blob;
        let per_layer = (cap_slots / self.arch.n_layer.max(1)).max(1);
        let p = self.profile.lock().unwrap();
        if p.uses() == 0 {
            return out;
        }
        let mut rounds: Vec<Vec<usize>> = (0..p.n_layer()).map(|l| p.ranked(l)).collect();
        drop(p);
        for rank in 0..per_layer {
            for (l, order) in rounds.iter_mut().enumerate() {
                let Some(&e) = order.get(rank) else { continue };
                // a score below ~2 uses means the expert is a long-tail visitor;
                // prefetching it would only displace something hotter
                if self.profile_score(l, e) < 2.0 {
                    continue;
                }
                // Already resident is not a target. Skipping it *here* rather than in
                // the queueing loop is the point: a list of mostly-resident experts
                // drains without queueing anything, which made every later token
                // re-rank the profile from scratch.
                if self
                    .cache
                    .lock()
                    .unwrap()
                    .peek(&(l as u32, e as u32))
                    .is_some()
                {
                    continue;
                }
                out.push_back((l as u32, e as u32));
            }
        }
        out
    }

    /// Called once per layer from the decode step: streams the profile's ranked
    /// experts into VRAM on the copy stream while the GPU is busy, and
    /// publishes each one only after its transfer completed. Never blocks and
    /// never makes the compute stream wait, so the only cost is link bandwidth
    /// that the demand path would not have used in this window anyway.
    /// `budget` bounds the bytes issued per call.
    ///
    /// An upload that fails here (a tight card, a driver error) is counted in
    /// `prefetch_failures`, ends this round and returns Ok: background prefill is
    /// an optimisation and must never cost a token, unlike the demand path whose
    /// miss the caller has to report.
    pub fn service_prefetch(&self, budget: usize) -> R<()> {
        let _t2 = Instant::now();
        let r = self.service_prefetch_inner(budget);
        self.t_prefetch
            .fetch_add(_t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    fn service_prefetch_inner(&self, budget: usize) -> R<()> {
        let _tp = Instant::now();
        // 1. publish uploads whose copy has completed
        // Completed uploads, taken only once the driver reports the copy done: a
        // cache hit must never need cross-stream ordering. Outcomes the demand path
        // abandoned (it timed out, or two callers raced) land here too, which is
        // free - those bytes are real and resident.
        for (l, e, res) in self.up.take_ready() {
            let key = (l, e);
            let (blob, _ev) = match res {
                Ok(pair) => pair,
                Err(err) => {
                    // A prefill upload that fails is not worth a token: count it, and
                    // on the first failure stop being optimistic so the demand path
                    // (which has to report its misses) is the only one allocating.
                    let n = self.prefetch_fails.fetch_add(1, Ordering::Relaxed);
                    if n == 0 {
                        eprintln!(
                            "nvidia: background expert prefill disabled itself after a failed upload ({err}); the demand path still loads experts on request"
                        );
                        self.set_prefill_enabled(false);
                    }
                    continue;
                }
            };
            let prio = self.profile_prio(l as usize, e as usize);
            if !self.cache.lock().unwrap().admits(blob_bytes(&blob), prio) {
                // the cap moved under this upload (a session shrank it); hand the
                // buffers back to the pool instead of inserting over the cap
                self.recycle(vec![blob])?;
                continue;
            }
            let evicted = self.cache.lock().unwrap().insert(key, blob, prio);
            self.recycle(evicted)?;
        }
        self.t_publish
            .fetch_add(_tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let _tf = Instant::now();
        // 2. refresh the target list when it drains. Rebuilding it ranks every
        // layer's experts, so it is throttled: the profile decays per token but its
        // *order* barely moves, and re-sorting 41 x 256 scores every token was the
        // 8.3 ms/token the queue-fill phase used to cost.
        let toks = self.tokens.load(Ordering::Relaxed);
        if self.targets.lock().unwrap().is_empty()
            && toks - self.rank_epoch.load(Ordering::Relaxed) >= RANK_REFRESH_TOKENS
        {
            self.rank_epoch.store(toks, Ordering::Relaxed);
            self.n_rank.fetch_add(1, Ordering::Relaxed);
            let t = self.rank_targets();
            *self.targets.lock().unwrap() = t;
        }
        // 3. queue ranked targets within this call's byte budget
        let blob = self.avg_blob_bytes();
        let mut issued = 0usize;
        while issued + blob <= budget {
            // the queue is VRAM the cache does not count yet, and its depth is what
            // `PENDING_HEADROOM_BYTES` reserves in `device.rs` (compile-time checked)
            if self.up.promised_n() >= PENDING_MAX_BLOBS {
                break;
            }
            let Some(key) = self.targets.lock().unwrap().pop_front() else {
                break;
            };
            let geom = match self
                .expert_geom
                .get(key.0 as usize)
                .and_then(|g| g.as_ref())
            {
                Some(g) => g,
                None => continue,
            };
            // skip work already done, in flight, or not worth a slot: checking
            // `admits` here is what stops a prefetch from being uploaded twice
            // (once now, once when the token actually asks for it)
            let prio = self.profile_prio(key.0 as usize, key.1 as usize);
            let (resident, fits) = {
                let cache = self.cache.lock().unwrap();
                (
                    cache.peek(&key).is_some(),
                    // `admits` alone cannot see the queue, and a promise already
                    // held (by prefill or by a demand path that has not collected
                    // its outcome yet) is bytes the driver has already handed out
                    cache.admits(blob, prio)
                        && self.up.promised_n() * blob + blob <= device::PENDING_HEADROOM_BYTES / 2,
                )
            };
            if resident {
                continue;
            }
            if !fits {
                // no room under the cap now, so there is none for the rest of the
                // list either; stop rather than chew through the target queue
                break;
            }
            // Queueing is now cheap on this thread - a mutex push and a signal -
            // so the budget bounds how much work one call takes on, not how long it
            // blocks. The worker does the read and the pinned copy.
            let Ok(job) = self.expert_job(key.0, key.1, geom, false) else {
                continue;
            };
            if self.up.submit(job) {
                issued += blob;
            }
        }
        self.t_fill
            .fetch_add(_tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Drop every queued prefetch (used when the pool/cache is about to be
    /// re-sized, e.g. a new session shrinking the cache budget).
    pub fn clear_prefetch(&self) {
        // demand jobs stay (a token is waiting on them); their outcomes are adopted
        // by the next `service_prefetch` if they arrive after the shrink
        self.up.cancel_prefill();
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
        let avg = self.avg_blob_bytes();
        let slots = (self.cache.lock().unwrap().cap_bytes() / avg).max(1);
        let per_layer = (slots / p.n_layer().max(1)).max(1);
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

    /// (worker busy ms, jobs completed, MiB staged, demand-wait ms, prefill ms,
    /// tokens). The first three belong to the upload threads: time spent there is
    /// time the decode thread is free to launch kernels.
    pub fn host_timing(&self) -> (f64, u64, u64, f64, f64, u64) {
        let (mib, busy, done, fails) = self.up.stats();
        self.up_fails.store(fails, Ordering::Relaxed);
        (
            busy,
            done,
            mib,
            self.t_wait.load(Ordering::Relaxed) as f64 / 1e6,
            self.t_prefetch.load(Ordering::Relaxed) as f64 / 1e6,
            self.tokens.load(Ordering::Relaxed),
        )
    }

    /// (publish ms/token, fill ms/token) split of the decode thread's prefill work.
    pub fn rank_rebuilds(&self) -> u64 {
        self.n_rank.load(Ordering::Relaxed)
    }

    pub fn prefill_split(&self, toks: u64) -> (f64, f64) {
        (
            self.t_publish.load(Ordering::Relaxed) as f64 / 1e6 / toks.max(1) as f64,
            self.t_fill.load(Ordering::Relaxed) as f64 / 1e6 / toks.max(1) as f64,
        )
    }

    /// Host-phase accumulators, written from the decode step (ns).
    pub fn t_sel_add(&self, ns: u64) {
        self.t_sel.fetch_add(ns, Ordering::Relaxed);
    }
    pub fn t_scores_add(&self, ns: u64) {
        self.t_scores.fetch_add(ns, Ordering::Relaxed);
    }
    pub fn t_out_add(&self, ns: u64) {
        self.t_out.fetch_add(ns, Ordering::Relaxed);
    }
    pub fn t_token_add(&self, ns: u64) {
        self.t_token.fetch_add(ns, Ordering::Relaxed);
    }

    /// (token span ms, sel sync ms, qsa score sync ms, logits fetch ms) for
    /// INFERRAM_STATS; divide by `tokens` for ms/token.
    pub fn phase_timing(&self) -> (f64, f64, f64, f64) {
        (
            self.t_token.load(Ordering::Relaxed) as f64 / 1e6,
            self.t_sel.load(Ordering::Relaxed) as f64 / 1e6,
            self.t_scores.load(Ordering::Relaxed) as f64 / 1e6,
            self.t_out.load(Ordering::Relaxed) as f64 / 1e6,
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

    pub fn pool_stats(&self) -> PoolStats {
        let p = self.pool.lock().unwrap();
        PoolStats {
            reuses: p.reuses,
            allocs: p.allocs,
            drops: p.drops,
            held_bytes: p.held_bytes,
        }
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache.lock().unwrap().stats()
    }

    pub fn cache_used(&self) -> usize {
        self.cache.lock().unwrap().used_bytes()
    }

    /// Byte ceiling the expert cache is currently allowed to occupy.
    pub fn cache_cap(&self) -> usize {
        self.cache.lock().unwrap().cap_bytes()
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
        } else {
            let buf = DeviceBuffer::from_host(&gpu.stream, data)
                .map_err(|e| ModelError(format!("upload {}: {e:?}", info.name)))?;
            resident.insert(info.name.clone(), buf);
        }
        Ok(byte_size)
    }
}
