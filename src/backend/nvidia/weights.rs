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

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use cuda_core::{CudaEvent, DeviceBuffer};

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::backend::layout;
use crate::backend::nvidia::device::Gpu;
use crate::backend::nvidia::expert_cache::{CacheStats, LruCache};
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
/// A recycled upload buffer plus the compute-stream event its reuse must
/// wait for (`None` for a buffer that nothing has read yet).
type PooledBuf = (DeviceBuffer<u8>, Option<Arc<CudaEvent>>);

struct BlobPool {
    free: HashMap<usize, Vec<PooledBuf>>,
    held_bytes: usize,
    reuses: u64,
    allocs: u64,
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
const POOL_MAX_BYTES: usize = 64 * 1024 * 1024;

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
    fn take(&mut self, len: usize) -> Option<PooledBuf> {
        let hit = self.free.get_mut(&len)?.pop()?;
        self.held_bytes -= len;
        self.reuses += 1;
        Some(hit)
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
    pub gpu: Gpu,
    /// rope theta decay per pair: powf(freq_base, -2/n_dims) in f32
    pub theta_scale: f32,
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
    pool: Mutex<BlobPool>,
}

impl NvWeights {
    pub fn load(trunk_path: &Path, engram_path: Option<&Path>, reserve_mib: usize) -> R<Self> {
        let gpu = Gpu::new(0, reserve_mib)?;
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
                        let g = geom.get_or_insert(ExpertGeom {
                            gate: (0, 0),
                            up: (0, 0),
                            down: (0, 0),
                            gate_dtype: 0,
                            up_dtype: 0,
                            down_dtype: 0,
                        });
                        let slice = (0, byte_size / arch.n_expert);
                        match s {
                            0 => {
                                g.gate = slice;
                                g.gate_dtype = info.dtype;
                            }
                            1 => {
                                g.up = slice;
                                g.up_dtype = info.dtype;
                            }
                            _ => {
                                g.down = slice;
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

        let cache_cap = gpu.budget_bytes.saturating_sub(resident_bytes);
        let cache = Mutex::new(LruCache::new(cache_cap, blob_bytes_arc));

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
            pool: Mutex::new(BlobPool::new()),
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
        if let Some(blob) = self.cache.lock().unwrap().get(&key) {
            return Ok(blob.clone());
        }
        let blob = self.load_expert(layer, expert, geom)?;
        let blob = Arc::new(blob);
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
            cache.insert(key, blob.clone())
        };
        self.recycle(evicted)?;
        Ok(blob)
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

    fn load_expert(&self, layer: u32, expert: u32, geom: &ExpertGeom) -> R<ExpertBlob> {
        let prefix = format!("blk.{layer}.");
        let per = [geom.gate.1, geom.up.1, geom.down.1];
        let mut parts: [Option<DeviceBuffer<u8>>; 3] = [None, None, None];
        for (i, (tensor, _)) in EXPERT_TENSORS.iter().enumerate() {
            let name = format!("{prefix}{tensor}");
            let t = self
                .trunk
                .tensor(&name)
                .ok_or_else(|| ModelError(format!("missing {name}")))?;
            let data = self
                .trunk
                .tensor_data_range(t, (expert as usize * per[i]) as u64, per[i] as u64)
                .map_err(|e| ModelError(e.to_string()))?;
            let mut buf = self.take_buf(per[i])?;
            // async on the copy stream; the mmap slice outlives the copy
            unsafe {
                buf.copy_from_host_async_unchecked(&self.gpu.copy_stream, data)
                    .map_err(|e| ModelError(format!("expert h2d {name}: {e:?}")))?;
            }
            parts[i] = Some(buf);
        }
        // order the copies against the compute stream: the expert gemv
        // kernels launch on gpu.stream and read these buffers via raw
        // cuLaunchKernel, which bypasses cuda-core's lease tracking, so the
        // wait must be explicit or they race the copy-stream uploads.
        let ev = self
            .gpu
            .copy_stream
            .record_event(None)
            .map_err(|e| ModelError(format!("record_event: {e:?}")))?;
        self.gpu
            .stream
            .wait(&ev)
            .map_err(|e| ModelError(format!("stream wait: {e:?}")))?;
        Ok(ExpertBlob {
            gate: parts[0].take().expect("gate uploaded"),
            up: parts[1].take().expect("up uploaded"),
            down: parts[2].take().expect("down uploaded"),
        })
    }

    /// A device buffer of `len` bytes for an expert upload: recycled from the
    /// pool when one fits (refill ordered after any in-flight compute read),
    /// otherwise allocated on the copy stream.
    fn take_buf(&self, len: usize) -> R<DeviceBuffer<u8>> {
        let reused = self.pool.lock().unwrap().take(len);
        match reused {
            Some((buf, ev)) => {
                if let Some(ev) = ev {
                    self.gpu
                        .copy_stream
                        .wait(&ev)
                        .map_err(|e| ModelError(format!("pool reuse wait: {e:?}")))?;
                }
                Ok(buf)
            }
            None => {
                self.pool.lock().unwrap().allocs += 1;
                unsafe { DeviceBuffer::uninitialized_async(&self.gpu.copy_stream, len) }
                    .map_err(|e| ModelError(format!("expert alloc ({len} B): {e:?}")))
            }
        }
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

    /// Shrink the cache capacity (called when a session allocation eats into
    /// the budget).
    pub fn shrink_cache_for_session(&self, session_bytes: usize) {
        let cap = self
            .gpu
            .budget_bytes
            .saturating_sub(self.resident_bytes + session_bytes);
        let evicted = self.cache.lock().unwrap().set_capacity(cap);
        if let Err(e) = self.recycle(evicted) {
            eprintln!("nvidia: cache shrink recycle: {e}");
        }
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
