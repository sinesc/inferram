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

use cuda_core::DeviceBuffer;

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

/// Per-layer byte geometry of the stacked expert tensors: (slice base, bytes
/// per expert). Bases are 0 - each expert's slice starts at its index within
/// the tensor's data.
struct ExpertGeom {
    gate: (usize, usize),
    up: (usize, usize),
    down: (usize, usize),
}

const EXPERT_TENSORS: [(&str, usize); 3] = [
    ("ffn_gate_exps.weight", 0),
    ("ffn_up_exps.weight", 1),
    ("ffn_down_exps.weight", 2),
];

pub struct NvWeights {
    pub arch: Arch,
    pub gpu: Gpu,
    trunk: GgufFile,
    /// kept alive; row fetching for PLE is P2/P3 work
    #[allow(dead_code)]
    engram: Option<GgufFile>,
    /// resident (non-expert) tensors, raw quantized bytes
    resident: HashMap<String, DeviceBuffer<u8>>,
    pub resident_bytes: usize,
    /// per-layer expert slice geometry, parallel to arch layers
    expert_geom: Vec<Option<ExpertGeom>>,
    cache: Mutex<LruCache<(u32, u32), Arc<ExpertBlob>>>,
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
                        });
                        let slice = (0, byte_size / arch.n_expert);
                        match s {
                            0 => g.gate = slice,
                            1 => g.up = slice,
                            _ => g.down = slice,
                        }
                    }
                    None => {
                        let data = trunk
                            .tensor_data_range(info, 0, byte_size as u64)
                            .map_err(|e| ModelError(e.to_string()))?;
                        let buf = DeviceBuffer::from_host(&gpu.stream, data)
                            .map_err(|e| ModelError(format!("upload {}: {e:?}", info.name)))?;
                        resident_bytes += byte_size;
                        resident.insert(info.name.clone(), buf);
                    }
                }
            }
            expert_geom.push(geom);
        }

        let cache_cap = gpu.budget_bytes.saturating_sub(resident_bytes);
        let cache = Mutex::new(LruCache::new(cache_cap, blob_bytes_arc));

        Ok(NvWeights {
            arch,
            gpu,
            trunk,
            engram,
            resident,
            resident_bytes,
            expert_geom,
            cache,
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
        let mut cache = self.cache.lock().unwrap();
        // another caller may have loaded it while our H2D was in flight
        if let Some(existing) = cache.peek(&key) {
            return Ok(existing.clone());
        }
        cache.insert(key, blob.clone());
        Ok(blob)
    }

    fn load_expert(&self, layer: u32, expert: u32, geom: &ExpertGeom) -> R<ExpertBlob> {
        let prefix = format!("blk.{layer}.");
        let part = |tensor: &str, per: usize| -> R<DeviceBuffer<u8>> {
            let name = format!("{prefix}{tensor}");
            let t = self
                .trunk
                .tensor(&name)
                .ok_or_else(|| ModelError(format!("missing {name}")))?;
            let data = self
                .trunk
                .tensor_data_range(t, (expert as usize * per) as u64, per as u64)
                .map_err(|e| ModelError(e.to_string()))?;
            // async on the copy stream; the mmap slice outlives the copy
            unsafe {
                DeviceBuffer::from_host_async_unchecked(&self.gpu.copy_stream, data)
                    .map_err(|e| ModelError(format!("expert h2d {name}: {e:?}")))
            }
        };
        let gate = part("ffn_gate_exps.weight", geom.gate.1)?;
        let up = part("ffn_up_exps.weight", geom.up.1)?;
        let down = part("ffn_down_exps.weight", geom.down.1)?;
        // order the copies against the compute stream
        let ev = self
            .gpu
            .copy_stream
            .record_event(None)
            .map_err(|e| ModelError(format!("record_event: {e:?}")))?;
        self.gpu
            .stream
            .wait(&ev)
            .map_err(|e| ModelError(format!("stream wait: {e:?}")))?;
        Ok(ExpertBlob { gate, up, down })
    }

    /// Shrink the cache capacity (called when a session allocation eats into
    /// the budget).
    pub fn shrink_cache_for_session(&self, session_bytes: usize) {
        let cap = self
            .gpu
            .budget_bytes
            .saturating_sub(self.resident_bytes + session_bytes);
        self.cache.lock().unwrap().set_capacity(cap);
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
}
