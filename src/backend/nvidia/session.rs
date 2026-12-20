//! Device-side decode state for the nvidia backend: KV cache (f16), GDN
//! state + conv history, QSA indexer caches, PLE conv history. Mirrors the
//! CPU `Session` layout exactly; all buffers live in VRAM and are zeroed.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::Arc;

use cuda_core::{CudaEvent, DeviceBuffer, IntoResult, PinnedHostBuffer, Stream};

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::{Gpu, MappedBytes};
use crate::backend::nvidia::graph::TokenGraph;
use crate::backend::nvidia::kv::{self, KvCache, KvFormat, DEFAULT_KV_RESIDENT};
use crate::backend::prefix::{self, PrefixCache};
use crate::backend::BackendSession;
use crate::backend::R;
/// VRAM bytes a session of `cap` positions needs when all KV is in VRAM
/// (legacy device-only budget helper).
pub fn session_bytes(arch: &Arch, cap: usize) -> usize {
    session_vram_bytes(arch, cap, 0, KvCache::Fp16, DEFAULT_KV_RESIDENT)
}

/// VRAM bytes for a session: KV storage as selected by host-backed/format,
/// indexer buffers, recurrent/PLE state and (when batch >= 2) prefill scratch.
pub fn session_vram_bytes(
    arch: &Arch,
    cap: usize,
    batch: usize,
    cache: KvCache,
    kv_resident: usize,
) -> usize {
    session_vram_bytes_mtp(arch, cap, batch, cache, kv_resident, false)
}

pub fn session_vram_bytes_mtp(
    arch: &Arch,
    cap: usize,
    batch: usize,
    cache: KvCache,
    kv_resident: usize,
    with_mtp: bool,
) -> usize {
    let host_backed = kv::is_host_backed(cap, kv_resident);
    let format = cache.resolve(host_backed);
    let batch = batch.min(cap.max(1));
    let mut bytes = kv::kv_storage_vram_bytes(arch, cap, host_backed, format, kv_resident);
    bytes += kv::kv_stage_vram_bytes(arch, cap, host_backed, format);
    for il in 0..arch.n_layer {
        if arch.recurrent[il] {
            bytes += arch.ssm_state_elems * 4; // f32 state
            bytes += (arch.ssm_conv_kernel - 1) * arch.ssm_conv_channels * 4;
        } else if let Some(&r) = arch.compress_ratios.get(il).filter(|&&r| r > 0) {
            bytes += r * arch.indexer_dim * 4; // raw key ring
            bytes += n_blocks(cap, r) * arch.indexer_dim * 4; // pooled blocks
        }
    }
    if !arch.ple_layers.is_empty() {
        bytes += (arch.ple_conv_kernel - 1) * arch.ple_ngram * arch.hc_dim * 4;
    }
    if batch >= 2 {
        bytes += crate::backend::nvidia::prefill::batch_scratch_bytes(arch, batch, cap);
    }
    if with_mtp {
        bytes += crate::backend::nvidia::mtp::state_vram_bytes(arch);
    }
    bytes
}

/// Per-layer decode staging for old KV blocks outside the VRAM ring.
/// `table` is a dense block directory (block id -> slot id or KV_STAGE_EMPTY),
/// `blocks` holds the copied 64-cell block rows.
pub struct KvStage {
    pub blocks: DeviceBuffer<u8>,
    pub table: DeviceBuffer<u32>,
    pub table_host: PinnedHostBuffer<u32>,
    pub slot_block: Vec<u32>,
    pub slot_stamp: Vec<u64>,
    pub clock: u64,
    pub dirty: bool,
}

impl KvStage {
    fn invalidate(&mut self, stream: &Arc<Stream>) -> R<()> {
        if self.table_host.is_empty() {
            return Ok(());
        }
        let table_bytes = std::mem::size_of_val(self.table_host.as_slice());
        self.table_host.as_mut_slice().fill(kv::KV_STAGE_EMPTY);
        self.slot_block.fill(kv::KV_STAGE_EMPTY);
        self.slot_stamp.fill(0);
        self.clock = 0;
        self.dirty = false;
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                self.table.cu_deviceptr(),
                self.table_host.as_ptr(),
                table_bytes,
                stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("kv stage table invalidate: {e:?}")))?;
        Ok(())
    }
}

pub enum KvStorage {
    Device {
        k: DeviceBuffer<u16>,
        v: DeviceBuffer<u16>,
    },
    Host {
        host: MappedBytes,
        ring: DeviceBuffer<u8>,
        stage: KvStage,
    },
}

pub struct KvLayer {
    pub storage: KvStorage,
}

/// f32 elements in the raw indexer key rings of all QSA layers.
pub fn raw_ring_elems(arch: &Arch) -> usize {
    (0..arch.n_layer)
        .filter_map(|il| {
            if arch.recurrent[il] {
                None
            } else {
                arch.compress_ratios.get(il).copied().filter(|&r| r > 0)
            }
        })
        .map(|r| r * arch.indexer_dim)
        .sum()
}

/// How many pooled block rows a sequence of `n` positions occupies.
///
/// The partial tail block gets a row too (the nvidia path writes it there every
/// step, and it is reused by the block that matures on the next multiple of `r`),
/// so this is `ceil`, not `floor`: with cap 2051 and r 4, `n_full` reaches 512
/// while a `cap / r` buffer would only have rows 0..511.
pub fn n_blocks(n: usize, r: usize) -> usize {
    n.div_ceil(r.max(1))
}

pub struct NvSession {
    pub cap: usize,
    pub pos: usize,
    /// per full-attention layer KV storage (device f16 or host-backed rows)
    pub kv: Vec<KvLayer>,
    pub kv_host_backed: bool,
    pub kv_format: KvFormat,
    pub kv_resident: usize,
    pub kv_ring_mask: u32,
    /// valid sliding-ring range shared by all full-attention layers; empty is
    /// encoded as start > end.
    pub kv_ring_start: u32,
    pub kv_ring_end: u32,
    /// row stride in bytes of one KV cell
    pub kv_row_bytes: usize,
    /// whether decode old-KV staging is enabled for this process
    pub stage_enabled: bool,
    /// decode staging event/stream for old KV blocks
    kv_stage_event: CudaEvent,
    kv_stream: Arc<Stream>,
    /// per-QSA-layer raw keys + pooled blocks
    pub indexer: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    /// per-GDN-layer (state, conv history)
    pub ssm: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    pub ple_hist: DeviceBuffer<f32>,
    /// host-side PLE token ring (most recent ple_ngram-1 tokens, oldest first)
    pub ple_toks: std::collections::VecDeque<u32>,
    /// decode scratch (taken by `forward()` for the duration of a call)
    pub scratch: Option<crate::backend::nvidia::forward::Scratch>,
    /// batched prefill scratch (None when the configured batch size is 1)
    pub pbatch: Option<crate::backend::nvidia::prefill::PrefillScratch>,
    /// captured dense whole-token decode graph (pos < dense_limit)
    pub dense_graph: Option<TokenGraph>,
    /// captured QSA-segment decode graphs (select regime, one per layer range)
    pub segment_graphs: Vec<TokenGraph>,
    /// captured dense verify-window graphs keyed by window length
    pub verify_graphs: std::collections::HashMap<usize, TokenGraph>,
    /// captured select-regime verify segment graphs keyed by window length
    pub verify_segment_graphs: std::collections::HashMap<usize, Vec<TokenGraph>>,
    /// set when capture failed; this session stays on the eager path
    pub graph_disabled: bool,
    stream: Arc<Stream>,
    ctx: Arc<cuda_core::CudaContext>,
    /// conversation-local prefix cache (None unless the server enabled it)
    pub prefix: Option<PrefixCache>,
    prefix_state_elems: usize,
    /// MTP drafter state when `--spec` loaded the drafter
    pub mtp: Option<crate::backend::nvidia::mtp::MtpState>,
}

impl NvSession {
    /// `batch` is the configured prefill chunk size: when >= 2 the session also
    /// allocates the batched prefill scratch (sized for `batch` tokens).
    pub fn new(
        arch: &Arch,
        cap: usize,
        gpu: &Gpu,
        batch: usize,
        kv_cache: KvCache,
        kv_resident: usize,
        with_mtp: bool,
    ) -> R<Self> {
        kv::validate_kv_resident(kv_resident)?;
        let batch = batch.min(cap.max(1));
        let host_backed = kv::is_host_backed(cap, kv_resident);
        let kv_format = kv_cache.resolve(host_backed);
        let host_need = kv::kv_host_bytes(arch, cap, host_backed, kv_format);
        if host_need > 0 {
            kv::check_host_ram(host_need)?;
        }
        if cap == 0 {
            return Err(ModelError("context cap must be > 0".into()));
        }
        if arch.context_length > 0 && cap > arch.context_length {
            return Err(ModelError(format!(
                "context cap {} exceeds the model's context_length {}",
                cap, arch.context_length
            )));
        }
        // Preflight the whole session against what the driver reports free NOW
        // (after the context and the resident weights exist). Without it an
        // over-large --ctx walks into the 40th DeviceBuffer::zeroed and fails on
        // an opaque alloc error, after having already fragmented the card.
        let need = session_vram_bytes_mtp(arch, cap, batch, kv_cache, kv_resident, with_mtp);
        let free = gpu.free_bytes().unwrap_or(usize::MAX);
        if need + crate::backend::nvidia::device::CACHE_OVERHEAD_BYTES > free {
            return Err(ModelError(format!(
                "session of {cap} positions needs {} MiB but only {} MiB is free; lower --ctx or --vram-reserve-mib",
                need / (1 << 20),
                free / (1 << 20)
            )));
        }
        let kv_elems = cap * arch.n_head_kv * arch.head_dim;
        let row_bytes = kv_format.row_bytes(arch.n_head_kv, arch.head_dim);
        let ring_cells = cap.min(kv_resident);
        let mut kv = Vec::new();
        let mut indexer = Vec::new();
        let mut ssm = Vec::new();
        for il in 0..arch.n_layer {
            if arch.recurrent[il] {
                ssm.push((
                    DeviceBuffer::zeroed(&gpu.stream, arch.ssm_state_elems)
                        .map_err(|e| ModelError(format!("ssm state alloc: {e:?}")))?,
                    DeviceBuffer::zeroed(
                        &gpu.stream,
                        (arch.ssm_conv_kernel - 1) * arch.ssm_conv_channels,
                    )
                    .map_err(|e| ModelError(format!("ssm conv alloc: {e:?}")))?,
                ));
            } else {
                if host_backed {
                    let host = MappedBytes::alloc(&gpu.ctx, cap * row_bytes)
                        .map_err(|e| ModelError(format!("host kv alloc: {e}")))?;
                    let ring = DeviceBuffer::zeroed(&gpu.stream, ring_cells * row_bytes)
                        .map_err(|e| ModelError(format!("kv ring alloc: {e:?}")))?;
                    let eligible = kv::staging_eligible(arch, cap);
                    let slots = if eligible { kv::stage_slots(cap) } else { 0 };
                    let entries = if eligible {
                        kv::stage_table_entries(cap)
                    } else {
                        0
                    };
                    let stage_blocks =
                        DeviceBuffer::zeroed(&gpu.stream, slots * kv::KV_STAGE_BLOCK * row_bytes)
                            .map_err(|e| ModelError(format!("kv stage blocks alloc: {e:?}")))?;
                    let stage_table = DeviceBuffer::zeroed(&gpu.stream, entries)
                        .map_err(|e| ModelError(format!("kv stage table alloc: {e:?}")))?;
                    let mut table_host = PinnedHostBuffer::<u32>::zeroed(&gpu.ctx, entries)
                        .map_err(|e| ModelError(format!("kv stage table host alloc: {e:?}")))?;
                    if entries > 0 {
                        table_host.as_mut_slice().fill(kv::KV_STAGE_EMPTY);
                        unsafe {
                            cuda_core::memory::memcpy_htod_async(
                                stage_table.cu_deviceptr(),
                                table_host.as_ptr(),
                                entries * std::mem::size_of::<u32>(),
                                gpu.stream.cu_stream(),
                            )
                        }
                        .map_err(|e| ModelError(format!("kv stage table init: {e:?}")))?;
                    }
                    let stage = KvStage {
                        blocks: stage_blocks,
                        table: stage_table,
                        table_host,
                        slot_block: vec![kv::KV_STAGE_EMPTY; slots],
                        slot_stamp: vec![0; slots],
                        clock: 0,
                        dirty: false,
                    };
                    kv.push(KvLayer {
                        storage: KvStorage::Host { host, ring, stage },
                    });
                } else {
                    kv.push(KvLayer {
                        storage: KvStorage::Device {
                            k: DeviceBuffer::zeroed(&gpu.stream, kv_elems)
                                .map_err(|e| ModelError(format!("kv k alloc: {e:?}")))?,
                            v: DeviceBuffer::zeroed(&gpu.stream, kv_elems)
                                .map_err(|e| ModelError(format!("kv v alloc: {e:?}")))?,
                        },
                    });
                }
                if let Some(&r) = arch.compress_ratios.get(il).filter(|&&r| r > 0) {
                    indexer.push((
                        DeviceBuffer::zeroed(&gpu.stream, r * arch.indexer_dim)
                            .map_err(|e| ModelError(format!("indexer keys alloc: {e:?}")))?,
                        DeviceBuffer::zeroed(&gpu.stream, n_blocks(cap, r) * arch.indexer_dim)
                            .map_err(|e| ModelError(format!("indexer blocks alloc: {e:?}")))?,
                    ));
                }
            }
        }
        let ple_hist = if arch.ple_layers.is_empty() {
            DeviceBuffer::<f32>::zeroed(&gpu.stream, 0)
                .map_err(|e| ModelError(format!("ple hist alloc: {e:?}")))?
        } else {
            DeviceBuffer::zeroed(
                &gpu.stream,
                (arch.ple_conv_kernel - 1) * arch.ple_ngram * arch.hc_dim,
            )
            .map_err(|e| ModelError(format!("ple hist alloc: {e:?}")))?
        };
        if host_backed {
            // finish the initial stage-table H2D before a later kv_stream upload
            // can reuse table_host
            gpu.stream
                .synchronize()
                .map_err(|e| ModelError(format!("kv stage init sync: {e:?}")))?;
        }
        let scratch = crate::backend::nvidia::forward::Scratch::new(gpu, arch, cap)?;
        let mtp_state = if with_mtp {
            Some(crate::backend::nvidia::mtp::MtpState::new(gpu, arch)?)
        } else {
            None
        };
        let pbatch = if batch >= 2 {
            Some(crate::backend::nvidia::prefill::PrefillScratch::new(
                gpu, arch, cap, batch,
            )?)
        } else {
            None
        };
        Ok(NvSession {
            cap,
            pos: 0,
            kv,
            kv_host_backed: host_backed,
            kv_format,
            kv_resident,
            kv_ring_mask: if host_backed {
                (kv_resident - 1) as u32
            } else {
                0
            },
            kv_ring_start: u32::MAX,
            kv_ring_end: 0,
            kv_row_bytes: row_bytes,
            stage_enabled: kv::stage_enabled(),
            kv_stage_event: gpu
                .ctx
                .new_event()
                .map_err(|e| ModelError(format!("kv stage event: {e:?}")))?,
            kv_stream: Arc::clone(&gpu.kv_stream),
            indexer,
            ssm,
            ple_hist,
            ple_toks: std::collections::VecDeque::new(),
            scratch: Some(scratch),
            pbatch,
            dense_graph: None,
            segment_graphs: Vec::new(),
            verify_graphs: std::collections::HashMap::new(),
            verify_segment_graphs: std::collections::HashMap::new(),
            graph_disabled: false,
            stream: Arc::clone(&gpu.stream),
            ctx: Arc::clone(&gpu.ctx),
            prefix: None,
            prefix_state_elems: prefix::state_elems(arch) + raw_ring_elems(arch),
            mtp: mtp_state,
        })
    }

    pub fn checkpoint_snapshot(&mut self, prompt: bool) {
        let pos = self.pos;
        let NvSession {
            prefix,
            ssm,
            ple_hist,
            indexer,
            stream,
            ctx,
            ..
        } = self;
        let Some(cache) = prefix.as_mut() else {
            return;
        };
        let idx = cache.reserve(prompt, pos);
        let data = cache.slot_data_mut(idx);
        match capture_recurrent_state(stream, ctx, ssm, ple_hist, indexer, data) {
            Ok(()) => cache.commit(idx, pos, prompt),
            Err(e) => eprintln!("nvidia prefix checkpoint failed: {e}"),
        }
    }

    pub fn prefix_after_forward(&mut self, chunk: &[u32]) {
        let pos = self.pos;
        let due = match self.prefix.as_mut() {
            Some(cache) => {
                cache.record_tokens(chunk);
                cache.due_rolling(pos)
            }
            None => false,
        };
        if due {
            self.checkpoint_snapshot(false);
        }
    }

    /// Restore the recurrent/PLE state and position metadata from a reserved
    /// snapshot slot, then truncate the token history to that position.
    pub fn restore_checkpoint(&mut self, slot: usize, ckpt_pos: usize, n_prev: usize) -> R<()> {
        {
            let NvSession {
                prefix,
                ssm,
                ple_hist,
                indexer,
                stream,
                ctx,
                pos,
                ple_toks,
                kv_ring_start,
                kv_ring_end,
                ..
            } = self;
            let cache = prefix.as_mut().expect("prefix cache");
            restore_recurrent_state(stream, ctx, ssm, ple_hist, indexer, &cache.slots[slot].data)?;
            *pos = ckpt_pos;
            *kv_ring_start = u32::MAX;
            *kv_ring_end = 0;
            ple_toks.clear();
            let start = ckpt_pos.saturating_sub(n_prev);
            for &t in &cache.history[start..ckpt_pos] {
                ple_toks.push_back(t);
            }
            cache.restore_meta(ckpt_pos);
        }
        self.invalidate_stages()
    }

    /// Drop all staged old-KV blocks after a reset/rewind and upload the empty
    /// block directory on the compute stream.
    fn invalidate_stages(&mut self) -> R<()> {
        if !self.kv_host_backed {
            return Ok(());
        }
        self.kv_stream
            .synchronize()
            .map_err(|e| ModelError(format!("kv stream sync: {e:?}")))?;
        let stream = Arc::clone(&self.stream);
        for layer in &mut self.kv {
            if let KvStorage::Host { stage, .. } = &mut layer.storage {
                stage.invalidate(&stream)?;
            }
        }
        stream
            .synchronize()
            .map_err(|e| ModelError(format!("kv stage table init sync: {e:?}")))?;
        Ok(())
    }

    /// Stage the 64-cell old blocks needed by `cells` for one attention layer
    /// into its VRAM stage slots on the dedicated KV stream. Cells still in
    /// the resident ring are ignored; cells whose block cannot be staged stay
    /// on the direct mapped-host fallback. Returns the number of selected
    /// cells outside the ring that ended up staged.
    pub fn ensure_blocks(
        &mut self,
        gpu: &Gpu,
        kv_slot: usize,
        cells: &[u32],
        pos: usize,
    ) -> R<usize> {
        if !self.kv_host_backed || !self.stage_enabled || cells.is_empty() {
            return Ok(0);
        }
        let stage_empty = match &self.kv[kv_slot].storage {
            KvStorage::Host { stage, .. } => stage.table_host.is_empty(),
            KvStorage::Device { .. } => true,
        };
        if stage_empty {
            return Ok(0);
        }
        let cap = self.cap;
        let row_bytes = self.kv_row_bytes;
        let ring_start = self.kv_ring_start;
        let ring_end = self.kv_ring_end;
        let event = &self.kv_stage_event;
        let kv_stream = Arc::clone(&self.kv_stream);
        let layer = &mut self.kv[kv_slot];
        let KvStorage::Host { host, stage, .. } = &mut layer.storage else {
            return Ok(0);
        };
        let block_bytes = kv::KV_STAGE_BLOCK * row_bytes;
        let table_len = stage.table_host.as_slice().len();

        // Count selected cells per old 64-cell block. Only completely written
        // blocks are staged: future appends can still add rows to the tail
        // block, while a completed block's host rows never change (until a
        // reset/restore clears the directory).
        let mut counts: HashMap<u32, u32> = HashMap::new();
        let mut miss_cells = 0u64;
        for &cell in cells {
            let in_ring = ring_start <= ring_end && cell >= ring_start && cell <= ring_end;
            if in_ring {
                continue;
            }
            miss_cells += 1;
            let block = cell / kv::KV_STAGE_BLOCK as u32;
            let block_end = (block as usize + 1) * kv::KV_STAGE_BLOCK;
            if (block as usize) < table_len && block_end <= pos + 1 {
                *counts.entry(block).or_insert(0) += 1;
            }
        }
        let needed: HashSet<u32> = counts.keys().copied().collect();
        // Touch already-staged needed blocks and collect misses.
        let slots = stage.slot_block.len();
        let mut missing: Vec<(u32, u32)> = Vec::new();
        for (&block, &count) in &counts {
            let mapped = stage.table_host.as_slice()[block as usize];
            if mapped != kv::KV_STAGE_EMPTY && (mapped as usize) < slots {
                let slot = mapped as usize;
                stage.clock += 1;
                stage.slot_stamp[slot] = stage.clock;
            } else {
                missing.push((block, count));
            }
        }
        // Prefer blocks contributing more selected cells, then newer blocks
        // (closer to the ring, more likely to stay hot).
        missing.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)));

        let mut staged_blocks = 0u64;
        let mut staged_bytes = 0u64;
        for (block, _) in missing {
            let slot = if let Some(free) = stage
                .slot_block
                .iter()
                .position(|&b| b == kv::KV_STAGE_EMPTY)
            {
                free
            } else {
                // Evict the least-recently-used slot whose block is not needed
                // by this attention call; if every slot is pinned by this call
                // we stop and let the remaining cells use the host fallback.
                let mut best: Option<(usize, u64)> = None;
                for i in 0..slots {
                    if needed.contains(&stage.slot_block[i]) {
                        continue;
                    }
                    if best.is_none_or(|(_, ts)| stage.slot_stamp[i] < ts) {
                        best = Some((i, stage.slot_stamp[i]));
                    }
                }
                match best {
                    Some((i, _)) => i,
                    None => break,
                }
            };
            let old = stage.slot_block[slot];
            if old != kv::KV_STAGE_EMPTY {
                stage.table_host.as_mut_slice()[old as usize] = kv::KV_STAGE_EMPTY;
            }
            let rows = (cap - block as usize * kv::KV_STAGE_BLOCK).min(kv::KV_STAGE_BLOCK);
            let src = unsafe {
                host.host_ptr()
                    .add(block as usize * kv::KV_STAGE_BLOCK * row_bytes)
            };
            let dst = stage.blocks.cu_deviceptr() + (slot as u64) * (block_bytes as u64);
            unsafe {
                cuda_core::memory::memcpy_htod_async(
                    dst,
                    src as *const c_void,
                    rows * row_bytes,
                    kv_stream.cu_stream(),
                )
            }
            .map_err(|e| ModelError(format!("kv stage block copy: {e:?}")))?;
            stage.slot_block[slot] = block;
            stage.clock += 1;
            stage.slot_stamp[slot] = stage.clock;
            stage.table_host.as_mut_slice()[block as usize] = slot as u32;
            stage.dirty = true;
            staged_blocks += 1;
            staged_bytes += (rows * row_bytes) as u64;
        }
        let mut fallback_cells = 0u64;
        let mut staged_cells = 0u64;
        for &cell in cells {
            let in_ring = ring_start <= ring_end && cell >= ring_start && cell <= ring_end;
            if in_ring {
                continue;
            }
            let block = cell / kv::KV_STAGE_BLOCK as u32;
            let mapped = if (block as usize) < table_len {
                stage.table_host.as_slice()[block as usize]
            } else {
                kv::KV_STAGE_EMPTY
            };
            if mapped != kv::KV_STAGE_EMPTY && (mapped as usize) < slots {
                staged_cells += 1;
            } else {
                fallback_cells += 1;
            }
        }
        kv::note_staging(miss_cells, staged_blocks, staged_bytes, fallback_cells);
        if stage.dirty {
            let table_bytes = std::mem::size_of_val(stage.table_host.as_slice());
            unsafe {
                cuda_core::memory::memcpy_htod_async(
                    stage.table.cu_deviceptr(),
                    stage.table_host.as_ptr(),
                    table_bytes,
                    kv_stream.cu_stream(),
                )
            }
            .map_err(|e| ModelError(format!("kv stage table upload: {e:?}")))?;
            stage.dirty = false;
            event
                .record(&kv_stream)
                .map_err(|e| ModelError(format!("kv stage event record: {e:?}")))?;
            gpu.stream
                .wait_event(event)
                .map_err(|e| ModelError(format!("kv stage wait: {e:?}")))?;
        }
        Ok(staged_cells as usize)
    }
}

fn capture_recurrent_state(
    stream: &Arc<Stream>,
    ctx: &Arc<cuda_core::CudaContext>,
    ssm: &[(DeviceBuffer<f32>, DeviceBuffer<f32>)],
    ple_hist: &DeviceBuffer<f32>,
    indexer: &[(DeviceBuffer<f32>, DeviceBuffer<f32>)],
    out: &mut [f32],
) -> R<()> {
    stream
        .synchronize()
        .map_err(|e| ModelError(format!("prefix snapshot sync: {e:?}")))?;
    ctx.bind_to_thread()
        .map_err(|e| ModelError(format!("prefix snapshot bind: {e:?}")))?;
    use cuda_core::sys as cb;
    let mut o = 0usize;
    for (state, conv) in ssm {
        for buf in [state, conv] {
            let n = buf.len();
            if o + n > out.len() {
                return Err(ModelError("prefix snapshot buffer too small".into()));
            }
            let r = unsafe {
                cb::cuMemcpyDtoH_v2(
                    out[o..].as_mut_ptr() as *mut c_void,
                    buf.cu_deviceptr(),
                    n * std::mem::size_of::<f32>(),
                )
            };
            r.result()
                .map_err(|e| ModelError(format!("prefix snapshot d2h: {e:?}")))?;
            o += n;
        }
    }
    let n = ple_hist.len();
    if o + n > out.len() {
        return Err(ModelError("prefix snapshot buffer too small (ple)".into()));
    }
    if n > 0 {
        let r = unsafe {
            cb::cuMemcpyDtoH_v2(
                out[o..].as_mut_ptr() as *mut c_void,
                ple_hist.cu_deviceptr(),
                n * std::mem::size_of::<f32>(),
            )
        };
        r.result()
            .map_err(|e| ModelError(format!("prefix snapshot d2h ple: {e:?}")))?;
        o += n;
    }
    for (keys, _blocks) in indexer {
        let n = keys.len();
        if o + n > out.len() {
            return Err(ModelError(
                "prefix snapshot buffer too small (raw ring)".into(),
            ));
        }
        let r = unsafe {
            cb::cuMemcpyDtoH_v2(
                out[o..].as_mut_ptr() as *mut c_void,
                keys.cu_deviceptr(),
                n * std::mem::size_of::<f32>(),
            )
        };
        r.result()
            .map_err(|e| ModelError(format!("prefix snapshot d2h raw ring: {e:?}")))?;
        o += n;
    }
    if o != out.len() {
        return Err(ModelError(format!(
            "prefix snapshot size mismatch: wrote {} of {}",
            o,
            out.len()
        )));
    }
    Ok(())
}

fn restore_recurrent_state(
    stream: &Arc<Stream>,
    ctx: &Arc<cuda_core::CudaContext>,
    ssm: &mut [(DeviceBuffer<f32>, DeviceBuffer<f32>)],
    ple_hist: &mut DeviceBuffer<f32>,
    indexer: &mut [(DeviceBuffer<f32>, DeviceBuffer<f32>)],
    src: &[f32],
) -> R<()> {
    stream
        .synchronize()
        .map_err(|e| ModelError(format!("prefix restore sync: {e:?}")))?;
    ctx.bind_to_thread()
        .map_err(|e| ModelError(format!("prefix restore bind: {e:?}")))?;
    use cuda_core::sys as cb;
    let mut o = 0usize;
    for (state, conv) in ssm.iter_mut() {
        for buf in [&mut *state, &mut *conv] {
            let n = buf.len();
            if o + n > src.len() {
                return Err(ModelError("prefix snapshot source too small".into()));
            }
            let r = unsafe {
                cb::cuMemcpyHtoD_v2(
                    buf.cu_deviceptr(),
                    src[o..].as_ptr() as *const c_void,
                    n * std::mem::size_of::<f32>(),
                )
            };
            r.result()
                .map_err(|e| ModelError(format!("prefix restore h2d: {e:?}")))?;
            o += n;
        }
    }
    let n = ple_hist.len();
    if o + n > src.len() {
        return Err(ModelError("prefix snapshot source too small (ple)".into()));
    }
    if n > 0 {
        let r = unsafe {
            cb::cuMemcpyHtoD_v2(
                ple_hist.cu_deviceptr(),
                src[o..].as_ptr() as *const c_void,
                n * std::mem::size_of::<f32>(),
            )
        };
        r.result()
            .map_err(|e| ModelError(format!("prefix restore h2d ple: {e:?}")))?;
        o += n;
    }
    for (keys, _blocks) in indexer.iter_mut() {
        let n = keys.len();
        if o + n > src.len() {
            return Err(ModelError(
                "prefix snapshot source too small (raw ring)".into(),
            ));
        }
        let r = unsafe {
            cb::cuMemcpyHtoD_v2(
                keys.cu_deviceptr(),
                src[o..].as_ptr() as *const c_void,
                n * std::mem::size_of::<f32>(),
            )
        };
        r.result()
            .map_err(|e| ModelError(format!("prefix restore h2d raw ring: {e:?}")))?;
        o += n;
    }
    if o != src.len() {
        return Err(ModelError(format!(
            "prefix snapshot size mismatch: read {} of {}",
            o,
            src.len()
        )));
    }
    Ok(())
}

impl Drop for NvSession {
    fn drop(&mut self) {
        // destroy graphs while the session's device buffers are still alive
        self.dense_graph = None;
        self.segment_graphs.clear();
        self.verify_graphs.clear();
        self.verify_segment_graphs.clear();
    }
}

impl BackendSession for NvSession {
    fn reset(&mut self) {
        // collect raw (ptr, bytes) first: memset works on bytes regardless of
        // the element type, and this avoids borrowing self twice
        let mut bufs: Vec<(cuda_core::sys::CUdeviceptr, usize)> = Vec::new();
        for l in self.kv.iter() {
            match &l.storage {
                KvStorage::Device { k, v } => {
                    bufs.push((k.cu_deviceptr(), k.num_bytes()));
                    bufs.push((v.cu_deviceptr(), v.num_bytes()));
                }
                KvStorage::Host { ring, .. } => {
                    bufs.push((ring.cu_deviceptr(), ring.num_bytes()));
                }
            }
        }
        for (keys, blocks) in self.indexer.iter() {
            bufs.push((keys.cu_deviceptr(), keys.num_bytes()));
            bufs.push((blocks.cu_deviceptr(), blocks.num_bytes()));
        }
        for (state, conv) in self.ssm.iter() {
            bufs.push((state.cu_deviceptr(), state.num_bytes()));
            bufs.push((conv.cu_deviceptr(), conv.num_bytes()));
        }
        bufs.push((self.ple_hist.cu_deviceptr(), self.ple_hist.num_bytes()));
        for (ptr, bytes) in bufs {
            if bytes == 0 {
                continue;
            }
            let r = unsafe { cuda_core::memset_d8_async(ptr, 0, bytes, &self.stream) };
            if let Err(e) = r {
                eprintln!("FATAL: session reset memset: {e:?}");
            }
        }
        self.ple_toks.clear();
        self.pos = 0;
        self.kv_ring_start = u32::MAX;
        self.kv_ring_end = 0;
        if let Some(p) = &mut self.prefix {
            p.clear_metadata();
        }
        if let Err(e) = self.invalidate_stages() {
            eprintln!("FATAL: session reset KV stage: {e}");
        }
        if let Some(m) = self.mtp.as_mut() {
            m.invalidate();
        }
    }

    fn enable_prefix_cache(&mut self) {
        if self.prefix.is_none() {
            match PrefixCache::new(self.prefix_state_elems) {
                Some(c) => self.prefix = Some(c),
                None => eprintln!("nvidia prefix cache: host allocation failed; disabled"),
            }
        }
    }

    fn save_prompt_checkpoint(&mut self) {
        self.checkpoint_snapshot(true);
    }

    fn prefix_stats(&self) -> Option<String> {
        self.prefix.as_ref().map(|p| p.stats_line())
    }
}
