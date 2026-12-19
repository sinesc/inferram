//! Device-side decode state for the nvidia backend: KV cache (f16), GDN
//! state + conv history, QSA indexer caches, PLE conv history. Mirrors the
//! CPU `Session` layout exactly; all buffers live in VRAM and are zeroed.

use std::ffi::c_void;
use std::sync::Arc;

use cuda_core::{DeviceBuffer, IntoResult, Stream};

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::Gpu;
use crate::backend::nvidia::graph::TokenGraph;
use crate::backend::prefix::{self, PrefixCache};
use crate::backend::BackendSession;
use crate::backend::R;
/// Total VRAM bytes a session of `cap` positions needs (for budget
/// accounting before allocation).
pub fn session_bytes(arch: &Arch, cap: usize) -> usize {
    let mut bytes = 0usize;
    let kv_elems = cap * arch.n_head_kv * arch.head_dim;
    for il in 0..arch.n_layer {
        if arch.recurrent[il] {
            bytes += arch.ssm_state_elems * 4; // f32 state
            bytes += (arch.ssm_conv_kernel - 1) * arch.ssm_conv_channels * 4;
        } else {
            bytes += 2 * kv_elems * 2; // K + V, f16
            if let Some(&r) = arch.compress_ratios.get(il).filter(|&&r| r > 0) {
                bytes += cap * arch.indexer_dim * 4; // raw keys
                bytes += n_blocks(cap, r) * arch.indexer_dim * 4; // pooled blocks
            }
        }
    }
    if !arch.ple_layers.is_empty() {
        bytes += (arch.ple_conv_kernel - 1) * arch.ple_ngram * arch.hc_dim * 4;
    }
    bytes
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
    /// parallel to the CPU session: one (K, V) per full-attention layer
    pub kv: Vec<(DeviceBuffer<u16>, DeviceBuffer<u16>)>,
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
    /// set when capture failed; this session stays on the eager path
    pub graph_disabled: bool,
    stream: Arc<Stream>,
    ctx: Arc<cuda_core::CudaContext>,
    /// conversation-local prefix cache (None unless the server enabled it)
    pub prefix: Option<PrefixCache>,
    prefix_state_elems: usize,
}

impl NvSession {
    /// `batch` is the configured prefill chunk size: when >= 2 the session also
    /// allocates the batched prefill scratch (sized for `batch` tokens).
    pub fn new(arch: &Arch, cap: usize, gpu: &Gpu, batch: usize) -> R<Self> {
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
        let need = session_bytes(arch, cap)
            + if batch >= 2 {
                crate::backend::nvidia::prefill::batch_scratch_bytes(arch, batch, cap)
            } else {
                0
            };
        let free = gpu.free_bytes().unwrap_or(usize::MAX);
        if need + crate::backend::nvidia::device::CACHE_OVERHEAD_BYTES > free {
            return Err(ModelError(format!(
                "session of {cap} positions needs {} MiB but only {} MiB is free; lower --ctx or --vram-reserve-mib",
                need / (1 << 20),
                free / (1 << 20)
            )));
        }
        let kv_elems = cap * arch.n_head_kv * arch.head_dim;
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
                kv.push((
                    DeviceBuffer::zeroed(&gpu.stream, kv_elems)
                        .map_err(|e| ModelError(format!("kv k alloc: {e:?}")))?,
                    DeviceBuffer::zeroed(&gpu.stream, kv_elems)
                        .map_err(|e| ModelError(format!("kv v alloc: {e:?}")))?,
                ));
                if let Some(&r) = arch.compress_ratios.get(il).filter(|&&r| r > 0) {
                    indexer.push((
                        DeviceBuffer::zeroed(&gpu.stream, cap * arch.indexer_dim)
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
        let scratch = crate::backend::nvidia::forward::Scratch::new(gpu, arch, cap)?;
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
            indexer,
            ssm,
            ple_hist,
            ple_toks: std::collections::VecDeque::new(),
            scratch: Some(scratch),
            pbatch,
            dense_graph: None,
            segment_graphs: Vec::new(),
            graph_disabled: false,
            stream: Arc::clone(&gpu.stream),
            ctx: Arc::clone(&gpu.ctx),
            prefix: None,
            prefix_state_elems: prefix::state_elems(arch),
        })
    }

    pub fn checkpoint_snapshot(&mut self, prompt: bool) {
        let pos = self.pos;
        let NvSession {
            prefix,
            ssm,
            ple_hist,
            stream,
            ctx,
            ..
        } = self;
        let Some(cache) = prefix.as_mut() else {
            return;
        };
        let idx = cache.reserve(prompt, pos);
        let data = cache.slot_data_mut(idx);
        match capture_recurrent_state(stream, ctx, ssm, ple_hist, data) {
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
        let NvSession {
            prefix,
            ssm,
            ple_hist,
            stream,
            ctx,
            pos,
            ple_toks,
            ..
        } = self;
        let cache = prefix.as_mut().expect("prefix cache");
        restore_recurrent_state(stream, ctx, ssm, ple_hist, &cache.slots[slot].data)?;
        *pos = ckpt_pos;
        ple_toks.clear();
        let start = ckpt_pos.saturating_sub(n_prev);
        for &t in &cache.history[start..ckpt_pos] {
            ple_toks.push_back(t);
        }
        cache.restore_meta(ckpt_pos);
        Ok(())
    }
}

fn capture_recurrent_state(
    stream: &Arc<Stream>,
    ctx: &Arc<cuda_core::CudaContext>,
    ssm: &[(DeviceBuffer<f32>, DeviceBuffer<f32>)],
    ple_hist: &DeviceBuffer<f32>,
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
    }
}

impl BackendSession for NvSession {
    fn reset(&mut self) {
        // collect raw (ptr, bytes) first: memset works on bytes regardless of
        // the element type, and this avoids borrowing self twice
        let mut bufs: Vec<(cuda_core::sys::CUdeviceptr, usize)> = Vec::new();
        for (k, v) in self.kv.iter() {
            bufs.push((k.cu_deviceptr(), k.num_bytes()));
            bufs.push((v.cu_deviceptr(), v.num_bytes()));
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
        if let Some(p) = &mut self.prefix {
            p.clear_metadata();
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
