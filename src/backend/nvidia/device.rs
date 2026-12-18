//! CUDA context + stream management for the nvidia backend.
//!
//! One process = one device (set `CUDA_VISIBLE_DEVICES` to pick it; the
//! backend always uses ordinal 0 of the visible set). The compute stream
//! carries kernels (once they exist); H2D staging runs on a forked copy
//! stream so expert uploads can overlap compute later.

use std::sync::Arc;

use cuda_core::{CudaContext, IntoResult, Stream};

use crate::backend::cpu::model::ModelError;
use crate::backend::R;

/// Headroom for recycled upload buffers: mirrors `POOL_MAX_BYTES` in
/// `weights.rs` (a compile-time test there keeps the two in step).
pub const POOL_HEADROOM_BYTES: usize = 64 * 1024 * 1024;
/// Headroom for background prefill uploads: a blob that is in flight is not in
/// the cache's accounting yet, so the bounded queue (`PENDING_MAX_BLOBS` in
/// `weights.rs`, ~1.8 MiB each) has to be paid for up front.
pub const PENDING_HEADROOM_BYTES: usize = 64 * 1024 * 1024;
/// Headroom for the per-forward scratch (~45 separate small allocations, so
/// driver rounding costs more than the ~2 MiB of bytes) plus one blob that has
/// to be allocated before `insert` can evict.
pub const SCRATCH_HEADROOM_BYTES: usize = 64 * 1024 * 1024;

/// VRAM that stays out of the expert cache even though the driver reports it
/// free. Measured on an RTX 5070 Ti: the driver hands out 15842 MiB of the
/// 16303 nvidia-smi shows (about 460 MiB reserved before any context exists), a
/// context costs ~230 MiB, and a full-size expert cache can only be reached if
/// the pool, the in-flight prefetches and the per-forward scratch are excluded
/// as well. Sizing the cache off `total - reserve` instead (the old rule) claimed
/// all of that as available, so the cache grew past the card and the first upload
/// that could not be served failed with CUDA_ERROR_OUT_OF_MEMORY - which killed
/// the running request and every request after it.
pub const CACHE_OVERHEAD_BYTES: usize =
    POOL_HEADROOM_BYTES + PENDING_HEADROOM_BYTES + SCRATCH_HEADROOM_BYTES;
/// The parts must stay named separately so a change to one is visible in the total.
const _: () = assert!(CACHE_OVERHEAD_BYTES >= 128 * 1024 * 1024);

/// The expert-cache capacity rule, split out so it is testable without a
/// device: whatever the driver reports free, minus what we hold back.
pub fn cache_capacity(free_bytes: usize, headroom_bytes: usize) -> usize {
    free_bytes.saturating_sub(headroom_bytes)
}

pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    /// compute stream (kernels + D2H results)
    pub stream: Arc<Stream>,
    /// H2D staging stream for expert uploads
    pub copy_stream: Arc<Stream>,
    pub device_name: String,
    pub total_vram: usize,
    /// informational: total_vram - reserve (NOT what the cache is sized from,
    /// see `cache_capacity_bytes`)
    pub budget_bytes: usize,
    /// bytes kept back for whoever else shares the card (`--vram-reserve-mib`)
    pub reserve_bytes: usize,
}

impl Gpu {
    pub fn new(device: usize, reserve_mib: usize) -> R<Self> {
        let ctx =
            CudaContext::new(device).map_err(|e| ModelError(format!("cuda context: {e:?}")))?;
        ctx.bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        let device_name = ctx
            .name()
            .map_err(|e| ModelError(format!("cuda name: {e:?}")))?;
        // A real non-blocking stream, deliberately not the legacy default one
        // (stream zero): `cuStreamBeginCapture` rejects stream 0 with
        // CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, so the default stream would make
        // CUDA graphs unreachable. It also drops the legacy stream's implicit
        // synchronisation with every blocking stream in the process, which this
        // backend never relied on - all cross-stream ordering is explicit through
        // events (see `weights.rs` and `uploader.rs`).
        let stream = ctx
            .new_stream()
            .map_err(|e| ModelError(format!("compute stream: {e:?}")))?;
        let copy_stream = stream
            .fork()
            .map_err(|e| ModelError(format!("stream fork: {e:?}")))?;

        // the shim queries the current context's device; `free` is only used
        // for the informational budget here, capacity decisions re-measure it
        // after every big allocation
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) }
            .result()
            .map_err(|e| ModelError(format!("cuMemGetInfo: {e:?}")))?;
        let reserve = reserve_mib.saturating_mul(1024 * 1024);
        let budget = total.saturating_sub(reserve);

        Ok(Gpu {
            ctx,
            stream,
            copy_stream,
            device_name,
            total_vram: total,
            budget_bytes: budget,
            reserve_bytes: reserve,
        })
    }

    /// Bytes the driver reports free right now. Measured from inside our own
    /// context, so the context itself, the resident weights and any other
    /// process on the card are already excluded.
    pub fn free_bytes(&self) -> R<usize> {
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) }
            .result()
            .map_err(|e| ModelError(format!("cuMemGetInfo: {e:?}")))?;
        Ok(free)
    }

    /// What the expert cache may occupy at this moment: measured free minus the
    /// caller's reserve and the fixed pool/scratch allowance.
    pub fn cache_capacity_bytes(&self) -> R<usize> {
        Ok(cache_capacity(
            self.free_bytes()?,
            self.reserve_bytes.saturating_add(CACHE_OVERHEAD_BYTES),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_is_free_minus_headroom() {
        assert_eq!(cache_capacity(1000, 400), 600);
        // never negative: a card with nothing left gets an empty cache, and the
        // demand path then works off evict-and-retry
        assert_eq!(cache_capacity(100, 400), 0);
    }
}
