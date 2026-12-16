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

pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    /// compute stream (kernels + D2H results)
    pub stream: Arc<Stream>,
    /// H2D staging stream for expert uploads
    pub copy_stream: Arc<Stream>,
    pub device_name: String,
    pub total_vram: usize,
    /// bytes the backend may allocate: total_vram - reserve
    pub budget_bytes: usize,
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
        let stream = ctx.default_stream();
        let copy_stream = stream
            .fork()
            .map_err(|e| ModelError(format!("stream fork: {e:?}")))?;

        // total VRAM of the device (free memory is workload-dependent);
        // the shim queries the current context's device
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) }
            .result()
            .map_err(|e| ModelError(format!("cuMemGetInfo: {e:?}")))?;
        let budget = total.saturating_sub(reserve_mib.saturating_mul(1024 * 1024));

        Ok(Gpu {
            ctx,
            stream,
            copy_stream,
            device_name,
            total_vram: total,
            budget_bytes: budget,
        })
    }
}
