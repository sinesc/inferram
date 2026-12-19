//! CUDA graph capture/replay for decode tokens (P10e).
//!
//! A dense decode token is a fixed sequence of kernels whose only dynamic inputs
//! are device-resident state words and runtime buffers. Capture it once on the
//! compute stream, instantiate/upload once, and replay with one `cuGraphLaunch`
//! per token instead of ~1,670 kernel launches. All memcpys (state/emb H2D and
//! logits/status D2H) stay eager stream operations outside the graph; FIFO order
//! on the compute stream orders them around the graph.

use std::sync::Arc;

use cuda_core::sys as cb;
use cuda_core::{CudaContext, Stream};

use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::Gpu;
use crate::backend::R;

pub struct TokenGraph {
    ctx: Arc<CudaContext>,
    stream: Arc<Stream>,
    exec: cb::CUgraphExec,
}

// SAFETY: the graph exec handle is only used through the CUDA APIs that bind the
// context on the calling thread; the backend is single-device/single-process.
unsafe impl Send for TokenGraph {}

impl TokenGraph {
    /// Capture `build` (which must enqueue only compute-stream CUDA work) and
    /// return an instantiated, uploaded graph exec.
    pub fn capture(gpu: &Gpu, build: impl FnOnce() -> R<()>) -> R<Self> {
        gpu.ctx
            .bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        let cs = gpu.stream.cu_stream();
        let r = unsafe {
            cb::cuStreamBeginCapture_v2(
                cs,
                cb::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        if r != cb::cudaError_enum_CUDA_SUCCESS {
            return Err(ModelError(format!("graph begin capture: {r}")));
        }
        let build_r = build();
        let mut graph: cb::CUgraph = std::ptr::null_mut();
        let end_r = unsafe { cb::cuStreamEndCapture(cs, &mut graph) };
        if end_r != cb::cudaError_enum_CUDA_SUCCESS {
            if !graph.is_null() {
                unsafe { cb::cuGraphDestroy(graph) };
            }
            return Err(ModelError(format!(
                "graph end capture: {end_r} (build: {:?})",
                build_r.err()
            )));
        }
        if let Err(e) = build_r {
            unsafe { cb::cuGraphDestroy(graph) };
            return Err(e);
        }
        let mut exec: cb::CUgraphExec = std::ptr::null_mut();
        let ri = unsafe { cb::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        if ri != cb::cudaError_enum_CUDA_SUCCESS {
            unsafe { cb::cuGraphDestroy(graph) };
            return Err(ModelError(format!("graph instantiate: {ri}")));
        }
        // the graph exec owns the instantiated nodes; release the graph handle
        unsafe { cb::cuGraphDestroy(graph) };
        let ru = unsafe { cb::cuGraphUpload(exec, cs) };
        if ru != cb::cudaError_enum_CUDA_SUCCESS {
            unsafe { cb::cuGraphExecDestroy(exec) };
            return Err(ModelError(format!("graph upload: {ru}")));
        }
        Ok(TokenGraph {
            ctx: gpu.ctx.clone(),
            stream: gpu.stream.clone(),
            exec,
        })
    }

    pub fn launch(&self, gpu: &Gpu) -> R<()> {
        gpu.ctx
            .bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        let cs = self.stream.cu_stream();
        let r = unsafe { cb::cuGraphLaunch(self.exec, cs) };
        if r != cb::cudaError_enum_CUDA_SUCCESS {
            return Err(ModelError(format!("graph launch: {r}")));
        }
        Ok(())
    }
}

impl Drop for TokenGraph {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let _ = self.stream.synchronize();
        unsafe { cb::cuGraphExecDestroy(self.exec) };
    }
}
