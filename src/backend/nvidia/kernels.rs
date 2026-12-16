//! Host side of the cuda-oxide device kernels: embed the checked-in PTX
//! artifact, load it into the CUDA context, resolve entries, and launch
//! through the raw driver ABI.
//!
//! The artifact is built by `scripts/build-nv-kernels.sh` (pinned cuda-oxide
//! toolchain) and committed under `nv-kernels/artifact/`, so the host crate
//! never needs cuda-oxide or nvcc at build time - only a CUDA driver at
//! runtime. PTX is JIT-compiled by the driver for the local arch; the
//! checked-in artifact targets sm_89 (rebuild for other arches).

use std::os::raw::c_void;
use std::sync::Arc;

use cuda_core::{DeviceBuffer, Function, Module};

use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::Gpu;
use crate::backend::R;

/// Q8_0 dequant gemv PTX (sm_89). Rebuild via scripts/build-nv-kernels.sh.
const Q8_GEMV_PTX: &[u8] = include_bytes!("../../../nv-kernels/artifact/qwen4_sm89.ptx");

pub struct NvKernels {
    #[allow(dead_code)]
    module: Arc<Module>,
    q8_gemv: Function,
}

impl NvKernels {
    pub fn load(gpu: &Gpu) -> R<Self> {
        gpu.ctx
            .bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        let module = gpu
            .ctx
            .load_module_from_image(Q8_GEMV_PTX)
            .map_err(|e| ModelError(format!("load q8_gemv module: {e:?}")))?;
        let q8_gemv = module
            .load_function("q8_gemv")
            .map_err(|e| ModelError(format!("resolve q8_gemv: {e:?}")))?;
        Ok(NvKernels { module, q8_gemv })
    }

    /// `out[r] = dot(dequant(w[r, :]), x)` for Q8_0 rows of `nb` 32-element
    /// blocks. Mirrors `cpu::kernels::matvec_q(dtype=8, ...)` semantics; FP
    /// add order differs (per-lane partials + warp butterfly), so compare
    /// with a small relative tolerance.
    pub fn q8_gemv(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        let (w_len, x_len, out_len) = (w.len(), x.len(), out.len());
        // host-side mirror of the kernel's indexing needs
        if w_len < out_len * nb as usize * 34 {
            return Err(ModelError(format!(
                "q8_gemv: w has {w_len} bytes, need {}",
                out_len * nb as usize * 34
            )));
        }
        if x_len < nb as usize * 32 {
            return Err(ModelError(format!(
                "q8_gemv: x has {x_len} elems, need {}",
                nb as usize * 32
            )));
        }
        let threads = out_len * 32;
        let blocks = (threads.div_ceil(256)) as u32;

        // cuLaunchKernel marshalling: each slice scalarizes to (ptr, len),
        // then the u32 scalar - matches the PTX .param list exactly.
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x_len;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out_len;
        let mut p_nb = nb;
        let mut params: [*mut c_void; 7] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
        ];

        gpu.ctx
            .bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        let f = unsafe { self.q8_gemv.cu_function() };
        unsafe {
            cuda_core::launch_kernel(
                f,
                (blocks, 1, 1),
                (256, 1, 1),
                0,
                gpu.stream.cu_stream(),
                &mut params,
            )
        }
        .map_err(|e| ModelError(format!("q8_gemv launch: {e:?}")))?;
        Ok(())
    }
}
