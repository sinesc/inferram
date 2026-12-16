//! Host side of the cuda-oxide device kernels: embed the checked-in PTX
//! artifact, load it into the CUDA context, resolve entries, and launch
//! through the raw driver ABI.
//!
//! The artifact is built by `scripts/build-nv-kernels.sh` (pinned cuda-oxide
//! toolchain) and committed under `nv-kernels/artifact/`, so the host crate
//! never needs cuda-oxide or nvcc at build time - only a CUDA driver at
//! runtime. PTX is JIT-compiled by the driver for the local arch; the
//! checked-in artifact targets sm_89 (rebuild for other arches).
//!
//! Parameter marshalling mirrors each kernel's PTX `.param` list: every
//! slice scalarizes to a (ptr, len) pair of u64 slots, scalars follow in
//! declaration order. Host-side bounds checks mirror the kernel guards.

use std::os::raw::c_void;
use std::sync::Arc;

use cuda_core::{DeviceBuffer, Function, Module};

use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::Gpu;
use crate::backend::R;

/// Q8_0 dequant gemv + elementwise/norm/rope PTX (sm_89). Rebuild via
/// scripts/build-nv-kernels.sh.
const KERNELS_PTX: &[u8] = include_bytes!("../../../nv-kernels/artifact/qwen4_sm89.ptx");

const BLOCK: u32 = 256;

pub struct NvKernels {
    #[allow(dead_code)]
    module: Arc<Module>,
    q8_gemv: Function,
    q5k_gemv: Function,
    iq4xs_gemv: Function,
    bf16_gemv: Function,
    f32_gemv: Function,
    silu: Function,
    rms_norm: Function,
    gdn_l2_norm: Function,
    rope: Function,
}

impl NvKernels {
    pub fn load(gpu: &Gpu) -> R<Self> {
        gpu.ctx
            .bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        let module = gpu
            .ctx
            .load_module_from_image(KERNELS_PTX)
            .map_err(|e| ModelError(format!("load kernels module: {e:?}")))?;
        let resolve = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| ModelError(format!("resolve {name}: {e:?}")))
        };
        Ok(NvKernels {
            q8_gemv: resolve("q8_gemv")?,
            q5k_gemv: resolve("q5k_gemv")?,
            iq4xs_gemv: resolve("iq4xs_gemv")?,
            bf16_gemv: resolve("bf16_gemv")?,
            f32_gemv: resolve("f32_gemv")?,
            silu: resolve("silu")?,
            rms_norm: resolve("rms_norm")?,
            gdn_l2_norm: resolve("gdn_l2_norm")?,
            rope: resolve("rope")?,
            module,
        })
    }

    /// Launch `f` with `blocks` x 256 threads on the compute stream.
    fn launch(&self, gpu: &Gpu, f: &Function, blocks: u32, params: &mut [*mut c_void]) -> R<()> {
        gpu.ctx
            .bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        let fc = unsafe { f.cu_function() };
        unsafe {
            cuda_core::launch_kernel(
                fc,
                (blocks.max(1), 1, 1),
                (BLOCK, 1, 1),
                0,
                gpu.stream.cu_stream(),
                params,
            )
        }
        .map_err(|e| ModelError(format!("kernel launch: {e:?}")))?;
        Ok(())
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
        let blocks = (out_len * 32).div_ceil(256) as u32;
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
        self.launch(gpu, &self.q8_gemv, blocks, &mut params)
    }

    /// Q5_K dequant gemv (256-element super-blocks of 176 bytes).
    /// Mirrors `cpu::kernels::matvec_q(dtype=13, ...)`.
    pub fn q5k_gemv(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        self.block_gemv(gpu, &self.q5k_gemv, w, x, out, nb, "q5k_gemv", 176)
    }

    /// IQ4_XS dequant gemv (256-element blocks of 136 bytes).
    /// Mirrors `cpu::kernels::matvec_q(dtype=23, ...)`.
    pub fn iq4xs_gemv(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        self.block_gemv(gpu, &self.iq4xs_gemv, w, x, out, nb, "iq4xs_gemv", 136)
    }

    /// Shared body of the block-quantized gemv launchers: (w, x, out, nb)
    /// marshalling with a per-dtype block byte size.
    #[allow(clippy::too_many_arguments)]
    fn block_gemv(
        &self,
        gpu: &Gpu,
        f: &Function,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        what: &str,
        block_bytes: usize,
    ) -> R<()> {
        let (w_len, x_len, out_len) = (w.len(), x.len(), out.len());
        if w_len < out_len * nb as usize * block_bytes {
            return Err(ModelError(format!(
                "{what}: w has {w_len} bytes, need {}",
                out_len * nb as usize * block_bytes
            )));
        }
        if x_len < nb as usize * 256 {
            return Err(ModelError(format!(
                "{what}: x has {x_len} elems, need {}",
                nb as usize * 256
            )));
        }
        let blocks = (out_len * 32).div_ceil(256) as u32;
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
        self.launch(gpu, f, blocks, &mut params)
    }

    /// BF16 gemv (w = raw bf16 bit pairs). Mirrors
    /// `cpu::kernels::matvec_q(dtype=30, ...)`.
    pub fn bf16_gemv(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n_in: u32,
    ) -> R<()> {
        let (w_len, x_len, out_len) = (w.len(), x.len(), out.len());
        if w_len < out_len * n_in as usize * 2 {
            return Err(ModelError(format!(
                "bf16_gemv: w has {w_len} bytes, need {}",
                out_len * n_in as usize * 2
            )));
        }
        if x_len < n_in as usize {
            return Err(ModelError("bf16_gemv: x too short".into()));
        }
        let blocks = (out_len * 32).div_ceil(256) as u32;
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x_len;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out_len;
        let mut p_n = n_in;
        let mut params: [*mut c_void; 7] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        self.launch(gpu, &self.bf16_gemv, blocks, &mut params)
    }

    /// F32 gemv. Mirrors `cpu::kernels::matvec_q(dtype=0, ...)`.
    pub fn f32_gemv(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<f32>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n_in: u32,
    ) -> R<()> {
        let (w_len, x_len, out_len) = (w.len(), x.len(), out.len());
        if w_len < out_len * n_in as usize {
            return Err(ModelError("f32_gemv: w too short".into()));
        }
        if x_len < n_in as usize {
            return Err(ModelError("f32_gemv: x too short".into()));
        }
        let blocks = (out_len * 32).div_ceil(256) as u32;
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x_len;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out_len;
        let mut p_n = n_in;
        let mut params: [*mut c_void; 7] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        self.launch(gpu, &self.f32_gemv, blocks, &mut params)
    }

    /// Elementwise SiLU over the whole buffer (one thread per element).
    pub fn silu(&self, gpu: &Gpu, x: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>) -> R<()> {
        if x.len() < out.len() {
            return Err(ModelError("silu: x shorter than out".into()));
        }
        let blocks = out.len().div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut params: [*mut c_void; 4] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
        ];
        self.launch(gpu, &self.silu, blocks, &mut params)
    }

    /// RMS-norm each row of `n` elements: `out = x * rms_scale(x) * gamma`.
    /// One 256-thread block per row.
    pub fn rms_norm(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        gamma: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n: u32,
        eps: f32,
    ) -> R<()> {
        let n = n as usize;
        if n == 0 || !x.len().is_multiple_of(n) || gamma.len() < n || out.len() < x.len() {
            return Err(ModelError("rms_norm: bad shapes".into()));
        }
        let rows = (x.len() / n) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_g = gamma.cu_deviceptr();
        let mut p_gl = gamma.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_n = n as u32;
        let mut p_eps = eps;
        let mut params: [*mut c_void; 8] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
        ];
        self.launch(gpu, &self.rms_norm, rows, &mut params)
    }

    /// GDN two-step L2 norm per row of `n` elements (mirrors cpu
    /// `gdn_l2_norm`). One 256-thread block per row.
    pub fn gdn_l2_norm(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n: u32,
        eps: f32,
    ) -> R<()> {
        let n = n as usize;
        if n == 0 || !x.len().is_multiple_of(n) || out.len() < x.len() {
            return Err(ModelError("gdn_l2_norm: bad shapes".into()));
        }
        let rows = (x.len() / n) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_n = n as u32;
        let mut p_eps = eps;
        let mut params: [*mut c_void; 6] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
        ];
        self.launch(gpu, &self.gdn_l2_norm, rows, &mut params)
    }

    /// Rotate every `head_dim`-wide head in place (NEOX pairs over the first
    /// `n_rot` dims). One thread per head.
    pub fn rope(
        &self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        head_dim: u32,
        n_rot: u32,
        pos: u32,
        theta_scale: f32,
    ) -> R<()> {
        if head_dim == 0 || !x.len().is_multiple_of(head_dim as usize) {
            return Err(ModelError("rope: bad head_dim".into()));
        }
        let heads = x.len() / head_dim as usize;
        let blocks = heads.div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_hd = head_dim;
        let mut p_nr = n_rot;
        let mut p_pos = pos;
        let mut p_ts = theta_scale;
        let mut params: [*mut c_void; 6] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_hd as *mut u32).cast(),
            (&mut p_nr as *mut u32).cast(),
            (&mut p_pos as *mut u32).cast(),
            (&mut p_ts as *mut f32).cast(),
        ];
        self.launch(gpu, &self.rope, blocks, &mut params)
    }
}
