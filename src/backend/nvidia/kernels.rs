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
    q4k_gemv: Function,
    q6k_gemv: Function,
    iq4xs_gemv: Function,
    bf16_gemv: Function,
    f32_gemv: Function,
    silu: Function,
    rms_norm: Function,
    gdn_l2_norm: Function,
    rope: Function,
    qk_prep: Function,
    kv_append: Function,
    attend_dense: Function,
    indexer_pool: Function,
    indexer_score: Function,
    gdn_conv: Function,
    gdn_beta_g: Function,
    gdn_recurrence: Function,
    sigmoid_mul: Function,
    softmax_1d: Function,
    moe_router_topk: Function,
    moe_gateup_silu_q4k: Function,
    moe_gateup_silu_iq4xs: Function,
    moe_gateup_silu_q5k: Function,
    moe_down_q5k: Function,
    moe_down_q6k: Function,
    silu_mul: Function,
    vec_dot: Function,
    weighted_add: Function,
    shared_add: Function,
    hc_grouped_norm: Function,
    silu_scaled: Function,
    hc_mix_mean: Function,
    hc_combine: Function,
    q5k_dequant_row: Function,
    ple_gate: Function,
    ple_conv: Function,
    hc_bcast: Function,
    spike_wait: Function,
    spike_read: Function,
    spike_sys_write: Function,
    spike_sys_read: Function,
    mark_done: Function,
    moe_wait: Function,
}

/// Warps to split one Q8_0 row's block range across. Warp-per-element is
/// optimal when the row count fills the device, but the HC projections are tiny
/// (4 rows x 8192 inputs for `inject`, 256 x 8192 for `down`), where one warp
/// per row serially scans hundreds of sub-blocks on a single SM. Split only
/// that far: never below 8 sub-blocks per warp, since the fold costs a barrier.
fn q8_seg(rows: usize, nb: usize) -> usize {
    let mut seg = 1usize;
    while seg < 8 && rows * seg < 1024 && nb / (seg * 2) >= 8 {
        seg *= 2;
    }
    seg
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
            q4k_gemv: resolve("q4k_gemv")?,
            q6k_gemv: resolve("q6k_gemv")?,
            iq4xs_gemv: resolve("iq4xs_gemv")?,
            bf16_gemv: resolve("bf16_gemv")?,
            f32_gemv: resolve("f32_gemv")?,
            silu: resolve("silu")?,
            rms_norm: resolve("rms_norm")?,
            gdn_l2_norm: resolve("gdn_l2_norm")?,
            rope: resolve("rope")?,
            qk_prep: resolve("qk_prep")?,
            kv_append: resolve("kv_append")?,
            attend_dense: resolve("attend_dense")?,
            indexer_pool: resolve("indexer_pool")?,
            indexer_score: resolve("indexer_score")?,
            gdn_conv: resolve("gdn_conv")?,
            gdn_beta_g: resolve("gdn_beta_g")?,
            gdn_recurrence: resolve("gdn_recurrence")?,
            sigmoid_mul: resolve("sigmoid_mul")?,
            softmax_1d: resolve("softmax_1d")?,
            moe_router_topk: resolve("moe_router_topk")?,
            moe_gateup_silu_q4k: resolve("moe_gateup_silu_q4k")?,
            moe_gateup_silu_iq4xs: resolve("moe_gateup_silu_iq4xs")?,
            moe_gateup_silu_q5k: resolve("moe_gateup_silu_q5k")?,
            moe_down_q5k: resolve("moe_down_q5k")?,
            moe_down_q6k: resolve("moe_down_q6k")?,
            silu_mul: resolve("silu_mul")?,
            vec_dot: resolve("vec_dot")?,
            weighted_add: resolve("weighted_add")?,
            shared_add: resolve("shared_add")?,
            hc_grouped_norm: resolve("hc_grouped_norm")?,
            silu_scaled: resolve("silu_scaled")?,
            hc_mix_mean: resolve("hc_mix_mean")?,
            hc_combine: resolve("hc_combine")?,
            q5k_dequant_row: resolve("q5k_dequant_row")?,
            ple_gate: resolve("ple_gate")?,
            ple_conv: resolve("ple_conv")?,
            hc_bcast: resolve("hc_bcast")?,
            spike_wait: resolve("spike_wait")?,
            spike_read: resolve("spike_read")?,
            spike_sys_write: resolve("spike_sys_write")?,
            spike_sys_read: resolve("spike_sys_read")?,
            mark_done: resolve("mark_done")?,
            moe_wait: resolve("moe_wait")?,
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
        .map_err(|e| {
            // name only on failure: zero overhead on the happy path
            let mut cname: *const std::os::raw::c_char = std::ptr::null();
            unsafe {
                cuda_core::sys::cuFuncGetName(&mut cname, fc);
            }
            let name = if cname.is_null() {
                "?".to_string()
            } else {
                unsafe { std::ffi::CStr::from_ptr(cname) }
                    .to_string_lossy()
                    .into_owned()
            };
            ModelError(format!("kernel launch {name}: {e:?}"))
        })?;
        Ok(())
    }

    /// `out[r] = dot(dequant(w[r, :]), x)` for Q8_0 rows of `nb` 32-element
    /// blocks. Mirrors `cpu::kernels::matvec_q(dtype=8, ...)` semantics; FP
    /// add order differs (per-lane partials + warp butterfly), so compare
    /// with a small relative tolerance.
    /// P10b spike: bounded acquire-load spin, one waiter per block. `status[block]`
    /// comes back 1 if the flag was observed, 0 if the budget ran out.
    pub fn spike_wait(
        &self,
        gpu: &Gpu,
        flag: &DeviceBuffer<u32>,
        status: &mut DeviceBuffer<u32>,
        budget: u32,
    ) -> R<()> {
        let blocks = status.len().max(1) as u32;
        let (mut p_f, mut p_fl) = (flag.cu_deviceptr(), flag.len());
        let (mut p_s, mut p_sl) = (status.cu_deviceptr(), status.len());
        let mut p_b = budget;
        let mut params: [*mut c_void; 5] = [
            (&mut p_f as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_fl as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_b as *mut u32).cast(),
        ];
        self.launch(gpu, &self.spike_wait, blocks, &mut params)
    }

    /// P10b spike: copy `flag[0]` into every block's status slot, to check that a
    /// `cuStreamWriteValue32` publication is visible to a later kernel.
    pub fn spike_read(
        &self,
        gpu: &Gpu,
        flag: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<u32>,
    ) -> R<()> {
        let blocks = out.len().max(1) as u32;
        let (mut p_f, mut p_fl) = (flag.cu_deviceptr(), flag.len());
        let (mut p_o, mut p_ol) = (out.cu_deviceptr(), out.len());
        let mut params: [*mut c_void; 4] = [
            (&mut p_f as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_fl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
        ];
        self.launch(gpu, &self.spike_read, blocks, &mut params)
    }

    /// P10d spike: thread 0 writes `val`, `val + 1` into mapped host memory, fences
    /// for system observers, then publishes `head[0] = 1` (release).
    pub fn spike_sys_write(
        &self,
        gpu: &Gpu,
        log: (u64, usize),
        head: (u64, usize),
        val: u32,
    ) -> R<()> {
        let mut p_l = log.0;
        let mut p_ll = log.1;
        let mut p_h = head.0;
        let mut p_hl = head.1;
        let mut p_v = val;
        let mut params: [*mut c_void; 5] = [
            (&mut p_l as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ll as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_v as *mut u32).cast(),
        ];
        self.launch(gpu, &self.spike_sys_write, 1, &mut params)
    }

    /// P10d spike: thread 0 reads a mapped host word with an acquire load.
    pub fn spike_sys_read(
        &self,
        gpu: &Gpu,
        word: (u64, usize),
        out: &mut DeviceBuffer<u32>,
    ) -> R<()> {
        let mut p_w = word.0;
        let mut p_wl = word.1;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut params: [*mut c_void; 4] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
        ];
        self.launch(gpu, &self.spike_sys_read, 1, &mut params)
    }

    /// Publish `seq` into the host-visible done word (compute stream).
    pub fn mark_done(&self, gpu: &Gpu, done: (u64, usize), seq: u32) -> R<()> {
        let mut p_d = done.0;
        let mut p_dl = done.1;
        let mut p_s = seq;
        let mut params: [*mut c_void; 3] = [
            (&mut p_d as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dl as *mut usize).cast(),
            (&mut p_s as *mut u32).cast(),
        ];
        self.launch(gpu, &self.mark_done, 1, &mut params)
    }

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
        let seg = q8_seg(out_len, nb as usize) as u32;
        let blocks = (out_len * seg as usize * 32).div_ceil(256) as u32;
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x_len;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out_len;
        let mut p_nb = nb;
        let mut p_seg = seg;
        let mut params: [*mut c_void; 8] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_seg as *mut u32).cast(),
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
        self.block_gemv_ptr(
            gpu,
            &self.q5k_gemv,
            w.cu_deviceptr(),
            w.len(),
            x,
            out,
            nb,
            "q5k_gemv",
            176,
        )
    }

    /// Q4_K dequant gemv (256-element super-blocks of 144 bytes).
    /// Mirrors `cpu::kernels::matvec_q(dtype=12, ...)`.
    pub fn q4k_gemv(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        self.block_gemv_ptr(
            gpu,
            &self.q4k_gemv,
            w.cu_deviceptr(),
            w.len(),
            x,
            out,
            nb,
            "q4k_gemv",
            144,
        )
    }

    /// Q6_K dequant gemv (256-element super-blocks of 210 bytes).
    /// Mirrors `cpu::kernels::matvec_q(dtype=14, ...)`.
    pub fn q6k_gemv(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        self.block_gemv_ptr(
            gpu,
            &self.q6k_gemv,
            w.cu_deviceptr(),
            w.len(),
            x,
            out,
            nb,
            "q6k_gemv",
            210,
        )
    }

    /// Q5_K gemv on a raw device pointer (e.g. an expert contribution slot).
    pub fn q5k_gemv_ptr(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        self.block_gemv_ptr(
            gpu,
            &self.q5k_gemv,
            w,
            w_len,
            x,
            out,
            nb,
            "q5k_gemv_ptr",
            176,
        )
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
        self.block_gemv_ptr(
            gpu,
            &self.iq4xs_gemv,
            w.cu_deviceptr(),
            w.len(),
            x,
            out,
            nb,
            "iq4xs_gemv",
            136,
        )
    }

    /// IQ4_XS gemv on a raw device pointer.
    pub fn iq4xs_gemv_ptr(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        self.block_gemv_ptr(
            gpu,
            &self.iq4xs_gemv,
            w,
            w_len,
            x,
            out,
            nb,
            "iq4xs_gemv_ptr",
            136,
        )
    }

    /// Shared body of the block-quantized gemv launchers: (w, x, out, nb)
    /// marshalling with a per-dtype block byte size and a raw weight pointer.
    #[allow(clippy::too_many_arguments)]
    fn block_gemv_ptr(
        &self,
        gpu: &Gpu,
        f: &Function,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        what: &str,
        block_bytes: usize,
    ) -> R<()> {
        let (x_len, out_len) = (x.len(), out.len());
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
        let mut p_w = w;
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

    /// GDN two-step L2 norm on a raw device pointer (offset into a larger
    /// buffer, e.g. the q or k region of the conv output).
    pub fn gdn_l2_norm_ptr(
        &self,
        gpu: &Gpu,
        x: cuda_core::sys::CUdeviceptr,
        x_elems: usize,
        out: &mut DeviceBuffer<f32>,
        n: u32,
        eps: f32,
    ) -> R<()> {
        if out.len() < n as usize {
            return Err(ModelError("gdn_l2_norm_ptr: out too short".into()));
        }
        let rows = out.len() / n as usize;
        let mut p_x = x;
        let mut p_xl = x_elems;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_n = n;
        let mut p_eps = eps;
        let mut params: [*mut c_void; 6] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
        ];
        self.launch(gpu, &self.gdn_l2_norm, rows as u32, &mut params)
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

    /// Per-head q/k prep for one decode token: rms-norm + rope the q half of
    /// each interleaved `qg` head in place, norm+rope k heads into `kn`.
    /// One block per q head; `head_dim` is fixed at 256 by the kernel.
    #[allow(clippy::too_many_arguments)] // ABI wrapper: arg list mirrors the kernel signature
    pub fn qk_prep(
        &self,
        gpu: &Gpu,
        qg: &mut DeviceBuffer<f32>,
        kk: &DeviceBuffer<f32>,
        kn: &mut DeviceBuffer<f32>,
        q_norm: &DeviceBuffer<f32>,
        k_norm: &DeviceBuffer<f32>,
        pos: u32,
        theta_scale: f32,
        eps: f32,
        n_rot: u32,
        n_head: u32,
        n_kv: u32,
    ) -> R<()> {
        const HD: usize = 256;
        if qg.len() < n_head as usize * 2 * HD
            || kk.len() < n_kv as usize * HD
            || kn.len() < n_kv as usize * HD
            || q_norm.len() < HD
            || k_norm.len() < HD
        {
            return Err(ModelError("qk_prep: bad shapes".into()));
        }
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_kk = kk.cu_deviceptr();
        let mut p_kkl = kk.len();
        let mut p_kn = kn.cu_deviceptr();
        let mut p_knl = kn.len();
        let mut p_qn = q_norm.cu_deviceptr();
        let mut p_qnl = q_norm.len();
        let mut p_knorm = k_norm.cu_deviceptr();
        let mut p_knl2 = k_norm.len();
        let mut p_pos = pos;
        let mut p_ts = theta_scale;
        let mut p_eps = eps;
        let mut p_nr = n_rot;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut params: [*mut c_void; 16] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_kk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kkl as *mut usize).cast(),
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl as *mut usize).cast(),
            (&mut p_qn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qnl as *mut usize).cast(),
            (&mut p_knorm as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl2 as *mut usize).cast(),
            (&mut p_pos as *mut u32).cast(),
            (&mut p_ts as *mut f32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_nr as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
        ];
        self.launch(gpu, &self.qk_prep, n_head, &mut params)
    }

    /// Append one token's k/v to the f16 KV cache at `pos` (RNE, bit-exact
    /// vs the CPU's fp32_to_fp16).
    #[allow(clippy::too_many_arguments)] // ABI wrapper: arg list mirrors the kernel signature
    pub fn kv_append(
        &self,
        gpu: &Gpu,
        kn: &DeviceBuffer<f32>,
        vv: &DeviceBuffer<f32>,
        kv_k: &mut DeviceBuffer<u16>,
        kv_v: &mut DeviceBuffer<u16>,
        pos: u32,
        n_kv: u32,
        head_dim: u32,
    ) -> R<()> {
        let need = (n_kv * head_dim) as usize;
        if kn.len() < need
            || vv.len() < need
            || kv_k.len() <= pos as usize * need
            || kv_v.len() <= pos as usize * need
        {
            return Err(ModelError("kv_append: bad shapes".into()));
        }
        let blocks = need.div_ceil(256) as u32;
        let mut p_kn = kn.cu_deviceptr();
        let mut p_knl = kn.len();
        let mut p_vv = vv.cu_deviceptr();
        let mut p_vvl = vv.len();
        let mut p_kk = kv_k.cu_deviceptr();
        let mut p_kkl = kv_k.len();
        let mut p_vv2 = kv_v.cu_deviceptr();
        let mut p_vv2l = kv_v.len();
        let mut p_pos = pos;
        let mut p_nkv = n_kv;
        let mut p_hd = head_dim;
        let mut params: [*mut c_void; 11] = [
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_kk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kkl as *mut usize).cast(),
            (&mut p_vv2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vv2l as *mut usize).cast(),
            (&mut p_pos as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_hd as *mut u32).cast(),
        ];
        self.launch(gpu, &self.kv_append, blocks, &mut params)
    }

    /// Causal GQA attention over `n_cells` cells. An empty `cells` buffer is the
    /// dense case (cell c == cache row c); otherwise `cells[c]` picks the cache row,
    /// i.e. the QSA-selected set. `n_cells` is bounded by the kernel's 2051-slot
    /// shared-memory score array either way.
    #[allow(clippy::too_many_arguments)] // ABI wrapper: arg list mirrors the kernel signature
    pub fn attend_dense(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        kv_k: &DeviceBuffer<u16>,
        kv_v: &DeviceBuffer<u16>,
        cells: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
        n_cells: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
    ) -> R<()> {
        const HD: usize = 256;
        const MAX_CELLS: u32 = 2051;
        if n_cells > MAX_CELLS {
            return Err(ModelError(format!(
                "attend_dense: {n_cells} cells > {MAX_CELLS} (selection width bound)"
            )));
        }
        if !cells.is_empty() && cells.len() < n_cells as usize {
            return Err(ModelError(format!(
                "attend_dense: {} cells for {n_cells}",
                cells.len()
            )));
        }
        if qg.len() < n_head as usize * 2 * HD
            || kv_k.len() < n_cells as usize * n_kv as usize * HD
            || kv_v.len() < n_cells as usize * n_kv as usize * HD
            || out.len() < n_head as usize * HD
        {
            return Err(ModelError("attend_dense: bad shapes".into()));
        }
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_kk = kv_k.cu_deviceptr();
        let mut p_kkl = kv_k.len();
        let mut p_vv = kv_v.cu_deviceptr();
        let mut p_vvl = kv_v.len();
        let mut p_cl = cells.cu_deviceptr();
        let mut p_cll = cells.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_nc = n_cells;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_grp = gqa_group;
        let mut params: [*mut c_void; 14] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_kk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kkl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_cl as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cll as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_grp as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_dense, n_head, &mut params)
    }

    /// Pool one indexer block of raw keys (mean -> rms_norm(k_norm) -> rope at the
    /// block's first position) into `out`, a row of the session's pooled-block
    /// buffer given as a device pointer + element count. Mirrors
    /// `cpu::model::qsa_pool_block`; `dim` is capped at the kernel's 128-wide
    /// shared array.
    #[allow(clippy::too_many_arguments)] // ABI wrapper: arg list mirrors the kernel signature
    pub fn indexer_pool(
        &self,
        gpu: &Gpu,
        keys: &DeviceBuffer<f32>,
        k_norm: &DeviceBuffer<f32>,
        out: cuda_core::sys::CUdeviceptr,
        out_len: usize,
        start: u32,
        end: u32,
        dim: u32,
        eps: f32,
        theta_scale: f32,
        n_rot: u32,
        rope_pos: u32,
    ) -> R<()> {
        const MAX_DIM: usize = 128;
        let dim = dim as usize;
        if dim == 0 || dim > MAX_DIM {
            return Err(ModelError(format!(
                "indexer_pool: dim {dim} outside 1..={MAX_DIM}"
            )));
        }
        if end <= start || end - start > 8 {
            return Err(ModelError(format!(
                "indexer_pool: bad row range {start}..{end}"
            )));
        }
        if out_len < dim
            || k_norm.len() < dim
            || keys.len() < end as usize * dim
            || (n_rot as usize) > dim
        {
            return Err(ModelError("indexer_pool: bad shapes".into()));
        }
        let mut p_k = keys.cu_deviceptr();
        let mut p_kl = keys.len();
        let mut p_n = k_norm.cu_deviceptr();
        let mut p_nl = k_norm.len();
        let mut p_o = out;
        let mut p_ol = dim;
        let mut p_s = start;
        let mut p_e = end;
        let mut p_d = dim as u32;
        let mut p_eps = eps;
        let mut p_ts = theta_scale;
        let mut p_nr = n_rot;
        let mut p_rp = rope_pos;
        let mut params: [*mut c_void; 13] = [
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_n as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_nl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_s as *mut u32).cast(),
            (&mut p_e as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_ts as *mut f32).cast(),
            (&mut p_nr as *mut u32).cast(),
            (&mut p_rp as *mut u32).cast(),
        ];
        self.launch(gpu, &self.indexer_pool, 1, &mut params)
    }

    /// Score `n_blocks` pooled indexer blocks against the [n_heads][dim] query.
    /// Mirrors the scoring part of `cpu::model::qsa_score_and_select`; the caller
    /// reads `scores` back and selects the cells on the host.
    #[allow(clippy::too_many_arguments)] // ABI wrapper: arg list mirrors the kernel signature
    pub fn indexer_score(
        &self,
        gpu: &Gpu,
        blocks: cuda_core::sys::CUdeviceptr,
        blocks_len: usize,
        q_idx: &DeviceBuffer<f32>,
        scores: &mut DeviceBuffer<f32>,
        n_blocks: u32,
        n_heads: u32,
        dim: u32,
    ) -> R<()> {
        let (n_blocks, n_heads, dim) = (n_blocks as usize, n_heads as usize, dim as usize);
        if n_blocks == 0 || dim == 0 || n_heads == 0 {
            return Err(ModelError("indexer_score: empty shape".into()));
        }
        if scores.len() < n_blocks || q_idx.len() < n_heads * dim || blocks_len < n_blocks * dim {
            return Err(ModelError(format!(
                "indexer_score: bad shapes (scores {}, q {}, blocks {})",
                scores.len(),
                q_idx.len(),
                blocks_len
            )));
        }
        let mut p_b = blocks;
        let mut p_bl = n_blocks * dim;
        let mut p_q = q_idx.cu_deviceptr();
        let mut p_ql = q_idx.len();
        let mut p_s = scores.cu_deviceptr();
        let mut p_sl = n_blocks;
        let mut p_nh = n_heads as u32;
        let mut p_d = dim as u32;
        let mut params: [*mut c_void; 8] = [
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
        ];
        let grid = n_blocks.div_ceil(BLOCK as usize);
        self.launch(gpu, &self.indexer_score, grid as u32, &mut params)
    }

    /// Causal depthwise conv + silu over [hist | qkv], fused with the
    /// history shift (one thread per channel; race-free by column ownership).
    /// Mirrors the conv section of the CPU `ssm_step` plus its shift.
    #[allow(clippy::too_many_arguments)] // ABI wrapper: arg list mirrors the kernel signature
    pub fn gdn_conv(
        &self,
        gpu: &Gpu,
        conv_out: &mut DeviceBuffer<f32>,
        hist: &mut DeviceBuffer<f32>,
        qkv: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        ch: u32,
        kern: u32,
    ) -> R<()> {
        let hist_elems = (kern - 1) * ch;
        if conv_out.len() < ch as usize
            || hist.len() < hist_elems as usize
            || qkv.len() < ch as usize
            || w.len() < (kern * ch) as usize
        {
            return Err(ModelError("gdn_conv: bad shapes".into()));
        }
        let blocks = ch.div_ceil(256);
        let mut p_co = conv_out.cu_deviceptr();
        let mut p_col = conv_out.len();
        let mut p_h = hist.cu_deviceptr();
        let mut p_hl = hist.len();
        let mut p_q = qkv.cu_deviceptr();
        let mut p_ql = qkv.len();
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w.len();
        let mut p_ch = ch;
        let mut p_k = kern;
        let mut params: [*mut c_void; 10] = [
            (&mut p_co as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_col as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_ch as *mut u32).cast(),
            (&mut p_k as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_conv, blocks, &mut params)
    }

    /// beta = sigmoid(beta_raw), g = softplus(alpha + dt_bias) * ssm_a.
    #[allow(clippy::too_many_arguments)] // ABI wrapper: arg list mirrors the kernel signature
    pub fn gdn_beta_g(
        &self,
        gpu: &Gpu,
        beta_raw: &DeviceBuffer<f32>,
        alpha_raw: &DeviceBuffer<f32>,
        dt_bias: &DeviceBuffer<f32>,
        ssm_a: &DeviceBuffer<f32>,
        beta: &mut DeviceBuffer<f32>,
        g: &mut DeviceBuffer<f32>,
        vh: u32,
    ) -> R<()> {
        let n = vh as usize;
        if beta_raw.len() < n
            || alpha_raw.len() < n
            || dt_bias.len() < n
            || ssm_a.len() < n
            || beta.len() < n
            || g.len() < n
        {
            return Err(ModelError("gdn_beta_g: bad shapes".into()));
        }
        let blocks = n.div_ceil(256) as u32;
        let mut p_br = beta_raw.cu_deviceptr();
        let mut p_brl = beta_raw.len();
        let mut p_ar = alpha_raw.cu_deviceptr();
        let mut p_arl = alpha_raw.len();
        let mut p_db = dt_bias.cu_deviceptr();
        let mut p_dbl = dt_bias.len();
        let mut p_sa = ssm_a.cu_deviceptr();
        let mut p_sal = ssm_a.len();
        let mut p_b = beta.cu_deviceptr();
        let mut p_bl = beta.len();
        let mut p_g = g.cu_deviceptr();
        let mut p_gl = g.len();
        let mut p_vh = vh;
        let mut params: [*mut c_void; 13] = [
            (&mut p_br as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_brl as *mut usize).cast(),
            (&mut p_ar as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_arl as *mut usize).cast(),
            (&mut p_db as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dbl as *mut usize).cast(),
            (&mut p_sa as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sal as *mut usize).cast(),
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_vh as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_beta_g, blocks, &mut params)
    }

    /// The delta-rule recurrence for one decode token (two v-heads per
    /// block). Updates `state` in place and writes the [vh * st] output.
    #[allow(clippy::too_many_arguments)] // ABI wrapper: arg list mirrors the kernel signature
    pub fn gdn_recurrence(
        &self,
        gpu: &Gpu,
        state: &mut DeviceBuffer<f32>,
        qn: &DeviceBuffer<f32>,
        kn: &DeviceBuffer<f32>,
        vv: &DeviceBuffer<f32>,
        beta: &DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        st: u32,
        kh: u32,
        vh: u32,
    ) -> R<()> {
        if st != 128 {
            return Err(ModelError("gdn_recurrence: st must be 128".into()));
        }
        let (st, kh, vh) = (st as usize, kh as usize, vh as usize);
        if state.len() < vh * st * st
            || qn.len() < kh * st
            || kn.len() < kh * st
            || vv.len() < vh * st
            || beta.len() < vh
            || g.len() < vh
            || out.len() < vh * st
        {
            return Err(ModelError("gdn_recurrence: bad shapes".into()));
        }
        // one block per v-head (8 warps, each warp owns st/8 rows), see the
        // kernel's layout comment
        let blocks = vh as u32;
        let mut p_s = state.cu_deviceptr();
        let mut p_sl = state.len();
        let mut p_qn = qn.cu_deviceptr();
        let mut p_qnl = qn.len();
        let mut p_kn = kn.cu_deviceptr();
        let mut p_knl = kn.len();
        let mut p_vv = vv.cu_deviceptr();
        let mut p_vvl = vv.len();
        let mut p_b = beta.cu_deviceptr();
        let mut p_bl = beta.len();
        let mut p_g = g.cu_deviceptr();
        let mut p_gl = g.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_st = st as u32;
        let mut p_kh = kh as u32;
        let mut p_vh = vh as u32;
        let mut params: [*mut c_void; 17] = [
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_qn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qnl as *mut usize).cast(),
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_st as *mut u32).cast(),
            (&mut p_kh as *mut u32).cast(),
            (&mut p_vh as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_recurrence, blocks, &mut params)
    }

    /// In-place `x[i] *= sigmoid(z[i])`.
    pub fn sigmoid_mul(
        &self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        z: &DeviceBuffer<f32>,
    ) -> R<()> {
        if x.len() > z.len() {
            return Err(ModelError("sigmoid_mul: z shorter than x".into()));
        }
        let blocks = x.len().div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_z = z.cu_deviceptr();
        let mut p_zl = z.len();
        let mut params: [*mut c_void; 4] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_z as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_zl as *mut usize).cast(),
        ];
        self.launch(gpu, &self.sigmoid_mul, blocks, &mut params)
    }

    /// In-place softmax over `x[0..n]` (n <= 256, router logits).
    pub fn softmax_1d(&self, gpu: &Gpu, x: &mut DeviceBuffer<f32>, n: u32) -> R<()> {
        if x.len() < n as usize {
            return Err(ModelError("softmax_1d: x shorter than n".into()));
        }
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_n = n;
        let mut params: [*mut c_void; 3] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        self.launch(gpu, &self.softmax_1d, 1, &mut params)
    }

    /// Router top-k + renormalisation into `sel` (the whole per-layer selection
    /// array, this layer's ids at `layer * k`) and `weights`, plus the residency
    /// publication: which selected ids are missing (`mask[layer]`), the host-visible
    /// log entry (`log` = this layer's words in the shared block) and the release
    /// store of `head` (the shared counter) that makes the entry visible.
    ///
    /// `doorbell` is the device doorbell array (`n_layer * n_expert`) and `mask` the
    /// per-layer mask array; both are offset for `layer` here.
    #[allow(clippy::too_many_arguments)] // mirrors the kernel ABI
    pub fn moe_router_topk(
        &self,
        gpu: &Gpu,
        logits: &DeviceBuffer<f32>,
        sel: &mut DeviceBuffer<u32>,
        weights: &mut DeviceBuffer<f32>,
        doorbell: &DeviceBuffer<u32>,
        mask: &mut DeviceBuffer<u32>,
        log: (u64, usize),
        head: (u64, usize),
        layer: u32,
        head_value: u32,
        n: u32,
        k: u32,
        n_expert: u32,
    ) -> R<()> {
        let li = layer as usize;
        let ni = n_expert as usize;
        let ki = k as usize;
        if logits.len() < n as usize
            || sel.len() < (li + 1) * ki
            || weights.len() < ki
            || doorbell.len() < (li + 1) * ni
            || mask.len() <= li
            || log.1 < 2 + ki
            || head.1 < 1
        {
            return Err(ModelError("moe_router_topk: bad shapes".into()));
        }
        let mut p_l = logits.cu_deviceptr();
        let mut p_ll = logits.len();
        let mut p_s = sel.cu_deviceptr();
        let mut p_sl = sel.len();
        let mut p_w = weights.cu_deviceptr();
        let mut p_wl = weights.len();
        let mut p_d = doorbell.cu_deviceptr() + (li * ni * 4) as u64;
        let mut p_dl = ni;
        let mut p_m = mask.cu_deviceptr() + (li * 4) as u64;
        let mut p_ml = 1usize;
        let mut p_g = log.0;
        let mut p_gl = log.1;
        let mut p_h = head.0;
        let mut p_hl = head.1;
        let mut p_layer = layer;
        let mut p_hv = head_value;
        let mut p_n = n;
        let mut p_k = k;
        let mut params: [*mut c_void; 18] = [
            (&mut p_l as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ll as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_d as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dl as *mut usize).cast(),
            (&mut p_m as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ml as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_hv as *mut u32).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_k as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_router_topk, 1, &mut params)
    }

    /// Wait for one layer's selected experts to be published: a dedicated
    /// one-block kernel that spins on the device doorbells until every id the
    /// router marked missing has landed (or the host stops the token). `status` is
    /// the per-layer outcome array (`n_layer` words): 1 proceed, 0 budget expired,
    /// 2 stopped. `stop` is the shared stop counter in mapped host memory.
    #[allow(clippy::too_many_arguments)] // mirrors the kernel ABI
    pub fn moe_wait(
        &self,
        gpu: &Gpu,
        doorbell: &DeviceBuffer<u32>,
        mask: &DeviceBuffer<u32>,
        sel: &DeviceBuffer<u32>,
        stop: (u64, usize),
        status: &mut DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        k: u32,
        budget: u32,
    ) -> R<()> {
        let li = layer as usize;
        let ni = n_expert as usize;
        let ki = k as usize;
        if doorbell.len() < (li + 1) * ni
            || mask.len() <= li
            || sel.len() < (li + 1) * ki
            || status.len() <= li
            || stop.1 < 1
        {
            return Err(ModelError("moe_wait: bad shapes".into()));
        }
        let mut p_d = doorbell.cu_deviceptr() + (li * ni * 4) as u64;
        let mut p_dl = ni;
        let mut p_m = mask.cu_deviceptr() + (li * 4) as u64;
        let mut p_ml = 1usize;
        let mut p_s = sel.cu_deviceptr() + (li * ki * 4) as u64;
        let mut p_sl = ki;
        let mut p_st = stop.0;
        let mut p_stl = stop.1;
        let mut p_out = status.cu_deviceptr() + (li * 4) as u64;
        let mut p_outl = 1usize;
        let mut p_k = k;
        let mut p_b = budget;
        let mut params: [*mut c_void; 12] = [
            (&mut p_d as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dl as *mut usize).cast(),
            (&mut p_m as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ml as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_outl as *mut usize).cast(),
            (&mut p_k as *mut u32).cast(),
            (&mut p_b as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_wait, 1, &mut params)
    }

    /// Fused gate+up+silu for all 8 experts of one MoE layer (Q4_K variant).
    /// Fixed geometry (qwen4exp): n_embd = 2048, n_ff_exp = 512, 8 experts.
    /// `table` holds the per-slot gate/up base pointers at
    /// Fused gate+up+silu for all 8 experts of one MoE layer (moe_gateup_silu_q4k). The kernel
    /// resolves each expert's slot through the device slot table, so the arguments
    /// are the same every token and the host writes no pointers before the launch.
    #[allow(clippy::too_many_arguments)] // mirrors the kernel ABI
    pub fn moe_gateup_silu_q4k(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        x: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
    ) -> R<()> {
        const NEXP: usize = 8;
        const ROWS: usize = 512;
        const NIN: usize = 2048;
        if x.len() < NIN
            || act.len() < NEXP * ROWS
            || sel.len() < (layer as usize + 1) * NEXP
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_q4k: bad shapes".into()));
        }
        let blocks = ((NEXP * ROWS) / 8) as u32; // 8 rows per block
        let mut p_tp = table.cu_deviceptr();
        let mut p_tn = table.len();
        let mut p_sp = sel.cu_deviceptr();
        let mut p_sn = sel.len();
        let mut p_layer = layer;
        let mut p_nexp = n_expert;
        let mut p_xp = x.cu_deviceptr();
        let mut p_xn = x.len();
        let mut p_ap = act.cu_deviceptr();
        let mut p_an = act.len();
        let mut params: [*mut c_void; 10] = [
            (&mut p_tp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tn as *mut usize).cast(),
            (&mut p_sp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sn as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_nexp as *mut u32).cast(),
            (&mut p_xp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xn as *mut usize).cast(),
            (&mut p_ap as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_an as *mut usize).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_q4k, blocks, &mut params)
    }

    /// Fused gate+up+silu for all 8 experts of one MoE layer (moe_gateup_silu_iq4xs). The kernel
    /// resolves each expert's slot through the device slot table, so the arguments
    /// are the same every token and the host writes no pointers before the launch.
    #[allow(clippy::too_many_arguments)] // mirrors the kernel ABI
    pub fn moe_gateup_silu_iq4xs(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        x: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
    ) -> R<()> {
        const NEXP: usize = 8;
        const ROWS: usize = 512;
        const NIN: usize = 2048;
        if x.len() < NIN
            || act.len() < NEXP * ROWS
            || sel.len() < (layer as usize + 1) * NEXP
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_iq4xs: bad shapes".into()));
        }
        let blocks = ((NEXP * ROWS) / 8) as u32; // 8 rows per block
        let mut p_tp = table.cu_deviceptr();
        let mut p_tn = table.len();
        let mut p_sp = sel.cu_deviceptr();
        let mut p_sn = sel.len();
        let mut p_layer = layer;
        let mut p_nexp = n_expert;
        let mut p_xp = x.cu_deviceptr();
        let mut p_xn = x.len();
        let mut p_ap = act.cu_deviceptr();
        let mut p_an = act.len();
        let mut params: [*mut c_void; 10] = [
            (&mut p_tp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tn as *mut usize).cast(),
            (&mut p_sp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sn as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_nexp as *mut u32).cast(),
            (&mut p_xp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xn as *mut usize).cast(),
            (&mut p_ap as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_an as *mut usize).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_iq4xs, blocks, &mut params)
    }

    /// Fused gate+up+silu for all 8 experts of one MoE layer (moe_gateup_silu_q5k). The kernel
    /// resolves each expert's slot through the device slot table, so the arguments
    /// are the same every token and the host writes no pointers before the launch.
    #[allow(clippy::too_many_arguments)] // mirrors the kernel ABI
    pub fn moe_gateup_silu_q5k(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        x: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
    ) -> R<()> {
        const NEXP: usize = 8;
        const ROWS: usize = 512;
        const NIN: usize = 2048;
        if x.len() < NIN
            || act.len() < NEXP * ROWS
            || sel.len() < (layer as usize + 1) * NEXP
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_q5k: bad shapes".into()));
        }
        let blocks = ((NEXP * ROWS) / 8) as u32; // 8 rows per block
        let mut p_tp = table.cu_deviceptr();
        let mut p_tn = table.len();
        let mut p_sp = sel.cu_deviceptr();
        let mut p_sn = sel.len();
        let mut p_layer = layer;
        let mut p_nexp = n_expert;
        let mut p_xp = x.cu_deviceptr();
        let mut p_xn = x.len();
        let mut p_ap = act.cu_deviceptr();
        let mut p_an = act.len();
        let mut params: [*mut c_void; 10] = [
            (&mut p_tp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tn as *mut usize).cast(),
            (&mut p_sp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sn as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_nexp as *mut u32).cast(),
            (&mut p_xp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xn as *mut usize).cast(),
            (&mut p_ap as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_an as *mut usize).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_q5k, blocks, &mut params)
    }

    /// Fused down projection for all 8 experts of one MoE layer (moe_down_q5k).
    #[allow(clippy::too_many_arguments)] // mirrors the kernel ABI
    pub fn moe_down_q5k(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        act: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
    ) -> R<()> {
        const NEXP: usize = 8;
        const NIN: usize = 512;
        const NOUT: usize = 2048;
        if act.len() < NEXP * NIN
            || contribs.len() < NEXP * NOUT
            || sel.len() < (layer as usize + 1) * NEXP
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_down_q5k: bad shapes".into()));
        }
        let blocks = ((NEXP * NOUT) / 8) as u32;
        let mut p_tp = table.cu_deviceptr();
        let mut p_tn = table.len();
        let mut p_sp = sel.cu_deviceptr();
        let mut p_sn = sel.len();
        let mut p_layer = layer;
        let mut p_nexp = n_expert;
        let mut p_ap = act.cu_deviceptr();
        let mut p_an = act.len();
        let mut p_cp = contribs.cu_deviceptr();
        let mut p_cn = contribs.len();
        let mut params: [*mut c_void; 10] = [
            (&mut p_tp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tn as *mut usize).cast(),
            (&mut p_sp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sn as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_nexp as *mut u32).cast(),
            (&mut p_ap as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_an as *mut usize).cast(),
            (&mut p_cp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cn as *mut usize).cast(),
        ];
        self.launch(gpu, &self.moe_down_q5k, blocks, &mut params)
    }

    /// Fused down projection for all 8 experts of one MoE layer (moe_down_q6k).
    #[allow(clippy::too_many_arguments)] // mirrors the kernel ABI
    pub fn moe_down_q6k(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        act: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
    ) -> R<()> {
        const NEXP: usize = 8;
        const NIN: usize = 512;
        const NOUT: usize = 2048;
        if act.len() < NEXP * NIN
            || contribs.len() < NEXP * NOUT
            || sel.len() < (layer as usize + 1) * NEXP
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_down_q6k: bad shapes".into()));
        }
        let blocks = ((NEXP * NOUT) / 8) as u32;
        let mut p_tp = table.cu_deviceptr();
        let mut p_tn = table.len();
        let mut p_sp = sel.cu_deviceptr();
        let mut p_sn = sel.len();
        let mut p_layer = layer;
        let mut p_nexp = n_expert;
        let mut p_ap = act.cu_deviceptr();
        let mut p_an = act.len();
        let mut p_cp = contribs.cu_deviceptr();
        let mut p_cn = contribs.len();
        let mut params: [*mut c_void; 10] = [
            (&mut p_tp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tn as *mut usize).cast(),
            (&mut p_sp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sn as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_nexp as *mut u32).cast(),
            (&mut p_ap as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_an as *mut usize).cast(),
            (&mut p_cp as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cn as *mut usize).cast(),
        ];
        self.launch(gpu, &self.moe_down_q6k, blocks, &mut params)
    }

    /// In-place `x[i] = silu(x[i]) * y[i]`.
    pub fn silu_mul(&self, gpu: &Gpu, x: &mut DeviceBuffer<f32>, y: &DeviceBuffer<f32>) -> R<()> {
        if x.len() > y.len() {
            return Err(ModelError("silu_mul: y shorter than x".into()));
        }
        let blocks = x.len().div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_y = y.cu_deviceptr();
        let mut p_yl = y.len();
        let mut params: [*mut c_void; 4] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_y as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_yl as *mut usize).cast(),
        ];
        self.launch(gpu, &self.silu_mul, blocks, &mut params)
    }

    /// `out[0] = dot(a[0..n], b[0..n])` (shared-expert gate).
    pub fn vec_dot(
        &self,
        gpu: &Gpu,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n: u32,
    ) -> R<()> {
        if a.len() < n as usize || b.len() < n as usize || out.is_empty() {
            return Err(ModelError("vec_dot: bad shapes".into()));
        }
        let mut p_a = a.cu_deviceptr();
        let mut p_al = a.len();
        let mut p_b = b.cu_deviceptr();
        let mut p_bl = b.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_n = n;
        let mut params: [*mut c_void; 7] = [
            (&mut p_a as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_al as *mut usize).cast(),
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        self.launch(gpu, &self.vec_dot, 1, &mut params)
    }

    /// `out[j] = sum_ei contribs[ei*n + j] * weights[ei]` in top-k order.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn weighted_add(
        &self,
        gpu: &Gpu,
        out: &mut DeviceBuffer<f32>,
        contribs: &DeviceBuffer<f32>,
        weights: &DeviceBuffer<f32>,
        n_sel: u32,
        n: u32,
    ) -> R<()> {
        if out.len() < n as usize
            || contribs.len() < (n_sel * n) as usize
            || weights.len() < n_sel as usize
        {
            return Err(ModelError("weighted_add: bad shapes".into()));
        }
        let blocks = n.div_ceil(256);
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_c = contribs.cu_deviceptr();
        let mut p_cl = contribs.len();
        let mut p_w = weights.cu_deviceptr();
        let mut p_wl = weights.len();
        let mut p_ns = n_sel;
        let mut p_n = n;
        let mut params: [*mut c_void; 8] = [
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_ns as *mut u32).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        self.launch(gpu, &self.weighted_add, blocks, &mut params)
    }

    /// `out[j] += sh[j] * sigmoid(shgate[0])` (shared-expert tail).
    pub fn shared_add(
        &self,
        gpu: &Gpu,
        out: &mut DeviceBuffer<f32>,
        sh: &DeviceBuffer<f32>,
        shgate: &DeviceBuffer<f32>,
    ) -> R<()> {
        if out.len() > sh.len() || shgate.is_empty() {
            return Err(ModelError("shared_add: bad shapes".into()));
        }
        let blocks = out.len().div_ceil(256) as u32;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_s = sh.cu_deviceptr();
        let mut p_sl = sh.len();
        let mut p_g = shgate.cu_deviceptr();
        let mut p_gl = shgate.len();
        let mut params: [*mut c_void; 6] = [
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
        ];
        self.launch(gpu, &self.shared_add, blocks, &mut params)
    }

    /// Grouped rms-norm + gamma over the HC streams (one block per stream).
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn hc_grouped_norm(
        &self,
        gpu: &Gpu,
        res: &DeviceBuffer<f32>,
        gamma: &DeviceBuffer<f32>,
        xn: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        eps: f32,
    ) -> R<()> {
        let total = (hc_count * n) as usize;
        if res.len() < total || gamma.len() < total || xn.len() < total {
            return Err(ModelError("hc_grouped_norm: bad shapes".into()));
        }
        let mut p_r = res.cu_deviceptr();
        let mut p_rl = res.len();
        let mut p_g = gamma.cu_deviceptr();
        let mut p_gl = gamma.len();
        let mut p_x = xn.cu_deviceptr();
        let mut p_xl = xn.len();
        let mut p_n = n;
        let mut p_c = hc_count;
        let mut p_eps = eps;
        let mut params: [*mut c_void; 9] = [
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_c as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
        ];
        self.launch(gpu, &self.hc_grouped_norm, hc_count, &mut params)
    }

    /// In-place `x[i] = silu(x[i] * scale)`.
    pub fn silu_scaled(&self, gpu: &Gpu, x: &mut DeviceBuffer<f32>, scale: f32) -> R<()> {
        let blocks = x.len().div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_s = scale;
        let mut params: [*mut c_void; 3] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_s as *mut f32).cast(),
        ];
        self.launch(gpu, &self.silu_scaled, blocks, &mut params)
    }

    /// `mixed[e] = (sum_c xn[c*n+e] * sigmoid(gate[c*n+e])) * inv_hc`.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn hc_mix_mean(
        &self,
        gpu: &Gpu,
        xn: &DeviceBuffer<f32>,
        gate: &DeviceBuffer<f32>,
        mixed: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        inv_hc: f32,
    ) -> R<()> {
        let total = (hc_count * n) as usize;
        if xn.len() < total || gate.len() < total || mixed.len() < n as usize {
            return Err(ModelError("hc_mix_mean: bad shapes".into()));
        }
        let blocks = n.div_ceil(256);
        let mut p_x = xn.cu_deviceptr();
        let mut p_xl = xn.len();
        let mut p_g = gate.cu_deviceptr();
        let mut p_gl = gate.len();
        let mut p_m = mixed.cu_deviceptr();
        let mut p_ml = mixed.len();
        let mut p_n = n;
        let mut p_c = hc_count;
        let mut p_ihc = inv_hc;
        let mut params: [*mut c_void; 9] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_m as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ml as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_c as *mut u32).cast(),
            (&mut p_ihc as *mut f32).cast(),
        ];
        self.launch(gpu, &self.hc_mix_mean, blocks, &mut params)
    }

    /// `res[c*n+e] += block_out[e] * 2*sigmoid(inject[c]*inv_hc)`.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn hc_combine(
        &self,
        gpu: &Gpu,
        res: &mut DeviceBuffer<f32>,
        block_out: &DeviceBuffer<f32>,
        inject: &DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        inv_hc: f32,
    ) -> R<()> {
        let total = (hc_count * n) as usize;
        if res.len() < total || block_out.len() < n as usize || inject.len() < hc_count as usize {
            return Err(ModelError("hc_combine: bad shapes".into()));
        }
        let blocks = total.div_ceil(256) as u32;
        let mut p_r = res.cu_deviceptr();
        let mut p_rl = res.len();
        let mut p_b = block_out.cu_deviceptr();
        let mut p_bl = block_out.len();
        let mut p_i = inject.cu_deviceptr();
        let mut p_il = inject.len();
        let mut p_n = n;
        let mut p_c = hc_count;
        let mut p_ihc = inv_hc;
        let mut params: [*mut c_void; 9] = [
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_i as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_il as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_c as *mut u32).cast(),
            (&mut p_ihc as *mut f32).cast(),
        ];
        self.launch(gpu, &self.hc_combine, blocks, &mut params)
    }

    /// Pointer-based Q8_0 gemv: same as `q8_gemv` but the weight matrix is a
    /// raw device pointer + length, so callers can address column slices of
    /// a larger resident buffer (e.g. the down/inject columns of
    /// `hc_*_down_inject`) without copying.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn q8_gemv_ptr(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        let (x_len, out_len) = (x.len(), out.len());
        if w_len < out_len * nb as usize * 34 {
            return Err(ModelError(format!(
                "q8_gemv_ptr: w has {w_len} bytes, need {}",
                out_len * nb as usize * 34
            )));
        }
        if x_len < nb as usize * 32 {
            return Err(ModelError("q8_gemv_ptr: x too short".into()));
        }
        let seg = q8_seg(out_len, nb as usize) as u32;
        let blocks = (out_len * seg as usize * 32).div_ceil(256) as u32;
        let mut p_w = w;
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x_len;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out_len;
        let mut p_nb = nb;
        let mut p_seg = seg;
        let mut params: [*mut c_void; 8] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_seg as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_gemv, blocks, &mut params)
    }

    /// Q5_K row dequant (token embedding row): `out` gets `n_blocks`
    /// dequantized super-blocks starting at block `row_off_blocks` of `w`.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn q5k_dequant_row(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        out: &mut DeviceBuffer<f32>,
        row_off_blocks: u32,
        n_blocks: u32,
    ) -> R<()> {
        if w.len() < (row_off_blocks + n_blocks) as usize * 176
            || out.len() < n_blocks as usize * 256
        {
            return Err(ModelError("q5k_dequant_row: bad shapes".into()));
        }
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_ro = row_off_blocks;
        let mut p_nb = n_blocks;
        let mut params: [*mut c_void; 6] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_ro as *mut u32).cast(),
            (&mut p_nb as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q5k_dequant_row, 1, &mut params)
    }

    /// PLE gating (signed-sqrt sigmoid gate over per-stream key/query dots).
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn ple_gate(
        &self,
        gpu: &Gpu,
        key: &DeviceBuffer<f32>,
        query: &DeviceBuffer<f32>,
        value: &DeviceBuffer<f32>,
        gated: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        inv_sqrt: f32,
    ) -> R<()> {
        let total = (hc_count * n) as usize;
        if key.len() < total
            || query.len() < total
            || value.len() < n as usize
            || gated.len() < total
        {
            return Err(ModelError("ple_gate: bad shapes".into()));
        }
        let mut p_k = key.cu_deviceptr();
        let mut p_kl = key.len();
        let mut p_q = query.cu_deviceptr();
        let mut p_ql = query.len();
        let mut p_v = value.cu_deviceptr();
        let mut p_vl = value.len();
        let mut p_g = gated.cu_deviceptr();
        let mut p_gl = gated.len();
        let mut p_n = n;
        let mut p_c = hc_count;
        let mut p_is = inv_sqrt;
        let mut params: [*mut c_void; 11] = [
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_v as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vl as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_c as *mut u32).cast(),
            (&mut p_is as *mut f32).cast(),
        ];
        self.launch(gpu, &self.ple_gate, hc_count, &mut params)
    }

    /// PLE dilated causal conv + silu, fused history shift + residual inject.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    #[allow(clippy::type_complexity)]
    pub fn ple_conv(
        &self,
        gpu: &Gpu,
        gn: &DeviceBuffer<f32>,
        hist: &mut DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        conv_out: &mut DeviceBuffer<f32>,
        res: &mut DeviceBuffer<f32>,
        gated: &DeviceBuffer<f32>,
        ch: u32,
        hist_rows: u32,
        dil: u32,
        kern: u32,
    ) -> R<()> {
        if gn.len() < ch as usize
            || hist.len() < (hist_rows * ch) as usize
            || w.len() < (kern * ch) as usize
            || conv_out.len() < ch as usize
            || res.len() < ch as usize
            || gated.len() < ch as usize
        {
            return Err(ModelError("ple_conv: bad shapes".into()));
        }
        let blocks = ch.div_ceil(256);
        let mut p_gn = gn.cu_deviceptr();
        let mut p_gnl = gn.len();
        let mut p_h = hist.cu_deviceptr();
        let mut p_hl = hist.len();
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w.len();
        let mut p_co = conv_out.cu_deviceptr();
        let mut p_col = conv_out.len();
        let mut p_r = res.cu_deviceptr();
        let mut p_rl = res.len();
        let mut p_gd = gated.cu_deviceptr();
        let mut p_gdl = gated.len();
        let mut p_ch = ch;
        let mut p_hr = hist_rows;
        let mut p_dil = dil;
        let mut p_k = kern;
        let mut params: [*mut c_void; 16] = [
            (&mut p_gn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gnl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_co as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_col as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_gd as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gdl as *mut usize).cast(),
            (&mut p_ch as *mut u32).cast(),
            (&mut p_hr as *mut u32).cast(),
            (&mut p_dil as *mut u32).cast(),
            (&mut p_k as *mut u32).cast(),
        ];
        self.launch(gpu, &self.ple_conv, blocks, &mut params)
    }

    /// Broadcast one embedding row into the HC streams (identical starts).
    pub fn hc_bcast(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        res: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
    ) -> R<()> {
        let total = (n * hc_count) as usize;
        if x.len() < n as usize || res.len() < total {
            return Err(ModelError("hc_bcast: bad shapes".into()));
        }
        let blocks = total.div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_r = res.cu_deviceptr();
        let mut p_rl = res.len();
        let mut p_n = n;
        let mut p_c = hc_count;
        let mut params: [*mut c_void; 6] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_c as *mut u32).cast(),
        ];
        self.launch(gpu, &self.hc_bcast, blocks, &mut params)
    }
}
