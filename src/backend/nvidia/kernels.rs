//! Host side of the cuda-oxide device kernels: embed the checked-in PTX
//! artifact, load it into the CUDA context, resolve entries, and launch
//! through the raw driver ABI.
//!
//! The artifact is built by `dev/scripts/build-nv-kernels.sh` (pinned cuda-oxide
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
use crate::backend::nvidia::device::{Gpu, MappedBytes};
use crate::backend::R;

/// Q8_0 dequant gemv + elementwise/norm/rope PTX (sm_89). Rebuild via
/// dev/scripts/build-nv-kernels.sh.
const KERNELS_PTX: &[u8] = include_bytes!("../../../nv-kernels/artifact/qwen4_sm89.ptx");

const BLOCK: u32 = 256;

pub struct NvKernels {
    #[allow(dead_code)]
    module: Arc<Module>,
    q8_gemv: Function,
    q8_gemv_multi: Function,
    q8_gemv_multi2: Function,
    q8_gemv_dual: Function,
    q8_gemv_dual_seg1: Function,
    q8_gemv_up_mix: Function,
    q8_gemv_gateup_silu: Function,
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
    mtp_add_bcast: Function,
    mtp_attend_window: Function,
    kv_append_host_f16_state: Function,
    kv_append_host_f16_batch: Function,
    kv_append_host_q8_state: Function,
    kv_append_host_q8_batch: Function,
    attend_dense_host: Function,
    attend_select_score_dev: Function,
    attend_select_score_host: Function,
    attend_select_softmax: Function,
    attend_select_v_dev: Function,
    attend_select_v_host: Function,
    attend_select_finalize: Function,
    attend_batch_host: Function,
    attend_batch_tc: Function,
    indexer_pool: Function,
    indexer_pool_state: Function,
    indexer_key_store_state: Function,
    indexer_score: Function,
    indexer_score_state: Function,
    indexer_pool_complete_batch: Function,
    indexer_pool_complete_batch_dyn: Function,
    indexer_keys_ext_batch_state: Function,
    indexer_ring_save_batch_state: Function,
    indexer_pool_tail_batch: Function,
    indexer_score_batch: Function,
    qsa_select_batch: Function,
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
    ple_gate_batch: Function,
    ple_conv_batch: Function,
    ple_conv: Function,
    hc_bcast: Function,
    spike_wait: Function,
    spike_read: Function,
    spike_sys_write: Function,
    spike_sys_read: Function,
    mark_done: Function,
    moe_wait: Function,
    f32_gemm: Function,
    bf16_gemm: Function,
    bf16_gemm_tc: Function,
    q5k_embed_batch: Function,
    vec_dot_batch: Function,
    hc_bcast_batch: Function,
    hc_grouped_norm_batch: Function,
    hc_mix_mean_batch: Function,
    hc_combine_batch: Function,
    hc_combine_norm_batch: Function,
    weighted_add_batch: Function,
    shared_add_batch: Function,
    softmax_rows: Function,
    rms_norm_rows: Function,
    sigmoid_mul_rows: Function,
    silu_mul_rows: Function,
    silu_scaled_rows: Function,
    gdn_beta_g_batch: Function,
    gdn_beta_g_batch_comb: Function,
    gdn_conv_batch: Function,
    gdn_l2_norm_qk_batch: Function,
    gdn_recurrence_batch: Function,
    gdn_wy_prep_batch: Function,
    gdn_wy_scan_batch: Function,
    qk_prep_batch: Function,
    kv_append_batch: Function,
    attend_batch: Function,
    rope_batch: Function,
    moe_router_topk_batch: Function,
    moe_router_topk_batch_pub: Function,
    moe_publish_batch: Function,
    moe_wait_batch: Function,
    moe_make_tiles: Function,
    moe_make_tiles32: Function,
    moe_make_tiles4: Function,
    moe_gateup_grouped: Function,
    moe_down_grouped: Function,
    q8_gemm: Function,
    q8_gemm_tc: Function,
    q8_dequant_bf16: Function,
    packed_dequant_bf16: Function,
    quant_act_s8: Function,
    s8_gemm_small: Function,
    s8_gemm_small2: Function,
    s8_gemm_reduce2: Function,
    s8_gemv2: Function,
    s8_gemv: Function,
    s8_gemm_reduce: Function,
    f32_to_bf16: Function,
    quant_act_rows: Function,
    quant_act_tiles: Function,
    moe_gateup_silu_q4k_batch: Function,
    moe_gateup_silu_iq4xs_batch: Function,
    moe_gateup_silu_q5k_batch: Function,
    moe_down_q5k_batch: Function,
    moe_down_q6k_batch: Function,
    moe_gateup_silu_iq4xs_tc: Function,
    moe_gateup_silu_q4k_tc: Function,
    moe_gateup_silu_q5k_tc: Function,
    moe_down_q5k_tc: Function,
    moe_down_q6k_tc: Function,
    moe_gateup_silu_tc32: Function,
    moe_down_tc32: Function,
    moe_gateup_silu_tc64: Function,
    moe_down_tc64: Function,
    moe_gateup_silu_tc128: Function,
    moe_down_tc128: Function,
    moe_count_experts_256: Function,
    moe_prefix_experts_256: Function,
    moe_scatter_order: Function,
    moe_make_tiles_width: Function,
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

/// Validate q8_gemm shapes and return `(rows, nb, bt)` as usize.
fn q8_gemm_check(
    w_len: usize,
    x_len: usize,
    out_len: usize,
    nb: u32,
    rows: u32,
    bt: u32,
) -> R<(usize, usize, usize)> {
    if bt == 0 || rows == 0 || nb == 0 {
        return Err(ModelError("q8_gemm: empty shape".into()));
    }
    let (rows_u, nb_u, bt_u) = (rows as usize, nb as usize, bt as usize);
    if w_len < rows_u * nb_u * 34 {
        return Err(ModelError(format!(
            "q8_gemm: w has {w_len} bytes, need {}",
            rows_u * nb_u * 34
        )));
    }
    if x_len < bt_u * nb_u * 32 {
        return Err(ModelError("q8_gemm: x too short".into()));
    }
    if out_len < bt_u * rows_u {
        return Err(ModelError("q8_gemm: out too short".into()));
    }
    Ok((rows_u, nb_u, bt_u))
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
            q8_gemv_multi: resolve("q8_gemv_multi")?,
            q8_gemv_multi2: resolve("q8_gemv_multi2")?,
            q8_gemv_dual: resolve("q8_gemv_dual")?,
            q8_gemv_dual_seg1: resolve("q8_gemv_dual_seg1")?,
            q8_gemv_up_mix: resolve("q8_gemv_up_mix")?,
            q8_gemv_gateup_silu: resolve("q8_gemv_gateup_silu")?,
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
            mtp_add_bcast: resolve("mtp_add_bcast")?,
            mtp_attend_window: resolve("mtp_attend_window")?,
            kv_append_host_f16_state: resolve("kv_append_host_f16_state")?,
            kv_append_host_f16_batch: resolve("kv_append_host_f16_batch")?,
            kv_append_host_q8_state: resolve("kv_append_host_q8_state")?,
            kv_append_host_q8_batch: resolve("kv_append_host_q8_batch")?,
            attend_dense_host: resolve("attend_dense_host")?,
            attend_select_score_dev: resolve("attend_select_score_dev")?,
            attend_select_score_host: resolve("attend_select_score_host")?,
            attend_select_softmax: resolve("attend_select_softmax")?,
            attend_select_v_dev: resolve("attend_select_v_dev")?,
            attend_select_v_host: resolve("attend_select_v_host")?,
            attend_select_finalize: resolve("attend_select_finalize")?,
            attend_batch_host: resolve("attend_batch_host")?,
            attend_batch_tc: resolve("attend_batch_tc")?,
            indexer_pool: resolve("indexer_pool")?,
            indexer_pool_state: resolve("indexer_pool_state")?,
            indexer_key_store_state: resolve("indexer_key_store_state")?,
            indexer_score: resolve("indexer_score")?,
            indexer_score_state: resolve("indexer_score_state")?,
            indexer_pool_complete_batch: resolve("indexer_pool_complete_batch")?,
            indexer_pool_complete_batch_dyn: resolve("indexer_pool_complete_batch_dyn")?,
            indexer_keys_ext_batch_state: resolve("indexer_keys_ext_batch_state")?,
            indexer_ring_save_batch_state: resolve("indexer_ring_save_batch_state")?,
            indexer_pool_tail_batch: resolve("indexer_pool_tail_batch")?,
            indexer_score_batch: resolve("indexer_score_batch")?,
            qsa_select_batch: resolve("qsa_select_batch")?,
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
            ple_gate_batch: resolve("ple_gate_batch")?,
            ple_conv_batch: resolve("ple_conv_batch")?,
            ple_conv: resolve("ple_conv")?,
            hc_bcast: resolve("hc_bcast")?,
            spike_wait: resolve("spike_wait")?,
            spike_read: resolve("spike_read")?,
            spike_sys_write: resolve("spike_sys_write")?,
            spike_sys_read: resolve("spike_sys_read")?,
            mark_done: resolve("mark_done")?,
            moe_wait: resolve("moe_wait")?,
            f32_gemm: resolve("f32_gemm")?,
            bf16_gemm: resolve("bf16_gemm")?,
            bf16_gemm_tc: resolve("bf16_gemm_tc")?,
            q5k_embed_batch: resolve("q5k_embed_batch")?,
            vec_dot_batch: resolve("vec_dot_batch")?,
            hc_bcast_batch: resolve("hc_bcast_batch")?,
            hc_grouped_norm_batch: resolve("hc_grouped_norm_batch")?,
            hc_mix_mean_batch: resolve("hc_mix_mean_batch")?,
            hc_combine_batch: resolve("hc_combine_batch")?,
            hc_combine_norm_batch: resolve("hc_combine_norm_batch")?,
            weighted_add_batch: resolve("weighted_add_batch")?,
            shared_add_batch: resolve("shared_add_batch")?,
            softmax_rows: resolve("softmax_rows")?,
            rms_norm_rows: resolve("rms_norm_rows")?,
            sigmoid_mul_rows: resolve("sigmoid_mul_rows")?,
            silu_mul_rows: resolve("silu_mul_rows")?,
            silu_scaled_rows: resolve("silu_scaled_rows")?,
            gdn_beta_g_batch: resolve("gdn_beta_g_batch")?,
            gdn_beta_g_batch_comb: resolve("gdn_beta_g_batch_comb")?,
            gdn_conv_batch: resolve("gdn_conv_batch")?,
            gdn_l2_norm_qk_batch: resolve("gdn_l2_norm_qk_batch")?,
            gdn_recurrence_batch: resolve("gdn_recurrence_batch")?,
            gdn_wy_prep_batch: resolve("gdn_wy_prep_batch")?,
            gdn_wy_scan_batch: resolve("gdn_wy_scan_batch")?,
            qk_prep_batch: resolve("qk_prep_batch")?,
            kv_append_batch: resolve("kv_append_batch")?,
            attend_batch: resolve("attend_batch")?,
            rope_batch: resolve("rope_batch")?,
            moe_router_topk_batch: resolve("moe_router_topk_batch")?,
            moe_router_topk_batch_pub: resolve("moe_router_topk_batch_pub")?,
            moe_publish_batch: resolve("moe_publish_batch")?,
            moe_wait_batch: resolve("moe_wait_batch")?,
            moe_make_tiles: resolve("moe_make_tiles")?,
            moe_make_tiles32: resolve("moe_make_tiles32")?,
            moe_make_tiles4: resolve("moe_make_tiles4")?,
            moe_gateup_grouped: resolve("moe_gateup_grouped")?,
            moe_down_grouped: resolve("moe_down_grouped")?,
            q8_gemm: resolve("q8_gemm")?,
            q8_gemm_tc: resolve("q8_gemm_tc")?,
            q8_dequant_bf16: resolve("q8_dequant_bf16")?,
            packed_dequant_bf16: resolve("packed_dequant_bf16")?,
            quant_act_s8: resolve("quant_act_s8")?,
            s8_gemm_small: resolve("s8_gemm_small")?,
            s8_gemm_small2: resolve("s8_gemm_small2")?,
            s8_gemm_reduce2: resolve("s8_gemm_reduce2")?,
            s8_gemv2: resolve("s8_gemv2")?,
            s8_gemv: resolve("s8_gemv")?,
            s8_gemm_reduce: resolve("s8_gemm_reduce")?,
            f32_to_bf16: resolve("f32_to_bf16")?,
            quant_act_rows: resolve("quant_act_rows")?,
            quant_act_tiles: resolve("quant_act_tiles")?,
            moe_gateup_silu_q4k_batch: resolve("moe_gateup_silu_q4k_batch")?,
            moe_gateup_silu_iq4xs_batch: resolve("moe_gateup_silu_iq4xs_batch")?,
            moe_gateup_silu_q5k_batch: resolve("moe_gateup_silu_q5k_batch")?,
            moe_down_q5k_batch: resolve("moe_down_q5k_batch")?,
            moe_down_q6k_batch: resolve("moe_down_q6k_batch")?,
            moe_gateup_silu_iq4xs_tc: resolve("moe_gateup_silu_iq4xs_tc")?,
            moe_gateup_silu_q4k_tc: resolve("moe_gateup_silu_q4k_tc")?,
            moe_gateup_silu_q5k_tc: resolve("moe_gateup_silu_q5k_tc")?,
            moe_down_q5k_tc: resolve("moe_down_q5k_tc")?,
            moe_down_q6k_tc: resolve("moe_down_q6k_tc")?,
            moe_gateup_silu_tc32: resolve("moe_gateup_silu_tc32")?,
            moe_down_tc32: resolve("moe_down_tc32")?,
            moe_gateup_silu_tc64: resolve("moe_gateup_silu_tc64")?,
            moe_down_tc64: resolve("moe_down_tc64")?,
            moe_gateup_silu_tc128: resolve("moe_gateup_silu_tc128")?,
            moe_down_tc128: resolve("moe_down_tc128")?,
            moe_count_experts_256: resolve("moe_count_experts_256")?,
            moe_prefix_experts_256: resolve("moe_prefix_experts_256")?,
            moe_scatter_order: resolve("moe_scatter_order")?,
            moe_make_tiles_width: resolve("moe_make_tiles_width")?,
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

    /// Fused Q8_0 gemv pair over one contiguous row stack `[out0 rows | out1
    /// rows]`. Each part uses the same block layout and reduction order as
    /// separate `q8_gemv` calls. `silu0` folds `silu(v*scale0)` into `out0`.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn q8_gemv_dual_ptr(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out0: &mut DeviceBuffer<f32>,
        out1: &mut DeviceBuffer<f32>,
        nb: u32,
        silu0: bool,
        scale0: f32,
    ) -> R<()> {
        let (rows0, rows1, x_len) = (out0.len(), out1.len(), x.len());
        let need = (rows0 + rows1) * nb as usize * 34;
        if w_len < need {
            return Err(ModelError(format!(
                "q8_gemv_dual: w has {w_len} bytes, need {need}"
            )));
        }
        if x_len < nb as usize * 32 {
            return Err(ModelError("q8_gemv_dual: x too short".into()));
        }
        let seg0 = q8_seg(rows0, nb as usize) as u32;
        let seg1 = q8_seg(rows1.max(1), nb as usize) as u32;
        let blocks0 = (rows0 * seg0 as usize * 32).div_ceil(256) as u32;
        let blocks1 = if rows1 == 0 {
            0
        } else {
            (rows1 * seg1 as usize * 32).div_ceil(256) as u32
        };
        let blocks = blocks0 + blocks1;
        if blocks == 0 {
            return Err(ModelError("q8_gemv_dual: empty shape".into()));
        }
        let mut p_w = w;
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x_len;
        let mut p_o0 = out0.cu_deviceptr();
        let mut p_o0l = rows0;
        let mut p_o1 = out1.cu_deviceptr();
        let mut p_o1l = rows1;
        let mut p_nb = nb;
        let mut p_seg0 = seg0;
        let mut p_seg1 = seg1;
        let mut p_blocks0 = blocks0;
        let mut p_silu0 = u32::from(silu0);
        let mut p_scale0 = scale0;
        let mut params: [*mut c_void; 14] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o0 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o0l as *mut usize).cast(),
            (&mut p_o1 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o1l as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_seg0 as *mut u32).cast(),
            (&mut p_seg1 as *mut u32).cast(),
            (&mut p_blocks0 as *mut u32).cast(),
            (&mut p_silu0 as *mut u32).cast(),
            (&mut p_scale0 as *mut f32).cast(),
        ];
        self.launch(gpu, &self.q8_gemv_dual, blocks, &mut params)
    }

    /// Seg=1 fused Q8_0 gemv pair over contiguous rows `[out0 | out1]`.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn q8_gemv_dual_seg1_ptr(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out0: &mut DeviceBuffer<f32>,
        out1: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        let (rows0, rows1, x_len) = (out0.len(), out1.len(), x.len());
        let rows = rows0 + rows1;
        let need = rows * nb as usize * 34;
        if w_len < need {
            return Err(ModelError(format!(
                "q8_gemv_dual_seg1: w has {w_len} bytes, need {need}"
            )));
        }
        if x_len < nb as usize * 32 {
            return Err(ModelError("q8_gemv_dual_seg1: x too short".into()));
        }
        let blocks = (rows * 32).div_ceil(256) as u32;
        let mut p_w = w;
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x_len;
        let mut p_o0 = out0.cu_deviceptr();
        let mut p_o0l = rows0;
        let mut p_o1 = out1.cu_deviceptr();
        let mut p_o1l = rows1;
        let mut p_nb = nb;
        let mut params: [*mut c_void; 9] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o0 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o0l as *mut usize).cast(),
            (&mut p_o1 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o1l as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_gemv_dual_seg1, blocks, &mut params)
    }

    /// Fused HC up projection + `hc_mix_mean`.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn q8_gemv_up_mix(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        lo: &DeviceBuffer<f32>,
        xn: &DeviceBuffer<f32>,
        mixed: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        nb: u32,
        inv_hc: f32,
    ) -> R<()> {
        let (w_len, lo_len, xn_len, m_len) = (w.len(), lo.len(), xn.len(), mixed.len());
        let need = hc_count as usize * n as usize * nb as usize * 34;
        if w_len < need {
            return Err(ModelError(format!(
                "q8_gemv_up_mix: w has {w_len} bytes, need {need}"
            )));
        }
        if lo_len < nb as usize * 32 {
            return Err(ModelError("q8_gemv_up_mix: lo too short".into()));
        }
        if xn_len < hc_count as usize * n as usize || m_len < n as usize {
            return Err(ModelError("q8_gemv_up_mix: bad shapes".into()));
        }
        let blocks = n.div_ceil(8);
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w_len;
        let mut p_lo = lo.cu_deviceptr();
        let mut p_lol = lo_len;
        let mut p_xn = xn.cu_deviceptr();
        let mut p_xnl = xn_len;
        let mut p_m = mixed.cu_deviceptr();
        let mut p_ml = m_len;
        let mut p_n = n;
        let mut p_c = hc_count;
        let mut p_nb = nb;
        let mut p_ihc = inv_hc;
        let mut params: [*mut c_void; 12] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_lo as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_lol as *mut usize).cast(),
            (&mut p_xn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xnl as *mut usize).cast(),
            (&mut p_m as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ml as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_c as *mut u32).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_ihc as *mut f32).cast(),
        ];
        self.launch(gpu, &self.q8_gemv_up_mix, blocks, &mut params)
    }

    /// Fused shared-expert gate/up gemvs + silu multiply.
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn q8_gemv_gateup_silu(
        &self,
        gpu: &Gpu,
        wg: &DeviceBuffer<u8>,
        wu: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
    ) -> R<()> {
        let (wg_len, wu_len, x_len, rows) = (wg.len(), wu.len(), x.len(), out.len());
        let need = rows * nb as usize * 34;
        if wg_len < need || wu_len < need {
            return Err(ModelError("q8_gemv_gateup_silu: weights too short".into()));
        }
        if x_len < nb as usize * 32 {
            return Err(ModelError("q8_gemv_gateup_silu: x too short".into()));
        }
        let seg = q8_seg(rows, nb as usize) as u32;
        let blocks = (rows * seg as usize * 32).div_ceil(256) as u32;
        let mut p_wg = wg.cu_deviceptr();
        let mut p_wgl = wg_len;
        let mut p_wu = wu.cu_deviceptr();
        let mut p_wul = wu_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x_len;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = rows;
        let mut p_nb = nb;
        let mut p_seg = seg;
        let mut params: [*mut c_void; 10] = [
            (&mut p_wg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wgl as *mut usize).cast(),
            (&mut p_wu as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wul as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_seg as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_gemv_gateup_silu, blocks, &mut params)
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
        state: &DeviceBuffer<u32>,
        theta_scale: f32,
    ) -> R<()> {
        if head_dim == 0 || !x.len().is_multiple_of(head_dim as usize) {
            return Err(ModelError("rope: bad head_dim".into()));
        }
        if state.len() < 4 {
            return Err(ModelError("rope: state too short".into()));
        }
        let heads = x.len() / head_dim as usize;
        let blocks = heads.div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_hd = head_dim;
        let mut p_nr = n_rot;
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_ts = theta_scale;
        let mut params: [*mut c_void; 7] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_hd as *mut u32).cast(),
            (&mut p_nr as *mut u32).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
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
        state: &DeviceBuffer<u32>,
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
            || state.len() < 4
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
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_ts = theta_scale;
        let mut p_eps = eps;
        let mut p_nr = n_rot;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut params: [*mut c_void; 17] = [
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
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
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
        state: &DeviceBuffer<u32>,
        n_kv: u32,
        head_dim: u32,
    ) -> R<()> {
        let need = (n_kv * head_dim) as usize;
        if need == 0
            || kn.len() < need
            || vv.len() < need
            || kv_k.len() < need
            || kv_v.len() < need
            || state.len() < 4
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
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_nkv = n_kv;
        let mut p_hd = head_dim;
        let mut params: [*mut c_void; 12] = [
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_kk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kkl as *mut usize).cast(),
            (&mut p_vv2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vv2l as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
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
        state: &DeviceBuffer<u32>,
        n_cells: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
    ) -> R<()> {
        const HD: usize = 256;
        const MAX_CELLS: u32 = 2051;
        if state.len() < 4 {
            return Err(ModelError("attend_dense: state too short".into()));
        }
        let selected = !cells.is_empty();
        if selected && n_cells > MAX_CELLS {
            return Err(ModelError(format!(
                "attend_dense: {n_cells} cells > {MAX_CELLS} (selection width bound)"
            )));
        }
        if selected && cells.len() < n_cells as usize {
            return Err(ModelError(format!(
                "attend_dense: {} cells for {n_cells}",
                cells.len()
            )));
        }
        let kv_need = if selected {
            n_cells as usize * n_kv as usize * HD
        } else {
            n_kv as usize * HD
        };
        if qg.len() < n_head as usize * 2 * HD
            || kv_k.len() < kv_need
            || kv_v.len() < kv_need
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
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_nc = n_cells;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_grp = gqa_group;
        let mut params: [*mut c_void; 16] = [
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
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_grp as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_dense, n_head, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_host_f16_state(
        &self,
        gpu: &Gpu,
        kn: &DeviceBuffer<f32>,
        vv: &DeviceBuffer<f32>,
        host_kv: &MappedBytes,
        ring_kv: &mut DeviceBuffer<u8>,
        state: &DeviceBuffer<u32>,
        n_kv: u32,
        head_dim: u32,
        ring_mask: u32,
    ) -> R<()> {
        let elems = (n_kv * head_dim) as usize;
        if elems == 0
            || kn.len() < elems
            || vv.len() < elems
            || host_kv.len() < elems * 4
            || ring_kv.len() < elems * 4
            || state.len() < 4
        {
            return Err(ModelError("kv_append_host_f16_state: bad shapes".into()));
        }
        let blocks = elems.div_ceil(256) as u32;
        let mut p_kn = kn.cu_deviceptr();
        let mut p_knl = kn.len();
        let mut p_vv = vv.cu_deviceptr();
        let mut p_vvl = vv.len();
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_nkv = n_kv;
        let mut p_hd = head_dim;
        let mut p_mask = ring_mask;
        let mut params: [*mut c_void; 13] = [
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_hd as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
        ];
        self.launch(gpu, &self.kv_append_host_f16_state, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_host_f16_batch(
        &self,
        gpu: &Gpu,
        kn: &DeviceBuffer<f32>,
        vv: &DeviceBuffer<f32>,
        host_kv: &MappedBytes,
        ring_kv: &mut DeviceBuffer<u8>,
        pos0: u32,
        state: &DeviceBuffer<u32>,
        n_kv: u32,
        head_dim: u32,
        ring_mask: u32,
        bt: u32,
    ) -> R<()> {
        let elems = (n_kv * head_dim) as usize;
        if elems == 0
            || bt == 0
            || kn.len() < bt as usize * elems
            || vv.len() < bt as usize * elems
            || host_kv.len() < (pos0 as usize + bt as usize) * elems * 4
            || ring_kv.len() < elems * 4
        {
            return Err(ModelError("kv_append_host_f16_batch: bad shapes".into()));
        }
        let blocks = (bt as usize * elems).div_ceil(256) as u32;
        let mut p_kn = kn.cu_deviceptr();
        let mut p_knl = kn.len();
        let mut p_vv = vv.cu_deviceptr();
        let mut p_vvl = vv.len();
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_nkv = n_kv;
        let mut p_hd = head_dim;
        let mut p_mask = ring_mask;
        let mut p_bt = bt;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 14] = [
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_hd as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.kv_append_host_f16_batch, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_host_q8_state(
        &self,
        gpu: &Gpu,
        kn: &DeviceBuffer<f32>,
        vv: &DeviceBuffer<f32>,
        host_kv: &MappedBytes,
        ring_kv: &mut DeviceBuffer<u8>,
        state: &DeviceBuffer<u32>,
        n_kv: u32,
        head_dim: u32,
        ring_mask: u32,
    ) -> R<()> {
        let elems = (n_kv * head_dim) as usize;
        if elems == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(64)
            || kn.len() < elems
            || vv.len() < elems
            || host_kv.len() < elems * 2
            || ring_kv.len() < elems * 2
            || state.len() < 4
        {
            return Err(ModelError("kv_append_host_q8_state: bad shapes".into()));
        }
        let groups = n_kv as usize * (head_dim / 64) as usize;
        let blocks = groups.div_ceil(256) as u32;
        let mut p_kn = kn.cu_deviceptr();
        let mut p_knl = kn.len();
        let mut p_vv = vv.cu_deviceptr();
        let mut p_vvl = vv.len();
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_nkv = n_kv;
        let mut p_hd = head_dim;
        let mut p_mask = ring_mask;
        let mut params: [*mut c_void; 13] = [
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_hd as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
        ];
        self.launch(gpu, &self.kv_append_host_q8_state, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_host_q8_batch(
        &self,
        gpu: &Gpu,
        kn: &DeviceBuffer<f32>,
        vv: &DeviceBuffer<f32>,
        host_kv: &MappedBytes,
        ring_kv: &mut DeviceBuffer<u8>,
        pos0: u32,
        state: &DeviceBuffer<u32>,
        n_kv: u32,
        head_dim: u32,
        ring_mask: u32,
        bt: u32,
    ) -> R<()> {
        let elems = (n_kv * head_dim) as usize;
        if elems == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(64)
            || bt == 0
            || kn.len() < bt as usize * elems
            || vv.len() < bt as usize * elems
            || host_kv.len() < (pos0 as usize + bt as usize) * elems * 2
            || ring_kv.len() < elems * 2
        {
            return Err(ModelError("kv_append_host_q8_batch: bad shapes".into()));
        }
        let blocks = bt;
        let mut p_kn = kn.cu_deviceptr();
        let mut p_knl = kn.len();
        let mut p_vv = vv.cu_deviceptr();
        let mut p_vvl = vv.len();
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_nkv = n_kv;
        let mut p_hd = head_dim;
        let mut p_mask = ring_mask;
        let mut p_bt = bt;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 14] = [
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_knl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_hd as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.kv_append_host_q8_batch, blocks, &mut params)
    }

    /// Decode selection attention score phase over device FP16 KV.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_select_score_dev(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        kv_k: &DeviceBuffer<u16>,
        cells: &DeviceBuffer<u32>,
        scores: &mut DeviceBuffer<f32>,
        n_cells: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        chunks: u32,
    ) -> R<()> {
        const HD: usize = 256;
        if cells.len() < n_cells as usize
            || qg.len() < n_head as usize * 2 * HD
            || scores.len() < n_head as usize * n_cells as usize
            || kv_k.len() < n_kv as usize * HD
        {
            return Err(ModelError("attend_select_score_dev: bad shapes".into()));
        }
        let blocks = n_head * chunks;
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_k = kv_k.cu_deviceptr();
        let mut p_kl = kv_k.len();
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_s = scores.cu_deviceptr();
        let mut p_sl = scores.len();
        let mut p_nc = n_cells;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_grp = gqa_group;
        let mut p_ch = chunks;
        let mut params: [*mut c_void; 13] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_grp as *mut u32).cast(),
            (&mut p_ch as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_select_score_dev, blocks, &mut params)
    }

    /// Decode selection attention score phase over host-backed/staged/ring KV.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_select_score_host(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        host_kv: &MappedBytes,
        ring_kv: &DeviceBuffer<u8>,
        stage_kv: &DeviceBuffer<u8>,
        stage_table: &DeviceBuffer<u32>,
        cells: &DeviceBuffer<u32>,
        scores: &mut DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        n_cells: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        ring_mask: u32,
        format: u32,
        chunks: u32,
    ) -> R<()> {
        const HD: usize = 256;
        let elems = n_kv as usize * HD;
        let row_bytes = if format == 1 {
            elems * 2 + (elems / 64) * 4
        } else {
            elems * 4
        };
        if cells.len() < n_cells as usize
            || qg.len() < n_head as usize * 2 * HD
            || scores.len() < n_head as usize * n_cells as usize
            || host_kv.len() / row_bytes < 1
            || state.len() < 4
        {
            return Err(ModelError("attend_select_score_host: bad shapes".into()));
        }
        let blocks = n_head * chunks;
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_stk = stage_kv.cu_deviceptr();
        let mut p_stkl = stage_kv.len();
        let mut p_tab = stage_table.cu_deviceptr();
        let mut p_tabl = stage_table.len();
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_s = scores.cu_deviceptr();
        let mut p_sl = scores.len();
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_nc = n_cells;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_grp = gqa_group;
        let mut p_mask = ring_mask;
        let mut p_fmt = format;
        let mut p_ch = chunks;
        let mut params: [*mut c_void; 23] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_stk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stkl as *mut usize).cast(),
            (&mut p_tab as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tabl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_grp as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_fmt as *mut u32).cast(),
            (&mut p_ch as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_select_score_host, blocks, &mut params)
    }

    pub fn attend_select_softmax(
        &self,
        gpu: &Gpu,
        scores: &mut DeviceBuffer<f32>,
        n_cells: u32,
        n_head: u32,
    ) -> R<()> {
        if scores.len() < n_head as usize * n_cells as usize {
            return Err(ModelError("attend_select_softmax: bad shapes".into()));
        }
        let mut p_s = scores.cu_deviceptr();
        let mut p_sl = scores.len();
        let mut p_nc = n_cells;
        let mut p_nh = n_head;
        let mut params: [*mut c_void; 4] = [
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_select_softmax, n_head, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_select_v_dev(
        &self,
        gpu: &Gpu,
        kv_v: &DeviceBuffer<u16>,
        cells: &DeviceBuffer<u32>,
        probs: &DeviceBuffer<f32>,
        partial: &mut DeviceBuffer<f32>,
        n_cells: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        chunks: u32,
    ) -> R<()> {
        const HD: usize = 256;
        if cells.len() < n_cells as usize
            || probs.len() < n_head as usize * n_cells as usize
            || partial.len() < n_head as usize * chunks as usize * HD
            || kv_v.len() < n_kv as usize * HD
        {
            return Err(ModelError("attend_select_v_dev: bad shapes".into()));
        }
        let blocks = n_head * chunks;
        let mut p_v = kv_v.cu_deviceptr();
        let mut p_vl = kv_v.len();
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_p = probs.cu_deviceptr();
        let mut p_pl = probs.len();
        let mut p_o = partial.cu_deviceptr();
        let mut p_ol = partial.len();
        let mut p_nc = n_cells;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_grp = gqa_group;
        let mut p_ch = chunks;
        let mut params: [*mut c_void; 13] = [
            (&mut p_v as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_p as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_pl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_grp as *mut u32).cast(),
            (&mut p_ch as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_select_v_dev, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_select_v_host(
        &self,
        gpu: &Gpu,
        host_kv: &MappedBytes,
        ring_kv: &DeviceBuffer<u8>,
        stage_kv: &DeviceBuffer<u8>,
        stage_table: &DeviceBuffer<u32>,
        cells: &DeviceBuffer<u32>,
        probs: &DeviceBuffer<f32>,
        partial: &mut DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        n_cells: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        ring_mask: u32,
        format: u32,
        chunks: u32,
    ) -> R<()> {
        const HD: usize = 256;
        let elems = n_kv as usize * HD;
        let row_bytes = if format == 1 {
            elems * 2 + (elems / 64) * 4
        } else {
            elems * 4
        };
        if cells.len() < n_cells as usize
            || probs.len() < n_head as usize * n_cells as usize
            || partial.len() < n_head as usize * chunks as usize * HD
            || host_kv.len() / row_bytes < 1
            || state.len() < 4
        {
            return Err(ModelError("attend_select_v_host: bad shapes".into()));
        }
        let blocks = n_head * chunks;
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_stk = stage_kv.cu_deviceptr();
        let mut p_stkl = stage_kv.len();
        let mut p_tab = stage_table.cu_deviceptr();
        let mut p_tabl = stage_table.len();
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_p = probs.cu_deviceptr();
        let mut p_pl = probs.len();
        let mut p_o = partial.cu_deviceptr();
        let mut p_ol = partial.len();
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_nc = n_cells;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_grp = gqa_group;
        let mut p_mask = ring_mask;
        let mut p_fmt = format;
        let mut p_ch = chunks;
        let mut params: [*mut c_void; 23] = [
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_stk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stkl as *mut usize).cast(),
            (&mut p_tab as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tabl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_p as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_pl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_grp as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_fmt as *mut u32).cast(),
            (&mut p_ch as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_select_v_host, blocks, &mut params)
    }

    pub fn attend_select_finalize(
        &self,
        gpu: &Gpu,
        partial: &DeviceBuffer<f32>,
        qg: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n_chunks: u32,
        n_head: u32,
    ) -> R<()> {
        const HD: usize = 256;
        if partial.len() < n_head as usize * n_chunks as usize * HD
            || qg.len() < n_head as usize * 2 * HD
            || out.len() < n_head as usize * HD
        {
            return Err(ModelError("attend_select_finalize: bad shapes".into()));
        }
        let mut p_p = partial.cu_deviceptr();
        let mut p_pl = partial.len();
        let mut p_q = qg.cu_deviceptr();
        let mut p_ql = qg.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_nc = n_chunks;
        let mut p_nh = n_head;
        let mut params: [*mut c_void; 8] = [
            (&mut p_p as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_pl as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_select_finalize, n_head, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_dense_host(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        host_kv: &MappedBytes,
        ring_kv: &DeviceBuffer<u8>,
        stage_kv: &DeviceBuffer<u8>,
        stage_table: &DeviceBuffer<u32>,
        cells: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        n_cells: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        ring_mask: u32,
        format: u32,
    ) -> R<()> {
        const HD: usize = 256;
        const MAX_CELLS: u32 = 2051;
        let selected = !cells.is_empty();
        if selected && n_cells > MAX_CELLS {
            return Err(ModelError("attend_dense_host: n_cells too large".into()));
        }
        let elems = n_kv as usize * HD;
        let row_bytes = if format == 1 {
            elems * 2 + (elems / 64) * 4
        } else {
            elems * 4
        };
        if qg.len() < n_head as usize * 2 * HD
            || out.len() < n_head as usize * HD
            || host_kv.len() < row_bytes
            || ring_kv.len() < row_bytes
            || (!stage_table.is_empty() && stage_kv.len() < 64 * row_bytes)
            || state.len() < 4
        {
            return Err(ModelError("attend_dense_host: bad shapes".into()));
        }
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_sk = stage_kv.cu_deviceptr();
        let mut p_skl = stage_kv.len();
        let mut p_stt = stage_table.cu_deviceptr();
        let mut p_sttl = stage_table.len();
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_nc = n_cells;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_gqa = gqa_group;
        let mut p_mask = ring_mask;
        let mut p_fmt = format;
        let mut params: [*mut c_void; 22] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_sk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_skl as *mut usize).cast(),
            (&mut p_stt as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sttl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_nc as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_gqa as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_fmt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_dense_host, n_head, &mut params)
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

    /// Copy this position's raw indexer key into the session cache (state-driven).
    pub fn indexer_key_store_state(
        &self,
        gpu: &Gpu,
        keys: &mut DeviceBuffer<f32>,
        idx_k: &DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        ratio: u32,
        dim: u32,
    ) -> R<()> {
        let d = dim as usize;
        if d == 0
            || ratio == 0
            || keys.len() < d * ratio as usize
            || idx_k.len() < d
            || state.len() < 4
        {
            return Err(ModelError("indexer_key_store_state: bad shapes".into()));
        }
        let mut p_k = keys.cu_deviceptr();
        let mut p_kl = keys.len();
        let mut p_i = idx_k.cu_deviceptr();
        let mut p_il = idx_k.len();
        let mut p_s = state.cu_deviceptr();
        let mut p_sl = state.len();
        let mut p_r = ratio;
        let mut p_d = dim;
        let mut params: [*mut c_void; 8] = [
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_i as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_il as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
        ];
        self.launch(gpu, &self.indexer_key_store_state, 1, &mut params)
    }

    /// State-guarded indexer block pooling (`tail == 0` completed block,
    /// `tail != 0` partial tail once selection is active). No-op otherwise.
    #[allow(clippy::too_many_arguments)] // mirrors the kernel ABI
    pub fn indexer_pool_state(
        &self,
        gpu: &Gpu,
        keys: &DeviceBuffer<f32>,
        k_norm: &DeviceBuffer<f32>,
        blocks: &mut DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        ratio: u32,
        width: u32,
        tail: u32,
        dim: u32,
        eps: f32,
        theta_scale: f32,
        n_rot: u32,
    ) -> R<()> {
        let d = dim as usize;
        if d == 0
            || d > 128
            || ratio == 0
            || keys.len() < d * ratio as usize
            || k_norm.len() < d
            || blocks.len() < d
            || state.len() < 4
        {
            return Err(ModelError("indexer_pool_state: bad shapes".into()));
        }
        let mut p_k = keys.cu_deviceptr();
        let mut p_kl = keys.len();
        let mut p_n = k_norm.cu_deviceptr();
        let mut p_nl = k_norm.len();
        let mut p_b = blocks.cu_deviceptr();
        let mut p_bl = blocks.len();
        let mut p_s = state.cu_deviceptr();
        let mut p_sl = state.len();
        let mut p_r = ratio;
        let mut p_w = width;
        let mut p_t = tail;
        let mut p_d = dim;
        let mut p_eps = eps;
        let mut p_ts = theta_scale;
        let mut p_nr = n_rot;
        let mut params: [*mut c_void; 15] = [
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_n as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_nl as *mut usize).cast(),
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_w as *mut u32).cast(),
            (&mut p_t as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_ts as *mut f32).cast(),
            (&mut p_nr as *mut u32).cast(),
        ];
        self.launch(gpu, &self.indexer_pool_state, 1, &mut params)
    }

    /// State-driven indexer scoring for captured graphs: fixed grid over the
    /// whole scores buffer, block count derived from state on device.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)] // ABI wrapper
    pub fn indexer_score_state(
        &self,
        gpu: &Gpu,
        blocks: &DeviceBuffer<f32>,
        q_idx: &DeviceBuffer<f32>,
        scores: &mut DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        ratio: u32,
        n_heads: u32,
        dim: u32,
    ) -> R<()> {
        let d = dim as usize;
        let nh = n_heads as usize;
        if ratio == 0
            || d == 0
            || nh == 0
            || blocks.len() < d
            || q_idx.len() < nh * d
            || scores.is_empty()
            || state.len() < 4
        {
            return Err(ModelError("indexer_score_state: bad shapes".into()));
        }
        let max_blocks = scores.len();
        let grid = max_blocks
            .div_ceil(32)
            .min(256)
            .max(max_blocks.div_ceil(BLOCK as usize))
            .max(1) as u32;
        let mut p_b = blocks.cu_deviceptr();
        let mut p_bl = blocks.len();
        let mut p_q = q_idx.cu_deviceptr();
        let mut p_ql = q_idx.len();
        let mut p_s = scores.cu_deviceptr();
        let mut p_sl = scores.len();
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_r = ratio;
        let mut p_nh = n_heads;
        let mut p_d = dim;
        let mut params: [*mut c_void; 11] = [
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
        ];
        self.launch(gpu, &self.indexer_score_state, grid, &mut params)
    }

    /// Batched pool of the blocks completed by a prefill chunk.
    /// Assemble the extended raw-key buffer using the state position.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_keys_ext_batch_state(
        &self,
        gpu: &Gpu,
        idx_k: &DeviceBuffer<f32>,
        ring: &DeviceBuffer<f32>,
        ext: &mut DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        bt: u32,
        ratio: u32,
        dim: u32,
    ) -> R<()> {
        if bt == 0 || ratio == 0 || dim == 0 {
            return Err(ModelError("indexer_keys_ext_batch_state: bad shape".into()));
        }
        if idx_k.len() < bt as usize * dim as usize
            || ring.len() < ratio as usize * dim as usize
            || ext.len() < (ratio as usize + bt as usize) * dim as usize
            || state.len() < 4
        {
            return Err(ModelError(
                "indexer_keys_ext_batch_state: bad shapes".into(),
            ));
        }
        let blocks = ((ratio as usize + bt as usize) * dim as usize).div_ceil(256) as u32;
        let mut p_k = idx_k.cu_deviceptr();
        let mut p_kl = idx_k.len();
        let mut p_r = ring.cu_deviceptr();
        let mut p_rl = ring.len();
        let mut p_e = ext.cu_deviceptr();
        let mut p_el = ext.len();
        let mut p_s = state.cu_deviceptr();
        let mut p_sl = state.len();
        let mut p_bt = bt;
        let mut p_ratio = ratio;
        let mut p_dim = dim;
        let mut params: [*mut c_void; 11] = [
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_e as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_el as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_ratio as *mut u32).cast(),
            (&mut p_dim as *mut u32).cast(),
        ];
        self.launch(gpu, &self.indexer_keys_ext_batch_state, blocks, &mut params)
    }

    /// State-driven completed-block pooling.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_pool_complete_batch_dyn(
        &self,
        gpu: &Gpu,
        keys: &DeviceBuffer<f32>,
        k_norm: &DeviceBuffer<f32>,
        blocks: &mut DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        bt: u32,
        ratio: u32,
        dim: u32,
        eps: f32,
        theta_scale: f32,
        n_rot: u32,
    ) -> R<()> {
        if bt == 0 || ratio == 0 || dim == 0 || dim > 128 || state.len() < 4 {
            return Err(ModelError(
                "indexer_pool_complete_batch_dyn: bad shape".into(),
            ));
        }
        let max_blocks = bt.div_ceil(ratio).max(1);
        let mut p_k = keys.cu_deviceptr();
        let mut p_kl = keys.len();
        let mut p_n = k_norm.cu_deviceptr();
        let mut p_nl = k_norm.len();
        let mut p_b = blocks.cu_deviceptr();
        let mut p_bl = blocks.len();
        let mut p_s = state.cu_deviceptr();
        let mut p_sl = state.len();
        let mut p_bt = bt;
        let mut p_r = ratio;
        let mut p_d = dim;
        let mut p_eps = eps;
        let mut p_ts = theta_scale;
        let mut p_nr = n_rot;
        let mut params: [*mut c_void; 14] = [
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_n as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_nl as *mut usize).cast(),
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_ts as *mut f32).cast(),
            (&mut p_nr as *mut u32).cast(),
        ];
        self.launch(
            gpu,
            &self.indexer_pool_complete_batch_dyn,
            max_blocks,
            &mut params,
        )
    }

    /// Save the chunk's trailing raw keys into the ring using state position.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_ring_save_batch_state(
        &self,
        gpu: &Gpu,
        ext: &DeviceBuffer<f32>,
        ring: &mut DeviceBuffer<f32>,
        state: &DeviceBuffer<u32>,
        bt: u32,
        ratio: u32,
        dim: u32,
    ) -> R<()> {
        if bt == 0 || ratio == 0 || dim == 0 || state.len() < 4 {
            return Err(ModelError(
                "indexer_ring_save_batch_state: bad shape".into(),
            ));
        }
        let blocks = (ratio as usize * dim as usize).div_ceil(256) as u32;
        let mut p_e = ext.cu_deviceptr();
        let mut p_el = ext.len();
        let mut p_r = ring.cu_deviceptr();
        let mut p_rl = ring.len();
        let mut p_s = state.cu_deviceptr();
        let mut p_sl = state.len();
        let mut p_bt = bt;
        let mut p_ratio = ratio;
        let mut p_dim = dim;
        let mut params: [*mut c_void; 9] = [
            (&mut p_e as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_el as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_ratio as *mut u32).cast(),
            (&mut p_dim as *mut u32).cast(),
        ];
        self.launch(
            gpu,
            &self.indexer_ring_save_batch_state,
            blocks,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_pool_complete_batch(
        &self,
        gpu: &Gpu,
        keys: &DeviceBuffer<f32>,
        k_norm: &DeviceBuffer<f32>,
        blocks: &mut DeviceBuffer<f32>,
        pos0: u32,
        state: &DeviceBuffer<u32>,
        count: u32,
        ratio: u32,
        dim: u32,
        eps: f32,
        theta_scale: f32,
        n_rot: u32,
    ) -> R<()> {
        if count == 0 || ratio == 0 || dim == 0 || dim > 128 {
            return Ok(());
        }
        let d = dim as usize;
        let r = ratio as usize;
        if k_norm.len() < d
            || blocks.len() < (pos0 as usize / r + count as usize) * d
            || keys.len() < count as usize * r * d
        {
            return Err(ModelError("indexer_pool_complete_batch: bad shapes".into()));
        }
        let blocks_p = blocks.cu_deviceptr();
        let blocks_len = blocks.len();
        let mut p_k = keys.cu_deviceptr();
        let mut p_kl = keys.len();
        let mut p_n = k_norm.cu_deviceptr();
        let mut p_nl = k_norm.len();
        let mut p_b = blocks_p;
        let mut p_bl = blocks_len;
        let mut p_cnt = count;
        let mut p_r = ratio;
        let mut p_d = dim;
        let mut p_eps = eps;
        let mut p_ts = theta_scale;
        let mut p_nr = n_rot;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 14] = [
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_n as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_nl as *mut usize).cast(),
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_cnt as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_ts as *mut f32).cast(),
            (&mut p_nr as *mut u32).cast(),
        ];
        self.launch(gpu, &self.indexer_pool_complete_batch, count, &mut params)
    }

    /// Batched partial-tail pooling for select-regime prefill tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_pool_tail_batch(
        &self,
        gpu: &Gpu,
        keys: &DeviceBuffer<f32>,
        k_norm: &DeviceBuffer<f32>,
        tails: &mut DeviceBuffer<f32>,
        _pos0: u32,
        state: &DeviceBuffer<u32>,
        prefix: u32,
        bt: u32,
        ratio: u32,
        width: u32,
        dim: u32,
        eps: f32,
        theta_scale: f32,
        n_rot: u32,
    ) -> R<()> {
        if bt == 0 || ratio == 0 || dim == 0 || dim > 128 {
            return Ok(());
        }
        let d = dim as usize;
        if k_norm.len() < d
            || tails.len() < bt as usize * d
            || keys.len() < (prefix as usize + bt as usize) * d
        {
            return Err(ModelError("indexer_pool_tail_batch: bad shapes".into()));
        }
        let mut p_k = keys.cu_deviceptr();
        let mut p_kl = keys.len();
        let mut p_n = k_norm.cu_deviceptr();
        let mut p_nl = k_norm.len();
        let mut p_t = tails.cu_deviceptr();
        let mut p_tl = tails.len();
        let mut p_prefix = prefix;
        let mut p_bt = bt;
        let mut p_r = ratio;
        let mut p_w = width;
        let mut p_d = dim;
        let mut p_eps = eps;
        let mut p_ts = theta_scale;
        let mut p_nr = n_rot;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 16] = [
            (&mut p_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kl as *mut usize).cast(),
            (&mut p_n as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_nl as *mut usize).cast(),
            (&mut p_t as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tl as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_prefix as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_w as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_ts as *mut f32).cast(),
            (&mut p_nr as *mut u32).cast(),
        ];
        self.launch(gpu, &self.indexer_pool_tail_batch, bt, &mut params)
    }

    /// Batched indexer score: one warp per (token, block) over a chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_score_batch(
        &self,
        gpu: &Gpu,
        blocks: &DeviceBuffer<f32>,
        tails: &DeviceBuffer<f32>,
        q_idx: &DeviceBuffer<f32>,
        scores: &mut DeviceBuffer<f32>,
        _pos0: u32,
        state: &DeviceBuffer<u32>,
        bt: u32,
        grid_x: u32,
        ratio: u32,
        heads: u32,
        dim: u32,
        stride: u32,
        tok_start: u32,
    ) -> R<()> {
        if bt == 0 || grid_x == 0 || ratio == 0 || heads == 0 || dim == 0 || stride == 0 {
            return Err(ModelError("indexer_score_batch: empty shape".into()));
        }
        let d = dim as usize;
        let nh = heads as usize;
        let btu = bt as usize;
        let ts = tok_start as usize;
        if q_idx.len() < (ts + btu) * nh * d
            || tails.len() < (ts + btu) * d
            || scores.len() < btu * stride as usize
        {
            return Err(ModelError("indexer_score_batch: bad shapes".into()));
        }
        let blocks_p = blocks.cu_deviceptr();
        let blocks_len = blocks.len();
        let mut p_b = blocks_p;
        let mut p_bl = blocks_len;
        let mut p_t = tails.cu_deviceptr();
        let mut p_tl = tails.len();
        let mut p_q = q_idx.cu_deviceptr();
        let mut p_ql = q_idx.len();
        let mut p_s = scores.cu_deviceptr();
        let mut p_sl = scores.len();
        let mut p_bt = bt;
        let mut p_gx = grid_x;
        let mut p_r = ratio;
        let mut p_nh = heads;
        let mut p_d = dim;
        let mut p_stride = stride;
        let mut p_tok_start = tok_start;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 17] = [
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bl as *mut usize).cast(),
            (&mut p_t as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tl as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_gx as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_d as *mut u32).cast(),
            (&mut p_stride as *mut u32).cast(),
            (&mut p_tok_start as *mut u32).cast(),
        ];
        let blocks = if heads == 4 && dim == 128 {
            (bt * grid_x).div_ceil(8)
        } else {
            bt * grid_x
        };
        self.launch(gpu, &self.indexer_score_batch, blocks, &mut params)
    }

    /// Device-side QSA selection: scores rows `[gn][stride]` (already on device)
    /// become fixed-width ascending cell rows and per-token cell counts, with
    /// the reference partial-tail bias and exact tie ordering applied on device.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_select_batch(
        &self,
        gpu: &Gpu,
        scores: &DeviceBuffer<f32>,
        cells: &mut DeviceBuffer<u32>,
        counts: &mut DeviceBuffer<u32>,
        pos0: u32,
        tok_start: u32,
        gn: u32,
        ratio: u32,
        width: u32,
        stride: u32,
    ) -> R<()> {
        if gn == 0 || ratio == 0 || width == 0 || stride == 0 {
            return Err(ModelError("qsa_select_batch: empty shape".into()));
        }
        if stride as usize > 4096 {
            return Err(ModelError(
                "qsa_select_batch: stride exceeds shared key bound".into(),
            ));
        }
        let gnu = gn as usize;
        let tsu = tok_start as usize;
        let w = width as usize;
        let total = tsu
            .checked_add(gnu)
            .ok_or_else(|| ModelError("qsa_select_batch: token bound overflow".into()))?;
        let cells_need = total
            .checked_mul(w)
            .ok_or_else(|| ModelError("qsa_select_batch: cells bound overflow".into()))?;
        if scores.len() < gnu * stride as usize || cells.len() < cells_need || counts.len() < total
        {
            return Err(ModelError("qsa_select_batch: bad shapes".into()));
        }
        let mut p_s = scores.cu_deviceptr();
        let mut p_sl = scores.len();
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_n = counts.cu_deviceptr();
        let mut p_nl = counts.len();
        let mut p_pos0 = pos0;
        let mut p_tok_start = tok_start;
        let mut p_gn = gn;
        let mut p_ratio = ratio;
        let mut p_width = width;
        let mut p_stride = stride;
        let mut params: [*mut c_void; 12] = [
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_n as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_nl as *mut usize).cast(),
            (&mut p_pos0 as *mut u32).cast(),
            (&mut p_tok_start as *mut u32).cast(),
            (&mut p_gn as *mut u32).cast(),
            (&mut p_ratio as *mut u32).cast(),
            (&mut p_width as *mut u32).cast(),
            (&mut p_stride as *mut u32).cast(),
        ];
        self.launch(gpu, &self.qsa_select_batch, gn, &mut params)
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
        state: &DeviceBuffer<u32>,
        layer: u32,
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
            || state.len() < 4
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
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_layer = layer;
        let mut p_n = n;
        let mut p_k = k;
        let mut params: [*mut c_void; 19] = [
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
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_k as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_router_topk, 1, &mut params)
    }

    /// Wait for one layer's selected experts to be published: a dedicated
    /// one-block kernel that spins on the device doorbells until every id the
    /// router marked missing has landed (or the host stops the token). `status` is
    /// the per-layer outcome array (`n_layer` words): 1 proceed, 0 timed out,
    /// 2 stopped. `stop` is the shared stop counter in mapped host memory.
    /// `timeout_us` is in microseconds (wall clock via `%globaltimer`).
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
        timeout_us: u32,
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
        let mut p_b = timeout_us;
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
        state: &DeviceBuffer<u32>,
        n_blocks: u32,
    ) -> R<()> {
        if state.len() < 4
            || w.len() < n_blocks as usize * 176
            || out.len() < n_blocks as usize * 256
        {
            return Err(ModelError("q5k_dequant_row: bad shapes".into()));
        }
        let mut p_w = w.cu_deviceptr();
        let mut p_wl = w.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_st = state.cu_deviceptr();
        let mut p_stl = state.len();
        let mut p_nb = n_blocks;
        let mut params: [*mut c_void; 7] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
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

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_batch(
        &self,
        gpu: &Gpu,
        key: &DeviceBuffer<f32>,
        query: &DeviceBuffer<f32>,
        value: &DeviceBuffer<f32>,
        gated: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        inv_sqrt: f32,
        bt: u32,
    ) -> R<()> {
        let total = (bt as usize) * (hc_count as usize) * (n as usize);
        let vtotal = (bt as usize) * (n as usize);
        if bt == 0
            || n == 0
            || hc_count == 0
            || key.len() < total
            || query.len() < total
            || value.len() < vtotal
            || gated.len() < total
        {
            return Err(ModelError("ple_gate_batch: bad shapes".into()));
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
        let mut p_bt = bt;
        let mut params: [*mut c_void; 12] = [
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
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.ple_gate_batch, bt * hc_count, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv_batch(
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
        bt: u32,
    ) -> R<()> {
        let total = (bt as usize) * (ch as usize);
        if bt == 0
            || ch == 0
            || gn.len() < total
            || conv_out.len() < ch as usize
            || res.len() < total
            || gated.len() < total
            || hist.len() < (hist_rows * ch) as usize
            || w.len() < (kern * ch) as usize
        {
            return Err(ModelError("ple_conv_batch: bad shapes".into()));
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
        let mut p_bt = bt;
        let mut params: [*mut c_void; 17] = [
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
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.ple_conv_batch, blocks, &mut params)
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

impl NvKernels {
    /// Batched prefill launcher (`f32_gemm`).
    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<f32>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n_in: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        if bt == 0 || rows == 0 || n_in == 0 {
            return Err(ModelError("f32_gemm: empty shape".into()));
        }
        let (rows_u, n_u, bt_u) = (rows as usize, n_in as usize, bt as usize);
        if w.len() < rows_u * n_u || x.len() < bt_u * n_u || out.len() < bt_u * rows_u {
            return Err(ModelError("f32_gemm: bad shapes".into()));
        }
        let ntiles = bt_u.div_ceil(8);
        let blocks = (rows_u * ntiles).div_ceil(8) as u32;
        let mut p_w = w.cu_deviceptr();
        let mut p_w_l = w.len();
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_n_in = n_in;
        let mut p_rows = rows;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 9] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_w_l as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_n_in as *mut u32).cast(),
            (&mut p_rows as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.f32_gemm, blocks, &mut params)
    }

    /// Batched prefill launcher (`bf16_gemm`).
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n_in: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        if bt == 0 || rows == 0 || n_in == 0 {
            return Err(ModelError("bf16_gemm: empty shape".into()));
        }
        let (rows_u, n_u, bt_u) = (rows as usize, n_in as usize, bt as usize);
        if w.len() < rows_u * n_u * 2 || x.len() < bt_u * n_u || out.len() < bt_u * rows_u {
            return Err(ModelError("bf16_gemm: bad shapes".into()));
        }
        if !n_in.is_multiple_of(32) {
            return Err(ModelError("bf16_gemm: n_in must be multiple of 32".into()));
        }
        let tc_blocks = bt_u.div_ceil(64) * rows_u.div_ceil(64);
        if bt_u >= 32 && rows_u >= 64 && tc_blocks >= 16 {
            let blocks = tc_blocks as u32;
            let mut p_w = w.cu_deviceptr();
            let mut p_w_l = w.len();
            let mut p_x = x.cu_deviceptr();
            let mut p_x_l = x.len();
            let mut p_out = out.cu_deviceptr();
            let mut p_out_l = out.len();
            let mut p_n_in = n_in;
            let mut p_rows = rows;
            let mut p_bt = bt;
            let mut p_split = 1u32;
            let mut params: [*mut c_void; 10] = [
                (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
                (&mut p_w_l as *mut usize).cast(),
                (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
                (&mut p_x_l as *mut usize).cast(),
                (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
                (&mut p_out_l as *mut usize).cast(),
                (&mut p_n_in as *mut u32).cast(),
                (&mut p_rows as *mut u32).cast(),
                (&mut p_bt as *mut u32).cast(),
                (&mut p_split as *mut u32).cast(),
            ];
            return self.launch(gpu, &self.bf16_gemm_tc, blocks, &mut params);
        }
        let ntiles = bt_u.div_ceil(8);
        let blocks = (rows_u * ntiles).div_ceil(8) as u32;
        let mut p_w = w.cu_deviceptr();
        let mut p_w_l = w.len();
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_n_in = n_in;
        let mut p_rows = rows;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 9] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_w_l as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_n_in as *mut u32).cast(),
            (&mut p_rows as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.bf16_gemm, blocks, &mut params)
    }

    /// Batched prefill launcher (`q5k_embed_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn q5k_embed_batch(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        out: &mut DeviceBuffer<f32>,
        rows: &DeviceBuffer<u32>,
        n_blocks: u32,
        bt: u32,
    ) -> R<()> {
        if bt == 0 || n_blocks == 0 {
            return Err(ModelError("q5k_embed_batch: empty shape".into()));
        }
        if out.len() < bt as usize * n_blocks as usize * 256 || rows.len() < bt as usize {
            return Err(ModelError("q5k_embed_batch: bad shapes".into()));
        }
        let blocks = bt;
        let mut p_w = w.cu_deviceptr();
        let mut p_w_l = w.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_rows = rows.cu_deviceptr();
        let mut p_rows_l = rows.len();
        let mut p_n_blocks = n_blocks;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 8] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_w_l as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_rows as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rows_l as *mut usize).cast(),
            (&mut p_n_blocks as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q5k_embed_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`vec_dot_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn vec_dot_batch(
        &self,
        gpu: &Gpu,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n: u32,
        bt: u32,
    ) -> R<()> {
        let n_u = n as usize;
        if bt == 0 || n == 0 {
            return Err(ModelError("vec_dot_batch: empty shape".into()));
        }
        if a.len() < bt as usize * n_u || b.len() < n_u || out.len() < bt as usize {
            return Err(ModelError("vec_dot_batch: bad shapes".into()));
        }
        let blocks = bt;
        let mut p_a = a.cu_deviceptr();
        let mut p_a_l = a.len();
        let mut p_b = b.cu_deviceptr();
        let mut p_b_l = b.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_n = n;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 8] = [
            (&mut p_a as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_a_l as *mut usize).cast(),
            (&mut p_b as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_b_l as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.vec_dot_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`hc_bcast_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_bcast_batch(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        res: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        bt: u32,
    ) -> R<()> {
        let (n_u, hc_u, bt_u) = (n as usize, hc_count as usize, bt as usize);
        if bt == 0 || n == 0 || hc_count == 0 {
            return Err(ModelError("hc_bcast_batch: empty shape".into()));
        }
        if x.len() < bt_u * n_u || res.len() < bt_u * hc_u * n_u {
            return Err(ModelError("hc_bcast_batch: bad shapes".into()));
        }
        let blocks = (bt_u * hc_u * n_u).div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_res = res.cu_deviceptr();
        let mut p_res_l = res.len();
        let mut p_n = n;
        let mut p_hc_count = hc_count;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 7] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_res as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_res_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_hc_count as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.hc_bcast_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`hc_grouped_norm_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_grouped_norm_batch(
        &self,
        gpu: &Gpu,
        res: &DeviceBuffer<f32>,
        gamma: &DeviceBuffer<f32>,
        xn: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        eps: f32,
        bt: u32,
    ) -> R<()> {
        let (n_u, hc_u, bt_u) = (n as usize, hc_count as usize, bt as usize);
        if bt == 0 || n == 0 || hc_count == 0 {
            return Err(ModelError("hc_grouped_norm_batch: empty shape".into()));
        }
        if res.len() < bt_u * hc_u * n_u || xn.len() < bt_u * hc_u * n_u || gamma.len() < hc_u * n_u
        {
            return Err(ModelError("hc_grouped_norm_batch: bad shapes".into()));
        }
        let blocks = (bt_u * hc_u) as u32;
        let mut p_res = res.cu_deviceptr();
        let mut p_res_l = res.len();
        let mut p_gamma = gamma.cu_deviceptr();
        let mut p_gamma_l = gamma.len();
        let mut p_xn = xn.cu_deviceptr();
        let mut p_xn_l = xn.len();
        let mut p_n = n;
        let mut p_hc_count = hc_count;
        let mut p_eps = eps;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 10] = [
            (&mut p_res as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_res_l as *mut usize).cast(),
            (&mut p_gamma as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gamma_l as *mut usize).cast(),
            (&mut p_xn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xn_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_hc_count as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.hc_grouped_norm_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`hc_mix_mean_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_mean_batch(
        &self,
        gpu: &Gpu,
        xn: &DeviceBuffer<f32>,
        gate: &DeviceBuffer<f32>,
        mixed: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        inv_hc: f32,
        bt: u32,
    ) -> R<()> {
        let (n_u, hc_u, bt_u) = (n as usize, hc_count as usize, bt as usize);
        if bt == 0 || n == 0 || hc_count == 0 {
            return Err(ModelError("hc_mix_mean_batch: empty shape".into()));
        }
        if xn.len() < bt_u * hc_u * n_u
            || gate.len() < bt_u * hc_u * n_u
            || mixed.len() < bt_u * n_u
        {
            return Err(ModelError("hc_mix_mean_batch: bad shapes".into()));
        }
        let blocks = (bt_u * n_u).div_ceil(256) as u32;
        let mut p_xn = xn.cu_deviceptr();
        let mut p_xn_l = xn.len();
        let mut p_gate = gate.cu_deviceptr();
        let mut p_gate_l = gate.len();
        let mut p_mixed = mixed.cu_deviceptr();
        let mut p_mixed_l = mixed.len();
        let mut p_n = n;
        let mut p_hc_count = hc_count;
        let mut p_inv_hc = inv_hc;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 10] = [
            (&mut p_xn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xn_l as *mut usize).cast(),
            (&mut p_gate as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gate_l as *mut usize).cast(),
            (&mut p_mixed as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_mixed_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_hc_count as *mut u32).cast(),
            (&mut p_inv_hc as *mut f32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.hc_mix_mean_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`hc_combine_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_batch(
        &self,
        gpu: &Gpu,
        res: &mut DeviceBuffer<f32>,
        block_out: &DeviceBuffer<f32>,
        inject: &DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        inv_hc: f32,
        bt: u32,
    ) -> R<()> {
        let (n_u, hc_u, bt_u) = (n as usize, hc_count as usize, bt as usize);
        if bt == 0 || n == 0 || hc_count == 0 {
            return Err(ModelError("hc_combine_batch: empty shape".into()));
        }
        if res.len() < bt_u * hc_u * n_u
            || block_out.len() < bt_u * n_u
            || inject.len() < bt_u * hc_u
        {
            return Err(ModelError("hc_combine_batch: bad shapes".into()));
        }
        let blocks = (bt_u * hc_u * n_u).div_ceil(256) as u32;
        let mut p_res = res.cu_deviceptr();
        let mut p_res_l = res.len();
        let mut p_block_out = block_out.cu_deviceptr();
        let mut p_block_out_l = block_out.len();
        let mut p_inject = inject.cu_deviceptr();
        let mut p_inject_l = inject.len();
        let mut p_n = n;
        let mut p_hc_count = hc_count;
        let mut p_inv_hc = inv_hc;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 10] = [
            (&mut p_res as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_res_l as *mut usize).cast(),
            (&mut p_block_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_block_out_l as *mut usize).cast(),
            (&mut p_inject as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_inject_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_hc_count as *mut u32).cast(),
            (&mut p_inv_hc as *mut f32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.hc_combine_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`hc_combine_norm_batch`): combine residual
    /// streams and immediately RMS-normalize the updated rows into `xn`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_norm_batch(
        &self,
        gpu: &Gpu,
        res: &mut DeviceBuffer<f32>,
        block_out: &DeviceBuffer<f32>,
        inject: &DeviceBuffer<f32>,
        gamma: &DeviceBuffer<f32>,
        xn: &mut DeviceBuffer<f32>,
        n: u32,
        hc_count: u32,
        eps: f32,
        inv_hc: f32,
        bt: u32,
    ) -> R<()> {
        let (n_u, hc_u, bt_u) = (n as usize, hc_count as usize, bt as usize);
        if bt == 0 || n == 0 || hc_count == 0 {
            return Err(ModelError("hc_combine_norm_batch: empty shape".into()));
        }
        if res.len() < bt_u * hc_u * n_u
            || block_out.len() < bt_u * n_u
            || inject.len() < bt_u * hc_u
            || gamma.len() < hc_u * n_u
            || xn.len() < bt_u * hc_u * n_u
        {
            return Err(ModelError("hc_combine_norm_batch: bad shapes".into()));
        }
        let blocks = (bt_u * hc_u) as u32;
        let mut p_res = res.cu_deviceptr();
        let mut p_res_l = res.len();
        let mut p_bo = block_out.cu_deviceptr();
        let mut p_bo_l = block_out.len();
        let mut p_inj = inject.cu_deviceptr();
        let mut p_inj_l = inject.len();
        let mut p_g = gamma.cu_deviceptr();
        let mut p_gl = gamma.len();
        let mut p_xn = xn.cu_deviceptr();
        let mut p_xnl = xn.len();
        let mut p_n = n;
        let mut p_hc = hc_count;
        let mut p_eps = eps;
        let mut p_invhc = inv_hc;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 15] = [
            (&mut p_res as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_res_l as *mut usize).cast(),
            (&mut p_bo as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bo_l as *mut usize).cast(),
            (&mut p_inj as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_inj_l as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_xn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xnl as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_hc as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_invhc as *mut f32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.hc_combine_norm_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`weighted_add_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn weighted_add_batch(
        &self,
        gpu: &Gpu,
        out: &mut DeviceBuffer<f32>,
        contribs: &DeviceBuffer<f32>,
        weights: &DeviceBuffer<f32>,
        n_sel: u32,
        n: u32,
        bt: u32,
    ) -> R<()> {
        let (n_u, k_u, bt_u) = (n as usize, n_sel as usize, bt as usize);
        if bt == 0 || n == 0 || n_sel == 0 {
            return Err(ModelError("weighted_add_batch: empty shape".into()));
        }
        if out.len() < bt_u * n_u || contribs.len() < bt_u * k_u * n_u || weights.len() < bt_u * k_u
        {
            return Err(ModelError("weighted_add_batch: bad shapes".into()));
        }
        let blocks = (bt_u * n_u).div_ceil(256) as u32;
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_contribs = contribs.cu_deviceptr();
        let mut p_contribs_l = contribs.len();
        let mut p_weights = weights.cu_deviceptr();
        let mut p_weights_l = weights.len();
        let mut p_n_sel = n_sel;
        let mut p_n = n;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 9] = [
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_contribs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_contribs_l as *mut usize).cast(),
            (&mut p_weights as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_weights_l as *mut usize).cast(),
            (&mut p_n_sel as *mut u32).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.weighted_add_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`shared_add_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn shared_add_batch(
        &self,
        gpu: &Gpu,
        out: &mut DeviceBuffer<f32>,
        sh: &DeviceBuffer<f32>,
        shgate: &DeviceBuffer<f32>,
        n: u32,
        bt: u32,
    ) -> R<()> {
        let (n_u, bt_u) = (n as usize, bt as usize);
        if bt == 0 || n == 0 {
            return Err(ModelError("shared_add_batch: empty shape".into()));
        }
        if out.len() < bt_u * n_u || sh.len() < bt_u * n_u || shgate.len() < bt_u {
            return Err(ModelError("shared_add_batch: bad shapes".into()));
        }
        let blocks = (bt_u * n_u).div_ceil(256) as u32;
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_sh = sh.cu_deviceptr();
        let mut p_sh_l = sh.len();
        let mut p_shgate = shgate.cu_deviceptr();
        let mut p_shgate_l = shgate.len();
        let mut p_n = n;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 8] = [
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_sh as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sh_l as *mut usize).cast(),
            (&mut p_shgate as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_shgate_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.shared_add_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`softmax_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn softmax_rows(&self, gpu: &Gpu, x: &mut DeviceBuffer<f32>, n: u32, bt: u32) -> R<()> {
        let n_u = n as usize;
        if bt == 0 || n == 0 || n > 256 {
            return Err(ModelError("softmax_rows: bad shape".into()));
        }
        if x.len() < bt as usize * n_u {
            return Err(ModelError("softmax_rows: bad shapes".into()));
        }
        let blocks = bt;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_n = n;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 4] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.softmax_rows, blocks, &mut params)
    }

    /// Batched prefill launcher (`rms_norm_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_rows(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        gamma: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n: u32,
        eps: f32,
        nrows: u32,
    ) -> R<()> {
        let (n_u, r_u) = (n as usize, nrows as usize);
        if nrows == 0 || n == 0 {
            return Err(ModelError("rms_norm_rows: empty shape".into()));
        }
        if x.len() < r_u * n_u || out.len() < r_u * n_u || gamma.len() < n_u {
            return Err(ModelError("rms_norm_rows: bad shapes".into()));
        }
        let blocks = nrows;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_gamma = gamma.cu_deviceptr();
        let mut p_gamma_l = gamma.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_n = n;
        let mut p_eps = eps;
        let mut p_nrows = nrows;
        let mut params: [*mut c_void; 9] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_gamma as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gamma_l as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_nrows as *mut u32).cast(),
        ];
        self.launch(gpu, &self.rms_norm_rows, blocks, &mut params)
    }

    /// Batched prefill launcher (`sigmoid_mul_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn sigmoid_mul_rows(
        &self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        z: &DeviceBuffer<f32>,
        n: u32,
        bt: u32,
    ) -> R<()> {
        let (n_u, bt_u) = (n as usize, bt as usize);
        if bt == 0 || n == 0 {
            return Err(ModelError("sigmoid_mul_rows: empty shape".into()));
        }
        if x.len() < bt_u * n_u || z.len() < bt_u * n_u {
            return Err(ModelError("sigmoid_mul_rows: bad shapes".into()));
        }
        let blocks = (bt_u * n_u).div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_z = z.cu_deviceptr();
        let mut p_z_l = z.len();
        let mut p_n = n;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 6] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_z as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_z_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.sigmoid_mul_rows, blocks, &mut params)
    }

    /// Batched prefill launcher (`silu_mul_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn silu_mul_rows(
        &self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        y: &DeviceBuffer<f32>,
        n: u32,
        bt: u32,
    ) -> R<()> {
        let (n_u, bt_u) = (n as usize, bt as usize);
        if bt == 0 || n == 0 {
            return Err(ModelError("silu_mul_rows: empty shape".into()));
        }
        if x.len() < bt_u * n_u || y.len() < bt_u * n_u {
            return Err(ModelError("silu_mul_rows: bad shapes".into()));
        }
        let blocks = (bt_u * n_u).div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_y = y.cu_deviceptr();
        let mut p_y_l = y.len();
        let mut p_n = n;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 6] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_y as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_y_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.silu_mul_rows, blocks, &mut params)
    }

    /// Batched prefill launcher (`silu_scaled_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn silu_scaled_rows(
        &self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        scale: f32,
        n: u32,
        bt: u32,
    ) -> R<()> {
        let (n_u, bt_u) = (n as usize, bt as usize);
        if bt == 0 || n == 0 {
            return Err(ModelError("silu_scaled_rows: empty shape".into()));
        }
        if x.len() < bt_u * n_u {
            return Err(ModelError("silu_scaled_rows: bad shapes".into()));
        }
        let blocks = (bt_u * n_u).div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_scale = scale;
        let mut p_n = n;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 5] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_scale as *mut f32).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.silu_scaled_rows, blocks, &mut params)
    }

    /// Combined beta/alpha prefill launcher (`gdn_beta_g_batch_comb`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_beta_g_batch_comb(
        &self,
        gpu: &Gpu,
        ba_raw: &DeviceBuffer<f32>,
        dt_bias: &DeviceBuffer<f32>,
        ssm_a: &DeviceBuffer<f32>,
        beta: &mut DeviceBuffer<f32>,
        g: &mut DeviceBuffer<f32>,
        vh: u32,
        bt: u32,
    ) -> R<()> {
        let (vh_u, bt_u) = (vh as usize, bt as usize);
        if bt == 0 || vh == 0 {
            return Err(ModelError("gdn_beta_g_batch_comb: empty shape".into()));
        }
        let per = bt_u * vh_u;
        if ba_raw.len() < per * 2
            || beta.len() < per
            || g.len() < per
            || dt_bias.len() < vh_u
            || ssm_a.len() < vh_u
        {
            return Err(ModelError("gdn_beta_g_batch_comb: bad shapes".into()));
        }
        let blocks = per.div_ceil(256) as u32;
        let mut p_ba = ba_raw.cu_deviceptr();
        let mut p_bal = ba_raw.len();
        let mut p_dt = dt_bias.cu_deviceptr();
        let mut p_dtl = dt_bias.len();
        let mut p_a = ssm_a.cu_deviceptr();
        let mut p_al = ssm_a.len();
        let mut p_beta = beta.cu_deviceptr();
        let mut p_betal = beta.len();
        let mut p_g = g.cu_deviceptr();
        let mut p_gl = g.len();
        let mut p_vh = vh;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 12] = [
            (&mut p_ba as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_bal as *mut usize).cast(),
            (&mut p_dt as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dtl as *mut usize).cast(),
            (&mut p_a as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_al as *mut usize).cast(),
            (&mut p_beta as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_betal as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gl as *mut usize).cast(),
            (&mut p_vh as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_beta_g_batch_comb, blocks, &mut params)
    }

    /// Batched prefill launcher (`gdn_beta_g_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_beta_g_batch(
        &self,
        gpu: &Gpu,
        beta_raw: &DeviceBuffer<f32>,
        alpha_raw: &DeviceBuffer<f32>,
        dt_bias: &DeviceBuffer<f32>,
        ssm_a: &DeviceBuffer<f32>,
        beta: &mut DeviceBuffer<f32>,
        g: &mut DeviceBuffer<f32>,
        vh: u32,
        bt: u32,
    ) -> R<()> {
        let (vh_u, bt_u) = (vh as usize, bt as usize);
        if bt == 0 || vh == 0 {
            return Err(ModelError("gdn_beta_g_batch: empty shape".into()));
        }
        let per = bt_u * vh_u;
        if beta_raw.len() < per
            || alpha_raw.len() < per
            || beta.len() < per
            || g.len() < per
            || dt_bias.len() < vh_u
            || ssm_a.len() < vh_u
        {
            return Err(ModelError("gdn_beta_g_batch: bad shapes".into()));
        }
        let blocks = (bt_u * vh_u).div_ceil(256) as u32;
        let mut p_beta_raw = beta_raw.cu_deviceptr();
        let mut p_beta_raw_l = beta_raw.len();
        let mut p_alpha_raw = alpha_raw.cu_deviceptr();
        let mut p_alpha_raw_l = alpha_raw.len();
        let mut p_dt_bias = dt_bias.cu_deviceptr();
        let mut p_dt_bias_l = dt_bias.len();
        let mut p_ssm_a = ssm_a.cu_deviceptr();
        let mut p_ssm_a_l = ssm_a.len();
        let mut p_beta = beta.cu_deviceptr();
        let mut p_beta_l = beta.len();
        let mut p_g = g.cu_deviceptr();
        let mut p_g_l = g.len();
        let mut p_vh = vh;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 14] = [
            (&mut p_beta_raw as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_beta_raw_l as *mut usize).cast(),
            (&mut p_alpha_raw as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_alpha_raw_l as *mut usize).cast(),
            (&mut p_dt_bias as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dt_bias_l as *mut usize).cast(),
            (&mut p_ssm_a as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ssm_a_l as *mut usize).cast(),
            (&mut p_beta as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_beta_l as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_g_l as *mut usize).cast(),
            (&mut p_vh as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_beta_g_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`gdn_conv_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv_batch(
        &self,
        gpu: &Gpu,
        conv_out: &mut DeviceBuffer<f32>,
        hist: &mut DeviceBuffer<f32>,
        qkv: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        ch: u32,
        kern: u32,
        bt: u32,
    ) -> R<()> {
        let (ch_u, k_u, bt_u) = (ch as usize, kern as usize, bt as usize);
        if bt == 0 || ch == 0 || kern == 0 || kern > 8 {
            return Err(ModelError("gdn_conv_batch: bad shape".into()));
        }
        if conv_out.len() < bt_u * ch_u
            || qkv.len() < bt_u * ch_u
            || hist.len() < (k_u - 1) * ch_u
            || w.len() < k_u * ch_u
        {
            return Err(ModelError("gdn_conv_batch: bad shapes".into()));
        }
        let ch_tiles = ch_u.div_ceil(32) as u32;
        let blocks = ch_tiles * bt_u.div_ceil(32) as u32;
        let mut p_conv_out = conv_out.cu_deviceptr();
        let mut p_conv_out_l = conv_out.len();
        let mut p_hist = hist.cu_deviceptr();
        let mut p_hist_l = hist.len();
        let mut p_qkv = qkv.cu_deviceptr();
        let mut p_qkv_l = qkv.len();
        let mut p_w = w.cu_deviceptr();
        let mut p_w_l = w.len();
        let mut p_ch = ch;
        let mut p_kern = kern;
        let mut p_bt = bt;
        let mut p_ct = ch_tiles;
        let mut params: [*mut c_void; 12] = [
            (&mut p_conv_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_conv_out_l as *mut usize).cast(),
            (&mut p_hist as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hist_l as *mut usize).cast(),
            (&mut p_qkv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qkv_l as *mut usize).cast(),
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_w_l as *mut usize).cast(),
            (&mut p_ch as *mut u32).cast(),
            (&mut p_kern as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_ct as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_conv_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`gdn_l2_norm_qk_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_l2_norm_qk_batch(
        &self,
        gpu: &Gpu,
        g_conv: &DeviceBuffer<f32>,
        qn: &mut DeviceBuffer<f32>,
        kn: &mut DeviceBuffer<f32>,
        ch_stride: u32,
        q_elems: u32,
        kh: u32,
        st: u32,
        eps: f32,
        bt: u32,
    ) -> R<()> {
        let (cs_u, qe_u, kh_u, st_u, bt_u) = (
            ch_stride as usize,
            q_elems as usize,
            kh as usize,
            st as usize,
            bt as usize,
        );
        if bt == 0 || kh == 0 || st == 0 {
            return Err(ModelError("gdn_l2_norm_qk_batch: empty shape".into()));
        }
        if g_conv.len() < bt_u * cs_u
            || qn.len() < bt_u * kh_u * st_u
            || kn.len() < bt_u * kh_u * st_u
            || qe_u + kh_u * st_u > cs_u
        {
            return Err(ModelError("gdn_l2_norm_qk_batch: bad shapes".into()));
        }
        let blocks = (bt_u * 2 * kh_u) as u32;
        let mut p_g_conv = g_conv.cu_deviceptr();
        let mut p_g_conv_l = g_conv.len();
        let mut p_qn = qn.cu_deviceptr();
        let mut p_qn_l = qn.len();
        let mut p_kn = kn.cu_deviceptr();
        let mut p_kn_l = kn.len();
        let mut p_ch_stride = ch_stride;
        let mut p_q_elems = q_elems;
        let mut p_kh = kh;
        let mut p_st = st;
        let mut p_eps = eps;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 12] = [
            (&mut p_g_conv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_g_conv_l as *mut usize).cast(),
            (&mut p_qn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qn_l as *mut usize).cast(),
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kn_l as *mut usize).cast(),
            (&mut p_ch_stride as *mut u32).cast(),
            (&mut p_q_elems as *mut u32).cast(),
            (&mut p_kh as *mut u32).cast(),
            (&mut p_st as *mut u32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_l2_norm_qk_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`gdn_recurrence_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_batch(
        &self,
        gpu: &Gpu,
        state: &mut DeviceBuffer<f32>,
        qn: &DeviceBuffer<f32>,
        kn: &DeviceBuffer<f32>,
        g_conv: &DeviceBuffer<f32>,
        v_off: u32,
        ch_stride: u32,
        beta: &DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        st: u32,
        kh: u32,
        vh: u32,
        bt: u32,
    ) -> R<()> {
        if st != 128 {
            return Err(ModelError("gdn_recurrence_batch: st must be 128".into()));
        }
        let (st_u, kh_u, vh_u, bt_u) = (st as usize, kh as usize, vh as usize, bt as usize);
        if bt == 0 || kh == 0 || vh == 0 {
            return Err(ModelError("gdn_recurrence_batch: empty shape".into()));
        }
        if state.len() < vh_u * st_u * st_u
            || qn.len() < bt_u * kh_u * st_u
            || kn.len() < bt_u * kh_u * st_u
            || g_conv.len() < bt_u * ch_stride as usize
            || (v_off as usize) + vh_u * st_u > ch_stride as usize
            || beta.len() < bt_u * vh_u
            || g.len() < bt_u * vh_u
            || out.len() < bt_u * vh_u * st_u
        {
            return Err(ModelError("gdn_recurrence_batch: bad shapes".into()));
        }
        // Keep in sync with RB in the kernel: one block per (v-head, row
        // partition); state rows are independent across the recurrence.
        let blocks = vh * 8;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut p_qn = qn.cu_deviceptr();
        let mut p_qn_l = qn.len();
        let mut p_kn = kn.cu_deviceptr();
        let mut p_kn_l = kn.len();
        let mut p_g_conv = g_conv.cu_deviceptr();
        let mut p_g_conv_l = g_conv.len();
        let mut p_v_off = v_off;
        let mut p_ch_stride = ch_stride;
        let mut p_beta = beta.cu_deviceptr();
        let mut p_beta_l = beta.len();
        let mut p_g = g.cu_deviceptr();
        let mut p_g_l = g.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_st = st;
        let mut p_kh = kh;
        let mut p_vh = vh;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 20] = [
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_qn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qn_l as *mut usize).cast(),
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kn_l as *mut usize).cast(),
            (&mut p_g_conv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_g_conv_l as *mut usize).cast(),
            (&mut p_v_off as *mut u32).cast(),
            (&mut p_ch_stride as *mut u32).cast(),
            (&mut p_beta as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_beta_l as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_g_l as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_st as *mut u32).cast(),
            (&mut p_kh as *mut u32).cast(),
            (&mut p_vh as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_recurrence_batch, blocks, &mut params)
    }

    /// WY-form GDN prep: one block per (sub-chunk, k-head), C=32, st=128.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_wy_prep_batch(
        &self,
        gpu: &Gpu,
        qn: &DeviceBuffer<f32>,
        kn: &DeviceBuffer<f32>,
        beta: &DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
        gamma: &mut DeviceBuffer<f32>,
        tinv: &mut DeviceBuffer<f32>,
        pmat: &mut DeviceBuffer<f32>,
        bt: u32,
        kh: u32,
        vh: u32,
    ) -> R<()> {
        let (bt_u, kh_u, vh_u) = (bt as usize, kh as usize, vh as usize);
        if bt == 0 || kh == 0 || vh == 0 {
            return Err(ModelError("gdn_wy_prep_batch: empty shape".into()));
        }
        let n_sub = bt_u.div_ceil(32);
        let gamma_n = n_sub * vh_u * 32;
        let mat_n = n_sub * vh_u * 32 * 32;
        if qn.len() < bt_u * kh_u * 128
            || kn.len() < bt_u * kh_u * 128
            || beta.len() < bt_u * vh_u
            || g.len() < bt_u * vh_u
            || gamma.len() < gamma_n
            || tinv.len() < mat_n
            || pmat.len() < mat_n
        {
            return Err(ModelError("gdn_wy_prep_batch: bad shapes".into()));
        }
        let blocks = (n_sub * kh_u) as u32;
        let mut p_qn = qn.cu_deviceptr();
        let mut p_qn_l = qn.len();
        let mut p_kn = kn.cu_deviceptr();
        let mut p_kn_l = kn.len();
        let mut p_beta = beta.cu_deviceptr();
        let mut p_beta_l = beta.len();
        let mut p_g = g.cu_deviceptr();
        let mut p_g_l = g.len();
        let mut p_gamma = gamma.cu_deviceptr();
        let mut p_gamma_l = gamma.len();
        let mut p_tinv = tinv.cu_deviceptr();
        let mut p_tinv_l = tinv.len();
        let mut p_pmat = pmat.cu_deviceptr();
        let mut p_pmat_l = pmat.len();
        let mut p_bt = bt;
        let mut p_kh = kh;
        let mut p_vh = vh;
        let mut params: [*mut c_void; 17] = [
            (&mut p_qn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qn_l as *mut usize).cast(),
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kn_l as *mut usize).cast(),
            (&mut p_beta as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_beta_l as *mut usize).cast(),
            (&mut p_g as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_g_l as *mut usize).cast(),
            (&mut p_gamma as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gamma_l as *mut usize).cast(),
            (&mut p_tinv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tinv_l as *mut usize).cast(),
            (&mut p_pmat as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_pmat_l as *mut usize).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_kh as *mut u32).cast(),
            (&mut p_vh as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_wy_prep_batch, blocks, &mut params[..17])
    }

    /// WY-form GDN scan: one block per (v-head, 16 value rows), C=32, st=128.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_wy_scan_batch(
        &self,
        gpu: &Gpu,
        state: &mut DeviceBuffer<f32>,
        qn: &DeviceBuffer<f32>,
        kn: &DeviceBuffer<f32>,
        g_conv: &DeviceBuffer<f32>,
        beta: &DeviceBuffer<f32>,
        gamma: &DeviceBuffer<f32>,
        tinv: &DeviceBuffer<f32>,
        pmat: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        v_off: u32,
        ch_stride: u32,
        bt: u32,
        kh: u32,
        vh: u32,
    ) -> R<()> {
        let (st_u, bt_u, kh_u, vh_u) = (128usize, bt as usize, kh as usize, vh as usize);
        if bt == 0 || kh == 0 || vh == 0 {
            return Err(ModelError("gdn_wy_scan_batch: empty shape".into()));
        }
        let n_sub = bt_u.div_ceil(32);
        let gamma_n = n_sub * vh_u * 32;
        let mat_n = n_sub * vh_u * 32 * 32;
        if state.len() < vh_u * st_u * st_u
            || qn.len() < bt_u * kh_u * st_u
            || kn.len() < bt_u * kh_u * st_u
            || g_conv.len() < bt_u * ch_stride as usize
            || (v_off as usize) + vh_u * st_u > ch_stride as usize
            || beta.len() < bt_u * vh_u
            || gamma.len() < gamma_n
            || tinv.len() < mat_n
            || pmat.len() < mat_n
            || out.len() < bt_u * vh_u * st_u
        {
            return Err(ModelError("gdn_wy_scan_batch: bad shapes".into()));
        }
        let blocks = (vh_u * 8) as u32;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut p_qn = qn.cu_deviceptr();
        let mut p_qn_l = qn.len();
        let mut p_kn = kn.cu_deviceptr();
        let mut p_kn_l = kn.len();
        let mut p_g_conv = g_conv.cu_deviceptr();
        let mut p_g_conv_l = g_conv.len();
        let mut p_beta = beta.cu_deviceptr();
        let mut p_beta_l = beta.len();
        let mut p_gamma = gamma.cu_deviceptr();
        let mut p_gamma_l = gamma.len();
        let mut p_tinv = tinv.cu_deviceptr();
        let mut p_tinv_l = tinv.len();
        let mut p_pmat = pmat.cu_deviceptr();
        let mut p_pmat_l = pmat.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_v_off = v_off;
        let mut p_ch_stride = ch_stride;
        let mut p_bt = bt;
        let mut p_kh = kh;
        let mut p_vh = vh;
        let mut params: [*mut c_void; 23] = [
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_qn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qn_l as *mut usize).cast(),
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kn_l as *mut usize).cast(),
            (&mut p_g_conv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_g_conv_l as *mut usize).cast(),
            (&mut p_beta as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_beta_l as *mut usize).cast(),
            (&mut p_gamma as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_gamma_l as *mut usize).cast(),
            (&mut p_tinv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tinv_l as *mut usize).cast(),
            (&mut p_pmat as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_pmat_l as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_v_off as *mut u32).cast(),
            (&mut p_ch_stride as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_kh as *mut u32).cast(),
            (&mut p_vh as *mut u32).cast(),
        ];
        self.launch(gpu, &self.gdn_wy_scan_batch, blocks, &mut params[..23])
    }

    /// Batched prefill launcher (`qk_prep_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_prep_batch(
        &self,
        gpu: &Gpu,
        qg: &mut DeviceBuffer<f32>,
        kk: &DeviceBuffer<f32>,
        kn: &mut DeviceBuffer<f32>,
        q_norm: &DeviceBuffer<f32>,
        k_norm: &DeviceBuffer<f32>,
        _pos0: u32,
        state: &DeviceBuffer<u32>,
        theta_scale: f32,
        eps: f32,
        n_rot: u32,
        n_head: u32,
        n_kv: u32,
        bt: u32,
    ) -> R<()> {
        let (nh_u, nkv_u, bt_u) = (n_head as usize, n_kv as usize, bt as usize);
        if bt == 0 || n_head == 0 || n_kv == 0 || n_kv > n_head {
            return Err(ModelError("qk_prep_batch: bad shape".into()));
        }
        if qg.len() < bt_u * nh_u * 512
            || kk.len() < bt_u * nkv_u * 256
            || kn.len() < bt_u * nkv_u * 256
            || q_norm.len() < 256
            || k_norm.len() < 256
        {
            return Err(ModelError("qk_prep_batch: bad shapes".into()));
        }
        let blocks = (bt_u * nh_u) as u32;
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qg_l = qg.len();
        let mut p_kk = kk.cu_deviceptr();
        let mut p_kk_l = kk.len();
        let mut p_kn = kn.cu_deviceptr();
        let mut p_kn_l = kn.len();
        let mut p_q_norm = q_norm.cu_deviceptr();
        let mut p_q_norm_l = q_norm.len();
        let mut p_k_norm = k_norm.cu_deviceptr();
        let mut p_k_norm_l = k_norm.len();
        let mut p_theta_scale = theta_scale;
        let mut p_eps = eps;
        let mut p_n_rot = n_rot;
        let mut p_n_head = n_head;
        let mut p_n_kv = n_kv;
        let mut p_bt = bt;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 18] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qg_l as *mut usize).cast(),
            (&mut p_kk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kk_l as *mut usize).cast(),
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kn_l as *mut usize).cast(),
            (&mut p_q_norm as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_norm_l as *mut usize).cast(),
            (&mut p_k_norm as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_k_norm_l as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_theta_scale as *mut f32).cast(),
            (&mut p_eps as *mut f32).cast(),
            (&mut p_n_rot as *mut u32).cast(),
            (&mut p_n_head as *mut u32).cast(),
            (&mut p_n_kv as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.qk_prep_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`kv_append_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_batch(
        &self,
        gpu: &Gpu,
        kn: &DeviceBuffer<f32>,
        vv: &DeviceBuffer<f32>,
        kv_k: &mut DeviceBuffer<u16>,
        kv_v: &mut DeviceBuffer<u16>,
        pos0: u32,
        state: &DeviceBuffer<u32>,
        ring_mask: u32,
        n_kv: u32,
        head_dim: u32,
        bt: u32,
    ) -> R<()> {
        let per = n_kv as usize * head_dim as usize;
        if bt == 0 || per == 0 || head_dim != 256 {
            return Err(ModelError("kv_append_batch: bad shape".into()));
        }
        let need = (pos0 as usize + bt as usize) * per;
        if kn.len() < bt as usize * per
            || vv.len() < bt as usize * per
            || kv_k.len() < need
            || kv_v.len() < need
        {
            return Err(ModelError("kv_append_batch: bad shapes".into()));
        }
        let blocks = (bt as usize * per).div_ceil(256) as u32;
        let mut p_kn = kn.cu_deviceptr();
        let mut p_kn_l = kn.len();
        let mut p_vv = vv.cu_deviceptr();
        let mut p_vv_l = vv.len();
        let mut p_kv_k = kv_k.cu_deviceptr();
        let mut p_kv_k_l = kv_k.len();
        let mut p_kv_v = kv_v.cu_deviceptr();
        let mut p_kv_v_l = kv_v.len();
        let mut p_n_kv = n_kv;
        let mut p_head_dim = head_dim;
        let mut p_bt = bt;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut p_ring_mask = ring_mask;
        let mut params: [*mut c_void; 14] = [
            (&mut p_kn as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kn_l as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vv_l as *mut usize).cast(),
            (&mut p_kv_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kv_k_l as *mut usize).cast(),
            (&mut p_kv_v as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kv_v_l as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_ring_mask as *mut u32).cast(),
            (&mut p_n_kv as *mut u32).cast(),
            (&mut p_head_dim as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.kv_append_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`attend_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_batch(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        kv_k: &DeviceBuffer<u16>,
        kv_v: &DeviceBuffer<u16>,
        cells: &DeviceBuffer<u32>,
        counts: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
        pos0: u32,
        state: &DeviceBuffer<u32>,
        width: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        bt: u32,
    ) -> R<()> {
        let (nh_u, nkv_u, bt_u, w_u) =
            (n_head as usize, n_kv as usize, bt as usize, width as usize);
        if bt == 0
            || n_head == 0
            || n_kv == 0
            || gqa_group == 0
            || !n_head.is_multiple_of(gqa_group)
        {
            return Err(ModelError("attend_batch: bad shape".into()));
        }
        let need = (pos0 as usize + bt_u) * nkv_u * 256;
        if qg.len() < bt_u * nh_u * 512
            || out.len() < bt_u * nh_u * 256
            || kv_k.len() < need
            || kv_v.len() < need
        {
            return Err(ModelError("attend_batch: bad shapes".into()));
        }
        let nc = cells.len();
        if nc > 0 {
            if w_u == 0 || nc < bt_u * w_u || counts.len() < bt_u {
                return Err(ModelError("attend_batch: bad shapes".into()));
            }
        } else if pos0 as usize + bt_u > 2051 {
            return Err(ModelError(
                "attend_batch: dense cell count exceeds 2051".into(),
            ));
        }
        let blocks = (bt_u * nh_u) as u32;
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qg_l = qg.len();
        let mut p_kv_k = kv_k.cu_deviceptr();
        let mut p_kv_k_l = kv_k.len();
        let mut p_kv_v = kv_v.cu_deviceptr();
        let mut p_kv_v_l = kv_v.len();
        let mut p_cells = cells.cu_deviceptr();
        let mut p_cells_l = cells.len();
        let mut p_counts = counts.cu_deviceptr();
        let mut p_counts_l = counts.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_out_l = out.len();
        let mut p_width = width;
        let mut p_n_head = n_head;
        let mut p_n_kv = n_kv;
        let mut p_gqa_group = gqa_group;
        let mut p_bt = bt;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 19] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qg_l as *mut usize).cast(),
            (&mut p_kv_k as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kv_k_l as *mut usize).cast(),
            (&mut p_kv_v as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kv_v_l as *mut usize).cast(),
            (&mut p_cells as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cells_l as *mut usize).cast(),
            (&mut p_counts as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_counts_l as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_out_l as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_width as *mut u32).cast(),
            (&mut p_n_head as *mut u32).cast(),
            (&mut p_n_kv as *mut u32).cast(),
            (&mut p_gqa_group as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_batch, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_batch_host(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        host_kv: &MappedBytes,
        ring_kv: &DeviceBuffer<u8>,
        stage_kv: &DeviceBuffer<u8>,
        stage_table: &DeviceBuffer<u32>,
        cells: &DeviceBuffer<u32>,
        counts: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
        pos0: u32,
        state: &DeviceBuffer<u32>,
        width: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        bt: u32,
        ring_mask: u32,
        ring_start: u32,
        ring_end: u32,
        format: u32,
    ) -> R<()> {
        const HD: usize = 256;
        let nh = n_head as usize;
        let nkv = n_kv as usize;
        let btu = bt as usize;
        if bt == 0 || nh == 0 || nkv == 0 || gqa_group == 0 || !n_head.is_multiple_of(gqa_group) {
            return Err(ModelError("attend_batch_host: bad shape".into()));
        }
        let elems = nkv * HD;
        let row_bytes = if format == 1 {
            elems * 2 + (elems / 64) * 4
        } else {
            elems * 4
        };
        if qg.len() < btu * nh * 512
            || out.len() < btu * nh * 256
            || host_kv.len() < row_bytes
            || ring_kv.len() < row_bytes
            || (!stage_table.is_empty() && stage_kv.len() < 64 * row_bytes)
        {
            return Err(ModelError("attend_batch_host: bad shapes".into()));
        }
        let nc = cells.len();
        if nc > 0 {
            let wu = width as usize;
            if wu == 0 || nc < btu * wu || counts.len() < btu {
                return Err(ModelError("attend_batch_host: bad cells shape".into()));
            }
        } else if pos0 as usize + btu > 2051 {
            return Err(ModelError("attend_batch_host: dense cells > 2051".into()));
        }
        let blocks = (btu * nh) as u32;
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_sk = stage_kv.cu_deviceptr();
        let mut p_skl = stage_kv.len();
        let mut p_stt = stage_table.cu_deviceptr();
        let mut p_sttl = stage_table.len();
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_cnt = counts.cu_deviceptr();
        let mut p_cntl = counts.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_w = width;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_gqa = gqa_group;
        let mut p_bt = bt;
        let mut p_mask = ring_mask;
        let mut p_rs = ring_start;
        let mut p_re = ring_end;
        let mut p_fmt = format;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 27] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_sk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_skl as *mut usize).cast(),
            (&mut p_stt as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sttl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_cnt as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cntl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_w as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_gqa as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_rs as *mut u32).cast(),
            (&mut p_re as *mut u32).cast(),
            (&mut p_fmt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_batch_host, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_batch_tc(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        dev_k: &DeviceBuffer<u16>,
        dev_v: &DeviceBuffer<u16>,
        cells: &DeviceBuffer<u32>,
        counts: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
        pos0: u32,
        state: &DeviceBuffer<u32>,
        width: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        bt: u32,
    ) -> R<()> {
        let nh = n_head as usize;
        let nkv = n_kv as usize;
        let btu = bt as usize;
        if bt == 0 || nh != 16 || nkv != 2 || gqa_group != 8 {
            return Err(ModelError("attend_batch_tc: unsupported shape".into()));
        }
        if qg.len() < btu * nh * 512 || out.len() < btu * nh * 256 {
            return Err(ModelError("attend_batch_tc: bad shapes".into()));
        }
        let nc = cells.len();
        if nc > 0 {
            let wu = width as usize;
            if wu == 0 || nc < btu * wu || counts.len() < btu {
                return Err(ModelError("attend_batch_tc: bad cells shape".into()));
            }
        } else if pos0 as usize + btu > 2051 {
            return Err(ModelError("attend_batch_tc: dense cells > 2051".into()));
        }
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_dk = dev_k.cu_deviceptr();
        let mut p_dkl = dev_k.len();
        let mut p_dv = dev_v.cu_deviceptr();
        let mut p_dvl = dev_v.len();
        let mut p_h = 0u64;
        let mut p_hl = 0usize;
        let mut p_r = 0u64;
        let mut p_rl = 0usize;
        let mut p_sk = 0u64;
        let mut p_skl = 0usize;
        let mut p_st = 0u64;
        let mut p_stl = 0usize;
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_cnt = counts.cu_deviceptr();
        let mut p_cntl = counts.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_w = width;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_gqa = gqa_group;
        let mut p_bt = bt;
        let mut p_mask = 0u32;
        let mut p_rs = 0u32;
        let mut p_re = 0u32;
        let mut p_fmt = 0u32;
        let mut p_host = 0u32;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 32] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_dk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dkl as *mut usize).cast(),
            (&mut p_dv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dvl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_sk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_skl as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_cnt as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cntl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_w as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_gqa as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_rs as *mut u32).cast(),
            (&mut p_re as *mut u32).cast(),
            (&mut p_fmt as *mut u32).cast(),
            (&mut p_host as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_batch_tc, bt * n_kv, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_batch_host_tc(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        host_kv: &MappedBytes,
        ring_kv: &DeviceBuffer<u8>,
        stage_kv: &DeviceBuffer<u8>,
        stage_table: &DeviceBuffer<u32>,
        cells: &DeviceBuffer<u32>,
        counts: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
        pos0: u32,
        state: &DeviceBuffer<u32>,
        width: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        bt: u32,
        ring_mask: u32,
        ring_start: u32,
        ring_end: u32,
        format: u32,
    ) -> R<()> {
        let nh = n_head as usize;
        let nkv = n_kv as usize;
        let btu = bt as usize;
        if bt == 0 || nh != 16 || nkv != 2 || gqa_group != 8 {
            return Err(ModelError("attend_batch_host_tc: unsupported shape".into()));
        }
        let elems = nkv * 256;
        let row_bytes = if format == 1 {
            elems * 2 + (elems / 64) * 4
        } else {
            elems * 4
        };
        if qg.len() < btu * nh * 512
            || out.len() < btu * nh * 256
            || host_kv.len() < row_bytes
            || ring_kv.len() < row_bytes
            || (!stage_table.is_empty() && stage_kv.len() < 64 * row_bytes)
        {
            return Err(ModelError("attend_batch_host_tc: bad shapes".into()));
        }
        let nc = cells.len();
        if nc > 0 {
            let wu = width as usize;
            if wu == 0 || nc < btu * wu || counts.len() < btu {
                return Err(ModelError("attend_batch_host_tc: bad cells shape".into()));
            }
        } else if pos0 as usize + btu > 2051 {
            return Err(ModelError(
                "attend_batch_host_tc: dense cells > 2051".into(),
            ));
        }
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_dk = 0u64;
        let mut p_dkl = 0usize;
        let mut p_dv = 0u64;
        let mut p_dvl = 0usize;
        let mut p_h = host_kv.dev_ptr();
        let mut p_hl = host_kv.len();
        let mut p_r = ring_kv.cu_deviceptr();
        let mut p_rl = ring_kv.len();
        let mut p_sk = stage_kv.cu_deviceptr();
        let mut p_skl = stage_kv.len();
        let mut p_st = stage_table.cu_deviceptr();
        let mut p_stl = stage_table.len();
        let mut p_c = cells.cu_deviceptr();
        let mut p_cl = cells.len();
        let mut p_cnt = counts.cu_deviceptr();
        let mut p_cntl = counts.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut p_w = width;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_gqa = gqa_group;
        let mut p_bt = bt;
        let mut p_mask = ring_mask;
        let mut p_rs = ring_start;
        let mut p_re = ring_end;
        let mut p_fmt = format;
        let mut p_host = 1u32;
        let mut params: [*mut c_void; 32] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_dk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dkl as *mut usize).cast(),
            (&mut p_dv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dvl as *mut usize).cast(),
            (&mut p_h as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_hl as *mut usize).cast(),
            (&mut p_r as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_rl as *mut usize).cast(),
            (&mut p_sk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_skl as *mut usize).cast(),
            (&mut p_st as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stl as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_cnt as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cntl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_w as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_gqa as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_rs as *mut u32).cast(),
            (&mut p_re as *mut u32).cast(),
            (&mut p_fmt as *mut u32).cast(),
            (&mut p_host as *mut u32).cast(),
        ];
        self.launch(gpu, &self.attend_batch_tc, bt * n_kv, &mut params)
    }

    /// Batched prefill launcher (`rope_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_batch(
        &self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        head_dim: u32,
        n_rot: u32,
        _pos0: u32,
        state: &DeviceBuffer<u32>,
        heads_per_token: u32,
        theta_scale: f32,
        bt: u32,
    ) -> R<()> {
        let (hp_u, bt_u) = (heads_per_token as usize, bt as usize);
        if bt == 0 || heads_per_token == 0 {
            return Err(ModelError("rope_batch: empty shape".into()));
        }
        if x.len() < bt_u * hp_u * head_dim as usize {
            return Err(ModelError("rope_batch: bad shapes".into()));
        }
        let blocks = (bt_u * hp_u).div_ceil(256) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_head_dim = head_dim;
        let mut p_n_rot = n_rot;
        let mut p_heads_per_token = heads_per_token;
        let mut p_theta_scale = theta_scale;
        let mut p_bt = bt;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut params: [*mut c_void; 9] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_head_dim as *mut u32).cast(),
            (&mut p_n_rot as *mut u32).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_heads_per_token as *mut u32).cast(),
            (&mut p_theta_scale as *mut f32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.rope_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`moe_router_topk_batch`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_topk_batch(
        &self,
        gpu: &Gpu,
        logits: &DeviceBuffer<f32>,
        sel: &mut DeviceBuffer<u32>,
        weights: &mut DeviceBuffer<f32>,
        n: u32,
        k: u32,
        bt: u32,
    ) -> R<()> {
        if bt == 0 || n == 0 || n > 256 || k == 0 {
            return Err(ModelError("moe_router_topk_batch: bad shape".into()));
        }
        let (n_u, k_u, bt_u) = (n as usize, k as usize, bt as usize);
        if logits.len() < bt_u * n_u || sel.len() < bt_u * k_u || weights.len() < bt_u * k_u {
            return Err(ModelError("moe_router_topk_batch: bad shapes".into()));
        }
        let blocks = bt;
        let mut p_logits = logits.cu_deviceptr();
        let mut p_logits_l = logits.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_weights = weights.cu_deviceptr();
        let mut p_weights_l = weights.len();
        let mut p_n = n;
        let mut p_k = k;
        let mut p_bt = bt;
        let mut params: [*mut c_void; 9] = [
            (&mut p_logits as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_logits_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_weights as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_weights_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_k as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_router_topk_batch, blocks, &mut params)
    }

    /// Batched router top-k with async log publication (verify windows).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_topk_batch_pub(
        &self,
        gpu: &Gpu,
        logits: &DeviceBuffer<f32>,
        sel: &mut DeviceBuffer<u32>,
        weights: &mut DeviceBuffer<f32>,
        doorbell: &DeviceBuffer<u32>,
        masks: &mut DeviceBuffer<u32>,
        log_all: (u64, usize),
        n: u32,
        k: u32,
        bt: u32,
        entry_base: u32,
        model_layer: u32,
    ) -> R<()> {
        if bt == 0 || n == 0 || n > 256 || k == 0 || k > 16 {
            return Err(ModelError("moe_router_topk_batch_pub: bad shape".into()));
        }
        let (n_u, k_u, bt_u) = (n as usize, k as usize, bt as usize);
        if logits.len() < bt_u * n_u
            || sel.len() < bt_u * k_u
            || weights.len() < bt_u * k_u
            || masks.len() < bt_u
            || doorbell.len() < n_u
        {
            return Err(ModelError("moe_router_topk_batch_pub: bad shapes".into()));
        }
        let blocks = bt;
        let mut p_logits = logits.cu_deviceptr();
        let mut p_logits_l = logits.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_weights = weights.cu_deviceptr();
        let mut p_weights_l = weights.len();
        let mut p_doorbell = doorbell.cu_deviceptr();
        let mut p_doorbell_l = doorbell.len();
        let mut p_masks = masks.cu_deviceptr();
        let mut p_masks_l = masks.len();
        let mut p_log = log_all.0;
        let mut p_log_l = log_all.1;
        let mut p_n = n;
        let mut p_k = k;
        let mut p_bt = bt;
        let mut p_entry_base = entry_base;
        let mut p_layer = model_layer;
        let mut params: [*mut c_void; 17] = [
            (&mut p_logits as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_logits_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_weights as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_weights_l as *mut usize).cast(),
            (&mut p_doorbell as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_doorbell_l as *mut usize).cast(),
            (&mut p_masks as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_masks_l as *mut usize).cast(),
            (&mut p_log as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_log_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_k as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_entry_base as *mut u32).cast(),
            (&mut p_layer as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_router_topk_batch_pub, blocks, &mut params)
    }

    /// Publish a layer's batch of routing log entries.
    pub fn moe_publish_batch(
        &self,
        gpu: &Gpu,
        head: (u64, usize),
        state: &DeviceBuffer<u32>,
        offset: u32,
    ) -> R<()> {
        let mut p_head = head.0;
        let mut p_head_l = head.1;
        let mut p_state = state.cu_deviceptr();
        let mut p_state_l = state.len();
        let mut p_offset = offset;
        let mut params: [*mut c_void; 5] = [
            (&mut p_head as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_head_l as *mut usize).cast(),
            (&mut p_state as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_state_l as *mut usize).cast(),
            (&mut p_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_publish_batch, 1, &mut params)
    }

    /// Wait for all experts selected by a layer's batch of tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_wait_batch(
        &self,
        gpu: &Gpu,
        doorbell: &DeviceBuffer<u32>,
        masks: &DeviceBuffer<u32>,
        sel: &DeviceBuffer<u32>,
        stop: (u64, usize),
        status: &mut DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        bt: u32,
        k: u32,
        timeout_us: u32,
    ) -> R<()> {
        if bt == 0 || k == 0 || status.len() < layer as usize + 1 {
            return Err(ModelError("moe_wait_batch: bad shape".into()));
        }
        if masks.len() < bt as usize || sel.len() < bt as usize * k as usize {
            return Err(ModelError("moe_wait_batch: bad shapes".into()));
        }
        let mut p_d = doorbell.cu_deviceptr();
        let mut p_dl = doorbell.len();
        let mut p_m = masks.cu_deviceptr();
        let mut p_ml = masks.len();
        let mut p_s = sel.cu_deviceptr();
        let mut p_sl = sel.len();
        let mut p_stop = stop.0;
        let mut p_stop_l = stop.1;
        let mut p_status = status.cu_deviceptr();
        let mut p_status_l = status.len();
        let mut p_layer = layer;
        let mut p_ne = n_expert;
        let mut p_bt = bt;
        let mut p_k = k;
        let mut p_timeout = timeout_us;
        let mut params: [*mut c_void; 15] = [
            (&mut p_d as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_dl as *mut usize).cast(),
            (&mut p_m as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ml as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_stop as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_stop_l as *mut usize).cast(),
            (&mut p_status as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_status_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_ne as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_k as *mut u32).cast(),
            (&mut p_timeout as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_wait_batch, 1, &mut params)
    }

    /// Persistent grouped gate+up+silu for async verify windows.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_grouped(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        x: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        tile_stride: u32,
        dtype: u32,
    ) -> R<()> {
        if n_tiles == 0 || tile_stride == 0 || n_tiles > 72 || tile_stride > n_tiles {
            return Err(ModelError("moe_gateup_grouped: bad shape".into()));
        }
        if table.len() < (layer as usize + 1) * n_expert as usize * 3
            || tiles.len() < n_tiles as usize * 4
        {
            return Err(ModelError("moe_gateup_grouped: bad shapes".into()));
        }
        let blocks = tile_stride * 64;
        let mut p_t = table.cu_deviceptr();
        let mut p_tl = table.len();
        let mut p_s = sel.cu_deviceptr();
        let mut p_sl = sel.len();
        let mut p_l = layer;
        let mut p_ne = n_expert;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_a = act.cu_deviceptr();
        let mut p_al = act.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_nt = n_tiles;
        let mut p_ts = tile_stride;
        let mut p_dt = dtype;
        let mut params: [*mut c_void; 15] = [
            (&mut p_t as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tl as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_l as *mut u32).cast(),
            (&mut p_ne as *mut u32).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_a as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_al as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_ts as *mut u32).cast(),
            (&mut p_dt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_grouped, blocks, &mut params)
    }

    /// Persistent grouped down projection for async verify windows.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_grouped(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        act: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        tile_stride: u32,
        dtype: u32,
    ) -> R<()> {
        if n_tiles == 0 || tile_stride == 0 || n_tiles > 72 || tile_stride > n_tiles {
            return Err(ModelError("moe_down_grouped: bad shape".into()));
        }
        if table.len() < (layer as usize + 1) * n_expert as usize * 3
            || tiles.len() < n_tiles as usize * 4
        {
            return Err(ModelError("moe_down_grouped: bad shapes".into()));
        }
        let blocks = tile_stride * 256;
        let mut p_t = table.cu_deviceptr();
        let mut p_tl = table.len();
        let mut p_s = sel.cu_deviceptr();
        let mut p_sl = sel.len();
        let mut p_l = layer;
        let mut p_ne = n_expert;
        let mut p_a = act.cu_deviceptr();
        let mut p_al = act.len();
        let mut p_c = contribs.cu_deviceptr();
        let mut p_cl = contribs.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_nt = n_tiles;
        let mut p_ts = tile_stride;
        let mut p_dt = dtype;
        let mut params: [*mut c_void; 15] = [
            (&mut p_t as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tl as *mut usize).cast(),
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_l as *mut u32).cast(),
            (&mut p_ne as *mut u32).cast(),
            (&mut p_a as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_al as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cl as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_ts as *mut u32).cast(),
            (&mut p_dt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_down_grouped, blocks, &mut params)
    }

    /// Build grouped MoE tiles on device (async verify windows).
    pub fn moe_make_tiles(
        &self,
        gpu: &Gpu,
        sel: &DeviceBuffer<u32>,
        tiles: &mut DeviceBuffer<u32>,
        n_entries: u32,
        max_tiles: u32,
    ) -> R<()> {
        if n_entries == 0 || n_entries > 72 || max_tiles == 0 || max_tiles > 72 {
            return Err(ModelError("moe_make_tiles: bad shape".into()));
        }
        if sel.len() < n_entries as usize || tiles.len() < max_tiles as usize * 4 {
            return Err(ModelError("moe_make_tiles: bad shapes".into()));
        }
        let mut p_s = sel.cu_deviceptr();
        let mut p_sl = sel.len();
        let mut p_t = tiles.cu_deviceptr();
        let mut p_tl = tiles.len();
        let mut p_e = n_entries;
        let mut p_m = max_tiles;
        let mut params: [*mut c_void; 6] = [
            (&mut p_s as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sl as *mut usize).cast(),
            (&mut p_t as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tl as *mut usize).cast(),
            (&mut p_e as *mut u32).cast(),
            (&mut p_m as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_make_tiles, 1, &mut params)
    }

    /// Batched Q8_0 gemm: `out[t*rows + r] = dot(w[r], x[t])`. Dispatches to
    /// the BF16 tensor-core kernel for large shapes (`bt >= 32`, `rows >= 64`)
    /// and to the bit-exact scalar kernel otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemm(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        self.q8_gemm_dispatch(gpu, w.cu_deviceptr(), w.len(), x, out, nb, rows, bt)
    }

    /// Pointer-based `q8_gemm` for slices of a larger resident buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemm_ptr(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        self.q8_gemm_dispatch(gpu, w, w_len, x, out, nb, rows, bt)
    }

    /// Explicit scalar Q8_0 gemm path (bit-exact per token, used by tests and
    /// for small shapes).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemm_scalar(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        let (rows_u, nb_u, bt_u) = q8_gemm_check(w.len(), x.len(), out.len(), nb, rows, bt)?;
        self.q8_gemm_scalar_launch(gpu, w.cu_deviceptr(), w.len(), x, out, rows_u, nb_u, bt_u)
    }

    /// Explicit BF16 tensor-core Q8_0 gemm path.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemm_tc(
        &self,
        gpu: &Gpu,
        w: &DeviceBuffer<u8>,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        let (rows_u, nb_u, bt_u) = q8_gemm_check(w.len(), x.len(), out.len(), nb, rows, bt)?;
        self.q8_gemm_tc_launch(gpu, w.cu_deviceptr(), w.len(), x, out, rows_u, nb_u, bt_u)
    }

    #[allow(clippy::too_many_arguments)]
    fn q8_gemm_dispatch(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        let (rows_u, nb_u, bt_u) = q8_gemm_check(w_len, x.len(), out.len(), nb, rows, bt)?;
        let tc_blocks = bt_u.div_ceil(64) * rows_u.div_ceil(128);
        // Tensor cores need enough M x N tiles to fill the card; below this
        // or on the small-row projections (e.g. HC down 256x8192, k/v 512x2048)
        // the scalar warp kernel is faster (measured on both cards).
        if rows_u >= 1024 && bt_u >= 32 && tc_blocks >= 64 {
            self.q8_gemm_tc_launch(gpu, w, w_len, x, out, rows_u, nb_u, bt_u)
        } else {
            self.q8_gemm_scalar_launch(gpu, w, w_len, x, out, rows_u, nb_u, bt_u)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn q8_gemm_scalar_launch(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        rows_u: usize,
        nb_u: usize,
        bt_u: usize,
    ) -> R<()> {
        let nb = nb_u as u32;
        let rows = rows_u as u32;
        let bt = bt_u as u32;
        let seg = q8_seg(rows_u, nb_u) as u32;
        let ntiles = bt_u.div_ceil(8);
        let blocks = (rows_u * ntiles).div_ceil(8 / seg as usize) as u32;
        let mut p_w = w;
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_nb = nb;
        let mut p_rows = rows;
        let mut p_bt = bt;
        let mut p_seg = seg;
        let mut params: [*mut c_void; 10] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_rows as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_seg as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_gemm, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    fn q8_gemm_tc_launch(
        &self,
        gpu: &Gpu,
        w: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        rows_u: usize,
        nb_u: usize,
        bt_u: usize,
    ) -> R<()> {
        let blocks = (bt_u.div_ceil(64) * rows_u.div_ceil(128)) as u32;
        let mut p_w = w;
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_nb = nb_u as u32;
        let mut p_rows = rows_u as u32;
        let mut p_bt = bt_u as u32;
        let mut params: [*mut c_void; 9] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_rows as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_gemm_tc, blocks, &mut params)
    }

    /// Dequantize Q8_0 weights into packed BF16 pairs in `out` (u32 words).
    pub fn q8_dequant_bf16(
        &self,
        gpu: &Gpu,
        w_ptr: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        nb: u32,
        rows: u32,
        out: &mut DeviceBuffer<u32>,
    ) -> R<()> {
        let nbu = nb as usize;
        let ru = rows as usize;
        let need_u32 = ru * nbu * 16;
        if nb == 0 || rows == 0 || w_len < ru * nbu * 34 || out.len() < need_u32 {
            return Err(ModelError("q8_dequant_bf16: bad shapes".into()));
        }
        let blocks = need_u32.div_ceil(256) as u32;
        let mut p_w = w_ptr;
        let mut p_wl = w_len;
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_nb = nb;
        let mut p_r = rows;
        let mut params: [*mut c_void; 6] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_dequant_bf16, blocks, &mut params)
    }

    /// Convert `x` (row-major f32) into packed BF16 pairs at `out_ptr`.
    pub fn f32_to_bf16_raw(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        out_ptr: cuda_core::sys::CUdeviceptr,
        out_cap_u32: usize,
        pairs: u32,
    ) -> R<()> {
        let n = pairs as usize;
        if x.len() < 2 * n || out_cap_u32 < n {
            return Err(ModelError("f32_to_bf16_raw: bad shapes".into()));
        }
        let blocks = pairs.div_ceil(BLOCK);
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_o = out_ptr;
        let mut p_ol = out_cap_u32;
        let mut p_n = pairs;
        let mut params: [*mut c_void; 5] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        self.launch(gpu, &self.f32_to_bf16, blocks, &mut params)
    }

    /// Raw-pointer variant of `q8_dequant_bf16` (out is a u32-capacity view of
    /// an existing f32 scratch buffer).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_dequant_bf16_raw(
        &self,
        gpu: &Gpu,
        w_ptr: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        nb: u32,
        rows: u32,
        out_ptr: cuda_core::sys::CUdeviceptr,
        out_cap_u32: usize,
    ) -> R<()> {
        let nbu = nb as usize;
        let ru = rows as usize;
        let need_u32 = ru * nbu * 16;
        if nb == 0 || rows == 0 || w_len < ru * nbu * 34 || out_cap_u32 < need_u32 {
            return Err(ModelError("q8_dequant_bf16_raw: bad shapes".into()));
        }
        let blocks = need_u32.div_ceil(256) as u32;
        let mut p_w = w_ptr;
        let mut p_wl = w_len;
        let mut p_o = out_ptr;
        let mut p_ol = out_cap_u32;
        let mut p_nb = nb;
        let mut p_r = rows;
        let mut params: [*mut c_void; 6] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_dequant_bf16, blocks, &mut params)
    }

    /// BF16-weight TC GEMM from a raw device pointer (used after in-place
    /// Q8_0 -> BF16 dequantization).
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_tc_ptr(
        &self,
        gpu: &Gpu,
        w_ptr: cuda_core::sys::CUdeviceptr,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        n_in: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        if bt == 0 || rows == 0 || n_in == 0 || !n_in.is_multiple_of(32) {
            return Err(ModelError("bf16_gemm_tc_ptr: bad shape".into()));
        }
        let (rows_u, n_u, bt_u) = (rows as usize, n_in as usize, bt as usize);
        if w_len < rows_u * n_u * 2 || x.len() < bt_u * n_u || out.len() < bt_u * rows_u {
            return Err(ModelError("bf16_gemm_tc_ptr: bad shapes".into()));
        }
        let blocks = (bt_u.div_ceil(64) * rows_u.div_ceil(64)) as u32;
        let mut p_w = w_ptr;
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_n = n_in;
        let mut p_r = rows;
        let mut p_bt = bt;
        let mut p_split = 0u32;
        let mut params: [*mut c_void; 10] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_split as *mut u32).cast(),
        ];
        self.launch(gpu, &self.bf16_gemm_tc, blocks, &mut params)
    }

    /// Batched prefill launcher (`moe_gateup_silu_q4k_batch`), 4-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_q4k_batch(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        x: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_gateup_silu_q4k_batch: bad shape".into()));
        }
        if x.len() < bt as usize * 2048
            || act.len() < bt as usize * 8 * 512
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 4
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_q4k_batch: bad shapes".into()));
        }
        let blocks = n_tiles * 64;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 14] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_q4k_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`moe_gateup_silu_iq4xs_batch`), 4-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_iq4xs_batch(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        x: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_gateup_silu_iq4xs_batch: bad shape".into()));
        }
        if x.len() < bt as usize * 2048
            || act.len() < bt as usize * 8 * 512
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 4
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_iq4xs_batch: bad shapes".into()));
        }
        let blocks = n_tiles * 64;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 14] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_iq4xs_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`moe_gateup_silu_q5k_batch`), 4-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_q5k_batch(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        x: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_gateup_silu_q5k_batch: bad shape".into()));
        }
        if x.len() < bt as usize * 2048
            || act.len() < bt as usize * 8 * 512
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 4
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_q5k_batch: bad shapes".into()));
        }
        let blocks = n_tiles * 64;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 14] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_q5k_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`moe_down_q5k_batch`), 4-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_q5k_batch(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        act: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_down_q5k_batch: bad shape".into()));
        }
        if act.len() < bt as usize * 8 * 512
            || contribs.len() < bt as usize * 8 * 2048
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 4
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_down_q5k_batch: bad shapes".into()));
        }
        let blocks = n_tiles * 256;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_contribs = contribs.cu_deviceptr();
        let mut p_contribs_l = contribs.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 14] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_contribs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_contribs_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_down_q5k_batch, blocks, &mut params)
    }

    /// Batched prefill launcher (`moe_down_q6k_batch`), 4-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_q6k_batch(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        act: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_down_q6k_batch: bad shape".into()));
        }
        if act.len() < bt as usize * 8 * 512
            || contribs.len() < bt as usize * 8 * 2048
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 4
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_down_q6k_batch: bad shapes".into()));
        }
        let blocks = n_tiles * 256;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_contribs = contribs.cu_deviceptr();
        let mut p_contribs_l = contribs.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 14] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_contribs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_contribs_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_down_q6k_batch, blocks, &mut params)
    }

    /// Batched int8 tensor-core gate+up+SwiGLU launcher (`moe_gateup_silu_iq4xs_tc`), 16-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_iq4xs_tc(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_gateup_silu_iq4xs_tc: bad shape".into()));
        }
        if q.len() < bt as usize * 512
            || qsc.len() < bt as usize * 64
            || qsum.len() < bt as usize * 64
            || act.len() < bt as usize * 8 * 512
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 16
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_iq4xs_tc: bad shapes".into()));
        }
        let blocks = n_tiles * 8;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 18] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_iq4xs_tc, blocks, &mut params)
    }

    /// Batched int8 tensor-core gate+up+SwiGLU launcher (`moe_gateup_silu_q4k_tc`), 16-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_q4k_tc(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_gateup_silu_q4k_tc: bad shape".into()));
        }
        if q.len() < bt as usize * 512
            || qsc.len() < bt as usize * 64
            || qsum.len() < bt as usize * 64
            || act.len() < bt as usize * 8 * 512
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 16
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_q4k_tc: bad shapes".into()));
        }
        let blocks = n_tiles * 8;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 18] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_q4k_tc, blocks, &mut params)
    }

    /// Batched int8 tensor-core gate+up+SwiGLU launcher (`moe_gateup_silu_q5k_tc`), 16-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_q5k_tc(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_gateup_silu_q5k_tc: bad shape".into()));
        }
        if q.len() < bt as usize * 512
            || qsc.len() < bt as usize * 64
            || qsum.len() < bt as usize * 64
            || act.len() < bt as usize * 8 * 512
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 16
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_q5k_tc: bad shapes".into()));
        }
        let blocks = n_tiles * 8;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 18] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_gateup_silu_q5k_tc, blocks, &mut params)
    }

    /// Batched int8 tensor-core down launcher (`moe_down_q5k_tc`), 16-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_q5k_tc(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_down_q5k_tc: bad shape".into()));
        }
        if q.len() < bt as usize * 1024
            || qsc.len() < bt as usize * 128
            || qsum.len() < bt as usize * 128
            || contribs.len() < bt as usize * 8 * 2048
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 16
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_down_q5k_tc: bad shapes".into()));
        }
        let blocks = n_tiles * 32;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_contribs = contribs.cu_deviceptr();
        let mut p_contribs_l = contribs.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 18] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_contribs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_contribs_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_down_q5k_tc, blocks, &mut params)
    }

    /// Batched int8 tensor-core down launcher (`moe_down_q6k_tc`), 16-token tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_q6k_tc(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_down_q6k_tc: bad shape".into()));
        }
        if q.len() < bt as usize * 1024
            || qsc.len() < bt as usize * 128
            || qsum.len() < bt as usize * 128
            || contribs.len() < bt as usize * 8 * 2048
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * 16
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_down_q6k_tc: bad shapes".into()));
        }
        let blocks = n_tiles * 32;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_contribs = contribs.cu_deviceptr();
        let mut p_contribs_l = contribs.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut params: [*mut c_void; 18] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_contribs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_contribs_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_down_q6k_tc, blocks, &mut params)
    }

    /// Dequantize packed int8 dense weights into row-major BF16 pairs in a raw
    /// scratch view (capacity in u32 elements).
    #[allow(clippy::too_many_arguments)]
    pub fn packed_dequant_bf16_raw(
        &self,
        gpu: &Gpu,
        q: &DeviceBuffer<u8>,
        ws: &DeviceBuffer<u16>,
        out_ptr: cuda_core::sys::CUdeviceptr,
        out_cap_u32: usize,
        nb: u32,
        rows: u32,
        kpad: u32,
        row_off: u32,
    ) -> R<()> {
        let (nbu, ru) = (nb as usize, rows as usize);
        let need_u32 = ru * nbu * 16;
        if nb == 0
            || rows == 0
            || !row_off.is_multiple_of(16)
            || q.len() < (row_off as usize / 16 + ru.div_ceil(16)) * nbu * 512
            || ws.len() < (ru + row_off as usize) * nbu
            || out_cap_u32 < need_u32
            || kpad < nb * 32
        {
            return Err(ModelError("packed_dequant_bf16_raw: bad shapes".into()));
        }
        let blocks = (ru.div_ceil(16) * nbu).div_ceil(8) as u32;
        let mut p_q = q.cu_deviceptr();
        let mut p_ql = q.len();
        let mut p_ws = ws.cu_deviceptr();
        let mut p_wsl = ws.len();
        let mut p_o = out_ptr;
        let mut p_ol = out_cap_u32;
        let mut p_nb = nb;
        let mut p_r = rows;
        let mut p_kp = kpad;
        let mut p_ro = row_off;
        let mut params: [*mut c_void; 10] = [
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_ws as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wsl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_kp as *mut u32).cast(),
            (&mut p_ro as *mut u32).cast(),
        ];
        self.launch(gpu, &self.packed_dequant_bf16, blocks, &mut params)
    }

    /// Quantize `n_rows` activation rows into packed int8 words and block scales.
    pub fn quant_act_s8(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        q: &mut DeviceBuffer<u32>,
        xs: &mut DeviceBuffer<f32>,
        n_rows: u32,
        nb: u32,
    ) -> R<()> {
        if n_rows == 0 || nb == 0 {
            return Ok(());
        }
        let blocks_n = n_rows as usize * nb as usize;
        if x.len() < blocks_n * 32 || q.len() < blocks_n * 8 || xs.len() < blocks_n {
            return Err(ModelError("quant_act_s8: bad shapes".into()));
        }
        let blocks = blocks_n.div_ceil(8) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_q = q.cu_deviceptr();
        let mut p_ql = q.len();
        let mut p_xs = xs.cu_deviceptr();
        let mut p_xsl = xs.len();
        let mut p_nr = n_rows;
        let mut p_nb = nb;
        let mut params: [*mut c_void; 8] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_xs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xsl as *mut usize).cast(),
            (&mut p_nr as *mut u32).cast(),
            (&mut p_nb as *mut u32).cast(),
        ];
        self.launch(gpu, &self.quant_act_s8, blocks, &mut params)
    }

    /// Choose split-K segments for `s8_gemm_small` from the row block count.
    pub fn s8_seg(rows: usize, nb: usize) -> u32 {
        const TARGET: usize = 64;
        let rblocks = rows.div_ceil(128).max(1);
        let seg = TARGET.div_ceil(rblocks);
        seg.clamp(1, 64).min(nb.max(1)) as u32
    }

    /// Single-token packed-int8 GEMV over the packed fragment layout.
    #[allow(clippy::too_many_arguments)]
    pub fn s8_gemv(
        &self,
        gpu: &Gpu,
        q: &DeviceBuffer<u8>,
        ws: &DeviceBuffer<u16>,
        row_off: usize,
        xq: &DeviceBuffer<u32>,
        xs: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        rows: u32,
    ) -> R<()> {
        let (ru, nbu) = (rows as usize, nb as usize);
        if rows == 0 || nb == 0 || !row_off.is_multiple_of(16) {
            return Err(ModelError("s8_gemv: bad shape".into()));
        }
        let qoff = (row_off / 16) * nbu * 512;
        let wsoff = row_off * nbu;
        if q.len() < qoff + ru.div_ceil(16) * nbu * 512
            || ws.len() < wsoff + ru * nbu
            || xq.len() < nbu * 8
            || xs.len() < nbu
            || out.len() < ru
        {
            return Err(ModelError("s8_gemv: bad buffer sizes".into()));
        }
        let blocks = ru.div_ceil(16) as u32;
        let mut p_q = q.cu_deviceptr() + qoff as u64;
        let mut p_ql = q.len() - qoff;
        let mut p_ws = ws.cu_deviceptr() + (wsoff * 2) as u64;
        let mut p_wsl = ws.len() - wsoff;
        let mut p_xq = xq.cu_deviceptr();
        let mut p_xql = xq.len();
        let mut p_xs = xs.cu_deviceptr();
        let mut p_xsl = xs.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_nb = nb;
        let mut p_r = rows;
        let mut params: [*mut c_void; 12] = [
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_ws as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wsl as *mut usize).cast(),
            (&mut p_xq as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xql as *mut usize).cast(),
            (&mut p_xs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xsl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
        ];
        self.launch(gpu, &self.s8_gemv, blocks, &mut params)
    }

    /// Packed-int8 small-batch GEMM with adaptive split-K. `part` must hold
    /// `s8_seg(rows, nb) * bt * rows` floats; unused when seg == 1.
    #[allow(clippy::too_many_arguments)]
    pub fn s8_gemm_small(
        &self,
        gpu: &Gpu,
        q: &DeviceBuffer<u8>,
        ws: &DeviceBuffer<u16>,
        row_off: usize,
        xq: &DeviceBuffer<u32>,
        xs: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        part: &mut DeviceBuffer<f32>,
        kpad: u32,
        nb: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        let (ru, bu, nbu) = (rows as usize, bt as usize, nb as usize);
        let kpu = kpad as usize;
        if rows == 0 || bt == 0 || nb == 0 || !kpad.is_multiple_of(64) {
            return Err(ModelError("s8_gemm_small: bad shape".into()));
        }
        if !row_off.is_multiple_of(16)
            || q.len() < (row_off / 16 + ru.div_ceil(16)) * nbu * 512
            || ws.len() < (row_off + ru) * nbu
            || xq.len() < bu * nbu * 8
            || xs.len() < bu * nbu
            || out.len() < bu * ru
        {
            return Err(ModelError("s8_gemm_small: bad buffer sizes".into()));
        }
        let seg = Self::s8_seg(ru, nbu);
        let need_part = if seg > 1 {
            seg as usize * bu * ru
        } else {
            bu * ru
        };
        if seg > 1 && part.len() < need_part {
            return Err(ModelError("s8_gemm_small: partial buffer too small".into()));
        }
        let rblocks = ru.div_ceil(128);
        let ntiles = bu.div_ceil(8);
        let blocks = (rblocks * ntiles * seg as usize) as u32;
        let qoff = (row_off / 16) * nbu * 512;
        let wsoff = row_off * nbu;
        if qoff >= q.len() || wsoff >= ws.len() {
            return Err(ModelError("s8_gemm_small: bad row offset".into()));
        }
        let _ = kpu;
        let (p_out, p_out_l) = if seg > 1 {
            (part.cu_deviceptr(), part.len())
        } else {
            (out.cu_deviceptr(), out.len())
        };
        let mut p_q = q.cu_deviceptr() + qoff as u64;
        let mut p_ql = q.len() - qoff;
        let mut p_ws = ws.cu_deviceptr() + (wsoff * 2) as u64;
        let mut p_wsl = ws.len() - wsoff;
        let mut p_xq = xq.cu_deviceptr();
        let mut p_xql = xq.len();
        let mut p_xs = xs.cu_deviceptr();
        let mut p_xsl = xs.len();
        let mut p_o = p_out;
        let mut p_ol = p_out_l;
        let mut p_kp = kpad;
        let mut p_nb = nb;
        let mut p_r = rows;
        let mut p_bt = bt;
        let mut p_seg = seg;
        let mut params: [*mut c_void; 15] = [
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ql as *mut usize).cast(),
            (&mut p_ws as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wsl as *mut usize).cast(),
            (&mut p_xq as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xql as *mut usize).cast(),
            (&mut p_xs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xsl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_kp as *mut u32).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_r as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_seg as *mut u32).cast(),
        ];
        self.launch(gpu, &self.s8_gemm_small, blocks, &mut params)?;
        if seg > 1 {
            let reduce_blocks = (ru * bu).div_ceil(BLOCK as usize) as u32;
            let mut p_p = part.cu_deviceptr();
            let mut p_pl = part.len();
            let mut p_o2 = out.cu_deviceptr();
            let mut p_o2l = out.len();
            let mut p_r2 = rows;
            let mut p_bt2 = bt;
            let mut p_seg2 = seg;
            let mut rparams: [*mut c_void; 7] = [
                (&mut p_p as *mut cuda_core::sys::CUdeviceptr).cast(),
                (&mut p_pl as *mut usize).cast(),
                (&mut p_o2 as *mut cuda_core::sys::CUdeviceptr).cast(),
                (&mut p_o2l as *mut usize).cast(),
                (&mut p_r2 as *mut u32).cast(),
                (&mut p_bt2 as *mut u32).cast(),
                (&mut p_seg2 as *mut u32).cast(),
            ];
            self.launch(gpu, &self.s8_gemm_reduce, reduce_blocks, &mut rparams)?;
        }
        Ok(())
    }

    /// Two-segment packed-int8 GEMM sharing one quantized activation. Each
    /// segment may use the same packed matrix (contiguous slices) or a second
    /// matrix with identical K/nb; partials are reduced deterministically.
    #[allow(clippy::too_many_arguments)]
    pub fn s8_gemm_small2(
        &self,
        gpu: &Gpu,
        q1: &DeviceBuffer<u8>,
        ws1: &DeviceBuffer<u16>,
        row_off1: usize,
        q2: &DeviceBuffer<u8>,
        ws2: &DeviceBuffer<u16>,
        row_off2: usize,
        xq: &DeviceBuffer<u32>,
        xs: &DeviceBuffer<f32>,
        out1: &mut DeviceBuffer<f32>,
        rows1: u32,
        out2: &mut DeviceBuffer<f32>,
        rows2: u32,
        part: &mut DeviceBuffer<f32>,
        nb: u32,
        bt: u32,
    ) -> R<()> {
        let (r1u, r2u, bu, nbu) = (rows1 as usize, rows2 as usize, bt as usize, nb as usize);
        if rows1 == 0 || rows2 == 0 || bt == 0 || nb == 0 {
            return Err(ModelError("s8_gemm_small2: bad shape".into()));
        }
        if !row_off1.is_multiple_of(16) || !row_off2.is_multiple_of(16) {
            return Err(ModelError("s8_gemm_small2: bad row offset".into()));
        }
        let qoff1 = (row_off1 / 16) * nbu * 512;
        let wsoff1 = row_off1 * nbu;
        let qoff2 = (row_off2 / 16) * nbu * 512;
        let wsoff2 = row_off2 * nbu;
        if q1.len() < qoff1 + r1u.div_ceil(16) * nbu * 512
            || ws1.len() < wsoff1 + r1u * nbu
            || q2.len() < qoff2 + r2u.div_ceil(16) * nbu * 512
            || ws2.len() < wsoff2 + r2u * nbu
            || xq.len() < bu * nbu * 8
            || xs.len() < bu * nbu
            || out1.len() < bu * r1u
            || out2.len() < bu * r2u
        {
            return Err(ModelError("s8_gemm_small2: bad buffer sizes".into()));
        }
        let rb1 = r1u.div_ceil(128);
        let rb2 = r2u.div_ceil(128);
        let total_rb = rb1 + rb2;
        let seg = Self::s8_seg(total_rb * 128, nbu);
        let rows_total = r1u + r2u;
        if seg > 1 && part.len() < seg as usize * bu * rows_total {
            return Err(ModelError(
                "s8_gemm_small2: partial buffer too small".into(),
            ));
        }
        let ntiles = bu.div_ceil(8);
        let blocks = (total_rb * ntiles * seg as usize) as u32;
        let part_out = seg > 1;
        let mut p_q1 = q1.cu_deviceptr() + qoff1 as u64;
        let mut p_q1l = q1.len() - qoff1;
        let mut p_ws1 = ws1.cu_deviceptr() + (wsoff1 * 2) as u64;
        let mut p_ws1l = ws1.len() - wsoff1;
        let mut p_q2 = q2.cu_deviceptr() + qoff2 as u64;
        let mut p_q2l = q2.len() - qoff2;
        let mut p_ws2 = ws2.cu_deviceptr() + (wsoff2 * 2) as u64;
        let mut p_ws2l = ws2.len() - wsoff2;
        let mut p_xq = xq.cu_deviceptr();
        let mut p_xql = xq.len();
        let mut p_xs = xs.cu_deviceptr();
        let mut p_xsl = xs.len();
        let (mut p_o1, mut p_o1l, mut p_o2, mut p_o2l) = if part_out {
            (
                part.cu_deviceptr(),
                part.len(),
                part.cu_deviceptr(),
                part.len(),
            )
        } else {
            (
                out1.cu_deviceptr(),
                out1.len(),
                out2.cu_deviceptr(),
                out2.len(),
            )
        };
        let mut p_nb = nb;
        let mut p_r1 = rows1;
        let mut p_r2 = rows2;
        let mut p_bt = bt;
        let mut p_seg = seg;
        let mut params: [*mut c_void; 21] = [
            (&mut p_q1 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q1l as *mut usize).cast(),
            (&mut p_ws1 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ws1l as *mut usize).cast(),
            (&mut p_q2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q2l as *mut usize).cast(),
            (&mut p_ws2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ws2l as *mut usize).cast(),
            (&mut p_xq as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xql as *mut usize).cast(),
            (&mut p_xs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xsl as *mut usize).cast(),
            (&mut p_o1 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o1l as *mut usize).cast(),
            (&mut p_o2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o2l as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_r1 as *mut u32).cast(),
            (&mut p_r2 as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_seg as *mut u32).cast(),
        ];
        self.launch(gpu, &self.s8_gemm_small2, blocks, &mut params)?;
        if part_out {
            let reduce_blocks = (rows_total * bu).div_ceil(BLOCK as usize) as u32;
            let mut p_p = part.cu_deviceptr();
            let mut p_pl = part.len();
            let mut p_o1r = out1.cu_deviceptr();
            let mut p_o1rl = out1.len();
            let mut p_o2r = out2.cu_deviceptr();
            let mut p_o2rl = out2.len();
            let mut p_r1r = rows1;
            let mut p_r2r = rows2;
            let mut p_btr = bt;
            let mut p_segr = seg;
            let mut rparams: [*mut c_void; 10] = [
                (&mut p_p as *mut cuda_core::sys::CUdeviceptr).cast(),
                (&mut p_pl as *mut usize).cast(),
                (&mut p_o1r as *mut cuda_core::sys::CUdeviceptr).cast(),
                (&mut p_o1rl as *mut usize).cast(),
                (&mut p_o2r as *mut cuda_core::sys::CUdeviceptr).cast(),
                (&mut p_o2rl as *mut usize).cast(),
                (&mut p_r1r as *mut u32).cast(),
                (&mut p_r2r as *mut u32).cast(),
                (&mut p_btr as *mut u32).cast(),
                (&mut p_segr as *mut u32).cast(),
            ];
            self.launch(gpu, &self.s8_gemm_reduce2, reduce_blocks, &mut rparams)?;
        }
        Ok(())
    }

    /// Two-segment single-token GEMV with shared quantized activation.
    #[allow(clippy::too_many_arguments)]
    pub fn s8_gemv2(
        &self,
        gpu: &Gpu,
        q1: &DeviceBuffer<u8>,
        ws1: &DeviceBuffer<u16>,
        row_off1: usize,
        q2: &DeviceBuffer<u8>,
        ws2: &DeviceBuffer<u16>,
        row_off2: usize,
        xq: &DeviceBuffer<u32>,
        xs: &DeviceBuffer<f32>,
        out1: &mut DeviceBuffer<f32>,
        rows1: u32,
        out2: &mut DeviceBuffer<f32>,
        rows2: u32,
        nb: u32,
    ) -> R<()> {
        let (r1u, r2u, nbu) = (rows1 as usize, rows2 as usize, nb as usize);
        if rows1 == 0 || rows2 == 0 || nb == 0 {
            return Err(ModelError("s8_gemv2: bad shape".into()));
        }
        if !row_off1.is_multiple_of(16) || !row_off2.is_multiple_of(16) {
            return Err(ModelError("s8_gemv2: bad row offset".into()));
        }
        let qoff1 = (row_off1 / 16) * nbu * 512;
        let wsoff1 = row_off1 * nbu;
        let qoff2 = (row_off2 / 16) * nbu * 512;
        let wsoff2 = row_off2 * nbu;
        if q1.len() < qoff1 + r1u.div_ceil(16) * nbu * 512
            || ws1.len() < wsoff1 + r1u * nbu
            || q2.len() < qoff2 + r2u.div_ceil(16) * nbu * 512
            || ws2.len() < wsoff2 + r2u * nbu
            || xq.len() < nbu * 8
            || xs.len() < nbu
            || out1.len() < r1u
            || out2.len() < r2u
        {
            return Err(ModelError("s8_gemv2: bad buffer sizes".into()));
        }
        let blocks = (r1u.div_ceil(16) + r2u.div_ceil(16)) as u32;
        let mut p_q1 = q1.cu_deviceptr() + qoff1 as u64;
        let mut p_q1l = q1.len() - qoff1;
        let mut p_ws1 = ws1.cu_deviceptr() + (wsoff1 * 2) as u64;
        let mut p_ws1l = ws1.len() - wsoff1;
        let mut p_q2 = q2.cu_deviceptr() + qoff2 as u64;
        let mut p_q2l = q2.len() - qoff2;
        let mut p_ws2 = ws2.cu_deviceptr() + (wsoff2 * 2) as u64;
        let mut p_ws2l = ws2.len() - wsoff2;
        let mut p_xq = xq.cu_deviceptr();
        let mut p_xql = xq.len();
        let mut p_xs = xs.cu_deviceptr();
        let mut p_xsl = xs.len();
        let mut p_o1 = out1.cu_deviceptr();
        let mut p_o1l = out1.len();
        let mut p_o2 = out2.cu_deviceptr();
        let mut p_o2l = out2.len();
        let mut p_nb = nb;
        let mut p_r1 = rows1;
        let mut p_r2 = rows2;
        let mut params: [*mut c_void; 19] = [
            (&mut p_q1 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q1l as *mut usize).cast(),
            (&mut p_ws1 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ws1l as *mut usize).cast(),
            (&mut p_q2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q2l as *mut usize).cast(),
            (&mut p_ws2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ws2l as *mut usize).cast(),
            (&mut p_xq as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xql as *mut usize).cast(),
            (&mut p_xs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xsl as *mut usize).cast(),
            (&mut p_o1 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o1l as *mut usize).cast(),
            (&mut p_o2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o2l as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_r1 as *mut u32).cast(),
            (&mut p_r2 as *mut u32).cast(),
        ];
        self.launch(gpu, &self.s8_gemv2, blocks, &mut params)
    }

    /// Quantize contiguous f32 rows to packed int8 words/scales/sums.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_act_rows(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        q: &mut DeviceBuffer<u32>,
        qsc: &mut DeviceBuffer<f32>,
        qsum: &mut DeviceBuffer<f32>,
        n_rows: u32,
        nb: u32,
    ) -> R<()> {
        if n_rows == 0 || nb == 0 {
            return Ok(());
        }
        let blocks_n = n_rows as usize * nb as usize;
        if x.len() < blocks_n * 32
            || q.len() < blocks_n * 8
            || qsc.len() < blocks_n
            || qsum.len() < blocks_n
        {
            return Err(ModelError("quant_act_rows: bad shapes".into()));
        }
        let blocks = blocks_n.div_ceil(8) as u32;
        let mut p_x = x.cu_deviceptr();
        let mut p_x_l = x.len();
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_n_rows = n_rows;
        let mut p_nb = nb;
        let mut params: [*mut c_void; 10] = [
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_x_l as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_n_rows as *mut u32).cast(),
            (&mut p_nb as *mut u32).cast(),
        ];
        self.launch(gpu, &self.quant_act_rows, blocks, &mut params)
    }

    /// Quantize the `act[e]` rows named by a wave's tiles (width 32).
    #[allow(clippy::too_many_arguments)]
    pub fn quant_act_tiles(
        &self,
        gpu: &Gpu,
        act: &DeviceBuffer<f32>,
        q: &mut DeviceBuffer<u32>,
        qsc: &mut DeviceBuffer<f32>,
        qsum: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        tile_offset: u32,
    ) -> R<()> {
        self.quant_act_tiles_w(gpu, act, q, qsc, qsum, tiles, n_tiles, tile_offset, 32)
    }

    /// Quantize the `act[e]` rows named by a wave's tiles of `tile_width`.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_act_tiles_w(
        &self,
        gpu: &Gpu,
        act: &DeviceBuffer<f32>,
        q: &mut DeviceBuffer<u32>,
        qsc: &mut DeviceBuffer<f32>,
        qsum: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        tile_offset: u32,
        tile_width: u32,
    ) -> R<()> {
        if n_tiles == 0 {
            return Ok(());
        }
        if tile_width != 32 && tile_width != 64 && tile_width != 128 {
            return Err(ModelError("quant_act_tiles: bad tile width".into()));
        }
        if tiles.len() < (tile_offset as usize + n_tiles as usize) * tile_width as usize
            || q.is_empty()
            || qsc.is_empty()
            || qsum.is_empty()
        {
            return Err(ModelError("quant_act_tiles: bad shapes".into()));
        }
        let blocks = n_tiles * tile_width * 2;
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut p_tile_width = tile_width;
        let mut params: [*mut c_void; 13] = [
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
            (&mut p_tile_width as *mut u32).cast(),
        ];
        self.launch(gpu, &self.quant_act_tiles, blocks, &mut params)
    }

    /// Zero and histogram a layer's expert selections on device (1 block).
    pub fn moe_count_experts_256(
        &self,
        gpu: &Gpu,
        sel: &DeviceBuffer<u32>,
        counts: &mut DeviceBuffer<u32>,
        n_entries: u32,
        n_expert: u32,
    ) -> R<()> {
        if n_expert == 0 || n_expert > 256 || n_entries == 0 {
            return Err(ModelError("moe_count_experts_256: bad shape".into()));
        }
        if sel.len() < n_entries as usize || counts.len() < n_expert as usize {
            return Err(ModelError("moe_count_experts_256: bad shapes".into()));
        }
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_c = counts.cu_deviceptr();
        let mut p_c_l = counts.len();
        let mut p_n = n_entries;
        let mut p_ne = n_expert;
        let mut params: [*mut c_void; 6] = [
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_c_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_ne as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_count_experts_256, 1, &mut params)
    }

    /// Exclusive prefix sum of expert counts, initializing the scatter cursor.
    pub fn moe_prefix_experts_256(
        &self,
        gpu: &Gpu,
        counts: &DeviceBuffer<u32>,
        offsets: &mut DeviceBuffer<u32>,
        cursor: &mut DeviceBuffer<u32>,
        n_expert: u32,
    ) -> R<()> {
        if n_expert == 0 || n_expert > 256 {
            return Err(ModelError("moe_prefix_experts_256: bad shape".into()));
        }
        if counts.len() < n_expert as usize
            || offsets.len() < n_expert as usize + 1
            || cursor.len() < n_expert as usize
        {
            return Err(ModelError("moe_prefix_experts_256: bad shapes".into()));
        }
        let mut p_c = counts.cu_deviceptr();
        let mut p_c_l = counts.len();
        let mut p_o = offsets.cu_deviceptr();
        let mut p_o_l = offsets.len();
        let mut p_cur = cursor.cu_deviceptr();
        let mut p_cur_l = cursor.len();
        let mut p_ne = n_expert;
        let mut params: [*mut c_void; 7] = [
            (&mut p_c as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_c_l as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_o_l as *mut usize).cast(),
            (&mut p_cur as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cur_l as *mut usize).cast(),
            (&mut p_ne as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_prefix_experts_256, 1, &mut params)
    }

    /// Scatter entry indices into expert-sorted `order` using `cursor`.
    pub fn moe_scatter_order(
        &self,
        gpu: &Gpu,
        sel: &DeviceBuffer<u32>,
        cursor: &DeviceBuffer<u32>,
        order: &mut DeviceBuffer<u32>,
        n_entries: u32,
    ) -> R<()> {
        if n_entries == 0 || sel.len() < n_entries as usize || order.len() < n_entries as usize {
            return Err(ModelError("moe_scatter_order: bad shapes".into()));
        }
        let blocks = n_entries.div_ceil(256);
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_cur = cursor.cu_deviceptr();
        let mut p_cur_l = cursor.len();
        let mut p_ord = order.cu_deviceptr();
        let mut p_ord_l = order.len();
        let mut p_n = n_entries;
        let mut params: [*mut c_void; 7] = [
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_cur as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_cur_l as *mut usize).cast(),
            (&mut p_ord as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ord_l as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_scatter_order, blocks, &mut params)
    }

    /// Build fixed-width MoE tiles on device from expert-sorted `order`.
    #[allow(clippy::too_many_arguments)]
    /// Small verify-window width-32 tile builder (single-block sort + clear).
    pub fn moe_make_tiles32(
        &self,
        gpu: &Gpu,
        sel: &DeviceBuffer<u32>,
        tiles: &mut DeviceBuffer<u32>,
        meta: &mut DeviceBuffer<u32>,
        n_entries: u32,
        max_tiles: u32,
    ) -> R<()> {
        if n_entries == 0 || n_entries > 72 || max_tiles == 0 {
            return Err(ModelError("moe_make_tiles32: bad shape".into()));
        }
        if sel.len() < n_entries as usize
            || tiles.len() < max_tiles as usize * 32
            || meta.is_empty()
        {
            return Err(ModelError("moe_make_tiles32: bad shapes".into()));
        }
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sell = sel.len();
        let mut p_t = tiles.cu_deviceptr();
        let mut p_tl = tiles.len();
        let mut p_m = meta.cu_deviceptr();
        let mut p_ml = meta.len();
        let mut p_n = n_entries;
        let mut p_mt = max_tiles;
        let mut params: [*mut c_void; 8] = [
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sell as *mut usize).cast(),
            (&mut p_t as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tl as *mut usize).cast(),
            (&mut p_m as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ml as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_mt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_make_tiles32, 1, &mut params)
    }

    pub fn moe_make_tiles4(
        &self,
        gpu: &Gpu,
        sel: &DeviceBuffer<u32>,
        tiles: &mut DeviceBuffer<u32>,
        meta: &mut DeviceBuffer<u32>,
        n_entries: u32,
        max_tiles: u32,
    ) -> R<()> {
        if n_entries == 0 || n_entries > 72 || max_tiles == 0 {
            return Err(ModelError("moe_make_tiles4: bad shape".into()));
        }
        if sel.len() < n_entries as usize || tiles.len() < max_tiles as usize * 4 || meta.is_empty()
        {
            return Err(ModelError("moe_make_tiles4: bad shapes".into()));
        }
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sell = sel.len();
        let mut p_t = tiles.cu_deviceptr();
        let mut p_tl = tiles.len();
        let mut p_m = meta.cu_deviceptr();
        let mut p_ml = meta.len();
        let mut p_n = n_entries;
        let mut p_mt = max_tiles;
        let mut params: [*mut c_void; 8] = [
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sell as *mut usize).cast(),
            (&mut p_t as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tl as *mut usize).cast(),
            (&mut p_m as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ml as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_mt as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_make_tiles4, 1, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_make_tiles_width(
        &self,
        gpu: &Gpu,
        order: &DeviceBuffer<u32>,
        offsets: &DeviceBuffer<u32>,
        perm: &DeviceBuffer<u32>,
        tiles: &mut DeviceBuffer<u32>,
        meta: &mut DeviceBuffer<u32>,
        n_expert: u32,
        tile_width: u32,
    ) -> R<()> {
        if n_expert == 0
            || n_expert > 256
            || !matches!(tile_width, 32 | 64 | 128)
            || offsets.len() < n_expert as usize + 1
            || perm.len() < n_expert as usize
            || meta.is_empty()
        {
            return Err(ModelError("moe_make_tiles_width: bad shapes".into()));
        }
        let mut p_ord = order.cu_deviceptr();
        let mut p_ord_l = order.len();
        let mut p_off = offsets.cu_deviceptr();
        let mut p_off_l = offsets.len();
        let mut p_perm = perm.cu_deviceptr();
        let mut p_perm_l = perm.len();
        let mut p_t = tiles.cu_deviceptr();
        let mut p_t_l = tiles.len();
        let mut p_meta = meta.cu_deviceptr();
        let mut p_meta_l = meta.len();
        let mut p_ne = n_expert;
        let mut p_tw = tile_width;
        let mut params: [*mut c_void; 12] = [
            (&mut p_ord as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ord_l as *mut usize).cast(),
            (&mut p_off as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_off_l as *mut usize).cast(),
            (&mut p_perm as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_perm_l as *mut usize).cast(),
            (&mut p_t as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_t_l as *mut usize).cast(),
            (&mut p_meta as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_meta_l as *mut usize).cast(),
            (&mut p_ne as *mut u32).cast(),
            (&mut p_tw as *mut u32).cast(),
        ];
        self.launch(gpu, &self.moe_make_tiles_width, 1, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_gateup_silu_tc_launch(
        &self,
        gpu: &Gpu,
        f: &Function,
        tt: usize,
        bpe: usize,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
        dtype: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_gateup_silu_tc: bad shape".into()));
        }
        if q.len() < bt as usize * 512
            || qsc.len() < bt as usize * 64
            || qsum.len() < bt as usize * 64
            || act.len() < bt as usize * 8 * 512
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * tt
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_gateup_silu_tc: bad shapes".into()));
        }
        let blocks = n_tiles * bpe as u32;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_act = act.cu_deviceptr();
        let mut p_act_l = act.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut p_dtype = dtype;
        let mut params: [*mut c_void; 19] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_act as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_act_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
            (&mut p_dtype as *mut u32).cast(),
        ];
        self.launch(gpu, f, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_tc32(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
        dtype: u32,
    ) -> R<()> {
        self.moe_gateup_silu_tc_launch(
            gpu,
            &self.moe_gateup_silu_tc32,
            32,
            8,
            table,
            sel,
            layer,
            n_expert,
            q,
            qsc,
            qsum,
            act,
            tiles,
            n_tiles,
            bt,
            tile_offset,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_tc64(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
        dtype: u32,
    ) -> R<()> {
        self.moe_gateup_silu_tc_launch(
            gpu,
            &self.moe_gateup_silu_tc64,
            64,
            16,
            table,
            sel,
            layer,
            n_expert,
            q,
            qsc,
            qsum,
            act,
            tiles,
            n_tiles,
            bt,
            tile_offset,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gateup_silu_tc128(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        act: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
        dtype: u32,
    ) -> R<()> {
        self.moe_gateup_silu_tc_launch(
            gpu,
            &self.moe_gateup_silu_tc128,
            128,
            32,
            table,
            sel,
            layer,
            n_expert,
            q,
            qsc,
            qsum,
            act,
            tiles,
            n_tiles,
            bt,
            tile_offset,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_down_tc_launch(
        &self,
        gpu: &Gpu,
        f: &Function,
        tt: usize,
        bpe: usize,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
        dtype: u32,
    ) -> R<()> {
        if bt == 0 || n_expert == 0 || n_tiles == 0 || n_tiles > bt * 8 {
            return Err(ModelError("moe_down_tc: bad shape".into()));
        }
        if q.len() < bt as usize * 1024
            || qsc.len() < bt as usize * 128
            || qsum.len() < bt as usize * 128
            || contribs.len() < bt as usize * 8 * 2048
            || sel.len() < bt as usize * 8
            || tiles.len() < (tile_offset as usize + n_tiles as usize) * tt
            || table.len() < (layer as usize + 1) * n_expert as usize * 3
        {
            return Err(ModelError("moe_down_tc: bad shapes".into()));
        }
        let blocks = n_tiles * bpe as u32;
        let mut p_table = table.cu_deviceptr();
        let mut p_table_l = table.len();
        let mut p_sel = sel.cu_deviceptr();
        let mut p_sel_l = sel.len();
        let mut p_layer = layer;
        let mut p_n_expert = n_expert;
        let mut p_q = q.cu_deviceptr();
        let mut p_q_l = q.len();
        let mut p_qsc = qsc.cu_deviceptr();
        let mut p_qsc_l = qsc.len();
        let mut p_qsum = qsum.cu_deviceptr();
        let mut p_qsum_l = qsum.len();
        let mut p_contribs = contribs.cu_deviceptr();
        let mut p_contribs_l = contribs.len();
        let mut p_tiles = tiles.cu_deviceptr();
        let mut p_tiles_l = tiles.len();
        let mut p_n_tiles = n_tiles;
        let mut p_tile_offset = tile_offset;
        let mut p_dtype = dtype;
        let mut params: [*mut c_void; 19] = [
            (&mut p_table as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_table_l as *mut usize).cast(),
            (&mut p_sel as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_sel_l as *mut usize).cast(),
            (&mut p_layer as *mut u32).cast(),
            (&mut p_n_expert as *mut u32).cast(),
            (&mut p_q as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_q_l as *mut usize).cast(),
            (&mut p_qsc as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsc_l as *mut usize).cast(),
            (&mut p_qsum as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qsum_l as *mut usize).cast(),
            (&mut p_contribs as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_contribs_l as *mut usize).cast(),
            (&mut p_tiles as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_tiles_l as *mut usize).cast(),
            (&mut p_n_tiles as *mut u32).cast(),
            (&mut p_tile_offset as *mut u32).cast(),
            (&mut p_dtype as *mut u32).cast(),
        ];
        self.launch(gpu, f, blocks, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_tc32(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
        dtype: u32,
    ) -> R<()> {
        self.moe_down_tc_launch(
            gpu,
            &self.moe_down_tc32,
            32,
            32,
            table,
            sel,
            layer,
            n_expert,
            q,
            qsc,
            qsum,
            contribs,
            tiles,
            n_tiles,
            bt,
            tile_offset,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_tc64(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
        dtype: u32,
    ) -> R<()> {
        self.moe_down_tc_launch(
            gpu,
            &self.moe_down_tc64,
            64,
            64,
            table,
            sel,
            layer,
            n_expert,
            q,
            qsc,
            qsum,
            contribs,
            tiles,
            n_tiles,
            bt,
            tile_offset,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_tc128(
        &self,
        gpu: &Gpu,
        table: &DeviceBuffer<u64>,
        sel: &DeviceBuffer<u32>,
        layer: u32,
        n_expert: u32,
        q: &DeviceBuffer<u32>,
        qsc: &DeviceBuffer<f32>,
        qsum: &DeviceBuffer<f32>,
        contribs: &mut DeviceBuffer<f32>,
        tiles: &DeviceBuffer<u32>,
        n_tiles: u32,
        bt: u32,
        tile_offset: u32,
        dtype: u32,
    ) -> R<()> {
        self.moe_down_tc_launch(
            gpu,
            &self.moe_down_tc128,
            128,
            128,
            table,
            sel,
            layer,
            n_expert,
            q,
            qsc,
            qsum,
            contribs,
            tiles,
            n_tiles,
            bt,
            tile_offset,
            dtype,
        )
    }
    /// Raw-pointer Q8_0 gemv for slices of a resident tensor / scratch buffer
    /// (addresses passed as usize and cast inside unsafe).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemv_raw(
        &self,
        gpu: &Gpu,
        w_addr: usize,
        w_len: usize,
        x_addr: usize,
        x_len: usize,
        out_addr: usize,
        out_len: usize,
        nb: u32,
    ) -> R<()> {
        let rows_u = out_len;
        if nb == 0 || rows_u == 0 || w_len < rows_u * nb as usize * 34 || x_len < nb as usize * 32 {
            return Err(ModelError("q8_gemv_raw: bad shapes".into()));
        }
        let seg = q8_seg(rows_u, nb as usize) as u32;
        let blocks = (rows_u * seg as usize * 32).div_ceil(BLOCK as usize) as u32;
        let mut p_w = w_addr as cuda_core::sys::CUdeviceptr;
        let mut p_wl = w_len;
        let mut p_x = x_addr as cuda_core::sys::CUdeviceptr;
        let mut p_xl = x_len;
        let mut p_o = out_addr as cuda_core::sys::CUdeviceptr;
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

    /// MTP hyper-connection input mix: res[c*n+i] = h2[c*n+i] + e2[i].
    pub fn mtp_add_bcast(
        &self,
        gpu: &Gpu,
        h2: &DeviceBuffer<f32>,
        e2: &DeviceBuffer<f32>,
        res: &mut DeviceBuffer<f32>,
        n: u32,
        hc: u32,
    ) -> R<()> {
        let total = hc as usize * n as usize;
        if n == 0 || hc == 0 || h2.len() < total || e2.len() < n as usize || res.len() < total {
            return Err(ModelError("mtp_add_bcast: bad shapes".into()));
        }
        let blocks = total.div_ceil(BLOCK as usize) as u32;
        let mut p_h2 = h2.cu_deviceptr();
        let mut p_h2l = h2.len();
        let mut p_e2 = e2.cu_deviceptr();
        let mut p_e2l = e2.len();
        let mut p_res = res.cu_deviceptr();
        let mut p_resl = res.len();
        let mut p_n = n;
        let mut p_hc = hc;
        let mut params: [*mut c_void; 8] = [
            (&mut p_h2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_h2l as *mut usize).cast(),
            (&mut p_e2 as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_e2l as *mut usize).cast(),
            (&mut p_res as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_resl as *mut usize).cast(),
            (&mut p_n as *mut u32).cast(),
            (&mut p_hc as *mut u32).cast(),
        ];
        self.launch(gpu, &self.mtp_add_bcast, blocks, &mut params)
    }

    /// MTP drafter ring-window attention.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_attend_window(
        &self,
        gpu: &Gpu,
        qg: &DeviceBuffer<f32>,
        kv_k: &DeviceBuffer<u16>,
        kv_v: &DeviceBuffer<u16>,
        out: &mut DeviceBuffer<f32>,
        pos: u32,
        n_head: u32,
        n_kv: u32,
        gqa_group: u32,
        window_mask: u32,
        first_cell: u32,
    ) -> R<()> {
        if pos as usize >= 1 << 31
            || n_head == 0
            || n_kv == 0
            || gqa_group == 0
            || !(window_mask + 1).is_power_of_two()
            || qg.len() < n_head as usize * 512
            || out.len() < n_head as usize * 256
            || kv_k.len() < (window_mask as usize + 1) * n_kv as usize * 256
            || kv_v.len() < (window_mask as usize + 1) * n_kv as usize * 256
        {
            return Err(ModelError("mtp_attend_window: bad shapes".into()));
        }
        let mut p_qg = qg.cu_deviceptr();
        let mut p_qgl = qg.len();
        let mut p_kk = kv_k.cu_deviceptr();
        let mut p_kkl = kv_k.len();
        let mut p_vv = kv_v.cu_deviceptr();
        let mut p_vvl = kv_v.len();
        let mut p_out = out.cu_deviceptr();
        let mut p_outl = out.len();
        let mut p_pos = pos;
        let mut p_nh = n_head;
        let mut p_nkv = n_kv;
        let mut p_gqa = gqa_group;
        let mut p_mask = window_mask;
        let mut p_first = first_cell;
        let mut params: [*mut c_void; 14] = [
            (&mut p_qg as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_qgl as *mut usize).cast(),
            (&mut p_kk as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_kkl as *mut usize).cast(),
            (&mut p_vv as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_vvl as *mut usize).cast(),
            (&mut p_out as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_outl as *mut usize).cast(),
            (&mut p_pos as *mut u32).cast(),
            (&mut p_nh as *mut u32).cast(),
            (&mut p_nkv as *mut u32).cast(),
            (&mut p_gqa as *mut u32).cast(),
            (&mut p_mask as *mut u32).cast(),
            (&mut p_first as *mut u32).cast(),
        ];
        self.launch(gpu, &self.mtp_attend_window, n_head, &mut params)
    }
    /// Small-batch Q8_0 gemv, two rows x up to four tokens per warp
    /// (bit-identical to `q8_gemv` per token/row).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemv_multi2_ptr(
        &self,
        gpu: &Gpu,
        w_addr: usize,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        let (rows_u, nb_u, bt_u) = (rows as usize, nb as usize, bt as usize);
        if bt == 0
            || bt > 4
            || rows == 0
            || nb == 0
            || w_len < rows_u * nb_u * 34
            || x.len() < bt_u * nb_u * 32
            || out.len() < bt_u * rows_u
        {
            return Err(ModelError("q8_gemv_multi2: bad shapes".into()));
        }
        let seg = q8_seg(rows_u, nb_u) as u32;
        let row_groups = rows_u.div_ceil(2);
        let gpb = 8 / seg as usize;
        let blocks = row_groups.div_ceil(gpb) as u32;
        let mut p_w = w_addr as cuda_core::sys::CUdeviceptr;
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_nb = nb;
        let mut p_rows = rows;
        let mut p_bt = bt;
        let mut p_seg = seg;
        let mut params: [*mut c_void; 10] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_rows as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_seg as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_gemv_multi2, blocks, &mut params)
    }

    /// Small-batch Q8_0 gemv (bt <= 8): one weight scan serves all tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemv_multi_ptr(
        &self,
        gpu: &Gpu,
        w_addr: usize,
        w_len: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        nb: u32,
        rows: u32,
        bt: u32,
    ) -> R<()> {
        let (rows_u, nb_u, bt_u) = (rows as usize, nb as usize, bt as usize);
        if bt == 0
            || bt > 8
            || rows == 0
            || nb == 0
            || w_len < rows_u * nb_u * 34
            || x.len() < bt_u * nb_u * 32
            || out.len() < bt_u * rows_u
        {
            return Err(ModelError("q8_gemv_multi: bad shapes".into()));
        }
        let seg = q8_seg(rows_u, nb_u) as u32;
        let blocks = (rows_u * seg as usize * 32).div_ceil(BLOCK as usize) as u32;
        let mut p_w = w_addr as cuda_core::sys::CUdeviceptr;
        let mut p_wl = w_len;
        let mut p_x = x.cu_deviceptr();
        let mut p_xl = x.len();
        let mut p_o = out.cu_deviceptr();
        let mut p_ol = out.len();
        let mut p_nb = nb;
        let mut p_rows = rows;
        let mut p_bt = bt;
        let mut p_seg = seg;
        let mut params: [*mut c_void; 10] = [
            (&mut p_w as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_wl as *mut usize).cast(),
            (&mut p_x as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_xl as *mut usize).cast(),
            (&mut p_o as *mut cuda_core::sys::CUdeviceptr).cast(),
            (&mut p_ol as *mut usize).cast(),
            (&mut p_nb as *mut u32).cast(),
            (&mut p_rows as *mut u32).cast(),
            (&mut p_bt as *mut u32).cast(),
            (&mut p_seg as *mut u32).cast(),
        ];
        self.launch(gpu, &self.q8_gemv_multi, blocks, &mut params)
    }
}
