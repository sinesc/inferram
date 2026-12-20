//! Optional dynamic cuBLAS bridge for prompt dense GEMMs.
//!
//! The prompt dense projections dequantize Q8_0 weights to BF16 and multiply
//! on tensor cores. Our custom BF16 GEMM is correct but reaches only ~25-30
//! TFLOPS on the 16 GiB target card; cuBLAS reaches ~85-90 TFLOPS on the same
//! shapes. The library is loaded at runtime with `dlopen` so builds without a
//! CUDA toolkit still link and fall back to the custom kernels.

use std::ffi::c_void;
use std::sync::Arc;

use cuda_core::sys::CUdeviceptr;
use libloading::Library;

use crate::backend::cpu::model::ModelError;
use crate::backend::R;

type CreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type DestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type SetStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type GemmExFn = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    *const c_void,
    i32,
    i32,
    *const c_void,
    i32,
    i32,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
) -> i32;

const CUBLAS_STATUS_SUCCESS: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLAS_OP_N: i32 = 0;
const CUDA_R_16BF: i32 = 14;
const CUDA_R_32F: i32 = 0;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUBLAS_GEMM_DEFAULT: i32 = -1;

pub struct Cublas {
    _lib: Arc<Library>,
    handle: *mut c_void,
    destroy: DestroyFn,
    gemm_ex: GemmExFn,
}

unsafe impl Send for Cublas {}
unsafe impl Sync for Cublas {}

impl Cublas {
    /// Load cuBLAS and create a handle bound to `stream`. Returns `None` when
    /// the library or symbols are unavailable; callers fall back to the custom
    /// BF16 GEMM kernels.
    pub fn new(stream: usize) -> Option<Self> {
        let lib = unsafe {
            Library::new("libcublas.so.13")
                .or_else(|_| Library::new("libcublas.so.12"))
                .or_else(|_| Library::new("libcublas.so"))
        }
        .ok()?;
        let create: CreateFn = unsafe { *lib.get::<CreateFn>(b"cublasCreate_v2\0").ok()? };
        let destroy: DestroyFn = unsafe { *lib.get::<DestroyFn>(b"cublasDestroy_v2\0").ok()? };
        let set_stream: SetStreamFn =
            unsafe { *lib.get::<SetStreamFn>(b"cublasSetStream_v2\0").ok()? };
        let gemm_ex: GemmExFn = unsafe { *lib.get::<GemmExFn>(b"cublasGemmEx\0").ok()? };
        let mut handle: *mut c_void = std::ptr::null_mut();
        let st = unsafe { create(&mut handle) };
        if st != CUBLAS_STATUS_SUCCESS || handle.is_null() {
            return None;
        }
        let st = unsafe { set_stream(handle, stream as *mut c_void) };
        if st != CUBLAS_STATUS_SUCCESS {
            unsafe { destroy(handle) };
            return None;
        }
        Some(Self {
            _lib: Arc::new(lib),
            handle,
            destroy,
            gemm_ex,
        })
    }

    /// Row-major F32 GEMM `out[bt][rows] = x[bt][k] * w[rows][k]^T`,
    /// enqueued on the compute stream.
    pub fn gemm_f32(
        &self,
        bt: usize,
        rows: usize,
        k: usize,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
    ) -> R<()> {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let st = unsafe {
            (self.gemm_ex)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                rows as i32,
                bt as i32,
                k as i32,
                &alpha as *const f32,
                w_ptr as *const c_void,
                CUDA_R_32F,
                k as i32,
                x_ptr as *const c_void,
                CUDA_R_32F,
                k as i32,
                &beta as *const f32,
                out_ptr as *mut c_void,
                CUDA_R_32F,
                rows as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != CUBLAS_STATUS_SUCCESS {
            return Err(ModelError(format!("cuBLAS F32 GEMM failed: status {st}")));
        }
        Ok(())
    }

    /// Row-major BF16 GEMM `out[bt][rows] = x[bt][k] * w[rows][k]^T` with F32
    /// output, enqueued on the compute stream.
    pub fn gemm_bf16(
        &self,
        bt: usize,
        rows: usize,
        k: usize,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
    ) -> R<()> {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let st = unsafe {
            (self.gemm_ex)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                rows as i32,
                bt as i32,
                k as i32,
                &alpha as *const f32,
                w_ptr as *const c_void,
                CUDA_R_16BF,
                k as i32,
                x_ptr as *const c_void,
                CUDA_R_16BF,
                k as i32,
                &beta as *const f32,
                out_ptr as *mut c_void,
                CUDA_R_32F,
                rows as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != CUBLAS_STATUS_SUCCESS {
            return Err(ModelError(format!("cuBLAS BF16 GEMM failed: status {st}")));
        }
        Ok(())
    }
}

impl Drop for Cublas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
        }
    }
}
