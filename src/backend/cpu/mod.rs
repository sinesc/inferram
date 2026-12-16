//! CPU backend: the original prototype engine (mmap weights, fused
//! dequant-on-read, AVX2 kernels, physical-core thread pool). `Model` and
//! `Session` keep their concrete API and implement `Backend`/`BackendSession`.

pub mod gdn_wy;
pub mod kernels;
pub mod model;
pub mod simd;
