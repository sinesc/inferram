//! CUDA context + stream management for the nvidia backend.
//!
//! One process = one device (set `CUDA_VISIBLE_DEVICES` to pick it; the
//! backend always uses ordinal 0 of the visible set). The compute stream
//! carries kernels (once they exist); H2D staging runs on a forked copy
//! stream so expert uploads can overlap compute later.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use cuda_core::{CudaContext, DeviceBuffer, IntoResult, PinnedHostBuffer, Stream};

use crate::backend::cpu::model::ModelError;
use crate::backend::R;

/// Headroom for the per-forward scratch (~45 separate small allocations, so
/// driver rounding costs more than the ~2 MiB of bytes) and for driver-side
/// allocation rounding. The P9/earlier pool and in-flight-prefetch reserves are
/// gone: expert blobs no longer allocate per upload at all, they land in slots
/// cut out of the slab that the cache budget *is*.
pub const SCRATCH_HEADROOM_BYTES: usize = 64 * 1024 * 1024;

/// VRAM that stays out of the expert cache even though the driver reports it
/// free. Measured on an RTX 5070 Ti: the driver hands out 15842 MiB of the
/// 16303 nvidia-smi shows (about 460 MiB reserved before any context exists), a
/// context costs ~230 MiB, and a full-size expert cache can only be reached if
/// the per-forward scratch is excluded as well. Sizing the cache off
/// `total - reserve` instead (the old rule) claimed all of that as available, so
/// the cache grew past the card and the first upload that could not be served
/// failed with CUDA_ERROR_OUT_OF_MEMORY - which killed the running request and
/// every request after it.
pub const CACHE_OVERHEAD_BYTES: usize = SCRATCH_HEADROOM_BYTES;
const _: () = assert!(CACHE_OVERHEAD_BYTES >= SCRATCH_HEADROOM_BYTES);

/// The expert-cache capacity rule, split out so it is testable without a
/// device: whatever the driver reports free, minus what we hold back.
pub fn cache_capacity(free_bytes: usize, headroom_bytes: usize) -> usize {
    free_bytes.saturating_sub(headroom_bytes)
}

/// Page-locked host memory that is mapped into the device address space
/// (`cuMemHostAlloc` with `CU_MEMHOSTALLOC_DEVICEMAP`).
///
/// This is the observation channel between the kernel side and the decode thread:
/// the router publishes its routing log here, `moe_wait` its outcome, and the host
/// stops a waiting kernel by writing one word. Both sides use atomics with the
/// matching ordering (`.sys` scope on the device, `AtomicU32` on the host), so the
/// host polls with a plain load - no CUDA API call, no copy, no event - and the
/// device sees the host's word without a stream operation. `moe_wait`'s stop flag
/// is the case that *needs* this: the host has to write it while the compute
/// stream is blocked inside the very kernel that reads it, which a stream write
/// could not do.
///
/// Mapped memory is also the reason the P10c worker's stream writes are not enough
/// for the host side: those are device-memory writes, visible to a DtoH copy but
/// not readable by the CPU without one.
pub struct MappedHost {
    host: *mut u32,
    dev: u64,
    len: usize,
    /// held so `Drop` can bind the context before `cuMemFreeHost`
    ctx: Arc<CudaContext>,
}

// SAFETY: the allocation is a plain pinned buffer; all accesses go through atomics
// (`AtomicU32` here, `.sys`-scoped atomics on the device).
unsafe impl Send for MappedHost {}
unsafe impl Sync for MappedHost {}

impl MappedHost {
    /// Allocate `words` zeroed u32 words. Requires a current CUDA context.
    pub fn zeroed(ctx: &Arc<CudaContext>, words: usize) -> R<Self> {
        ctx.bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        use cuda_core::sys as cb;
        let bytes = words.max(1) * 4;
        let mut p: *mut c_void = std::ptr::null_mut();
        let r = unsafe {
            cb::cuMemHostAlloc(
                &mut p,
                bytes,
                cb::CU_MEMHOSTALLOC_PORTABLE | cb::CU_MEMHOSTALLOC_DEVICEMAP,
            )
        };
        r.result()
            .map_err(|e| ModelError(format!("mapped host alloc ({bytes} B): {e:?}")))?;
        let mut dptr = 0u64;
        let r = unsafe { cb::cuMemHostGetDevicePointer_v2(&mut dptr, p, 0) };
        if let Err(e) = r.result() {
            unsafe { cb::cuMemFreeHost(p) };
            return Err(ModelError(format!("mapped host device ptr: {e:?}")));
        }
        unsafe { std::ptr::write_bytes(p as *mut u32, 0, words.max(1)) };
        Ok(MappedHost {
            host: p as *mut u32,
            dev: dptr,
            len: words,
            ctx: ctx.clone(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Device base address (what the kernels address).
    pub fn dev_ptr(&self) -> u64 {
        self.dev
    }
    /// Device address of word `i`.
    pub fn dev_word(&self, i: usize) -> u64 {
        self.dev + (i * 4) as u64
    }
    /// `(device address, length in words)` for a kernel slice parameter.
    pub fn dev_slice(&self, i: usize, n: usize) -> (u64, usize) {
        assert!(
            i + n <= self.len,
            "mapped host slice {i}+{n} > {}",
            self.len
        );
        (self.dev_word(i), n)
    }

    fn at(&self, i: usize) -> &AtomicU32 {
        assert!(
            i < self.len,
            "mapped host word {i} out of range {}",
            self.len
        );
        // SAFETY: `host` is a live, aligned allocation of `len` u32 words
        unsafe { &*(self.host.add(i) as *const AtomicU32) }
    }

    /// Host address of word `i` (async-signal-safe stop-word access).
    pub fn host_word_addr(&self, i: usize) -> usize {
        assert!(
            i < self.len,
            "mapped host word {i} out of range {}",
            self.len
        );
        unsafe { self.host.add(i) as usize }
    }

    /// Host load, acquire-ordered against a device release store.
    pub fn load(&self, i: usize) -> u32 {
        self.at(i).load(Ordering::Acquire)
    }
    /// Host store, release-ordered for a device acquire load.
    pub fn store(&self, i: usize, v: u32) {
        self.at(i).store(v, Ordering::Release)
    }
    /// Relaxed host load of a word already covered by the acquire load of its
    /// publication flag.
    pub fn get(&self, i: usize) -> u32 {
        self.at(i).load(Ordering::Relaxed)
    }
    /// Relaxed host store.
    pub fn set(&self, i: usize, v: u32) {
        self.at(i).store(v, Ordering::Relaxed)
    }
}

impl Drop for MappedHost {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        unsafe { cuda_core::sys::cuMemFreeHost(self.host as *mut c_void) };
    }
}

/// Pinned host memory mapped into device address space (arbitrary bytes, no
/// zeroing). Used for full-context KV backing: kernels address rows through
/// the mapped device pointer, while host stream copies address the same bytes.
pub struct MappedBytes {
    host: *mut u8,
    dev: u64,
    len: usize,
    ctx: Arc<CudaContext>,
}

// SAFETY: plain pinned allocation; device reads/writes are stream-ordered and
// host does not mutate it while a kernel can read it.
unsafe impl Send for MappedBytes {}
unsafe impl Sync for MappedBytes {}

impl MappedBytes {
    pub fn alloc(ctx: &Arc<CudaContext>, len: usize) -> R<Self> {
        ctx.bind_to_thread()
            .map_err(|e| ModelError(format!("cuda bind: {e:?}")))?;
        use cuda_core::sys as cb;
        let bytes = len.max(1);
        let mut p: *mut c_void = std::ptr::null_mut();
        let r = unsafe {
            cb::cuMemHostAlloc(
                &mut p,
                bytes,
                cb::CU_MEMHOSTALLOC_PORTABLE | cb::CU_MEMHOSTALLOC_DEVICEMAP,
            )
        };
        r.result()
            .map_err(|e| ModelError(format!("mapped host alloc ({bytes} B): {e:?}")))?;
        let mut dptr = 0u64;
        let r = unsafe { cb::cuMemHostGetDevicePointer_v2(&mut dptr, p, 0) };
        if let Err(e) = r.result() {
            unsafe { cb::cuMemFreeHost(p) };
            return Err(ModelError(format!("mapped host device ptr: {e:?}")));
        }
        Ok(MappedBytes {
            host: p as *mut u8,
            dev: dptr,
            len: bytes,
            ctx: ctx.clone(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn dev_ptr(&self) -> u64 {
        self.dev
    }
    pub fn host_ptr(&self) -> *mut u8 {
        self.host
    }
}

impl Drop for MappedBytes {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        unsafe { cuda_core::sys::cuMemFreeHost(self.host as *mut c_void) };
    }
}

pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    /// compute stream (kernels + D2H results)
    pub stream: Arc<Stream>,
    /// H2D staging stream for expert uploads
    pub copy_stream: Arc<Stream>,
    /// dedicated H2D stream for old-KV block staging (independent of expert uploads)
    pub kv_stream: Arc<Stream>,
    pub device_name: String,
    pub total_vram: usize,
    /// informational: total_vram - reserve (NOT what the cache is sized from,
    /// see `cache_capacity_bytes`)
    pub budget_bytes: usize,
    /// bytes kept back for whoever else shares the card (`--vram-reserve-mib`)
    pub reserve_bytes: usize,
    /// measured host-to-device copy bandwidth at startup (GB/s; 0 if the
    /// probe failed). Used to decide whether the prefill CPU share is worth it.
    pub h2d_gbs: f32,
    /// Lazily loaded cuBLAS handle for prompt dense GEMMs (initialized on the
    /// first batched forward, after session scratch/cache allocation so its
    /// internal workspace does not steal expert-cache slots).
    pub cublas: std::sync::OnceLock<Option<crate::backend::nvidia::cublas::Cublas>>,
}

/// Measure a small pinned host-to-device copy throughput so prefill can tell
/// a Gen4 x16 link from a narrow/Gen3 one where CPU expert offload pays.
fn probe_h2d_gbs(ctx: &std::sync::Arc<CudaContext>, stream: &std::sync::Arc<Stream>) -> f32 {
    const BYTES: usize = 16 * 1024 * 1024;
    const COPIES: usize = 8;
    let Ok(host) = PinnedHostBuffer::<u8>::zeroed(ctx, BYTES) else {
        return 0.0;
    };
    let Ok(dev) = DeviceBuffer::<u8>::zeroed(stream, BYTES) else {
        return 0.0;
    };
    let ptr = dev.cu_deviceptr();
    unsafe {
        if cuda_core::memory::memcpy_htod_async(ptr, host.as_ptr(), BYTES, stream.cu_stream())
            .is_err()
        {
            return 0.0;
        }
    }
    if stream.synchronize().is_err() {
        return 0.0;
    }
    let t = std::time::Instant::now();
    for _ in 0..COPIES {
        unsafe {
            if cuda_core::memory::memcpy_htod_async(ptr, host.as_ptr(), BYTES, stream.cu_stream())
                .is_err()
            {
                return 0.0;
            }
        }
    }
    if stream.synchronize().is_err() {
        return 0.0;
    }
    let secs = t.elapsed().as_secs_f64();
    if secs <= 0.0 {
        0.0
    } else {
        (BYTES * COPIES) as f32 / (secs as f32 * 1e9)
    }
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
        let kv_stream = stream
            .fork()
            .map_err(|e| ModelError(format!("kv stream fork: {e:?}")))?;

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
        let h2d_gbs = probe_h2d_gbs(&ctx, &stream);
        Ok(Gpu {
            ctx,
            stream,
            copy_stream,
            kv_stream,
            device_name,
            total_vram: total,
            budget_bytes: budget,
            reserve_bytes: reserve,
            h2d_gbs,
            cublas: std::sync::OnceLock::new(),
        })
    }

    /// Lazy cuBLAS handle for prompt dense GEMMs. The library is loaded with
    /// `dlopen` and the handle is bound to the compute stream.
    pub fn cublas(&self) -> Option<&crate::backend::nvidia::cublas::Cublas> {
        self.cublas
            .get_or_init(|| {
                if crate::backend::nvidia::cublas_enabled() {
                    let c = crate::backend::nvidia::cublas::Cublas::new(
                        self.stream.cu_stream() as usize
                    );
                    if c.is_none() {
                        eprintln!("nvidia: cuBLAS unavailable; using custom dense GEMM kernels");
                    }
                    c
                } else {
                    None
                }
            })
            .as_ref()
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
