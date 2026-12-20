//! Persistent host expert arena (strata-parity plan P11 phase 1.1).
//!
//! The file-backed uploader reads a blob's three parts with `pread` into
//! pinned staging slots on every cache miss. On the first prompt of a process
//! that is a page-cache cliff: a cold 4K prompt staged ~48 GiB through the
//! disk stack and took 10.3 s vs 2.6 s warm. Strata instead holds every
//! expert part in one stable host allocation loaded at model open, so a
//! device upload is a single pinned copy from a stable source address.
//!
//! The arena is optional by design: it is only loaded when it fits host RAM
//! (see `fits_host_ram`), and the file-backed uploader stays the fallback.
//! Pages are registered with `cuHostRegister` when the driver accepts them;
//! if registration fails the bytes stay pageable and copies simply take the
//! driver's bounce path (still correct, just slower).

use std::ffi::{c_int, c_uint, c_void};
use std::fs::File;
use std::io::ErrorKind;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use crate::backend::cpu::model::ModelError;
use crate::backend::R;

/// One expert part's span inside the arena buffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct PartSpan {
    pub off: usize,
    pub len: usize,
}

/// Per-tensor descriptor: absolute file offset of expert 0's slice and the
/// per-expert stride. A layer without experts uses all-zero spans, and its
/// arena spans stay zero-length.
#[derive(Clone, Copy, Debug, Default)]
pub struct TensorSpan {
    pub file_off: u64,
    pub per_expert: usize,
}

/// Arena layout spec: `layers[layer][part]` in `EXPERT_TENSORS` order.
pub struct ArenaSpec {
    pub n_expert: usize,
    pub layers: Vec<[TensorSpan; 3]>,
}

impl ArenaSpec {
    /// Total bytes the arena must hold.
    pub fn total_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|p| {
                p.iter()
                    .map(|t| t.per_expert * self.n_expert)
                    .sum::<usize>()
            })
            .sum()
    }

    /// Host-RAM preflight: enable the arena when `total_bytes` fits into
    /// `MemAvailable` minus `headroom_bytes`. Without `/proc/meminfo` the
    /// check passes and the allocation itself reports the failure.
    pub fn fits_host_ram(&self, headroom_bytes: usize) -> bool {
        let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
            return true;
        };
        let available_kib = text
            .lines()
            .find_map(|l| l.strip_prefix("MemAvailable:"))
            .and_then(|r| r.split_whitespace().next())
            .and_then(|n| n.parse::<u64>().ok());
        let Some(kib) = available_kib else {
            return true;
        };
        let need = self.total_bytes().saturating_add(headroom_bytes) as u64;
        need <= kib * 1024
    }
}

/// One stable host allocation holding every expert part of every layer,
/// indexed `layer * n_expert + expert`.
pub struct HostArena {
    buf: Vec<u8>,
    /// indexed `layer * n_expert + expert`, parts in `EXPERT_TENSORS` order
    spans: Vec<[PartSpan; 3]>,
    /// whether `cuHostRegister` accepted the buffer (diagnostics)
    registered: bool,
}

// SAFETY: the buffer is written only during `load` (before the arena is
// shared) and read afterwards; copies from it are stream-ordered by the
// uploader, and the arena outlives the uploader by construction (field
// order in `NvWeights`: the uploader drops and joins its workers first).
unsafe impl Send for HostArena {}
unsafe impl Sync for HostArena {}

impl HostArena {
    /// Load every expert part into one allocation. Reads run on parallel
    /// worker threads, one contiguous read per (layer, tensor). Returns the
    /// arena and the load time in ms.
    pub fn load(path: &Path, spec: &ArenaSpec) -> R<(HostArena, f64)> {
        let total = spec.total_bytes();
        if total == 0 {
            return Err(ModelError("expert arena: nothing to load".into()));
        }
        let file = File::open(path)
            .map_err(|e| ModelError(format!("arena open {}: {e}", path.display())))?;
        let t0 = Instant::now();
        let mut buf = vec![0u8; total];
        // Assign spans and collect read tasks. Cursor order is deterministic,
        // so `src()` indices are stable for the arena's life.
        let mut spans = vec![[PartSpan::default(); 3]; spec.layers.len() * spec.n_expert];
        let mut cursor = 0usize;
        // (file off, arena off, len) per non-empty (layer, tensor)
        let mut tasks: Vec<(u64, usize, usize)> = Vec::new();
        for (li, parts) in spec.layers.iter().enumerate() {
            for (pi, t) in parts.iter().enumerate() {
                let len = t.per_expert * spec.n_expert;
                let base = cursor;
                if len > 0 {
                    tasks.push((t.file_off, base, len));
                }
                for e in 0..spec.n_expert {
                    spans[li * spec.n_expert + e][pi] = PartSpan {
                        off: base + e * t.per_expert,
                        len: t.per_expert,
                    };
                }
                cursor += len;
            }
        }
        if cursor != total {
            return Err(ModelError(format!(
                "arena layout mismatch: {cursor} planned, {total} expected"
            )));
        }
        // Parallel contiguous reads. Each task owns a disjoint range of the
        // buffer, so workers take mutable slices through a raw pointer; the
        // disjointness of task ranges is what makes this safe.
        struct BufPtr(*mut u8);
        // SAFETY: the pointer is the arena buffer; tasks hand out disjoint
        // ranges and the buffer outlives the scope.
        unsafe impl Send for BufPtr {}
        // SAFETY: same as Send - concurrent access is to disjoint ranges.
        unsafe impl Sync for BufPtr {}
        let bufp = BufPtr(buf.as_mut_ptr());
        // Bind by reference: the closures would otherwise capture the raw
        // pointer field itself, which is not `Send`.
        let bufp = &bufp;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 8);
        let fail: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..n_threads {
                let fail = &fail;
                let next = &next;
                let tasks = &tasks;
                let file = &file;
                scope.spawn(move || loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= tasks.len() {
                        return;
                    }
                    let (file_off, aoff, len) = tasks[i];
                    // SAFETY: task ranges are disjoint by construction (the
                    // cursor walk assigns each byte to exactly one task).
                    let dst = unsafe { std::slice::from_raw_parts_mut(bufp.0.add(aoff), len) };
                    if let Err(e) = file.read_exact_at(dst, file_off) {
                        let why = if e.kind() == ErrorKind::UnexpectedEof {
                            "short read"
                        } else {
                            "read failed"
                        };
                        *fail.lock().unwrap() =
                            Some(format!("arena read {why} at {file_off}: {e}"));
                        return;
                    }
                });
            }
        });
        if let Some(msg) = fail.lock().unwrap().take() {
            return Err(ModelError(msg));
        }
        // Try to pin the whole buffer. Failure is not fatal: the bytes stay
        // valid, only copies lose the pinned fast path.
        let registered = register(buf.as_ptr(), total);
        Ok((
            HostArena {
                buf,
                spans,
                registered,
            },
            t0.elapsed().as_secs_f64() * 1e3,
        ))
    }

    /// Source pointer + length for `(layer * n_expert + expert, part)`.
    /// Returns a null pointer for zero-length spans so callers can fall back.
    pub fn src(&self, idx: usize, part: usize) -> (*const u8, usize) {
        let s = self.spans[idx][part];
        if s.len == 0 {
            return (std::ptr::null(), 0);
        }
        unsafe { (self.buf.as_ptr().add(s.off), s.len) }
    }

    pub fn bytes(&self) -> usize {
        self.buf.len()
    }

    pub fn registered(&self) -> bool {
        self.registered
    }
}

/// `cuMemHostRegister_v2` / `cuMemHostUnregister` via the driver library.
/// The bindings crate does not shim these symbols, so resolve them directly
/// (same pattern as `cublas.rs`). Registration flags: 0 - the arena only
/// needs pinned DMA copies, not device-space mapping.
fn libcuda() -> Option<&'static libloading::Library> {
    static LIB: std::sync::OnceLock<Option<libloading::Library>> = std::sync::OnceLock::new();
    LIB.get_or_init(|| unsafe { libloading::Library::new("libcuda.so.1").ok() })
        .as_ref()
}

fn register(ptr: *const u8, bytes: usize) -> bool {
    let Some(lib) = libcuda() else {
        eprintln!("nvidia: expert arena: libcuda unavailable, keeping pageable host memory");
        return false;
    };
    let found = unsafe {
        lib.get::<unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int>(
            b"cuMemHostRegister_v2",
        )
    };
    let Ok(sym) = found else {
        eprintln!("nvidia: expert arena: cuMemHostRegister_v2 symbol missing, staying pageable");
        return false;
    };
    let r = unsafe { sym(ptr as *mut c_void, bytes, 0) };
    if r != 0 {
        eprintln!(
            "nvidia: expert arena cuMemHostRegister failed ({r}); keeping pageable host memory"
        );
        false
    } else {
        true
    }
}

fn unregister(ptr: *const u8) {
    if let Some(lib) = libcuda() {
        let found = unsafe {
            lib.get::<unsafe extern "C" fn(*mut c_void) -> c_int>(b"cuMemHostUnregister")
        };
        if let Ok(sym) = found {
            unsafe { sym(ptr as *mut c_void) };
        }
    }
}

impl Drop for HostArena {
    fn drop(&mut self) {
        if self.registered {
            unregister(self.buf.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_index_layer_and_expert_contiguously() {
        // two layers, 3 experts; part lengths differ per layer like Unsloth
        // Dynamic does. Layer 1 has no experts (all-zero spans).
        let dir = std::env::temp_dir().join("inferram-arena-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("arena.bin");
        let l0 = [2usize, 3, 4];
        let n = 3;
        let mut data: Vec<u8> = Vec::new();
        // file: L0 gate | L0 up | L0 down, each n * per_expert, byte value =
        // a unique tag per part so reads can be verified
        for (pi, &per) in l0.iter().enumerate() {
            for e in 0..n {
                for _ in 0..per {
                    data.push((pi * 10 + e) as u8);
                }
            }
        }
        std::fs::write(&path, &data).unwrap();
        let mut off = 0u64;
        let mut l0spans = [TensorSpan::default(); 3];
        for (pi, &per) in l0.iter().enumerate() {
            l0spans[pi] = TensorSpan {
                file_off: off,
                per_expert: per,
            };
            off += (per * n) as u64;
        }
        let spec = ArenaSpec {
            n_expert: n,
            layers: vec![l0spans, [TensorSpan::default(); 3]],
        };
        assert_eq!(spec.total_bytes(), (2 + 3 + 4) * n);
        let (arena, _ms) = HostArena::load(&path, &spec).unwrap();
        assert_eq!(arena.bytes(), (2 + 3 + 4) * n);
        // layer 0, expert 1, each part reads back its tag pattern
        for (pi, &per) in l0.iter().enumerate() {
            // layer 0, expert 1 -> index 0 * n + 1
            let (p, len) = arena.src(1, pi);
            assert_eq!(len, per);
            let slice = unsafe { std::slice::from_raw_parts(p, len) };
            assert_eq!(slice[0], (pi * 10 + 1) as u8);
            assert!(slice.iter().all(|&b| b == (pi * 10 + 1) as u8));
        }
        // layer 1 has zero spans -> null pointer, caller falls back
        // layer 1 starts at index n
        assert_eq!(arena.src(n + 2, 0), (std::ptr::null(), 0));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn preflight_reads_mem_available() {
        // geometry is arbitrary here; only the arithmetic matters. With a
        // huge requirement the check must fail whenever /proc/meminfo is
        // readable, and pass when it is not.
        let spec = ArenaSpec {
            n_expert: 1,
            layers: vec![
                [TensorSpan {
                    file_off: 0,
                    per_expert: 1 << 40,
                }; 3],
            ],
        };
        assert!(!spec.fits_host_ram(4 << 30));
        let tiny = ArenaSpec {
            n_expert: 1,
            layers: vec![
                [TensorSpan {
                    file_off: 0,
                    per_expert: 64,
                }; 3],
            ],
        };
        assert!(tiny.fits_host_ram(0));
    }
}
