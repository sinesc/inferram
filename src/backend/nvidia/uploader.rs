//! Expert bytes are staged and copied on dedicated worker threads.
//!
//! Why this exists (`dev/plans/nvidia-backend-plan.md`, P9 diagnosis): decode is
//! one host thread issuing ~1700 kernel launches per token. Copying an expert
//! straight out of the GGUF mmap is a *pageable* host-to-device transfer, and
//! `cuMemcpyHtoDAsync` from pageable memory does not return until the driver has
//! pinned and bounced the bytes: measured 246 us per 1.81 MiB blob, 7.4 GB/s on a
//! link that sustains 35 GB/s. That parked the compute thread for 4.8 ms/token on
//! GPU0 and 9.3 ms/token on GPU1, which is the whole ~25% of wall time that
//! `nvtop` reports as idle.
//!
//! Here the compute thread only posts jobs. A worker `pread`s the file into a
//! pinned ring slot (page-cache hits, and any fault happens off the critical
//! path), issues a *pinned* copy that returns in single-digit microseconds, and
//! publishes the expert's slot-table entry on the same stream.
//!
//! Destinations are **slab slots**: each MoE layer owns three contiguous slabs
//! (`LayerSlab` in `weights.rs`) and a slot is a fixed slice of each. The host
//! reserves a slot before submitting a job, so an upload never allocates: the
//! buffer pool and the out-of-memory retry path are gone.
//!
//! The stream-ordering rules (P10d):
//!
//! - A job's three copies, the slot-table entry and the doorbell all go on
//!   `copy_stream` in that order. The doorbell's stream write carries the default
//!   fence, so a kernel that observes the doorbell with an acquire load sees the
//!   entry and the bytes - that is what lets `moe_wait` replace the old
//!   compute-stream wait.
//! - A finished job becomes a *cache entry* only once [`CudaEvent::query`] reports
//!   its event complete (`weights.rs::publish_ready`), so a cache hit never needs
//!   cross-stream ordering; the device already has the bytes via the doorbell.
//! - Reusing a slot after an eviction needs no fence: `weights.rs`'s pin rule
//!   guarantees the victim is not an expert the token in flight selected, earlier
//!   tokens completed, and no later token has launched.
//!
//! Errors travel back per job instead of being logged: a failed demand upload
//! stops the token and is reported to the caller, and prefill treats a failure as
//! "stop being optimistic".

use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::ErrorKind;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cuda_core::{CudaEvent, PinnedHostBuffer};

use crate::backend::cpu::model::ModelError;
use crate::backend::nvidia::device::Gpu;
use crate::backend::R;

/// One expert upload: where its bytes come from and where they go.
pub struct Job {
    pub key: (u32, u32),
    /// Source pointer per part in `EXPERT_TENSORS` order: a stable pinned
    /// address inside the host expert arena (0 when there is no arena).
    pub src: [usize; 3],
    /// byte length per part
    pub len: [usize; 3],
    /// fallback file offset per part, used when `src[i] == 0`
    pub off: [u64; 3],
    /// device addresses of the three slab slots this expert was given
    pub dst: [u64; 3],
    /// device address of this expert's 24-byte slot-table entry
    pub entry: u64,
    /// device address of this expert's doorbell word (one per (layer, expert)),
    /// rung after the entry is written so a waiting kernel can proceed
    pub doorbell: u64,
    /// a demand job jumps ahead of prefill work: a token is waiting on it
    pub urgent: bool,
}

/// A finished job: `(layer, expert, was a demand job, result)`. The event was
/// recorded on the copy stream after the three copies, the slot-table entry and
/// the doorbell, so waiting on it orders a kernel after all of them.
pub type Outcome = (u32, u32, bool, R<CudaEvent>);

/// Everything a worker needs that outlives the job it is running.
pub struct Ctx {
    pub gpu: Arc<Gpu>,
    pub file: Arc<File>,
    /// bytes read from the file into pinned staging (diagnostics)
    pub staged: AtomicU64,
    /// bytes copied straight from the host arena, bypassing file reads
    pub arena_bytes: AtomicU64,
    /// jobs served from the arena vs from the file (diagnostics)
    pub arena_jobs: AtomicU64,
    pub file_jobs: AtomicU64,
    /// worker host time, ns: how long the workers are busy, which is time the
    /// decode thread is no longer spending
    pub busy_ns: AtomicU64,
    pub done: AtomicU64,
    pub fails: AtomicU64,
}

impl Ctx {
    pub fn new(gpu: Arc<Gpu>, path: &std::path::Path) -> R<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| ModelError(format!("open {}: {e}", path.display())))?;
        Ok(Ctx {
            gpu,
            file: Arc::new(file),
            staged: AtomicU64::new(0),
            arena_bytes: AtomicU64::new(0),
            arena_jobs: AtomicU64::new(0),
            file_jobs: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            done: AtomicU64::new(0),
            fails: AtomicU64::new(0),
        })
    }
}

/// Write (or with `None`, clear) one slot-table entry on `stream`.
///
/// The entry is three `u64` device addresses; there is no 24-byte stream write
/// primitive, so each address is two 32-bit `cuStreamWriteValue32_v2` operations.
/// This has to be a **copy-engine** operation and never a kernel: a publishing
/// kernel would need SMs that kernels waiting on this entry are holding.
///
/// The default flag includes a stream-scoped memory barrier, so whatever the same
/// stream copied before this write is visible to a later reader; the 64-bit split
/// is invisible because the reader is ordered after the whole stream write (and
/// P10d's doorbell is written after it too).
pub fn write_u32(stream: &cuda_core::Stream, addr: u64, val: u32) -> R<()> {
    use cuda_core::sys as cb;
    let r = unsafe {
        cb::cuStreamWriteValue32_v2(
            stream.cu_stream(),
            addr,
            val,
            cb::CUstreamWriteValue_flags_enum_CU_STREAM_WRITE_VALUE_DEFAULT,
        )
    };
    if r != cb::cudaError_enum_CUDA_SUCCESS {
        return Err(ModelError(format!("stream write at {addr:#x}: {r}")));
    }
    Ok(())
}

pub fn write_entry(stream: &cuda_core::Stream, entry: u64, vals: Option<[u64; 3]>) -> R<()> {
    let v = vals.unwrap_or([0u64; 3]);
    for (i, &val) in v.iter().enumerate() {
        let addr = entry + (i * 8) as u64;
        write_u32(stream, addr, (val & 0xffff_ffff) as u32)?;
        write_u32(stream, addr + 4, (val >> 32) as u32)?;
    }
    Ok(())
}

struct State {
    jobs: VecDeque<Job>,
    done: VecDeque<Outcome>,
    /// keys queued, in flight, or awaiting pickup: keeps a demand miss from
    /// starting a second copy of bytes that are already on their way
    promised: HashSet<(u32, u32)>,
    /// background (non-urgent) jobs queued or in flight: what the prefetch
    /// pacing in `weights.rs` bounds, so a demand copy never queues behind a
    /// deep backlog of speculative work
    prefetch_out: usize,
    quit: bool,
}

pub struct Uploader {
    st: Arc<Mutex<State>>,
    /// workers wait here for jobs
    work: Arc<Condvar>,
    /// the compute thread waits here for a specific result
    made: Arc<Condvar>,
    ctx: Arc<Ctx>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

/// Worker count. The reads and the copy issues are cheap and mostly wait on the
/// link, so a few workers overlap them; the machine has 16 cores and decode needs
/// one. More workers also shorten a layer's demand wait, since its misses are
/// fetched in parallel (see `NvWeights::post_expert`). With the host arena the
/// workers only issue pinned copies, so the right count is a link property -
/// `INFERRAM_UPLOAD_WORKERS` lets benchmarks A/B it (dev/doc/env-vars.md).
fn workers() -> usize {
    std::env::var("INFERRAM_UPLOAD_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .clamp(1, 16)
}
/// Pinned ring slots per worker: 8 x ~896 KiB in flight per worker, which the x16
/// link drains in a few hundred microseconds, so a worker rarely waits to recycle.
const SLOTS: usize = 8;
/// Bug guard, not a limit the workload should reach: a demand miss may wait this
/// long before the caller reports a failure instead of hanging.
const WAIT_LIMIT: Duration = Duration::from_secs(20);

impl Uploader {
    /// `slot_bytes` must be at least the largest single tensor of any job.
    pub fn start(ctx: Arc<Ctx>, slot_bytes: usize) -> R<Self> {
        let me = Self {
            st: Arc::new(Mutex::new(State {
                jobs: VecDeque::new(),
                done: VecDeque::new(),
                promised: HashSet::new(),
                prefetch_out: 0,
                quit: false,
            })),
            work: Arc::new(Condvar::new()),
            made: Arc::new(Condvar::new()),
            ctx,
            threads: Mutex::new(Vec::new()),
        };
        for i in 0..workers() {
            let (ctx, st, work, made) = (
                me.ctx.clone(),
                me.st.clone(),
                me.work.clone(),
                me.made.clone(),
            );
            let h = std::thread::Builder::new()
                .name(format!("nvupload{i}"))
                .spawn(move || worker(ctx, st, work, made, slot_bytes))
                .map_err(|e| ModelError(format!("spawn upload worker: {e}")))?;
            me.threads.lock().unwrap().push(h);
        }
        Ok(me)
    }

    /// Queue a blob for upload. Returns false when the key is already promised, in
    /// which case the caller waits for the existing job instead of paying for a
    /// second copy of the same bytes. An urgent request for a still-queued job
    /// moves it to the front.
    pub fn submit(&self, job: Job) -> bool {
        let mut s = self.st.lock().unwrap();
        if s.promised.contains(&job.key) {
            if job.urgent {
                if let Some(i) = s.jobs.iter().position(|j| j.key == job.key) {
                    let j = s.jobs.remove(i).expect("position");
                    s.jobs.push_front(j);
                }
            }
            return false;
        }
        s.promised.insert(job.key);
        if job.urgent {
            s.jobs.push_front(job);
        } else {
            s.prefetch_out += 1;
            s.jobs.push_back(job);
        }
        drop(s);
        self.work.notify_one();
        true
    }

    /// A key whose bytes are queued, in flight, or finished and not yet collected.
    pub fn promised(&self, key: (u32, u32)) -> bool {
        self.st.lock().unwrap().promised.contains(&key)
    }

    pub fn queued(&self) -> usize {
        self.st.lock().unwrap().jobs.len()
    }

    /// Jobs the workers have finished so far (lock-free hint the decode thread
    /// polls to decide whether an upload may need publishing).
    pub fn finished(&self) -> u64 {
        self.ctx.done.load(Ordering::Relaxed)
    }

    /// How many blobs the queue has claimed. Those bytes are VRAM the moment a
    /// worker picks the job up, but the cache does not count them yet, so prefill
    /// pacing has to subtract them from the cap itself.
    pub fn promised_n(&self) -> usize {
        self.st.lock().unwrap().promised.len()
    }

    /// Take every finished job whose copy the driver already completed. Used by the
    /// prefill publisher: publishing only after the event cleared is what keeps a
    /// cache hit free of cross-stream ordering.
    pub fn take_ready(&self) -> Vec<Outcome> {
        let mut out = Vec::new();
        let mut s = self.st.lock().unwrap();
        let mut i = 0;
        while i < s.done.len() {
            let ready = match &s.done[i].3 {
                Ok(ev) => ev.query().unwrap_or(true),
                // failures carry no ordering requirement
                Err(_) => true,
            };
            if ready {
                let o = s.done.remove(i).expect("index");
                s.promised.remove(&(o.0, o.1));
                if !o.2 {
                    s.prefetch_out = s.prefetch_out.saturating_sub(1);
                }
                out.push(o);
            } else {
                i += 1;
            }
        }
        out
    }

    /// Block until this exact key has been uploaded, or the worker failed. Only the
    /// demand path may do this: it is the one place where a token cannot continue
    /// without the bytes.
    pub fn wait_for(&self, key: (u32, u32)) -> R<CudaEvent> {
        let t0 = Instant::now();
        let mut s = self.st.lock().unwrap();
        loop {
            if let Some(i) = s.done.iter().position(|o| (o.0, o.1) == key) {
                let (_, _, urgent, res) = s.done.remove(i).expect("position");
                s.promised.remove(&key);
                if !urgent {
                    s.prefetch_out = s.prefetch_out.saturating_sub(1);
                }
                return res;
            }
            if s.quit || !s.promised.contains(&key) {
                return Err(ModelError(format!("upload queue has no job for {key:?}")));
            }
            let (guard, wait) = self
                .made
                .wait_timeout(s, Duration::from_millis(200))
                .map_err(|e| ModelError(format!("upload wait: {e}")))?;
            s = guard;
            if wait.timed_out() && t0.elapsed() > WAIT_LIMIT {
                return Err(ModelError(format!("upload wait timeout on {key:?}")));
            }
        }
    }

    /// Abandon queued prefill work; demand jobs stay because a token is waiting on
    /// them. Returns the keys that were dropped, so the caller can release the
    /// slab slots it had reserved for them (a job that is already running is kept:
    /// its slot must stay reserved until its outcome is collected).
    pub fn cancel_prefill(&self) -> Vec<(u32, u32)> {
        let mut s = self.st.lock().unwrap();
        let mut keep = VecDeque::new();
        let mut dropped = Vec::new();
        while let Some(j) = s.jobs.pop_front() {
            if j.urgent {
                keep.push_back(j);
            } else {
                s.promised.remove(&j.key);
                s.prefetch_out = s.prefetch_out.saturating_sub(1);
                dropped.push(j.key);
            }
        }
        s.jobs = keep;
        dropped
    }

    /// Raise a queued job to the front (a token is now waiting on it).
    pub fn promote(&self, key: (u32, u32)) {
        let mut s = self.st.lock().unwrap();
        if let Some(i) = s.jobs.iter().position(|j| j.key == key) {
            if let Some(mut j) = s.jobs.remove(i) {
                if !j.urgent {
                    s.prefetch_out = s.prefetch_out.saturating_sub(1);
                }
                j.urgent = true;
                s.jobs.push_front(j);
            }
        }
    }

    /// Background jobs currently queued or in flight.
    pub fn prefetch_outstanding(&self) -> usize {
        self.st.lock().unwrap().prefetch_out
    }

    /// Stop the workers and join them. Safe to call more than once.
    pub fn stop(&self) {
        self.st.lock().unwrap().quit = true;
        self.work.notify_all();
        self.made.notify_all();
        let handles: Vec<JoinHandle<()>> = self.threads.lock().unwrap().drain(..).collect();
        for h in handles {
            let _ = h.join();
        }
    }

    /// (MiB staged from file, MiB copied from arena, worker busy ms, jobs
    /// done, jobs failed, arena jobs, file jobs)
    pub fn stats(&self) -> (u64, u64, f64, u64, u64, u64, u64) {
        (
            self.ctx.staged.load(Ordering::Relaxed) / (1024 * 1024),
            self.ctx.arena_bytes.load(Ordering::Relaxed) / (1024 * 1024),
            self.ctx.busy_ns.load(Ordering::Relaxed) as f64 / 1e6,
            self.ctx.done.load(Ordering::Relaxed),
            self.ctx.fails.load(Ordering::Relaxed),
            self.ctx.arena_jobs.load(Ordering::Relaxed),
            self.ctx.file_jobs.load(Ordering::Relaxed),
        )
    }
}

/// A worker's private pinned staging slot.
struct Slot {
    buf: PinnedHostBuffer<u8>,
    /// records the copy that last read this slot. Reused rather than recreated:
    /// `cuEventDestroy` blocks on pending work, and the P9 trace counted ~58
    /// event create/destroy pairs per token from allocation churn alone.
    ev: CudaEvent,
}

fn worker(
    ctx: Arc<Ctx>,
    st: Arc<Mutex<State>>,
    work: Arc<Condvar>,
    made: Arc<Condvar>,
    slot_bytes: usize,
) {
    let mut ring: Vec<Slot> = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        match PinnedHostBuffer::zeroed(&ctx.gpu.ctx, slot_bytes)
            .ok()
            .zip(ctx.gpu.copy_stream.record_event(None).ok())
        {
            Some((buf, ev)) => ring.push(Slot { buf, ev }),
            None => break,
        }
    }
    if ring.is_empty() {
        // Not fatal: arena-sourced jobs copy straight from the host arena
        // and need no staging slot. Only the file fallback is unusable.
        eprintln!("nvidia: expert upload staging unavailable, file-backed uploads disabled");
    }
    let mut rr = 0usize;
    loop {
        let job = {
            let mut s = st.lock().unwrap();
            loop {
                if s.quit {
                    return;
                }
                if let Some(j) = s.jobs.pop_front() {
                    break j;
                }
                let g = work.wait(s).expect("upload queue wait");
                s = g;
            }
        };
        let t0 = Instant::now();
        let res = upload_one(&ctx, &mut ring, &mut rr, &job);
        ctx.busy_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        match &res {
            Ok(_) => {
                ctx.done.fetch_add(1, Ordering::Relaxed);
                if job.src[0] != 0 {
                    ctx.arena_jobs.fetch_add(1, Ordering::Relaxed);
                    ctx.arena_bytes.fetch_add(
                        job.len.iter().map(|&l| l as u64).sum::<u64>(),
                        Ordering::Relaxed,
                    );
                } else {
                    ctx.file_jobs.fetch_add(1, Ordering::Relaxed);
                    ctx.staged.fetch_add(
                        job.len.iter().map(|&l| l as u64).sum::<u64>(),
                        Ordering::Relaxed,
                    );
                }
            }
            Err(_) => {
                ctx.fails.fetch_add(1, Ordering::Relaxed);
            }
        }
        st.lock()
            .unwrap()
            .done
            .push_back((job.key.0, job.key.1, job.urgent, res));
        made.notify_all();
    }
}

/// arena copy, or read -> pinned -> slab slot, then publish the slot-table entry.
fn upload_one(ctx: &Ctx, ring: &mut [Slot], rr: &mut usize, job: &Job) -> R<CudaEvent> {
    let cs = &ctx.gpu.copy_stream;
    if job.src[0] != 0 {
        // Arena job: the source bytes live in one stable (pinned when the
        // driver accepted the registration) allocation, so no staging slot,
        // no read, and no slot-recency wait - just the three copies.
        for i in 0..3 {
            if job.len[i] == 0 {
                return Err(ModelError(format!("upload: empty arena part {i}")));
            }
            // SAFETY: the arena outlives the uploader (field order in
            // NvWeights), the bytes are never written after load, and
            // `job.dst[i]` is the slab slot reserved for this job.
            unsafe {
                cuda_core::memory::memcpy_htod_async(
                    job.dst[i],
                    job.src[i] as *const u8,
                    job.len[i],
                    cs.cu_stream(),
                )
            }
            .map_err(|e| ModelError(format!("arena h2d: {e:?}")))?;
        }
        write_entry(cs, job.entry, Some(job.dst))?;
        write_u32(cs, job.doorbell, 1)?;
        return cs
            .record_event(None)
            .map_err(|e| ModelError(format!("record_event: {e:?}")));
    }
    for (i, (len, off)) in job.len.iter().zip(job.off.iter()).enumerate() {
        if ring.is_empty() {
            return Err(ModelError(
                "upload: no pinned staging slot available".into(),
            ));
        }
        if *len == 0 || *len > ring[0].buf.len() {
            return Err(ModelError(format!(
                "upload: bad expert slice length {len} (slot {})",
                ring[0].buf.len()
            )));
        }
        let slot = &mut ring[*rr % ring.len()];
        *rr += 1;
        // this slot may still be feeding the copy issued SLOTS jobs ago
        slot.ev
            .synchronize()
            .map_err(|e| ModelError(format!("upload slot wait: {e:?}")))?;
        ctx.file
            .read_exact_at(&mut slot.buf[..*len], *off)
            .map_err(|e| {
                let why = if e.kind() == ErrorKind::UnexpectedEof {
                    "short read"
                } else {
                    "read failed"
                };
                ModelError(format!("upload read {why} at {off}: {e}"))
            })?;
        // SAFETY: `slot.buf` is pinned host memory that is not written again
        // until `slot.ev` completes, and `job.dst[i]` is the slab slot the host
        // reserved for this job and will not hand out again until the outcome is
        // collected.
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                job.dst[i],
                slot.buf.as_ptr(),
                *len,
                cs.cu_stream(),
            )
        }
        .map_err(|e| ModelError(format!("expert h2d: {e:?}")))?;
        slot.ev
            .record(cs)
            .map_err(|e| ModelError(format!("upload slot record: {e:?}")))?;
    }
    // publish the pointer entry, then ring the doorbell, both on the same stream
    // so they are ordered behind the three copies above. The doorbell write's
    // default flag carries a stream-scoped system fence, which is what lets a
    // kernel that acquires the doorbell trust the entry and the bytes.
    write_entry(cs, job.entry, Some(job.dst))?;
    write_u32(cs, job.doorbell, 1)?;
    cs.record_event(None)
        .map_err(|e| ModelError(format!("record_event: {e:?}")))
}

impl Drop for Uploader {
    fn drop(&mut self) {
        self.stop();
    }
}
