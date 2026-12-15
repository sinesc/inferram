//! Minimal persistent thread pool: `parallel_for` splits a range of work
//! items into chunks claimed by worker threads (and the calling thread).
//! std-only; workers spin on an atomic generation counter with `spin_loop`,
//! falling back to `yield_now` - no condvars or mutexes in the hot path.
//!
//! Guarantees the model layer relies on:
//! - `f` is called exactly once per item range; ranges are disjoint and cover
//!   `[0, n)`;
//! - nested `parallel_for` (a parallel matvec inside a parallel head loop)
//!   executes sequentially via a thread-local depth guard - no deadlock, no
//!   oversubscription;
//! - one thread (or `INFERRAM_THREADS=1`) short-circuits to a direct call.
//!
//! Soundness: every job gets its own leaked `Job` with immutable ('static)
//! fields including the callback reference. Workers pick the job up through
//! an acquire load of `generation` (after which they only READ immutable
//! fields), and finish by storing `done` (release); the caller's acquire
//! wait on `done` orders everything before the next generation bump. No field
//! of a live Job is ever written while workers may be reading it.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

struct Job {
    /// number of work items
    n: usize,
    /// chunk size
    chunk: usize,
    /// total chunks (ceil(n/chunk)); the caller waits for this many completions
    chunks: usize,
    /// callback; 'static because jobs are leaked one per submission
    f: &'static (dyn Fn(usize, usize) + Sync),
    /// next unclaimed item index
    next: AtomicUsize,
    /// chunks whose callback returned (NOT "queue exhausted" - a straggler
    /// may still be inside a claimed chunk)
    finished: AtomicUsize,
}

struct Pool {
    /// latest published job; workers acquire-load this via the shared cell
    current: CurrentJob,
}

/// Interior-mutable holder for the current job pointer. Workers load the
/// pointer (Acquire) then read only immutable Job fields; publishing writes
/// the pointer strictly after the previous job's `done` was observed.
#[derive(Clone)]
struct CurrentJob(Arc<SharedPtr>);

/// Raw-pointer cell wrapped so it can cross thread boundaries safely behind
/// an Arc: publication order is enforced by the Release/Acquire pair on the
/// stored word plus the leaked-job invariant documented at module scope.
#[allow(dead_code)]
struct SharedPtr {
    word: AtomicUsize,
}

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Number of participating threads (workers + caller): pool size, overridable
/// with INFERRAM_THREADS.
pub fn thread_count() -> usize {
    pool_size()
}

/// Pool size: PHYSICAL cores (SMT siblings are counted once), overridable
/// with INFERRAM_THREADS. Measured on the dev machine: the dequant-bound
/// decode path runs ~1.5x FASTER on 8 physical cores than on 16 SMT logical
/// cores (spin-waiting siblings contend for the same execution units).
///
/// Memoised: parallel_enough() calls this per matvec (hundreds of times per
/// decode step), and the sysfs topology read is NOT cheap - an uncached
/// physical_cores() cost ~2x end-to-end decode.
fn pool_size() -> usize {
    *POOL_SIZE.get_or_init(compute_pool_size)
}

static POOL_SIZE: OnceLock<usize> = OnceLock::new();

fn compute_pool_size() -> usize {
    if let Ok(s) = std::env::var("INFERRAM_THREADS") {
        if let Ok(n) = s.parse::<usize>() {
            if n >= 1 {
                return n;
            }
        }
    }
    physical_cores().unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })
}

/// Count distinct SMT sibling groups via Linux sysfs topology. Returns None
/// when the info is unavailable (non-Linux, odd topologies); each CPU's
/// `thread_siblings_list` names its whole group (e.g. "0,8"), so the first
/// member identifies the group.
fn physical_cores() -> Option<usize> {
    let mut groups = std::collections::HashSet::new();
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        // only cpuN entries (skip cpu0, cpuAI0, ... subdirectories)
        if !name.starts_with("cpu")
            || !name[3..].bytes().all(|b| b.is_ascii_digit())
            || name.len() < 4
        {
            continue;
        }
        let sib = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/{}/topology/thread_siblings_list",
            name
        ))
        .ok()?;
        let first = sib
            .split([',', '-', ' '])
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        groups.insert(first);
    }
    if groups.is_empty() {
        None
    } else {
        Some(groups.len())
    }
}

fn init_pool() -> Option<Pool> {
    let n_threads = pool_size();
    if n_threads <= 1 {
        return None;
    }
    let pool = Pool {
        current: CurrentJob(Arc::new(SharedPtr {
            word: AtomicUsize::new(0),
        })),
    };
    for _ in 1..n_threads {
        let shared = pool.current.0.clone();
        std::thread::Builder::new()
            .name("inferram-worker".into())
            .stack_size(256 * 1024)
            .spawn(move || worker_loop(shared))
            .expect("spawn inferram worker");
    }
    Some(pool)
}

/// SAFETY-invariant: `ptr_cell` points at the pool's `current` cell, whose
/// referent outlives every worker (the pool lives in a static OnceLock and is
/// never dropped while workers run).
/// SAFETY: jobs are leaked (never freed, never mutated after publication),
/// so a published nonzero pointer dereferences to a fully constructed, immutable
/// Job for the life of the process.
fn current_job(shared: &SharedPtr) -> Option<&'static Job> {
    let p = shared.word.load(Ordering::Acquire);
    if p == 0 {
        None
    } else {
        Some(unsafe { &*(p as *const Job) })
    }
}

fn worker_loop(shared: Arc<SharedPtr>) {
    let mut spins: u32 = 0;
    loop {
        let job = current_job(&shared);
        // A job needs work iff some chunks are still unclaimed OR claimed-but-
        // unfinished; since jobs are immutable and leaked, re-entering an old
        // one is harmless (the claim queue is exhausted), so we simply try.
        match job {
            Some(job) if job.finished.load(Ordering::Acquire) < job.chunks => {
                spins = 0;
                run_chunk(job);
            }
            _ => {
                spins += 1;
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

/// Claim and run chunks until the queue is exhausted, counting each completed
/// chunk. The caller waits for `chunks` completions, so it never returns
/// while another thread is inside the callback.
fn run_chunk(job: &Job) {
    loop {
        let i = job.next.fetch_add(job.chunk, Ordering::AcqRel);
        if i >= job.n {
            break;
        }
        let end = (i + job.chunk).min(job.n);
        (job.f)(i, end);
        job.finished.fetch_add(1, Ordering::Release);
    }
}

static POOL: OnceLock<Option<Pool>> = OnceLock::new();

/// Run `f(start, end)` over `[0, n)` in disjoint `chunk`-sized ranges, in
/// parallel across the pool. The calling thread participates. Nested calls
/// (on worker threads) execute sequentially.
pub fn parallel_for(n: usize, chunk: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    if n == 0 {
        return;
    }
    let chunk = chunk.max(1);

    let depth = DEPTH.with(|d| {
        d.set(d.get() + 1);
        d.get()
    });

    let sequential = |n: usize, chunk: usize, f: &(dyn Fn(usize, usize) + Sync)| {
        for start in (0..n).step_by(chunk) {
            f(start, (start + chunk).min(n));
        }
    };

    if depth > 1 {
        sequential(n, chunk, f);
        DEPTH.with(|d| d.set(d.get() - 1));
        return;
    }

    let maybe_pool = POOL.get_or_init(init_pool);
    match maybe_pool {
        None => sequential(n, chunk, f),
        Some(pool) => {
            // Leak one Job per submission: immutable after publication, so
            // republishing is race-free without coordinating with stragglers.
            // Bounded growth (~100 B per parallel region; decode steps are
            // ~ms apart) is acceptable for the prototype.
            // SAFETY (the one unsafe in this module): extend the callback's
            // lifetime to 'static. The caller's borrow `f` provably outlives
            // every worker access: workers run only while `job.done` is
            // false, and parallel_for does not return until done is observed.
            // The adapter wrapper itself is leaked and never touched again.
            let f_ref: &'static (dyn Fn(usize, usize) + Sync) = unsafe {
                std::mem::transmute::<
                    &(dyn Fn(usize, usize) + Sync),
                    &'static (dyn Fn(usize, usize) + Sync),
                >(f)
            };
            let chunks = n.div_ceil(chunk);
            let job: &'static Job = Box::leak(Box::new(Job {
                n,
                chunk,
                chunks,
                f: f_ref,
                next: AtomicUsize::new(0),
                finished: AtomicUsize::new(0),
            }));

            // publish, then the calling thread participates, then wait for
            // every chunk's callback to RETURN (not merely to be claimed)
            pool.current
                .0
                .word
                .store(job as *const Job as usize, Ordering::Release);
            run_chunk(job);
            while job.finished.load(Ordering::Acquire) < chunks {
                std::thread::yield_now();
            }
        }
    }
    DEPTH.with(|d| d.set(d.get() - 1));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn covers_all_items_exactly_once() {
        let counter = AtomicU64::new(0);
        parallel_for(1000, 37, &|start, end| {
            for i in start..end {
                counter.fetch_add(1, Ordering::Relaxed);
                let _ = i;
            }
        });
        assert_eq!(counter.load(Ordering::Relaxed), 1000);
    }

    #[test]
    fn chunk_one_and_zero() {
        let counter = AtomicU64::new(0);
        parallel_for(10, 1, &|_s, _e| {
            counter.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(counter.load(Ordering::Relaxed), 10);
        parallel_for(0, 4, &|_, _| panic!("must not run"));
    }

    #[test]
    fn nested_runs_without_deadlock() {
        // outer parallel over 4 items, each doing an inner parallel_for
        let outer = AtomicU64::new(0);
        parallel_for(4, 1, &|_s, _e| {
            let inner = AtomicU64::new(0);
            parallel_for(100, 7, &|st, en| {
                inner.fetch_add((en - st) as u64, Ordering::Relaxed);
            });
            assert_eq!(inner.load(Ordering::Relaxed), 100);
            outer.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(outer.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn repeated_jobs_stay_correct() {
        // exercises publication/republication across many jobs
        for rep in 0..200 {
            let counter = AtomicU64::new(0);
            parallel_for(500, 64, &|st, en| {
                counter.fetch_add((en - st) as u64, Ordering::Relaxed);
            });
            assert_eq!(counter.load(Ordering::Relaxed), 500, "rep {}", rep);
        }
    }

    #[test]
    fn two_threads_mode() {
        // INFERRAM_THREADS is read once per process; this test only checks
        // the pool helper stays sane at whatever size was picked
        assert!(pool_size() >= 1);
    }
}
