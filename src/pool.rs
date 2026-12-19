//! Minimal persistent thread pool: `parallel_for` splits a range of work
//! items into chunks claimed by worker threads (and the calling thread).
//! std-only; workers spin on an atomic generation counter with `spin_loop`,
//! back off to `yield_now`, then PARK on a condvar, so an idle process costs
//! nothing. The mutex guards sleep/wake only - the hot claim path stays
//! lock-free.
//!
//! Guarantees the model layer relies on:
//! - `f` is called exactly once per item range; ranges are disjoint and cover
//!   `[0, n)`;
//! - nested `parallel_for` (a parallel matvec inside a parallel head loop)
//!   executes sequentially via a thread-local depth guard - no deadlock, no
//!   oversubscription;
//! - one thread (or `--threads 1`) short-circuits to a direct call;
//! - idle workers park after ~2 ms: a server between requests uses no CPU.
//!
//! Soundness: every job gets its own leaked `Job` with immutable ('static)
//! fields including the callback reference. Workers pick the job up through
//! an acquire load of `generation` (after which they only READ immutable
//! fields), and finish by storing `done` (release); the caller's acquire
//! wait on `done` orders everything before the next generation bump. No field
//! of a live Job is ever written while workers may be reading it.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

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
struct CurrentJob(Arc<Shared>);

/// Raw-pointer cell wrapped so it can cross thread boundaries safely behind
/// an Arc: publication order is enforced by the Release/Acquire pair on the
/// stored word plus the leaked-job invariant documented at module scope.
/// `lock` + `cv` guard parking only: a publisher stores the word and notifies
/// while holding the lock, and a worker re-checks the word under that same
/// lock before waiting, so a publication can never be missed.
#[allow(dead_code)]
struct Shared {
    word: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
}

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Number of participating threads (workers + caller): pool size, settable via
/// the `--threads` CLI flag (see `set_pool_size`).
pub fn thread_count() -> usize {
    pool_size()
}

/// Override the pool size from the command line (`--threads`). Must be called
/// before the pool is first used (the first `parallel_for`); later calls are
/// ignored. Values below 1 are rejected (the pool stays at its default).
pub fn set_pool_size(n: usize) {
    if n >= 1 {
        let _ = POOL_SIZE.set(n);
    }
}

/// Pool size: PHYSICAL cores (SMT siblings are counted once), overridable with
/// `--threads` (or the INFERRAM_THREADS env var, kept as a test/benchmark hook).
/// Measured on the dev machine: the dequant-bound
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
    // INFERRAM_THREADS is a test/benchmark hook (e.g. kernels_bench runs with
    // =1); the user-facing knob is the --threads CLI flag, which calls
    // set_pool_size() before the pool is first used and therefore wins.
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
        current: CurrentJob(Arc::new(Shared {
            word: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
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
fn current_job(shared: &Shared) -> Option<&'static Job> {
    let p = shared.word.load(Ordering::Acquire);
    if p == 0 {
        None
    } else {
        Some(unsafe { &*(p as *const Job) })
    }
}

/// How long a worker busy-spins before yielding, and before parking. Spinning
/// keeps back-to-back parallel regions (microseconds apart inside one decode
/// step) wakeup-free; parking is what lets an idle server drop to 0 CPU.
const SPIN_BUDGET: std::time::Duration = std::time::Duration::from_micros(750);
const YIELD_BUDGET: std::time::Duration = std::time::Duration::from_millis(2);
/// Safety net only: publication notifies, so this never fires in practice.
const PARK_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(50);
/// Read the clock once every this many spins (the read costs more than pause).
const CLOCK_EVERY: u32 = 1024;

/// True when the latest published job still has chunks that may be claimed.
fn has_work(shared: &Shared) -> bool {
    match current_job(shared) {
        Some(job) => job.finished.load(Ordering::Acquire) < job.chunks,
        None => false,
    }
}

fn worker_loop(shared: Arc<Shared>) {
    let mut idle_since: Option<std::time::Instant> = None;
    let mut spins: u32 = 0;
    loop {
        // A job needs work iff some chunks are still unclaimed OR claimed-but-
        // unfinished; since jobs are immutable and leaked, re-entering an old
        // one is harmless (the claim queue is exhausted), so we simply try.
        if has_work(&shared) {
            idle_since = None;
            spins = 0;
            if let Some(job) = current_job(&shared) {
                run_chunk(job);
            }
            continue;
        }
        spins = spins.wrapping_add(1);
        let Some(t0) = idle_since else {
            idle_since = Some(std::time::Instant::now());
            std::hint::spin_loop();
            continue;
        };
        if !spins.is_multiple_of(CLOCK_EVERY) {
            std::hint::spin_loop();
            continue;
        }
        let idle = t0.elapsed();
        if idle < SPIN_BUDGET {
            std::hint::spin_loop();
        } else if idle < YIELD_BUDGET {
            std::thread::yield_now();
        } else {
            park(&shared);
            idle_since = None;
            spins = 0;
        }
    }
}

/// Sleep until the next publication. Waits on the condvar and, if the safety
/// timeout ever fires while there is still nothing to do, goes straight back to
/// sleep - an idle pool must cost ~0 CPU, not a periodic wake-up. Lock
/// poisoning cannot happen in practice (the publisher only stores + notifies
/// under the lock) but is tolerated rather than panicked on, so a broken worker
/// can never take the process down.
fn park(shared: &Shared) {
    let mut guard = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let (g, result) = shared
            .cv
            .wait_timeout_while(guard, PARK_TIMEOUT, |_| !has_work(shared))
            .unwrap_or_else(|e| e.into_inner());
        guard = g;
        if has_work(shared) || !result.timed_out() {
            return;
        }
        // timed out with no work: stay parked
    }
}

/// Publish a job and wake parked workers. Done under the lock so a worker that
/// is between "check for work" and "wait" always receives the notification.
fn publish(shared: &Shared, job: &Job) {
    let _guard = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
    shared
        .word
        .store(job as *const Job as usize, Ordering::Release);
    shared.cv.notify_all();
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
            //
            // This is a real leak, measured: ~1.4k submissions per decode token
            // x 56 B = ~58 KB per token (~15 MB per 256-token turn). Freeing it
            // safely needs deferred reclamation (a worker may still touch
            // `next`/`finished` for a few instructions after the join, and `f`
            // dangles once parallel_for returns), so it stays a known
            // prototype tradeoff - the MoE per-token scratch leak next to it
            // was 45x larger and is now reclaimed properly (see model.rs).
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
            publish(&pool.current.0, job);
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
        // the pool size is fixed once per process; this test only checks
        // the pool helper stays sane at whatever size was picked
        assert!(pool_size() >= 1);
    }
}
