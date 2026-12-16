//! Idle pool behaviour: after the work is done the workers must SLEEP, not
//! spin. Regression test for "CPU usage never goes down after the first
//! response" - the workers used to spin on the job pointer forever
//! (spin_loop, then sched_yield, which returns immediately when nothing else
//! is runnable), so a server that had served one request pinned every core for
//! the rest of its life.
//!
//! Measures this process's own CPU time (utime+stime from /proc/self/stat,
//! which counts all threads) across a quiet window.

use std::time::{Duration, Instant};

use inferram::pool::parallel_for;

/// CPU seconds consumed by the pool worker threads only.
///
/// Filtered by thread name because `cargo test` runs tests in parallel: the
/// whole-process counter would include whatever else the harness is doing.
fn worker_cpu_seconds() -> f64 {
    let mut total = 0.0f64;
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return 0.0;
    };
    for t in tasks.flatten() {
        let Ok(stat) = std::fs::read_to_string(t.path().join("stat")) else {
            continue;
        };
        // field 2 is the comm and may contain spaces/parentheses: count from
        // the last ')'; the rest are whitespace-separated starting at field 3
        let Some(close) = stat.rfind(')') else {
            continue;
        };
        let comm = &stat[stat.find('(').map(|i| i + 1).unwrap_or(0)..close];
        if comm != "inferram-worker" {
            continue;
        }
        let f: Vec<&str> = stat[close + 1..].split_whitespace().collect();
        // f[0] is field 3 (state), so utime is field 14 -> f[11], stime f[12]
        let utime: f64 = f[11].parse().unwrap_or(0.0);
        let stime: f64 = f[12].parse().unwrap_or(0.0);
        total += (utime + stime) / 100.0; // USER_HZ is 100 on Linux
    }
    total
}

fn work_burst(n: usize) {
    for _ in 0..n {
        // a real fan-out so the workers wake up and participate
        parallel_for(4096, 64, &|start, end| {
            let mut acc = 0usize;
            for i in start..end {
                acc = acc.wrapping_add(i);
            }
            std::hint::black_box(acc);
        });
    }
}

#[test]
fn idle_workers_do_not_burn_cpu() {
    if !std::path::Path::new("/proc/self/task").exists() {
        eprintln!("skipping: no /proc");
        return;
    }
    work_burst(200);
    // park budget is ~2 ms; give the workers room to settle
    std::thread::sleep(Duration::from_millis(300));
    let t0 = Instant::now();
    let c0 = worker_cpu_seconds();
    std::thread::sleep(Duration::from_millis(1500));
    let spent_cpu = worker_cpu_seconds() - c0;
    let wall = t0.elapsed().as_secs_f64();
    let cores = spent_cpu / wall;
    eprintln!(
        "idle window {:.2}s wall, {:.3}s worker CPU = {:.2} cores busy",
        wall, spent_cpu, cores
    );
    // a spinning pool shows ~7 cores here
    assert!(
        cores < 0.1,
        "idle pool keeps {} cores busy - workers are spinning instead of parking",
        cores
    );

    // and the pool still works after parking (wake-up path)
    work_burst(50);
    let c1 = worker_cpu_seconds();
    std::thread::sleep(Duration::from_millis(300));
    assert!(worker_cpu_seconds() - c1 < 0.1, "post-work spinning again");
}

#[test]
fn wake_up_latency_stays_small() {
    // a parked pool must pick work up promptly: 100 tiny regions after a long
    // idle must not cost seconds (each missed wakeup would show as a ~50 ms
    // park timeout)
    work_burst(50);
    std::thread::sleep(Duration::from_millis(200));
    let t0 = Instant::now();
    work_burst(100);
    let dt = t0.elapsed();
    eprintln!("100 regions after idle took {:?}", dt);
    assert!(dt < Duration::from_secs(5), "slow wake-up: {:?}", dt);
}
