//! MEASUREMENT COUNTERS: what one simplify call spends in the search and in the certificates, by
//! name, read and reset by `_core.search_counters()`.
//!
//! Compiled only with the `search-counters` feature, which no default, test or wheel build
//! enables: without it every [`count!`](crate::count) site expands to `()` and nothing here
//! exists. The counters are the calling thread's (a simplify call runs on its caller's thread).

#[cfg(feature = "search-counters")]
pub use imp::*;

#[cfg(feature = "search-counters")]
mod imp {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::hash::{Hash, Hasher};

    #[derive(Default)]
    struct Counters {
        totals: BTreeMap<&'static str, u64>,
        /// The expressions a named family has met since the last read, by hash.
        seen: BTreeMap<&'static str, rustc_hash::FxHashSet<u64>>,
    }

    thread_local! {
        static C: RefCell<Counters> = RefCell::new(Counters::default());
    }

    /// Add `n` to the counter `name`.
    pub fn bump(name: &'static str, n: u64) {
        C.with(|c| *c.borrow_mut().totals.entry(name).or_insert(0) += n);
    }

    /// Count `x` under `name` and, the first time it is met since the last read, under
    /// `name_distinct`: the repeats of a family are `name - name_distinct`.
    pub fn bump_distinct<T: Hash + ?Sized>(name: &'static str, name_distinct: &'static str, x: &T) {
        let mut h = rustc_hash::FxHasher::default();
        x.hash(&mut h);
        let key = h.finish();
        C.with(|c| {
            let mut c = c.borrow_mut();
            *c.totals.entry(name).or_insert(0) += 1;
            if c.seen.entry(name).or_default().insert(key) {
                *c.totals.entry(name_distinct).or_insert(0) += 1;
            }
        });
    }

    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    extern "C" {
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    }

    /// This thread's CPU time in nanoseconds (Linux `CLOCK_THREAD_CPUTIME_ID`): what a measured
    /// piece of work cost, whatever else the machine runs.
    pub fn thread_cpu_ns() -> u64 {
        const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
        let mut t = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `t` is a valid, writable timespec; the call writes it and reads nothing else.
        unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut t) };
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }

    thread_local! {
        /// The witness searches running on this thread, innermost last: each one's time spent in
        /// searches nested in it (a cell's value can ask a zero-set question of its own).
        static FRAMES: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
        /// Is a classification's own work running (its probe and its rerun)? Nothing is counted then.
        static CLASSIFYING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Enter a witness search: its start on this thread's CPU clock.
    pub fn frame_enter() -> u64 {
        FRAMES.with(|f| f.borrow_mut().push(0));
        thread_cpu_ns()
    }

    /// The search entered at `start`'s own time so far: its time less the searches nested in it.
    pub fn frame_exclusive(start: u64) -> u64 {
        let nested = FRAMES.with(|f| f.borrow().last().copied().unwrap_or(0));
        (thread_cpu_ns() - start).saturating_sub(nested)
    }

    /// Leave the search entered at `start`: its whole time counts as nested in its caller's.
    pub fn frame_exit(start: u64) {
        let spent = thread_cpu_ns() - start;
        FRAMES.with(|f| {
            let mut f = f.borrow_mut();
            f.pop();
            if let Some(caller) = f.last_mut() {
                *caller += spent;
            }
        });
    }

    thread_local! {
        /// Are the witness search's probe cells skipped (to read what the bisection alone finds)?
        static PROBE_SUPPRESSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Are the probe cells skipped on this thread?
    pub fn probe_suppressed() -> bool {
        PROBE_SUPPRESSED.with(std::cell::Cell::get)
    }

    /// Skip the probe cells on this thread (or not); the previous mark.
    pub fn set_probe_suppressed(on: bool) -> bool {
        PROBE_SUPPRESSED.with(|c| c.replace(on))
    }

    /// Is a classification's own work running?
    pub fn classifying() -> bool {
        CLASSIFYING.with(std::cell::Cell::get)
    }

    /// Mark a classification's own work running (or not); the previous mark.
    pub fn set_classifying(on: bool) -> bool {
        CLASSIFYING.with(|c| c.replace(on))
    }

    /// The nodes of `e`.
    pub fn nodes(e: &crate::ac::expr::Ex) -> usize {
        use crate::ac::expr::Ex;
        1 + match e {
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().map(nodes).sum(),
            Ex::Pow(b, x) => nodes(b) + nodes(x),
            _ => 0,
        }
    }

    static ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Has a caller read the counters yet (`take`)? Dumps wait for it, so an engine's load (its
    /// rules' certificates) does not fill the example slots before the first measured call.
    pub fn armed() -> bool {
        ARMED.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Is every exhausted search printed (`SIMPLIPY_SEARCH_DUMP=all`), not only the first examples?
    pub fn dump_all() -> bool {
        static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ALL.get_or_init(|| std::env::var("SIMPLIPY_SEARCH_DUMP").is_ok_and(|v| v == "all"))
    }

    /// The counters since the last read, and reset.
    pub fn take() -> Vec<(&'static str, u64)> {
        ARMED.store(true, std::sync::atomic::Ordering::Relaxed);
        C.with(|c| {
            let mut c = c.borrow_mut();
            c.seen.clear();
            std::mem::take(&mut c.totals).into_iter().collect()
        })
    }
}

/// `timed!(name, expr)`: `expr`, its thread CPU added to the counter `name` in nanoseconds (feature
/// `search-counters`; `expr` alone without it). Nested timings each count their whole time.
#[cfg(feature = "search-counters")]
#[macro_export]
macro_rules! timed {
    ($name:expr, $e:expr) => {{
        let started = $crate::counters::thread_cpu_ns();
        let r = $e;
        $crate::counters::bump($name, $crate::counters::thread_cpu_ns() - started);
        r
    }};
}

/// `timed!(name, expr)`: `expr` (feature `search-counters` off).
#[cfg(not(feature = "search-counters"))]
#[macro_export]
macro_rules! timed {
    ($name:expr, $e:expr) => {
        $e
    };
}

/// `count!(name, n)`: add `n` to the counter `name` (feature `search-counters`; `()` without it).
#[cfg(feature = "search-counters")]
#[macro_export]
macro_rules! count {
    ($name:expr, $n:expr) => {
        $crate::counters::bump($name, ($n) as u64)
    };
}

/// `count!(name, n)`: add `n` to the counter `name` (feature `search-counters`; `()` without it).
#[cfg(not(feature = "search-counters"))]
#[macro_export]
macro_rules! count {
    ($name:expr, $n:expr) => {
        ()
    };
}

/// Is the speed-up `name` switched off for measurement (`SIMPLIPY_SPEEDUPS_OFF=rootn,probe_cells`)?
/// The names are the pieces that make canonicalizing high-dimensional sums of products fast:
/// `sum_rebuild`, `sum_rebuild_trade` and `summary_values` (the search's incremental sums, their
/// trade flips and the values read from their summaries), `probe_cells`, `near_probe_cells` and
/// `domain_probe_cells` (the certificates' probe cells), `call_memos` and `zsn_cache` (the
/// per-call memos and the cross-call zero-set cache), `rootn` (a root of varying index read as
/// NaN) and `sumchain` (a sum chain read at once). Read once per process; feature
/// `search-counters` only.
#[cfg(feature = "search-counters")]
pub fn off(name: &str) -> bool {
    static OFF: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    OFF.get_or_init(|| {
        std::env::var("SIMPLIPY_SPEEDUPS_OFF")
            .map(|v| v.split(',').map(str::to_string).collect())
            .unwrap_or_default()
    })
    .iter()
    .any(|s| s == name)
}

/// `speedup_off!(name)`: is the speed-up `name` switched off for measurement (`counters::off`)?
/// Always `false` without the feature `search-counters`.
#[cfg(feature = "search-counters")]
#[macro_export]
macro_rules! speedup_off {
    ($name:expr) => {
        $crate::counters::off($name)
    };
}

/// `speedup_off!(name)`: is the speed-up `name` switched off for measurement? Always `false`
/// without the feature `search-counters`.
#[cfg(not(feature = "search-counters"))]
#[macro_export]
macro_rules! speedup_off {
    ($name:expr) => {
        false
    };
}
