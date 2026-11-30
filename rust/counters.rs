//! FX-85 MEASUREMENT COUNTERS: what one simplify call spends in the search and in the
//! certificates, by name, read and reset by `_core.search_counters()`.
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

    /// The nodes of `e`.
    pub fn nodes(e: &crate::ac::expr::Ex) -> usize {
        use crate::ac::expr::Ex;
        1 + match e {
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().map(nodes).sum(),
            Ex::Pow(b, x) => nodes(b) + nodes(x),
            _ => 0,
        }
    }

    /// The counters since the last read, and reset.
    pub fn take() -> Vec<(&'static str, u64)> {
        C.with(|c| {
            let mut c = c.borrow_mut();
            c.seen.clear();
            std::mem::take(&mut c.totals).into_iter().collect()
        })
    }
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
