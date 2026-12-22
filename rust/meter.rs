//! THE CALL'S WORK: one deterministic meter over a default simplify call.
//!
//! The default call (`effort=None`) counts all of its work in one meter, charged where the work
//! is done: every member the sum and product constructors are handed, every node the rewrite walk
//! visits, every rule it tries past the signature filter, every node the price walk visits, every
//! node of every candidate state the search builds, every pair of terms the FACTOR move reads, every
//! tape the interval layer evaluates on a cell (its nodes), every token of a zero-set question's
//! recursion, every certificate subject spelled for the interval layer, and every ground reading
//! (its tokens; its real value's tokens apart). The weights make a unit about a nanosecond of the
//! reference machine's CPU (calibrated on the time ECDF's slowest rows and the Friedman random
//! functions, where the meter tracks the call's CPU to within a factor 0.47-1.46 on every row it
//! rates above 10 ms, and on states of thousands of nodes, where the search's rebuilt states are
//! most of the work); the meter itself is a count, the same on every machine, never a clock.
//!
//! THE LIMITS. An input of `n` nodes as read has the search's allowance
//! `A(n) = ALLOWANCE_BASE + ALLOWANCE_PER_NODE * n` and the call's ceiling
//! `C(n) = CEILING_RATIO * A(n)`, the same in both modes:
//! * the search spends at most `A(n)`: it stops before its next rebuild or descent once its own
//!   work reaches it (`ac::search`);
//! * the call spends at most `C(n)` (parse, canon, chain, search, landings and its name-rounds):
//!   once it reaches it, the rewrite walk takes no further step (`rules::step_allowed`);
//! * once either is spent, the interval layer reads no further cell and the zero-set recursion
//!   asks no further question: the certificates fail closed, as a search that runs its own
//!   budget out does.
//!
//! The meter is read before every rebuild and descent of the search, at every interval
//! evaluation and zero-set question, and at every step of the walk, so a call overshoots its
//! limit by at most one such piece of work. Where a limit binds, the call reports the cap
//! `'allowance'` (`rules::CAP_ALLOWANCE`).
//!
//! A FUNCTION OF THE INPUT ALONE. No cache that outlives the call answers a question of a metered
//! call: the certificate caches an engine keeps across calls are neither read nor written under
//! the meter (`engine::ac`), a ground reading is charged at every access whether its thread's
//! memo holds it or not (`ground::read`), and a verdict a spent meter cut short never answers a
//! question asked once the meter has left the stretch it was cut short in ([`Mark`]): the
//! certificate memos do not keep it, and the memos of the call's decisions and regions keep it
//! with its mark. The per-call memos stay: their contents are a function of the call so far. So
//! the meter's reading, and with it every answer, is the same with every cache cold or warm. A
//! debug build's own consistency checks run with the meter held still (`uncharged`), so debug
//! and release builds meter a call alike.
//!
//! Only the default call is metered (`CallScope::open(true)` and `set_limits`, from `engine::ac`,
//! for `search::BUDGET_ALLOWANCE`): from its first token, so its parse's certificates read no
//! cross-call cache either; its limits are set once its input is read. The unbounded search (`effort=UNBOUNDED`), an `effort=k` cap, the
//! miner and every other entry never arm it: their charges have no reader, no limit is ever spent
//! for them and their certificates read the caches as before.

use std::cell::Cell;

/// Units per member handed to the sum or product constructor (`expr::add`, `expr::mul`).
pub const MEMBER: u64 = 200;
/// Units per node the rewrite walk visits (`rules::visit`).
pub const VISIT: u64 = 200;
/// Units per rule tried at a node, past the signature filter (`rules::try_rules_at`).
pub const RULE_TRY: u64 = 300;
/// Units per node the price walk visits (`expr::priced`).
pub const PRICED_NODE: u64 = 200;
/// Units per node of each whole state the search builds as a candidate (`search`: a candidate is
/// the round's state with one move made, copied, priced and decided through the constructors around
/// the move, so its work grows with the state, not with the members its constructors are handed).
/// Charged per candidate as the nodes of the state its move builds, estimated before the rebuild
/// as the round's state with the moved part in place of the node it replaces: a move that
/// multiplies out a product or expands a power is charged the terms it builds. The constructors can
/// add nodes to the estimate (a power spread over a product) or remove some (flattening, merges).
/// Without it the meter charged a
/// search over a quotient of 1,011 tokens (a state of 3,300 nodes) about a sixth of its work, and
/// a smaller share the larger the state: about a twentieth on a sum of nested quotients of 2,237
/// tokens. A flat weight per node charges a sum of large products above its work, as a move in one
/// term copies the others without deciding them again: such a call stops sooner.
pub const CANDIDATE_NODE: u64 = 200;
/// Units per pair of terms the FACTOR move reads (`search::factor_moves`: the square of the
/// sum's terms).
pub const FACTOR_PAIR: u64 = 500;
/// Units per node of a tape the interval layer evaluates on one cell (`interval`), charged once
/// per evaluation as the tape's length times this.
pub const IV_NODE: u64 = 32;
/// Units per token of a zero-set question's recursion (`interval::zsn`).
pub const ZSN_TOKEN: u64 = 128;
/// Units per token of a certificate's subject, spelled for the interval layer (`engine::ac`).
pub const CERT_KEY_TOKEN: u64 = 1_000;
/// Units per token of a ground reading (`ground::read`), at every access.
pub const GROUND_TOKEN: u64 = 200;
/// Units per token of a ground reading's real value (`ground::Reading::real`), at every access.
pub const GROUND_REAL_TOKEN: u64 = 10_000;

/// The base of the search's allowance `A(n)`, in units (about 10 ms of the reference machine).
pub const ALLOWANCE_BASE: u64 = 10_000_000;
/// The search's allowance per node of the input as read, in units.
pub const ALLOWANCE_PER_NODE: u64 = 150_000;
/// The call's ceiling as a multiple of the search's allowance: `C(n) = CEILING_RATIO * A(n)`.
pub const CEILING_RATIO: f64 = 1.5;

/// The meter of the call running on this thread.
struct Meter {
    /// The units spent since the call's scope opened.
    spent: Cell<u64>,
    /// Is a metered (default) call running on this thread (`CallScope::open(true)`)?
    armed: Cell<bool>,
    /// Is the meter held still (`uncharged`: a build's own checks, which are no work of the
    /// call's)?
    frozen: Cell<bool>,
    /// The units spent when the running search began (`u64::MAX`: no search runs).
    search_from: Cell<u64>,
    /// The search's allowance `A(n)`.
    search_limit: Cell<u64>,
    /// The call's ceiling `C(n)`.
    call_limit: Cell<u64>,
    /// The serial of the call whose scope is open (`call_serial`).
    serial: Cell<u64>,
    /// The serial the next scope takes.
    next_serial: Cell<u64>,
    /// The work of the last default call that closed on this thread (`last_call_work`).
    last: Cell<u64>,
    /// Has the spent meter refused a certificate in the running call (`refused`)?
    refusal: Cell<bool>,
    /// The stretch the meter is in ([`Mark`]): a new one where the search ends and where a call's
    /// scope opens, so no two stretches of a thread share one.
    stretch: Cell<u64>,
    /// The stretch the next one takes.
    next_stretch: Cell<u64>,
}

thread_local! {
    static METER: Meter = const {
        Meter {
            spent: Cell::new(0),
            armed: Cell::new(false),
            frozen: Cell::new(false),
            search_from: Cell::new(u64::MAX),
            search_limit: Cell::new(u64::MAX),
            call_limit: Cell::new(u64::MAX),
            serial: Cell::new(0),
            next_serial: Cell::new(1),
            last: Cell::new(0),
            refusal: Cell::new(false),
            stretch: Cell::new(1),
            next_stretch: Cell::new(2),
        }
    };
}

/// Charge `units` of work.
#[inline]
pub fn charge(units: u64) {
    METER.with(|m| {
        if !m.frozen.get() {
            m.spent.set(m.spent.get().saturating_add(units));
        }
    });
}

/// The units spent since the call's scope opened.
#[cfg(any(test, feature = "search-counters"))]
pub fn spent() -> u64 {
    METER.with(|m| m.spent.get())
}

/// Is a metered (default) call running on this thread?
#[inline]
pub fn armed() -> bool {
    METER.with(|m| m.armed.get())
}

/// Has the running search spent its allowance `A(n)`?
pub fn search_spent() -> bool {
    METER.with(|m| {
        m.armed.get() && {
            let from = m.search_from.get();
            from != u64::MAX && m.spent.get().saturating_sub(from) >= m.search_limit.get()
        }
    })
}

/// Has the call spent its ceiling `C(n)`?
pub fn call_spent() -> bool {
    METER.with(|m| m.armed.get() && m.spent.get() >= m.call_limit.get())
}

/// Is either limit spent? The certificates then fail closed.
#[inline]
pub fn spent_out() -> bool {
    METER.with(|m| {
        m.armed.get() && {
            let spent = m.spent.get();
            let from = m.search_from.get();
            spent >= m.call_limit.get()
                || (from != u64::MAX && spent.saturating_sub(from) >= m.search_limit.get())
        }
    })
}

/// Charge `units`, and say whether a limit is spent (the certificates' check: charge the
/// evaluation, then refuse it where the meter has run out, which the call then reports).
#[inline]
pub fn charge_and_check(units: u64) -> bool {
    charge(units);
    refuses()
}

/// Is a limit spent? Then the certificate asking is refused (fails closed), and the call reports
/// the cap (`refused`).
#[inline]
pub fn refuses() -> bool {
    let out = spent_out();
    if out {
        METER.with(|m| m.refusal.set(true));
    }
    out
}

/// Has the spent meter refused a certificate in the running call?
pub fn refused() -> bool {
    METER.with(|m| m.refusal.get())
}

/// Run `f` with the meter held still: what it does is no work of the call's (a debug build's
/// own consistency checks), so a debug build and a release build meter a call alike. The limits
/// read inside `f` are those the call has reached.
pub fn uncharged<R>(f: impl FnOnce() -> R) -> R {
    struct Thaw(bool);
    impl Drop for Thaw {
        fn drop(&mut self) {
            METER.with(|m| m.frozen.set(self.0));
        }
    }
    let _thaw = Thaw(METER.with(|m| m.frozen.replace(true)));
    f()
}

/// The search's allowance `A(n)` for an input of `n` nodes as read.
pub fn allowance(n: u64) -> u64 {
    ALLOWANCE_BASE.saturating_add(ALLOWANCE_PER_NODE.saturating_mul(n))
}

/// The call's ceiling `C(n)` for an input of `n` nodes as read.
pub fn ceiling(n: u64) -> u64 {
    (allowance(n) as f64 * CEILING_RATIO) as u64
}

/// The meter of one simplify call (all of its name-rounds): opened at the call's entry, it starts
/// at zero, metered (the default call) or not, with no limit until `set_limits`, and restores the
/// caller's meter when it closes (a call nested in another keeps its own).
pub struct CallScope {
    prev: (u64, bool, bool, u64, u64, u64, u64, bool, u64),
}

impl CallScope {
    /// Open the call's meter: `metered` for the default call.
    pub fn open(metered: bool) -> Self {
        let prev = METER.with(|m| {
            let serial = m.next_serial.get();
            m.next_serial.set(serial.wrapping_add(1));
            (
                m.spent.replace(0),
                m.armed.replace(metered),
                m.frozen.replace(false),
                m.search_from.replace(u64::MAX),
                m.search_limit.replace(u64::MAX),
                m.call_limit.replace(u64::MAX),
                m.serial.replace(serial),
                m.refusal.replace(false),
                m.stretch.get(),
            )
        });
        METER.with(new_stretch);
        CallScope { prev }
    }
}

impl Drop for CallScope {
    fn drop(&mut self) {
        METER.with(|m| {
            if m.armed.get() {
                m.last.set(m.spent.get());
            }
            m.spent.set(self.prev.0);
            m.armed.set(self.prev.1);
            m.frozen.set(self.prev.2);
            m.search_from.set(self.prev.3);
            m.search_limit.set(self.prev.4);
            m.call_limit.set(self.prev.5);
            m.serial.set(self.prev.6);
            m.refusal.set(self.prev.7);
            m.stretch.set(self.prev.8);
        });
    }
}

/// The work, in units, of the last default call that ended on this thread (0 before the first):
/// a function of that call's input alone, whatever the caches held.
pub fn last_call_work() -> u64 {
    METER.with(|m| m.last.get())
}

/// The serial of the call whose meter is open on this thread: a memo kept for one metered call
/// (`interval::zero_set_certified`) holds only the entries of the call that wrote them.
pub fn call_serial() -> u64 {
    METER.with(|m| m.serial.get())
}

/// Set the metered call's limits for an input of `n` nodes as read: the search's allowance `A(n)`
/// and the call's ceiling `C(n)`. Its first round sets them; its later name-rounds keep them (and
/// the units spent). An unmetered call has none.
pub fn set_limits(n: u64) {
    METER.with(|m| {
        if !m.armed.get() || m.call_limit.get() != u64::MAX {
            return;
        }
        m.search_limit.set(allowance(n));
        m.call_limit.set(ceiling(n));
    });
}

/// The search begins: its allowance counts from here.
pub fn search_begin() {
    METER.with(|m| m.search_from.set(m.spent.get()));
}

/// The search has ended: its allowance is no longer spent, so the meter's stretch ends ([`Mark`]).
pub fn search_end() {
    METER.with(|m| {
        m.search_from.set(u64::MAX);
        new_stretch(m);
    });
}

/// The meter enters a new stretch ([`Mark`]).
fn new_stretch(m: &Meter) {
    let next = m.next_stretch.get();
    m.next_stretch.set(next.wrapping_add(1).max(1));
    m.stretch.set(next);
}

/// THE STANDING OF A VERDICT (THE CALL'S WORK): a verdict decided while no limit is spent is
/// complete, a function of its question alone, and answers it for the rest of the call. One decided
/// while a limit is spent was cut short (its certificates failed closed), and answers only within
/// the stretch of the meter it was decided in: the meter stays spent through a stretch, as the units
/// spent only grow, so a fresh ask there fails closed too. A stretch ends where the search does
/// (`search_end`), as the search's allowance stops counting there; the call's ceiling, once
/// spent, stays spent to the call's end. A memo kept for the call holds each verdict with its mark
/// (`Mark::now`, where it is decided) and takes it again only where the mark stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark(u64);

impl Mark {
    /// The mark of a verdict decided now: complete (no limit spent), or cut short in the meter's
    /// present stretch.
    #[inline]
    pub fn now() -> Mark {
        Mark(if spent_out() {
            METER.with(|m| m.stretch.get())
        } else {
            0
        })
    }

    /// Does the verdict still answer its question: complete, or cut short in the stretch the meter
    /// is still in?
    #[inline]
    pub fn stands(self) -> bool {
        self.0 == 0 || (METER.with(|m| m.stretch.get()) == self.0 && spent_out())
    }
}

/// The nodes of `e` (the input as read: the limits' `n`).
pub fn nodes(e: &crate::ac::expr::Ex) -> u64 {
    use crate::ac::expr::Ex;
    1 + match e {
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().map(nodes).sum(),
        Ex::Pow(b, x) => nodes(b) + nodes(x),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unarmed_meter_never_spends_out() {
        let _scope = CallScope::open(false);
        set_limits(1);
        charge(u64::MAX);
        assert!(!armed());
        assert!(!spent_out());
        assert!(!call_spent());
        assert!(!search_spent());
    }

    #[test]
    fn the_limits_bind_at_the_allowance_and_the_ceiling() {
        let _scope = CallScope::open(true);
        assert!(!spent_out(), "no limit before the input is read");
        set_limits(10);
        set_limits(0);
        assert_eq!(allowance(10), ALLOWANCE_BASE + 10 * ALLOWANCE_PER_NODE);
        assert_eq!(ceiling(10), allowance(10) * 3 / 2);
        charge(5);
        search_begin();
        assert!(!spent_out());
        charge(allowance(10) - 1);
        assert!(!search_spent());
        charge(1);
        assert!(search_spent() && spent_out() && !call_spent());
        assert!(!refused());
        assert!(charge_and_check(0) && refused());
        search_end();
        assert!(!spent_out());
        charge(ceiling(10));
        assert!(call_spent() && spent_out());
    }

    #[test]
    fn uncharged_work_leaves_the_meter_still() {
        let _scope = CallScope::open(true);
        charge(4);
        let r = uncharged(|| {
            charge(1_000);
            spent()
        });
        assert_eq!(r, 4);
        charge(1);
        assert_eq!(spent(), 5);
    }

    #[test]
    fn a_nested_scope_keeps_its_own_meter() {
        let _outer = CallScope::open(true);
        set_limits(1);
        charge(7);
        {
            let _inner = CallScope::open(false);
            assert!(!armed());
            assert_eq!(spent(), 0);
            charge(3);
        }
        assert!(armed());
        assert_eq!(spent(), 7);
    }

    #[test]
    fn a_closed_default_call_leaves_its_work() {
        {
            let _scope = CallScope::open(true);
            set_limits(3);
            charge(42);
        }
        assert_eq!(last_call_work(), 42);
        {
            let _scope = CallScope::open(false);
            charge(7);
        }
        assert_eq!(last_call_work(), 42, "an unarmed call leaves no work");
    }

    #[test]
    fn a_cut_short_mark_stands_only_within_its_stretch() {
        let _scope = CallScope::open(true);
        set_limits(1);
        let complete = Mark::now();
        search_begin();
        charge(allowance(1));
        let cut = Mark::now();
        assert_ne!(cut, complete);
        assert!(
            complete.stands() && cut.stands(),
            "the meter stays spent through the stretch"
        );
        {
            // a nested call keeps its own meter, and the caller's stretch runs on after it
            let _inner = CallScope::open(true);
            assert!(!cut.stands());
        }
        assert!(cut.stands());
        search_end();
        assert!(
            complete.stands() && !cut.stands(),
            "the stretch ends with the search"
        );
        charge(ceiling(1));
        let late = Mark::now();
        assert!(
            late.stands() && !cut.stands(),
            "a later stretch is not the one it was cut in"
        );
        let _unarmed = CallScope::open(false);
        charge(u64::MAX);
        assert_eq!(
            Mark::now(),
            complete,
            "an unmetered call decides every verdict complete"
        );
    }

    #[test]
    fn each_call_has_its_own_serial() {
        let a = CallScope::open(true);
        let sa = call_serial();
        drop(a);
        let _b = CallScope::open(true);
        assert_ne!(call_serial(), sa);
    }
}
