//! THE SEARCH: the exploration phase after the chain's fixpoint.
//!
//! The deterministic chain (rules and constructors) runs UNCHANGED to its fixpoint (the
//! termination theorem is untouched), then the search tries EXPANSION moves -- states the
//! descent chain refuses because they ascend the reduction ordering at their node -- runs each
//! candidate through the SAME certified machinery (canonical constructors under the caller's
//! [`Cx`], then the [`rewrite_pass`] descent loop), and accepts an endpoint iff it is STRICTLY
//! below the incumbent in the engine's one reduction ordering ([`ordered_below`]). Every mode
//! runs it, `permissive` included, in its own pass context; `effort=0` never enters it.
//!
//! ONE WALK ([`explore`]): a round takes the best state's candidates -- every move at every
//! place, each rebuilt into the whole state it is -- cheapest rebuilt state first, descends each
//! to its fixpoint, steps to the first endpoint strictly below the best and starts the next
//! round there; a round that accepts nothing ends the search. `effort=k` is the first `k`
//! descents of that walk.
//!
//! WHERE IT ENDS (FX-85): the uncapped search ends at the first landed state it has already
//! searched from. It starts another round only from a state no round has started from, and it
//! decides that by asking whether a round has already started from that state -- never by
//! comparing a landed state with a read-back one, which differ wherever the root's landing
//! releases a sum the constructors hold (`expr::release_unread`). The states rounds start from
//! are one set per call (`searched`), shared by the restarts inside the search ([`search`]) and
//! the rounds the call runs from each landed endpoint (`engine::ac`).
//!
//! THE ALLOWANCE (FX-85): the default search (`effort=None`) does at most `A(n) = b + n` units of
//! work, `n` the nodes of the input as read, `b` the mode's ([`ALLOWANCE_STRICT`] 10,000,
//! [`ALLOWANCE_PERMISSIVE`] 25,000: permissive's candidates cost more members, its sums' orientation
//! read by strict's prices). The units: for every
//! candidate, the members of each bag on the path from the root to the move's place, and every
//! member the sum and product constructors are handed ([`add`], [`mul`]:
//! `expr::members_processed`) while the candidate is rebuilt and valued; for every descent of the
//! search (the candidates', the confined ones', the read-back states'), each node the rewrite walk
//! visits (`rules::visit`). Nothing else is counted: not the chain before the search, not the
//! listing of the moves, not the landing descents between the search's rounds. The count is a
//! function of the input and the engine alone, never of time or the machine. Where the work
//! reaches the allowance, the search stops before its next rebuild or descent and returns the
//! cheapest state an accepted candidate read back as, as an `effort` cap does, and the call says
//! so (`rules::CAP_ALLOWANCE`). The constants were set from srbf's census, where no search does
//! more than 7,284 units in strict and 19,827 in permissive (both t81_train 61780, n = 52), and
//! its 12 Friedman random functions, which search 14,000 to 77,000 units in strict and 19,000 to
//! 256,000 in permissive without finding anything: at the allowance each whole call takes under a
//! second on the reference machine. The unbounded search (`effort=UNBOUNDED`) and an `effort=k` cap
//! read no allowance.
//!
//! MEASURE-AGNOSTIC by construction: no measure number appears anywhere in this module --
//! acceptance is the `ordered_below` predicate, the same Knuth-Bendix orientation the chain
//! and the miner judge in. The numeric caps below are CANDIDATE-SIZE guards (budget-class,
//! like `max_passes`), not measure values.
//!
//! The properties, and where they live:
//! * SOUNDNESS -- every candidate is built through the canonical constructors under
//!   the caller's certificate context, and the moves carry their own licences (see
//!   `distribute_product`): value preservation a.e. exactly as the chain's own
//!   collections. A candidate whose recollection is unlicensed simply settles to a
//!   fat endpoint and is refused by the ordering test -- wasted budget, never
//!   unsoundness.
//! * NEVER-WORSE -- `best` starts at the chain's fixpoint and is only ever replaced
//!   by a state strictly below it: fall back to the fixpoint is the identity case.
//! * TERMINATION -- `budget` bounds candidate descents; independent of the budget,
//!   the search moves only on strict descent of a well-founded ordering (it steps only to a
//!   strictly lower best), so it terminates as a theorem even with the budget effectively
//!   infinite.
//! * IDEMPOTENCE -- deterministic order (canonical bag order, pre-order walk, candidates
//!   ordered by price, single thread), and a reached valley re-explores to nothing: its own
//!   expansions all settle at or above it. That holds for the answer only when the search ran
//!   until a whole round of the answer's candidates found nothing (the default,
//!   `effort=None`), and the call ends at the first landed state it has already searched from
//!   (WHERE IT ENDS above), the state a second call would start its search from: a cap can stop
//!   it between two accepted valleys, and a second call then
//!   continues from the first one's answer. It also needs the answer
//!   to re-read to itself (L6a, docs/formal.md) and the step cap not to bind.
//!
//! MOVE SET: the distributive law, which the search owns (the rule load refuses a rule that
//! states it, `rules::engine_owned_law`), both ways: DISTRIBUTE (a Mul bag's Add children,
//! fully distributed, or one factor into one sum factor, or the other factors over one term of
//! a sum factor) and its Pow sibling POW-EXPAND (an integer power of a sum, expanded through the
//! same product builder), and their reverse FACTOR (terms of a sum that share a factor, as that
//! factor times the quotient sum, see [`factorings`]). In `permissive` the RECIPROCAL JOIN
//! ([`reciprocal_joins`]) also joins a product's reciprocal sums, which permissive's `pow`
//! holds split. The enumeration in [`local_moves`] is the single extension point for further
//! kinds of the law. Beside them, the COMPOSITE STEP: a rebuild the settling refused, because
//! it rises at its node and in the whole expression (`rules::PassCtx::refused`), proposed as the
//! state it builds, and kept where that state's descent lands below ([`refused_sites`]). One deliberate bound: the search moves only from ACCEPTED valleys, so every win is
//! reachable by depth-1 moves from a valley -- composite hills that need two unaccepted
//! expansions in sequence are out of scope.
//!
//! Shared-state note: the caller's [`PassCtx`] (normal-form memo, step counter) is
//! reused across candidate descents -- same semantics as the chain's own passes; on
//! very large budgets the defense-in-depth step cap can begin refusing steps, which
//! is sound (candidates then settle high and are refused by the ordering test).

use super::expr::{
    add, atan2_of, distributes_power, fun, keeps_zero_sign, mul, orient_term_classes,
    orientation_near_miss, pow, product_members, remember_sign_trade_flip, spread_groups,
    vanishes_with_a_sign, zero_read_below, BagSummary, Cx, Ex,
};
use super::laws::Law;
use super::rat::Rat;
use super::rules::{no_nested_bags, ordered_below, rewrite_pass, PassCtx};

/// Cap on the addend count of a fully-distributed candidate (cartesian width), and on the terms
/// of a sum whose pairs FACTOR reads ([`factorings`]). A size guard for candidate construction,
/// not a measure: candidates past it are simply not proposed.
const EXPAND_TERM_CAP: usize = 64;

/// The constant of the search's work allowance in `strict` (THE ALLOWANCE, module docs).
pub const ALLOWANCE_STRICT: u64 = 10_000;

/// The constant of the search's work allowance in `permissive` (THE ALLOWANCE, module docs).
pub const ALLOWANCE_PERMISSIVE: u64 = 25_000;

/// The allowance's units per node of the input (THE ALLOWANCE, module docs).
pub const ALLOWANCE_PER_NODE: u64 = 1;

/// The `explore_budget` of the default search: no cap on the descents, the work allowance
/// [`allowance_of`] the input instead (`engine::ac`). Every other budget is a cap on the descents
/// alone, `usize::MAX` the unbounded search.
pub const BUDGET_ALLOWANCE: usize = usize::MAX - 1;

/// The default search's work allowance in `mode` for an input read as `input` (THE ALLOWANCE).
pub fn allowance_of(input: &Ex, mode: crate::engine::RuleMode) -> u64 {
    fn nodes(e: &Ex) -> u64 {
        1 + match e {
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().map(nodes).sum(),
            Ex::Pow(b, x) => nodes(b) + nodes(x),
            _ => 0,
        }
    }
    allowance_base(mode) + ALLOWANCE_PER_NODE * nodes(input)
}

/// The mode's constant ([`ALLOWANCE_STRICT`], [`ALLOWANCE_PERMISSIVE`]); a measurement build reads
/// `FX85_BASE` instead where it is set.
fn allowance_base(mode: crate::engine::RuleMode) -> u64 {
    #[cfg(feature = "search-counters")]
    {
        static BASE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        if let Some(b) =
            *BASE.get_or_init(|| std::env::var("FX85_BASE").ok().and_then(|v| v.parse().ok()))
        {
            return b;
        }
    }
    match mode {
        crate::engine::RuleMode::Strict => ALLOWANCE_STRICT,
        crate::engine::RuleMode::Permissive => ALLOWANCE_PERMISSIVE,
    }
}

/// The search's work so far in the call, in the allowance's units (THE ALLOWANCE, `PassCtx::work`).
pub fn search_work(pass: &PassCtx) -> u64 {
    pass.work.get()
}

/// Add `units` to the search's work (THE ALLOWANCE).
fn spend(pass: &PassCtx, units: u64) {
    pass.work.set(pass.work.get() + units);
}

/// The work a candidate's rebuild path costs: the members of every node on the path from the root
/// to the move's place (a power: its base and exponent).
fn rebuild_work(e: &Ex, path: &[usize]) -> u64 {
    let mut work = 0u64;
    let mut cur = e;
    for &i in path {
        match cur {
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => {
                work += v.len() as u64;
                cur = &v[i];
            }
            Ex::Pow(b, x) => {
                work += 2;
                cur = if i == 0 { b } else { x };
            }
            _ => break,
        }
    }
    work
}

/// Are the constructors' members counted in a candidate's rebuild (THE ALLOWANCE)? Always; a
/// measurement build reads `FX85_UNIT=1` as no (FX-85's first design).
fn counts_rebuild_members() -> bool {
    #[cfg(feature = "search-counters")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("FX85_UNIT").map_or(true, |v| v != "1"))
    }
    #[cfg(not(feature = "search-counters"))]
    true
}

/// Has the search's work reached its allowance? Then it records the cap.
fn allowance_spent(pass: &PassCtx) -> bool {
    let spent = search_work(pass) >= pass.allowance.get();
    if spent {
        super::rules::note_cap(super::rules::CAP_ALLOWANCE);
    }
    spent
}

/// pow-expand opens `(sum)^n` for integer `2 <= n <= POW_EXPAND_CAP` only -- the
/// candidate's size is exponential in `n`, and `EXPAND_TERM_CAP` above already
/// bounds the width; this keeps the factor list itself small.
const POW_EXPAND_CAP: i128 = 6;

/// The exploration phase. `fix` is the chain's fixpoint for the calling mode; `pass` is that
/// mode's OWN pass context -- the same certified machinery as its chain, byte for byte.
/// `budget` counts candidate descents; 0 disables the phase (the caller's guard makes
/// that the no-call case, so unused exploration is byte-identical behavior).
///
/// One strategy, one acceptance (strictly below the incumbent in [`ordered_below`]): FIRST
/// IMPROVEMENT. A round takes the best state's candidates -- every move ([`local_moves`]:
/// DISTRIBUTE, POW-EXPAND and FACTOR) at every place, each with its ancestors rebuilt through the
/// canonical constructors ([`rebuild`]) into the WHOLE STATE it is -- cheapest rebuilt state first
/// (ties in pre-order), descends each by [`rewrite_pass`] to its fixpoint (or the same
/// `max_passes` truncation the chain itself accepts, which is sound), steps to the first endpoint
/// strictly below the best, and starts the next round there; a round that finds nothing ends the
/// search. The rebuilt price is the order, not a filter: the merges a move enables across its
/// ancestors happen in the constructors that rebuild them, so a candidate that already pays there
/// is tried first, and one whose payoff appears only in its descent (a rule that fires on the
/// factored sum) is still tried. `budget` counts descents: `effort=k` is the first `k` of them.
///
/// `searched` holds every state a round of this call has started from: the search adds each
/// round's start and restarts only from a state not in it, and the caller ends its rounds at the
/// first landed endpoint in it (WHERE IT ENDS, module docs).
pub fn explore(
    fix: Ex,
    pass: &PassCtx,
    max_passes: usize,
    budget: usize,
    searched: &mut rustc_hash::FxHashSet<Ex>,
) -> Ex {
    if budget == 0 {
        return fix;
    }
    search(fix, pass, max_passes, budget, searched)
}

/// The descent of a candidate to its fixpoint under `pass` (or the `max_passes` truncation
/// the chain itself accepts; 0 runs no pass, as in the chain).
fn descend(mut cur: Ex, pass: &PassCtx, max_passes: usize) -> Ex {
    let visits = pass.visits.get();
    #[cfg(feature = "search-counters")]
    let fires = pass.fires.get();
    let mut settled = max_passes == 0;
    for _ in 0..max_passes {
        let next = rewrite_pass(cur.clone(), pass);
        if next == cur {
            settled = true;
            break;
        }
        cur = next;
    }
    if !settled {
        super::rules::note_cap(super::rules::CAP_PASSES);
    }
    // the descent's work (THE ALLOWANCE)
    spend(pass, pass.visits.get() - visits);
    crate::count!("work_visits", pass.visits.get() - visits);
    crate::count!("work_fires", pass.fires.get() - fires);
    debug_assert!(
        no_nested_bags(&cur),
        "explored endpoint has nested bags: {cur:?}"
    );
    cur
}

/// A candidate: the place of a move and the moved node.
type Site = (Vec<usize>, Ex);

/// THE PHASES OF A ROUND: every move but FACTOR's pairs of terms first (`Whole`: the whole bag's
/// content, the shared bases, a spread sum factor, DISTRIBUTE, POW-EXPAND, the reciprocal join,
/// the composite step), then, where none was accepted, the pairs (`Pairs`: every two terms that
/// share a base, and every term holding all the two share). The pairs grow with the square of a
/// sum's terms, and a content all of them share goes first: `x0*x1 + ... + x0*x64` factors `x0` out
/// without reading its 2,016 pairs. `All`: both, for a rule's instance (`is_factoring`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Groups {
    Whole,
    Pairs,
    All,
}

/// The search of [`explore`]. Returns the best state.
fn search(
    fix: Ex,
    pass: &PassCtx,
    max_passes: usize,
    budget: usize,
    searched: &mut rustc_hash::FxHashSet<Ex>,
) -> Ex {
    let view = pass.cx.view;
    // `best` is the state the moves start from and are compared against; `answer` the cheapest
    // state any accepted one reads back as ([`read_back`]), which the search returns. Where the
    // search ends at a state that is not its own answer, it goes on from the answer, so the
    // answer is a valley a second call finds nothing below -- but only from an answer no round of
    // this call has started from (`searched`, WHERE IT ENDS in the module docs): a round from a
    // state already searched from repeats that round. Answers only fall, so the restarts end.
    crate::count!("search_calls", 1);
    let mut answer = crate::timed!("t_read_back", read_back(&fix, pass, max_passes));
    let mut best = fix;
    let mut spent = 0usize;
    loop {
        // This round starts from `best`.
        searched.insert(best.clone());
        crate::count!("search_rounds", 1);
        crate::count!("search_round_state_nodes", crate::counters::nodes(&best));
        // The whole states, cheapest first; a state two moves rebuild alike is tried once, and
        // a move that rebuilds the best itself not at all. A round's pairs of terms come in its
        // second phase, after every other move found nothing ([`Groups`]).
        // (by the hash of their shape, `expr::shape_hash_by`, the states that meet one compared)
        let mut seen: rustc_hash::FxHashMap<u64, Vec<Ex>> = rustc_hash::FxHashMap::default();
        let mut accepted: Option<(Ex, Ex)> = None;
        // The round's summaries of the best state's sums (B1), and what the search reads of the
        // best state itself: its price, its nestings and its shape's hash (B2, `expr::Vals`).
        let bags = RoundBags::default();
        let best_vals = crate::ac::expr::vals(&best, pass.cx);
        for groups in [Groups::Whole, Groups::Pairs] {
            let mut sites: Vec<Site> = Vec::new();
            // Nothing reads the zero of the answer itself (`expr::land_root`).
            crate::timed!(
                "t_sites",
                site_list(
                    &best,
                    pass.cx,
                    groups,
                    None,
                    false,
                    &mut Vec::new(),
                    &mut sites,
                )
            );
            // The composite step: a rebuild the settling refused, at every place that holds its
            // node.
            let refused = pass.refused.borrow().clone();
            if groups == Groups::Whole && !refused.is_empty() {
                refused_sites(&best, &refused, &mut Vec::new(), &mut sites);
            }
            let mut round: Vec<(u64, Ex)> = Vec::with_capacity(sites.len());
            // No move nests a quantity's own powers where the state did not
            // (`expr::own_power_nestings`): a factor is never left out of a sum in which it still
            // stands as a factor of a term, `x1^2 + 3*x1 + 2` offers no `x1*(x1 + 3) + 2`, while a factoring whose
            // sum cancels across a quotient is the state it is rebuilt into.
            let nested = best_vals.nest;
            crate::count!("search_sites", sites.len());
            for (path, moved) in sites {
                // The work allowance (THE ALLOWANCE, module docs), read before every rebuild.
                if allowance_spent(pass) {
                    return answer;
                }
                crate::count!("moved_nodes", crate::counters::nodes(&moved));
                // The candidate and what the search reads of it (B2): from its sum's summary where
                // the move rebuilt the best state's sum (`BagSummary::vals`), else walked.
                spend(pass, rebuild_work(&best, &path));
                let members = super::expr::members_processed();
                let (rebuilt, known) = crate::timed!(
                    "t_rebuild",
                    rebuild_root(&best, &path, moved, pass.cx, &bags)
                );
                crate::count!("search_rebuilds", 1);
                let vals = match known {
                    Some(v) => v,
                    None => crate::timed!("t_vals", crate::ac::expr::vals(&rebuilt, pass.cx)),
                };
                // the members the constructors processed in the rebuild and its valuation
                let members = super::expr::members_processed() - members;
                crate::count!("rebuild_ctor_members", members);
                if counts_rebuild_members() {
                    spend(pass, members);
                }
                #[cfg(feature = "b1-differential")]
                b2_differential(&rebuilt, &vals, pass.cx);
                if (vals.hash != best_vals.hash || rebuilt != best)
                    && vals.nest <= nested
                    && seen_first(&mut seen, vals.hash, &rebuilt)
                {
                    round.push((vals.price, rebuilt));
                }
            }
            crate::count!("search_candidates", round.len());
            round.sort_by_key(|(mu, _)| *mu);
            for (_, rebuilt) in round {
                if spent >= budget {
                    super::rules::note_cap(super::rules::CAP_EFFORT);
                    return answer;
                }
                // ... and before every descent.
                if allowance_spent(pass) {
                    return answer;
                }
                spent += 1;
                crate::count!("search_descents", 1);
                let cur = crate::timed!("t_descend", descend(rebuilt, pass, max_passes));
                // A candidate is compared as the root's landing reads it (`confine.sibling`): a
                // move that multiplies out `rootn(x1, 2)*(rootn(x1, 2) + 1)` reaches
                // `x1 + rootn(x1, 2)` only there.
                let confined = crate::timed!(
                    "t_confine",
                    crate::ac::expr::release_confined(cur.clone(), pass.cx)
                );
                let cur = if confined == cur {
                    cur
                } else {
                    crate::timed!("t_descend", descend(confined, pass, max_passes))
                };
                if ordered_below(&cur, &best, view) {
                    let read = crate::timed!("t_read_back", read_back(&cur, pass, max_passes));
                    accepted = Some((cur, read));
                    break;
                }
            }
            if accepted.is_some() {
                break;
            }
        }
        match accepted {
            Some((cur, read)) => {
                crate::count!("search_accepted", 1);
                best = cur;
                if ordered_below(&read, &answer, view) {
                    answer = read;
                }
            }
            // `best` is in `searched` (this round started from it), so a new answer is one that
            // differs from it.
            None if !searched.contains(&answer) => {
                crate::count!("search_restarts", 1);
                best = answer.clone()
            }
            None => return answer,
        }
    }
}

/// A STATE AS ITS PRINT READS BACK (canon-10): the state re-walked by the constructors (`canon`),
/// descended and landed. A move builds its state with the pieces as it writes them, and that is
/// not always the state its print reads back as: a factoring written as it writes it
/// (`expr::mul_keeping_sums`) nests a quantity's own powers, which the product constructor
/// multiplies out where the distributive law's premises allow (ruling 38, R1: `x1*(x1 + x2*S)`
/// reads back as `x1^2 + x1*x2*S`), and a distributed zero leaves a term's sign beside it
/// (`cosh(0*log(x3) - (-0.0)*x1)` reads back as `cosh(0*x1 + 0*log(x3))`). The search moves
/// through the states as they are built (a factoring through `x1*((x1 + a)^2 + x1 + a)` reaches
/// `x1*(x1 + a)*(x1 + a + 1)`), and returns the cheapest state its accepted states read back as,
/// so the answer is what its print reads back to, in one call. Read once per accepted state.
fn read_back(cur: &Ex, pass: &PassCtx, max_passes: usize) -> Ex {
    let read = crate::ac::expr::canon(cur.clone(), pass.cx);
    if read == *cur {
        return read;
    }
    let read = descend(read, pass, max_passes);
    let confined = crate::ac::expr::release_confined(read.clone(), pass.cx);
    if confined == read {
        read
    } else {
        descend(confined, pass, max_passes)
    }
}

/// The places of `e` with a move, in deterministic pre-order (the moves at a node first, then its
/// children in canonical bag order), each with its moved node. `power` is the integer exponent
/// `e` is the base of, if any (FACTOR's licence, see [`factor_moves`]). `read`: may the
/// expression around `e` read the sign of its zero (`zero_read_below`)?
#[allow(clippy::too_many_arguments)]
fn site_list(
    e: &Ex,
    cx: &Cx,
    groups: Groups,
    power: Option<&Rat>,
    read: bool,
    path: &mut Vec<usize>,
    out: &mut Vec<Site>,
) {
    let mut own = Vec::new();
    local_moves(e, cx, power, read, groups, &mut own);
    for m in own {
        out.push((path.clone(), m));
    }
    match e {
        // `atan2` reads the signs of its arguments' zeros (`expr::atan2_of`): in `f64` a move
        // inside an argument is taken only where neither the product member it rewrites (the
        // whole argument, for a move at the argument) nor what it writes vanishes with a sign of
        // its own (`expr::vanishes_with_a_sign`), so no move turns `atan2(+0, -1) = pi` into
        // `-pi`.
        Ex::Fun(f, v) if v.len() == 2 && cx.ieee_zeros() && cx.view.tok_is(*f, "atan2") => {
            for (i, arg) in v.iter().enumerate() {
                let mut inner = Vec::new();
                site_list(arg, cx, groups, None, true, &mut Vec::new(), &mut inner);
                for (rel, moved) in inner {
                    let (old, new) = match (arg, rel.split_first()) {
                        (Ex::Mul(w), Some((&j, rest))) => {
                            (&w[j], rebuild(&w[j], rest, moved.clone(), cx, None, false))
                        }
                        _ => (arg, rebuild(arg, &rel, moved.clone(), cx, None, false)),
                    };
                    if vanishes_with_a_sign(old, cx) || vanishes_with_a_sign(&new, cx) {
                        continue;
                    }
                    let mut at = path.clone();
                    at.push(i);
                    at.extend(rel);
                    out.push((at, moved));
                }
            }
        }
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => {
            for (i, c) in v.iter().enumerate() {
                path.push(i);
                site_list(
                    c,
                    cx,
                    groups,
                    None,
                    zero_read_below(e, i, read, cx),
                    path,
                    out,
                );
                path.pop();
            }
        }
        Ex::Pow(b, x) => {
            let k = match &**x {
                Ex::Num(r) if r.is_integer() => Some(r),
                _ => None,
            };
            path.push(0);
            site_list(b, cx, groups, k, zero_read_below(e, 0, read, cx), path, out);
            path.pop();
            path.push(1);
            site_list(x, cx, groups, None, false, path, out);
            path.pop();
        }
        _ => {}
    }
}

/// THE COMPOSITE STEP (`search.composite_step`, `PassCtx::refused`): every place of `e` that holds
/// the node of a rebuild the settling refused, with the rebuilt node, in pre-order.
fn refused_sites(e: &Ex, refused: &[(Ex, Ex)], path: &mut Vec<usize>, out: &mut Vec<Site>) {
    for (node, rebuilt) in refused {
        if node == e {
            out.push((path.clone(), rebuilt.clone()));
        }
    }
    let kids: Vec<&Ex> = match e {
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().collect(),
        Ex::Pow(b, x) => vec![&**b, &**x],
        _ => Vec::new(),
    };
    for (i, c) in kids.into_iter().enumerate() {
        path.push(i);
        refused_sites(c, refused, path, out);
        path.pop();
    }
}

/// Is `state` the first of the round's states with its shape's hash `hash` to be met (the states
/// a hash meets compared)? It is remembered.
fn seen_first(seen: &mut rustc_hash::FxHashMap<u64, Vec<Ex>>, hash: u64, state: &Ex) -> bool {
    let met = seen.entry(hash).or_default();
    if met.contains(state) {
        return false;
    }
    met.push(state.clone());
    true
}

/// [`rebuild`] of the best state itself, and what the search reads of the candidate (B2,
/// `expr::Vals`) where the best state is a sum the round's summary rebuilds: read from the summary
/// (`BagSummary::vals`), else `None` (the caller walks the candidate).
fn rebuild_root(
    best: &Ex,
    path: &[usize],
    moved: Ex,
    cx: &Cx,
    bags: &RoundBags,
) -> (Ex, Option<crate::ac::expr::Vals>) {
    let (Ex::Add(v), Some((&i, rest))) = (best, path.split_first()) else {
        return (rebuild(best, path, moved, cx, Some(bags), false), None);
    };
    if v.len() < b1_min_members() || crate::fx85_off!("b1") || crate::fx85_off!("b2") {
        return (rebuild(best, path, moved, cx, Some(bags), false), None);
    }
    let new = crate::timed!(
        "t_rebuild_inner",
        rebuild(&v[i], rest, moved, cx, Some(bags), false)
    );
    crate::count!("rebuild_add_calls", 1);
    crate::count!("rebuild_add_members", v.len());
    crate::count!("work_rebuild", v.len());
    let summary = crate::timed!("t_summary", bags.summary(best, v, cx));
    match crate::timed!("t_replace", summary.replace(v, i, &new, cx)) {
        Ok(r) => {
            crate::count!("b1_fast", 1);
            crate::count!("b1_fast_members", v.len());
            #[cfg(feature = "b1-differential")]
            b1_differential(v, i, &new, &r.sum, cx);
            let vals = crate::timed!("t_summary_vals", summary.vals(&r, cx));
            (r.sum, Some(vals))
        }
        Err(_why) => {
            crate::count!(_why.counter(), 1);
            crate::count!("b1_fallback", 1);
            crate::count!("b1_fallback_members", v.len());
            let mut items = v.clone();
            items[i] = new;
            (crate::timed!("t_add", add(items, cx)), None)
        }
    }
}

/// B2'S DIFFERENTIAL GATE (feature `b1-differential`): what the search read of a candidate
/// (`vals`) against its walk: `complexity`, `own_power_nestings` and the shape's hash walked whole.
#[cfg(feature = "b1-differential")]
fn b2_differential(rebuilt: &Ex, vals: &crate::ac::expr::Vals, cx: &Cx) {
    let full = crate::ac::expr::vals(rebuilt, cx);
    let walked = (
        crate::ac::expr::complexity(rebuilt, cx.view),
        crate::ac::expr::own_power_nestings(rebuilt, cx),
        full.hash,
    );
    crate::counters::bump("b2_diff_checked", 1);
    if walked != (vals.price, vals.nest, vals.hash) || full != *vals {
        crate::counters::bump("b2_diff_mismatch", 1);
        eprintln!("B2 DIFFERENTIAL MISMATCH {vals:?} vs {walked:?} {full:?}\n  {rebuilt:?}");
        if cfg!(test) {
            panic!("B2 differential mismatch: the candidate's values are not its walk's");
        }
    }
}

/// The smallest sum a round summarizes (B1): a smaller one is rebuilt by [`add`] alone, which costs
/// about what a summary does.
const B1_MIN_MEMBERS: usize = 6;

/// [`B1_MIN_MEMBERS`]; in measurement builds (`search-counters`) `FX85_B1_MIN` sets it, so the
/// differential gate's coverage runs can summarize every sum.
#[cfg(feature = "search-counters")]
fn b1_min_members() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("FX85_B1_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(B1_MIN_MEMBERS)
    })
}

/// [`B1_MIN_MEMBERS`].
#[cfg(not(feature = "search-counters"))]
fn b1_min_members() -> usize {
    B1_MIN_MEMBERS
}

/// THE ROUND'S SUMS (FX-85 B1): the summary of each sum of the best state a candidate rebuilds
/// ([`BagSummary`]), built at its first rebuild in the round, by the sum's place in the state (the
/// address of its node: the best state stands still through the round). A rebuild of the sum with
/// one member replaced then costs the change ([`BagSummary::replace`]), and returns what [`add`]
/// returns.
#[derive(Default)]
pub(crate) struct RoundBags {
    map: std::cell::RefCell<rustc_hash::FxHashMap<usize, std::rc::Rc<BagSummary>>>,
}

impl RoundBags {
    fn summary(&self, e: &Ex, v: &[Ex], cx: &Cx) -> std::rc::Rc<BagSummary> {
        let at = e as *const Ex as usize;
        if let Some(s) = self.map.borrow().get(&at) {
            return s.clone();
        }
        crate::count!("b1_summaries", 1);
        crate::count!("b1_summary_members", v.len());
        let s = std::rc::Rc::new(BagSummary::build(v, cx));
        self.map.borrow_mut().insert(at, s.clone());
        s
    }
}

/// `e` with the node at `path` replaced by `moved`: the WHOLE STATE the candidate is, its
/// ancestors rebuilt through the canonical constructors under `cx`. A sum of the best state
/// (`bags`: the round's) is rebuilt at the cost of its change where the summary decides it
/// ([`BagSummary::replace`]), else by [`add`]; where it is a `factor` of a product rebuilt around
/// it, the summary also decides the sum's trade flip, which the product's sign placement asks
/// (`expr::remember_sign_trade_flip`).
fn rebuild(
    e: &Ex,
    path: &[usize],
    moved: Ex,
    cx: &Cx,
    bags: Option<&RoundBags>,
    factor: bool,
) -> Ex {
    let Some((&i, rest)) = path.split_first() else {
        return moved;
    };
    match e {
        Ex::Add(v) => {
            let new = rebuild(&v[i], rest, moved, cx, bags, false);
            crate::count!("rebuild_add_calls", 1);
            crate::count!("rebuild_add_members", v.len());
            crate::count!("work_rebuild", v.len());
            if let Some(bags) =
                bags.filter(|_| v.len() >= b1_min_members() && !crate::fx85_off!("b1"))
            {
                let summary = bags.summary(e, v, cx);
                match summary.replace(v, i, &new, cx) {
                    Ok(r) => {
                        crate::count!("b1_fast", 1);
                        crate::count!("b1_fast_members", v.len());
                        #[cfg(feature = "b1-differential")]
                        b1_differential(v, i, &new, &r.sum, cx);
                        if factor && !crate::fx85_off!("b1trade") {
                            let decided = summary.trade_flip(&r, cx);
                            crate::count!(
                                if decided.is_some() {
                                    "b1_trade_decided"
                                } else {
                                    "b1_trade_undecided"
                                },
                                1
                            );
                            if let Some(flip) = decided {
                                #[cfg(feature = "b1-differential")]
                                b1_trade_differential(&r.sum, &flip, cx);
                                remember_sign_trade_flip(r.sum.clone(), flip, cx);
                            }
                        }
                        return r.sum;
                    }
                    Err(_why) => {
                        crate::count!(_why.counter(), 1);
                        crate::count!("b1_fallback", 1);
                        crate::count!("b1_fallback_members", v.len());
                    }
                }
            }
            let mut items = v.clone();
            items[i] = new;
            #[cfg(feature = "search-counters")]
            let new = items[i].clone();
            let out = crate::timed!("t_rebuild_add", add(items, cx));
            #[cfg(feature = "search-counters")]
            crate::ac::expr::b1_classify(v, i, &new, &out, cx);
            out
        }
        Ex::Mul(v) => {
            let mut items = v.clone();
            items[i] = rebuild(&v[i], rest, moved, cx, bags, true);
            crate::count!("rebuild_mul_calls", 1);
            crate::count!("rebuild_mul_members", v.len());
            crate::count!("work_rebuild", v.len());
            crate::timed!("t_rebuild_mul", mul(items, cx))
        }
        // `atan2` is rebuilt from its arguments' members (`expr::atan2_of`), as the parse and the
        // rule pass build it: a rewritten member is not re-decided with the others as a product.
        Ex::Fun(f, v) if v.len() == 2 && cx.ieee_zeros() && cx.view.tok_is(*f, "atan2") => {
            let mut members: Vec<Vec<Ex>> = v.iter().map(|a| product_members(a.clone())).collect();
            match (&v[i], rest.split_first()) {
                (Ex::Mul(w), Some((&j, deeper))) => {
                    members[i][j] = rebuild(&w[j], deeper, moved, cx, bags, false);
                }
                _ => members[i] = product_members(rebuild(&v[i], rest, moved, cx, bags, false)),
            }
            let xm = members.pop().expect("two arguments");
            let ym = members.pop().expect("two arguments");
            atan2_of(*f, ym, xm, cx)
        }
        Ex::Fun(f, v) => {
            let mut items = v.clone();
            items[i] = rebuild(&v[i], rest, moved, cx, bags, false);
            fun(*f, items, cx)
        }
        Ex::Pow(b, x) => {
            if i == 0 {
                pow(rebuild(b, rest, moved, cx, bags, false), (**x).clone(), cx)
            } else {
                pow((**b).clone(), rebuild(x, rest, moved, cx, bags, false), cx)
            }
        }
        _ => moved,
    }
}

/// B1'S DIFFERENTIAL GATE (feature `b1-differential`): the incremental rebuild `out` of the sum
/// `v` with member `i` replaced by `new` against [`add`]'s. A mismatch panics in tests and is
/// counted (`b1_diff_mismatch`) in measurement runs, the first ones printed.
#[cfg(feature = "b1-differential")]
fn b1_differential(v: &[Ex], i: usize, new: &Ex, out: &Ex, cx: &Cx) {
    let mut items = v.to_vec();
    items[i] = new.clone();
    let full = add(items, cx);
    crate::counters::bump("b1_diff_checked", 1);
    if full != *out {
        crate::counters::bump("b1_diff_mismatch", 1);
        static SHOWN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if cfg!(test) || SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            eprintln!(
                "B1 DIFFERENTIAL MISMATCH i={i}\n  bag={v:?}\n  new={new:?}\n  incremental={out:?}\n  add={full:?}"
            );
        }
        if cfg!(test) {
            panic!("B1 differential mismatch: the incremental rebuild is not add's");
        }
    }
}

/// B1'S DIFFERENTIAL GATE for the trade flips (feature `b1-differential`): the summary's trade flip
/// `flip` of the sum `sum` against `sign_trade_flip`'s own, computed afresh. A mismatch panics in
/// tests and is counted (`b1_diff_trade_mismatch`) in measurement runs.
#[cfg(feature = "b1-differential")]
fn b1_trade_differential(sum: &Ex, flip: &Option<Ex>, cx: &Cx) {
    let full = crate::ac::expr::sign_trade_flip_fresh(sum, cx);
    crate::counters::bump("b1_diff_trade_checked", 1);
    if full != *flip {
        crate::counters::bump("b1_diff_trade_mismatch", 1);
        eprintln!("B1 DIFFERENTIAL TRADE FLIP MISMATCH\n  sum={sum:?}\n  summary={flip:?}\n  fresh={full:?}");
        if cfg!(test) {
            panic!("B1 differential mismatch: the summary's trade flip is not sign_trade_flip's");
        }
    }
}

/// The move kinds at one node. THE extension point: a new move is a new arm here (with its own
/// licences), nothing else changes.
fn local_moves(
    e: &Ex,
    cx: &Cx,
    power: Option<&Rat>,
    read: bool,
    groups: Groups,
    out: &mut Vec<Ex>,
) {
    if groups == Groups::Pairs {
        if let Ex::Add(v) = e {
            out.extend(factor_moves(v, cx, power, read, groups));
        }
        return;
    }
    match e {
        // DISTRIBUTE (the row-156 move): fully distribute a Mul bag over its Add
        // children; and on a sub-multiset, the reverse of FACTOR on some of a sum's terms: one
        // factor into one sum factor, the other factors left outside
        // (`x2*sqrt(x1)*(sqrt(x1) - x3)` is `x2*(x1 - x3*sqrt(x1))`), and the other factors over
        // one term of a sum factor, the rest of the sum left inside (`(x1 + x2 + x3)/x2` is
        // `(x1 + x3)/x2 + 1`).
        Ex::Mul(v) => {
            if let Some(cand) = distribute_product(v, cx, read, Law::SearchDistribute) {
                out.push(cand);
            }
            if cx.permits(crate::ac::expr::Permissive::Agreement) {
                out.extend(reciprocal_joins(v, cx));
            }
            for (si, s) in v.iter().enumerate() {
                let Ex::Add(ts) = s else {
                    continue;
                };
                if v.len() > 2 {
                    for (fi, f) in v.iter().enumerate() {
                        if matches!(f, Ex::Add(_)) {
                            continue;
                        }
                        let pieces = [f.clone(), s.clone()];
                        if let Some(inner) =
                            distribute_product(&pieces, cx, read, Law::SearchDistribute)
                        {
                            let mut rest: Vec<Ex> = v
                                .iter()
                                .enumerate()
                                .filter(|&(k, _)| k != si && k != fi)
                                .map(|(_, x)| x.clone())
                                .collect();
                            rest.push(inner);
                            out.push(mul(rest, cx));
                        }
                    }
                }
                // The other factors go into two terms, so DISTRIBUTE's licences: no
                // `<constant>` among them, each a piece shared by two addends, and the terms
                // each in one addend.
                let rest: Vec<Ex> = v
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k != si)
                    .map(|(_, x)| x.clone())
                    .collect();
                if ts.len() > 2
                    && rest
                        .iter()
                        .all(|f| !f.contains_const() && Law::SearchDistribute.holds(f, cx))
                    && ts.iter().all(|t| single_piece(t, cx))
                    && !(read && sign_moves_over(s, &rest, cx))
                {
                    for (ti, t) in ts.iter().enumerate() {
                        let left: Vec<Ex> = ts
                            .iter()
                            .enumerate()
                            .filter(|&(k, _)| k != ti)
                            .map(|(_, x)| x.clone())
                            .collect();
                        let left = add(left, cx);
                        let mut a = rest.clone();
                        a.push(left.clone());
                        let mut b = rest.clone();
                        b.push(t.clone());
                        let (a, b) = (mul(a, cx), mul(b, cx));
                        if splits_a_pole(&rest, &[(&left, &a), (t, &b)], cx) {
                            continue;
                        }
                        out.push(add(vec![a, b], cx));
                    }
                }
            }
        }
        // POW-EXPAND: `(sum)^n` for small integer n, expanded through the same
        // product builder (the factor list is n copies of the base).
        Ex::Pow(b, x) => {
            if let (Ex::Add(_), Ex::Num(r)) = (&**b, &**x) {
                if let Some(n) = r.small_int() {
                    if (2..=POW_EXPAND_CAP).contains(&n) {
                        let factors: Vec<Ex> = std::iter::repeat_with(|| (**b).clone())
                            .take(n as usize)
                            .collect();
                        if let Some(cand) =
                            distribute_product(&factors, cx, read, Law::SearchPowExpand)
                        {
                            out.push(cand);
                        }
                    }
                }
            }
        }
        // FACTOR: the reverse of DISTRIBUTE, at a sum.
        Ex::Add(v) => {
            out.extend(factor_moves(v, cx, power, read, groups));
        }
        _ => {}
    }
}

/// The bases of a term's factors, borrowed, as [`term_factors`] reads them.
fn term_bases(t: &Ex) -> Vec<&Ex> {
    fn base(f: &Ex) -> Option<&Ex> {
        match f {
            Ex::Num(_) => None,
            Ex::Pow(b, x) => match &**x {
                Ex::Num(r) if !r.is_zero() => Some(&**b),
                _ => Some(f),
            },
            _ => Some(f),
        }
    }
    match t {
        Ex::Mul(fs) => fs.iter().filter_map(base).collect(),
        _ => base(t).into_iter().collect(),
    }
}

/// A term split into its coefficient literals and its factors as `(base, exponent)`.
type SplitTerm = (Vec<Ex>, Vec<(Ex, Rat)>);

/// A term's coefficient and its factors as `(base, exponent)`: a literal power `b^r` reads as
/// `(b, r)`, so `x1` and `x1^2` share `x1`, and `1/x1` and `x1` share it at exponent -1; any
/// other factor is itself with exponent 1.
fn term_factors(t: &Ex) -> SplitTerm {
    let one = |f: &Ex| match f {
        Ex::Pow(b, x) => match &**x {
            Ex::Num(r) if !r.is_zero() => ((**b).clone(), r.clone()),
            _ => (f.clone(), Rat::int(1)),
        },
        _ => (f.clone(), Rat::int(1)),
    };
    match t {
        Ex::Mul(fs) => {
            let (coef, rest): (Vec<&Ex>, Vec<&Ex>) =
                fs.iter().partition(|f| matches!(f, Ex::Num(_)));
            (
                coef.into_iter().cloned().collect(),
                rest.into_iter().map(one).collect(),
            )
        }
        Ex::Num(_) => (vec![t.clone()], Vec::new()),
        _ => (Vec::new(), vec![one(t)]),
    }
}

/// The FACTOR moves of the sum `terms` at its place (see [`site_list`]): every factoring
/// ([`factorings`]) whose pieces carry DISTRIBUTE's licences, read backwards. `c*q1 + c*q2` and
/// `c*(q1 + q2)` differ only where the content `c` is infinite: where the quotients take one
/// sign there both are that infinity, and where they differ in sign the sum has no value and the
/// product may have one. So in `f64` the content is infinite only on a null set
/// (`search.factor`: a value gained on a null set, never a region) and may have no value on a
/// region (`x1*sqrt(x0) + sqrt(x0)` is `sqrt(x0)*(x1 + 1)`), and a quotient needs nothing
/// ([`single_piece`]); a piece that spells an infinity needs the sound certificate in every mode.
/// Factoring a sum under a negative power is distributing that power read backwards: the
/// factored product then splits under it, so it takes the same licence (`distributes_power`).
/// Where `pow` would hold the product -- a factor whose zero set may hold a region, where the
/// inverse's infinity takes the product's sign -- the sum is not factored either.
///
/// Every licensed factoring is proposed, whether or not it is cheaper by itself: whether it pays
/// is the whole state's question. Under a lone inverse the factored spelling can tie the sum
/// (`1/(x1 - x1*x2)` against `-(1/(x2 - 1))/x1`), while the merges it enables across the product
/// pay (`rootn(x1, 2)/(x1 - x1*x2)` becomes `-(1/pow(x1, 1/2))*(1/(x2 - 1))`); and a rule can fire
/// on the factored sum alone.
fn factor_moves(terms: &[Ex], cx: &Cx, power: Option<&Rat>, read: bool, groups: Groups) -> Vec<Ex> {
    let negative = power.filter(|k| k.is_negative());
    // Read once per sum, where a content asks it (the certificate is dear on a long sum).
    let held = std::cell::OnceCell::new();
    // The factorings read the sum's terms as its flatten does: a shared number's group is its
    // terms (`spread_groups`), so the group hides none of them; a candidate that only groups the
    // number again is the sum itself.
    let spread = spread_groups(terms, cx);
    let current = matches!(spread, std::borrow::Cow::Owned(_)).then(|| Ex::Add(terms.to_vec()));
    factorings(
        &spread,
        cx,
        &|f| Law::SearchFactor.holds(f, cx),
        &|f| single_piece(f, cx),
        groups,
    )
    .into_iter()
    .filter(|(cand, _)| current.as_ref() != Some(cand))
    .filter(|(cand, _)| match (cand, negative) {
        (Ex::Mul(fs), Some(k)) => {
            distributes_power(fs, k, cx) && !(k.is_odd_integer() && moves_a_zero_sign(fs, cx))
        }
        _ => true,
    })
    // Where the expression around the sum reads its zero's sign (`read`), a content that may
    // be negative is not joined out of a sum that holds its sign (`sign_moves_over`).
    .filter(|(cand, c)| !(read && joins_over_a_held_sum(cand, c, cx)))
    // Where it reads the zero's sign of a sum that keeps it on a region (`keeps_zero_sign`), the
    // content leaves the sum only where it is positive and never zero (`strict_sign`): float64's
    // sum is `+0` wherever its terms cancel, while the product's zero takes the content's sign
    // (`1/(2*asin(ceil(x1)) - asin(ceil(x1)))` is `+inf` on (-1, 0), `1/asin(ceil(x1))` `-inf`).
    .filter(|(_, c)| {
        !(read
            && strict_sign(c, cx) != Some(false)
            && *held.get_or_init(|| keeps_zero_sign(&Ex::Add(terms.to_vec()), cx)))
    })
    .map(|(cand, _)| cand)
    .collect()
}

/// Does the factored candidate `cand` hold a product of the content `c` and a sum the content's
/// sign would move the zero of (`sign_moves_over`)?
fn joins_over_a_held_sum(cand: &Ex, c: &Ex, cx: &Cx) -> bool {
    let holds = |p: &Ex| match p {
        Ex::Mul(fs) => fs
            .iter()
            .any(|f| matches!(f, Ex::Add(_)) && sign_moves_over(f, std::slice::from_ref(c), cx)),
        _ => false,
    };
    match cand {
        Ex::Add(ts) => ts.iter().any(holds),
        p => holds(p),
    }
}

/// THE DISTRIBUTIVE LAW read as factoring, at the sum `terms`: each candidate is the sum with
/// some of its terms replaced by their content `c` times the sum of their quotients, returned with
/// `c`. Every way the engine factors is here, once: the search proposes these moves
/// ([`factor_moves`], with the licences in `licensed`), and the rule load refuses a rule that
/// states one of them ([`is_factoring`], with the licence read off the pattern), since the
/// search owns the law.
///
/// * SHARED FACTORS -- a group of terms is factored by everything its terms all share, each base
///   at its least exponent (`x1*x2 + x1*x3 + x4` is `x4 + x1*(x2 + x3)`). The groups: the whole
///   bag, by the content every term shares; the terms holding a base, for every base two or more
///   terms share; and, in the pairs' phase ([`Groups`]) and up to `EXPAND_TERM_CAP` terms, every
///   two terms that share a base and every term holding all the two share, each base at an
///   exponent at least theirs (so `x8 + x3*x8 + 1/x8^3` proposes `x8*(x3 + 1) + 1/x8^3`, not
///   only `(x8^4*(x3 + 1) + 1)/x8^3`). The pairs grow with the square of the terms, the rest
///   with their count, so a longer sum keeps its whole content and its shared bases (a cost
///   bound, not a measure: no sum on srbf's ground truths, a tenth of its predictions or a tenth
///   of the simplify inputs of flash-ansr's training-data generator reaches it).
///   A bare term is its own product with the unit coefficient ([`term_factors`]):
///   `x2*x3 + x2` is `x2*(x3 + 1)`. A base counts up to sign, as a repeated wildcard binds a
///   class up to sign: where a base of one term meets in another its negation through a class's
///   orientation (a near miss, `orientation_near_miss`), those terms are factored with every class
///   in one orientation, the signs in the coefficients (`orient_term_classes`):
///   `x1/(x2 - x3) + x4/(x3 - x2)` is `(x1 - x4)/(x2 - x3)`.
/// * A SUM FACTOR SPREAD AMONG THE TERMS -- a term `c*S*q` whose sum factor `S`, or its negation,
///   also stands among the other terms (flattened into the bag, so no term holds it as a factor)
///   factors as `S*(c*q + 1)` or `S*(c*q - 1)`: `x3 - x2 + (x2 - x3)*x4` is `(x2 - x3)*(x4 - 1)`.
///
/// The content holds no `<constant>`, whose occurrences in the terms are independent constants
/// that one factor would merge into one. `content` and `quotient` are the licences of the pieces
/// ([`factor_moves`]).
pub(crate) fn factorings(
    terms: &[Ex],
    cx: &Cx,
    content: &dyn Fn(&Ex) -> bool,
    quotient: &dyn Fn(&Ex) -> bool,
    groups: Groups,
) -> Vec<(Ex, Ex)> {
    let mut out: Vec<(Ex, Ex)> = Vec::new();
    if terms.len() < 2 {
        return out;
    }
    let whole = Ex::Add(terms.to_vec());
    // The sum with the terms at `members` (ascending) replaced by `group` factored.
    let push = |members: &[usize], group: &[Ex], out: &mut Vec<(Ex, Ex)>| {
        // Everything the terms share, and, where a base of it still stands in a quotient, the
        // rest of it (a factor that does not reappear inside is taken out: `x1^2*x13 - x1*x13` is
        // `x13*(x1^2 - x1)`, where `x1*x13*(x1 - 1)` would nest x1's own powers).
        for own_only in [false, true] {
            let Some((factored, c)) = factor_shared(group, cx, content, quotient, own_only) else {
                continue;
            };
            let mut items: Vec<Ex> = terms
                .iter()
                .enumerate()
                .filter(|(j, _)| members.binary_search(j).is_err())
                .map(|(_, t)| t.clone())
                .collect();
            let cand = if items.is_empty() {
                factored
            } else {
                items.push(factored);
                add(items, cx)
            };
            if cand != whole && !out.iter().any(|(o, _)| *o == cand) {
                out.push((cand, c));
            }
        }
    };
    let phase = groups;
    // The whole bag, by what every term shares (in the pairs' phase, known: proposed before).
    let mut groups: Vec<(Vec<usize>, bool)> = Vec::new();
    let mut known: rustc_hash::FxHashSet<(Vec<usize>, bool)> = rustc_hash::FxHashSet::default();
    let whole = ((0..terms.len()).collect::<Vec<usize>>(), false);
    known.insert(whole.clone());
    if phase != Groups::Pairs {
        groups.push(whole);
    }
    // Shared bases: the terms holding each base (as spelled, or up to sign), once per group (in
    // the pairs' phase, known).
    let bases: Vec<Vec<&Ex>> = terms.iter().map(term_bases).collect();
    let mut seen: Vec<&Ex> = Vec::new();
    for bs in &bases {
        for &b in bs {
            if seen.contains(&b) {
                continue;
            }
            seen.push(b);
            let mut members = Vec::new();
            let mut signed = false;
            for (j, cs) in bases.iter().enumerate() {
                if cs.contains(&b) {
                    members.push(j);
                } else if cs.iter().any(|c| orientation_near_miss(b, c, cx.view)) {
                    members.push(j);
                    signed = true;
                }
            }
            if members.len() >= 2
                && known.insert((members.clone(), signed))
                && phase != Groups::Pairs
            {
                groups.push((members, signed));
            }
        }
    }
    // Every two terms that share a base, and every term holding all the two share (each base at
    // an exponent at least the least of theirs), in the pairs' phase and up to the pair bound.
    let splits: Vec<SplitTerm> = if phase != Groups::Whole && terms.len() <= EXPAND_TERM_CAP {
        terms.iter().map(term_factors).collect()
    } else {
        Vec::new()
    };
    for (i, (_, fi)) in splits.iter().enumerate() {
        for (j, (_, fj)) in splits[i + 1..].iter().enumerate() {
            let content: Vec<(&Ex, &Rat)> = fi
                .iter()
                .filter_map(|(b, r)| {
                    let (_, s) = fj.iter().find(|(c, _)| c == b)?;
                    Some((
                        b,
                        if s.cmp_exact(r) == std::cmp::Ordering::Less {
                            s
                        } else {
                            r
                        },
                    ))
                })
                .collect();
            if content.is_empty() {
                continue;
            }
            let members: Vec<usize> = (0..terms.len())
                .filter(|&k| {
                    content.iter().all(|&(b, e)| {
                        splits[k]
                            .1
                            .iter()
                            .any(|(c, s)| c == b && s.cmp_exact(e) != std::cmp::Ordering::Less)
                    })
                })
                .collect();
            if known.insert((members.clone(), false)) {
                groups.push((members, false));
            }
            let pair = vec![i, i + 1 + j];
            if known.insert((pair.clone(), false)) {
                groups.push((pair, false));
            }
        }
    }
    for (members, signed) in &groups {
        let group: Vec<Ex> = members
            .iter()
            .map(|&j| {
                let t = &terms[j];
                if *signed {
                    orient_term_classes(t, cx).unwrap_or_else(|| t.clone())
                } else {
                    t.clone()
                }
            })
            .collect();
        push(members, &group, &mut out);
    }
    // A sum factor spread among the other terms, as itself (`k = 1`) or negated (`k = -1`).
    for (i, t) in terms.iter().enumerate() {
        if phase == Groups::Pairs {
            break;
        }
        let (_, fs) = term_factors(t);
        for (s, r) in &fs {
            if !matches!(s, Ex::Add(_)) || r.is_negative() {
                continue;
            }
            for k in [1, -1] {
                let spread = mul(vec![Ex::int(k), s.clone()], cx);
                let Ex::Add(us) = &spread else {
                    continue;
                };
                let mut members = vec![i];
                let found = us.iter().all(|u| {
                    let hit = (0..terms.len()).find(|j| !members.contains(j) && terms[*j] == *u);
                    hit.inspect(|&j| members.push(j)).is_some()
                });
                if !found {
                    continue;
                }
                members.sort_unstable();
                // The spread terms as the one product `k*S` they are, so the content is `S`.
                let group = [t.clone(), Ex::Mul(vec![Ex::int(k), s.clone()])];
                push(&members, &group, &mut out);
            }
        }
    }
    out
}

/// Does one FACTOR move -- the search's own ([`factor_moves`], with its licence and its
/// negative-power filter), at any sum of the pattern `lhs` -- turn `lhs` into `rhs`? Both
/// canonical under `cx`. A rule that states this is an instance of the distributive law as the
/// search applies it, so the search owns it, and the rule load refuses it (`AcRules::translate`).
///
/// `cx` is the licence context of the search the rule would serve beside: its mode, and
/// certificates that answer for every binding the wildcards' sorts admit
/// (`Engine::law_instance` builds it). A piece the certificates cannot vouch for at every
/// binding -- a `_` wildcard inside it, say -- is unlicensed, so a rule over it stays a rule.
pub(crate) fn is_factoring(lhs: &Ex, rhs: &Ex, cx: &Cx) -> bool {
    fn walk(
        e: &Ex,
        power: Option<&Rat>,
        root: &Ex,
        rhs: &Ex,
        cx: &Cx,
        path: &mut Vec<usize>,
    ) -> bool {
        if let Ex::Add(v) = e {
            // A pattern has no region, so no zero's sign is held (`read` moot).
            for cand in factor_moves(v, cx, power, false, Groups::All) {
                if rebuild(root, path, cand, cx, None, false) == *rhs {
                    return true;
                }
            }
        }
        // The children with the power each is the base of, as `site_list` reads them.
        let kids: Vec<(&Ex, Option<&Rat>)> = match e {
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().map(|c| (c, None)).collect(),
            Ex::Pow(b, x) => {
                let k = match &**x {
                    Ex::Num(r) if r.is_integer() => Some(r),
                    _ => None,
                };
                vec![(&**b, k), (&**x, None)]
            }
            _ => Vec::new(),
        };
        kids.into_iter().enumerate().any(|(i, (k, p))| {
            path.push(i);
            let hit = walk(k, p, root, rhs, cx, path);
            path.pop();
            hit
        })
    }
    walk(lhs, None, lhs, rhs, cx, &mut Vec::new())
}

/// `terms` as their content `c` (every base they all share, each at its least exponent) times
/// the sum of their quotients; returned with `c`. `None` when they share nothing, `c` holds a
/// `<constant>`, or a piece is not licensed (`content`, `quotient`).
fn factor_shared(
    terms: &[Ex],
    cx: &Cx,
    content: &dyn Fn(&Ex) -> bool,
    quotient: &dyn Fn(&Ex) -> bool,
    own_only: bool,
) -> Option<(Ex, Ex)> {
    let split: Vec<SplitTerm> = terms.iter().map(term_factors).collect();
    // A term that holds one base twice holds two powers of it its constructor would not merge,
    // so its exponent does not split as `b^r = b^c * b^(r - c)` either: it is not factored
    // (soundness, not cost; on srbf's ground truths and a tenth of its predictions and of the
    // simplify inputs of flash-ansr's training-data generator, no answer depends on it).
    let twice = |fs: &[(Ex, Rat)]| {
        fs.iter()
            .enumerate()
            .any(|(i, (b, _))| fs[i + 1..].iter().any(|(c, _)| c == b))
    };
    if split.iter().any(|(_, fs)| twice(fs)) {
        return None;
    }
    let mut common: Vec<(Ex, Rat)> = split[0].1.clone();
    for (_, fs) in &split[1..] {
        common = common
            .into_iter()
            .filter_map(|(b, r)| {
                let (_, s) = fs.iter().find(|(c, _)| *c == b)?;
                let least = if s.cmp_exact(&r) == std::cmp::Ordering::Less {
                    s.clone()
                } else {
                    r
                };
                Some((b, least))
            })
            .collect();
        if common.is_empty() {
            return None;
        }
    }
    if own_only {
        // The bases no quotient keeps a power of: each term holds exactly the shared exponent.
        let kept: Vec<(Ex, Rat)> = common
            .iter()
            .filter(|(b, r)| {
                split.iter().all(|(_, fs)| {
                    fs.iter()
                        .find(|(c, _)| c == b)
                        .is_some_and(|(_, s)| s.cmp_exact(r) == std::cmp::Ordering::Equal)
                })
            })
            .cloned()
            .collect();
        if kept.is_empty() || kept.len() == common.len() {
            return None;
        }
        common = kept;
    }
    let power = |b: Ex, r: Rat| {
        if r.is_one() {
            b
        } else {
            pow(b, Ex::Num(r), cx)
        }
    };
    let c = mul(
        common
            .iter()
            .map(|(b, r)| power(b.clone(), r.clone()))
            .collect(),
        cx,
    );
    if c.contains_const() {
        return None;
    }
    let mut quotients = Vec::with_capacity(terms.len());
    for (coef, fs) in split {
        let mut items = coef;
        for (b, r) in fs {
            let left = match common.iter().find(|(c, _)| *c == b) {
                Some((_, rc)) => r.checked_add(&rc.checked_neg()?)?,
                None => r,
            };
            if !left.is_zero() {
                items.push(power(b, left));
            }
        }
        quotients.push(if items.is_empty() {
            Ex::int(1)
        } else {
            mul(items, cx)
        });
    }
    if !content(&c) || !quotients.iter().all(quotient) {
        return None;
    }
    // The factored product as the factoring writes it, its own powers not multiplied out again
    // (`expr::mul_keeping_sums`): the state it is rebuilt into decides, where the sum cancels
    // across a quotient (`x1/(x1*x2 - x1^2)` is `1/(x2 - x1)`) or the product reads back as the
    // sum it came from ([`explore`]'s nesting check).
    let factored = crate::ac::expr::mul_keeping_sums(vec![c.clone(), add(quotients, cx)], cx);
    Some((factored, c))
}

/// THE DISTRIBUTIVE LAW'S PREMISE ON A PIECE IN ONE ADDEND (`B`, `C`; a quotient of a
/// factoring): none beyond the spelled infinity's. Where the shared piece is finite, `A*(B + C)`
/// and `A*B + A*C` agree whatever `B` and `C` are, infinities and no value included.
fn single_piece(f: &Ex, cx: &Cx) -> bool {
    !f.contains_infinity() || cx.fin_certified(f)
}

/// A DISTRIBUTED POLE: does moving the product of `piece` into the addends it `meets` -- each as
/// `(co-piece, the addend built)` -- split a pole whose limit the product keeps? `f64` reads a
/// pole by its limit (reading A): `P*(a + b)` keeps `P`'s one-signed limit (`1/x^2`, `abs(1/x)`,
/// `log(x)`, `x^(-1/2)`) times `sign(a + b)`, while `P*a + P*b` is `inf - inf`, NaN, wherever `a`
/// and `b` differ in sign there: `(1 + x3 - x1 + 5/3*exp(x2))/abs(x3)` split as
/// `5/3*exp(x2)*abs(1/x3) + (x3 + 1 - x1)*abs(1/x3)` is NaN at `x3 = 0` on the whole slab
/// `1 < x1 < 1 + 5/3*exp(x2)`, where the product is `+inf`. The pole is split only where two or
/// more addends keep it: an addend whose co-piece cancelled it is certainly finite
/// (`(x1 + x2 + x3)/x2` is `(x1 + x3)/x2 + 1`, one move whose constructors cancel `x2/x2`), and
/// where one addend holds the pole the sum takes that addend's value there, which is the
/// product's. Where two or more hold it, each of those addends, the piece times its co-piece,
/// carries two-signed poles only ([`two_signed_poles`]), whose infinity's sign is an isolated
/// zero's, no value the answer keeps, or their co-pieces keep one strict sign ([`strict_sign`]),
/// which each then takes at the pole. A co-piece that shares the pole's variable can make it
/// one-sided or even: `(x2 + 2*sqrt(x1))/x1` stays, `-inf` at `x1 = 0` where `x2 < 0`, the limit
/// from `x1 > 0`, where `x2/x1 + 2/sqrt(x1)` is NaN. `permissive` keeps no value at a pole.
///
/// FACTOR runs the law the other way and needs no such licence: the joined product keeps the
/// limit wherever the quotients' sum is nonzero at the pole, and where the quotients differ in
/// sign there the unjoined sum was NaN.
fn splits_a_pole(piece: &[Ex], meets: &[(&Ex, &Ex)], cx: &Cx) -> bool {
    if cx.permits(crate::ac::expr::Permissive::Agreement) {
        return false;
    }
    let held: Vec<&Ex> = meets
        .iter()
        .filter(|(_, addend)| holds_a_pole_of(addend, piece, cx))
        .map(|(co, _)| *co)
        .collect();
    if held.len() < 2
        || held
            .iter()
            .all(|co| two_signed_poles(&members_of(piece.iter().chain([*co])), cx))
    {
        return false;
    }
    let first = strict_sign(held[0], cx);
    first.is_none() || !held[1..].iter().all(|co| strict_sign(co, cx) == first)
}

/// The members of the product of `factors`, a product among them read as its own members.
fn members_of<'e>(factors: impl Iterator<Item = &'e Ex>) -> Vec<Ex> {
    let mut out = Vec::new();
    for f in factors {
        match f {
            Ex::Mul(fs) => out.extend(fs.iter().cloned()),
            other => out.push(other.clone()),
        }
    }
    out
}

/// Are all the poles of the product of `members` two-signed, so that it keeps no limit at any?
/// Every member is certainly finite (`Cx::certainly_finite`) or a negative odd power of a
/// certainly finite base that changes sign at its zeros -- a variable, a sum (as the class
/// reading takes a sum to change sign there), or `sin`, `cos`, `sinh`, `tanh`, `atan` or `asinh`
/// of one -- an odd pole at its zero, and no member shares a variable with another's pole, since a
/// factor vanishing there, or a second pole there, can make the product even (`sin(x)/x^3`).
/// Anything else may hold a one-signed pole: an even or fractional power, `abs`, `log`, a
/// function of something not finite.
fn two_signed_poles(members: &[Ex], cx: &Cx) -> bool {
    // A base that changes sign at its zeros: a variable, a sum, or an odd function or cosine of
    // one (simple zeros; `sin(x2^2)` touches zero without changing sign, so its argument is a
    // variable or a sum).
    let crossing = |b: &Ex| match b {
        Ex::Leaf(_) | Ex::Add(_) => true,
        Ex::Fun(op, args) => {
            args.len() == 1
                && matches!(&args[0], Ex::Leaf(_) | Ex::Add(_))
                && ["sin", "cos", "sinh", "tanh", "atan", "asinh"]
                    .iter()
                    .any(|n| cx.view.tok_is(*op, n))
        }
        _ => false,
    };
    let odd_pole = |f: &Ex| match f {
        Ex::Pow(b, k) => {
            matches!(&**k, Ex::Num(r) if r.is_negative() && r.is_odd_integer())
                && crossing(b)
                && cx.certainly_finite(b)
        }
        _ => false,
    };
    let mut poles: Vec<usize> = Vec::new();
    for (i, f) in members.iter().enumerate() {
        if odd_pole(f) {
            poles.push(i);
        } else if !cx.certainly_finite(f) {
            return false;
        }
    }
    poles.iter().all(|&p| {
        let Ex::Pow(b, _) = &members[p] else {
            unreachable!("an odd pole is a power")
        };
        members
            .iter()
            .enumerate()
            .all(|(i, f)| i == p || !shares_a_variable(f, b))
    })
}

/// Do `a` and `b` hold a common leaf?
fn shares_a_variable(a: &Ex, b: &Ex) -> bool {
    fn leaves<'e>(e: &'e Ex, out: &mut Vec<&'e Ex>) {
        match e {
            Ex::Leaf(_) => out.push(e),
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().for_each(|c| leaves(c, out)),
            Ex::Pow(x, y) => {
                leaves(x, out);
                leaves(y, out);
            }
            _ => {}
        }
    }
    let (mut la, mut lb) = (Vec::new(), Vec::new());
    leaves(a, &mut la);
    leaves(b, &mut lb);
    la.iter().any(|x| lb.contains(x))
}

/// Does `addend`, built from the product of `pieces` and a co-piece, still hold one of their
/// poles: anywhere inside it, a member that is not certainly finite, or, for a negative power, a
/// negative power of the same base (`log(x)*log(x)` is `log(x)^2`, which holds `log(x)`)? A
/// co-piece that cancelled the pole leaves none (`x2*x2^-1` is `1`), and a pole of the co-piece's
/// own is not the pieces'.
fn holds_a_pole_of(addend: &Ex, pieces: &[Ex], cx: &Cx) -> bool {
    fn inverse_base(f: &Ex) -> Option<&Ex> {
        match f {
            Ex::Pow(b, k) if matches!(&**k, Ex::Num(r) if r.is_negative()) => Some(&**b),
            _ => None,
        }
    }
    fn holds(e: &Ex, f: &Ex) -> bool {
        let here = match inverse_base(f) {
            Some(b) => inverse_base(e) == Some(b),
            None => e == f,
        };
        here || match e {
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().any(|c| holds(c, f)),
            Ex::Pow(x, y) => holds(x, f) || holds(y, f),
            _ => false,
        }
    }
    !cx.certainly_finite(addend)
        && pieces
            .iter()
            .filter(|f| !cx.certainly_finite(f))
            .any(|f| holds(addend, f))
}

/// FACTOR UNDER AN INVERSE AT A SUM THAT KEEPS THE SIGN OF ITS ZERO (`expr::keeps_zero_sign`,
/// `f64`): on the region where the quotients' sum vanishes, `1/(c*q1 + c*q2)` is `+inf` (the terms
/// cancel to `+0`) while `1/(c*(q1 + q2))` is the infinity of `c`'s sign: does the factored
/// product `fs` hold such a sum beside members that are not certainly positive (`strict_sign`)?
fn moves_a_zero_sign(fs: &[Ex], cx: &Cx) -> bool {
    fs.iter().enumerate().any(|(i, f)| {
        keeps_zero_sign(f, cx) && {
            let co: Vec<Ex> = fs
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, g)| g.clone())
                .collect();
            strict_sign(&Ex::Mul(co), cx) != Some(false)
        }
    })
}

/// The one sign `e` takes wherever it is defined, finite and nonzero (`Some(true)`: negative),
/// read syntactically: a nonzero literal, `pi`, `e`, `exp` or `cosh` of something certainly
/// finite, and the products, integer powers and sums of such. `None` where that is not read.
pub(crate) fn strict_sign(e: &Ex, cx: &Cx) -> Option<bool> {
    match e {
        Ex::Num(r) => (!r.is_zero()).then(|| r.is_negative()),
        Ex::Pi | Ex::E => Some(false),
        Ex::Fun(op, args)
            if args.len() == 1
                && (cx.view.tok_is(*op, "exp") || cx.view.tok_is(*op, "cosh"))
                && cx.certainly_finite(&args[0]) =>
        {
            Some(false)
        }
        Ex::Mul(fs) => fs
            .iter()
            .try_fold(false, |neg, f| Some(neg ^ strict_sign(f, cx)?)),
        Ex::Pow(b, k) => match &**k {
            Ex::Num(r) if r.is_integer() => {
                let s = strict_sign(b, cx)?;
                Some(s && r.is_odd_integer())
            }
            _ => None,
        },
        Ex::Add(ts) => {
            let first = strict_sign(ts.first()?, cx)?;
            ts.iter()
                .all(|t| strict_sign(t, cx) == Some(first))
                .then_some(first)
        }
        _ => None,
    }
}

/// RECIPROCAL JOIN (permissive): the product's reciprocal sums, joined and distributed inside.
/// Permissive's `pow` distributes a reciprocal over a product unconditionally, so `c/(A*B)` is
/// held as `c * A^-1 * B^-1`: no DISTRIBUTE can reach the product inside the reciprocal, and the
/// coefficient can never merge into a sum it divides. The sound modes keep such a reciprocal
/// joined where it is not certified to split, and their DISTRIBUTE expands inside it. This
/// move gives permissive the same reach, as a candidate the search descends and keeps only when
/// it lands strictly below (never a projection):
///
/// * two reciprocal sums: `A^-1 * B^-1 -> (A*B)^-1`, with `A*B` distributed into one sum;
/// * the coefficient into one reciprocal sum: `c * A^-1 -> (A/c)^-1`, with `1/c` distributed
///   over `A`'s terms (`v1/(76.06*(82165.5 - 84.64*v1))` is `v1/(6249720.55 - 6438.02*v1)`);
/// * any other factor without a zero into one reciprocal sum: `f * A^-1 -> (A/f)^-1`, with `1/f`
///   distributed (`exp(x7)/(x7 - x5)` is `1/(x7/exp(x7) - x5/exp(x7))`).
///
/// Each is an identity wherever the pieces are finite, the licence `distribute_product` checks,
/// and the third only where `f` is nonzero: at a zero of `f` where `A` is finite and nonzero the
/// left side is 0 and `(A/0)^-1` has no value, a value lost, which permissive's criterion refuses
/// pointwise (clause (a) has no null set). So `f` takes one strict sign wherever it is defined
/// (`strict_sign`: a nonzero literal, `exp`, `cosh`, and their products and powers):
/// `2*tan(x)/(1 - tan(x)^2)` stays, where `2/(1/tan(x) - tan(x))` has no value at the zeros of
/// `tan`, and so does `x7/(x7 - x5)`. The distributed sum is built by the same constructors, so
/// its coefficients land once (`expr::land`).
fn reciprocal_joins(v: &[Ex], cx: &Cx) -> Vec<Ex> {
    let recips: Vec<usize> = v
        .iter()
        .enumerate()
        .filter(|(_, f)| match f {
            Ex::Pow(b, x) => {
                matches!(&**b, Ex::Add(_)) && matches!(&**x, Ex::Num(r) if *r == Rat::NEG_ONE)
            }
            _ => false,
        })
        .map(|(i, _)| i)
        .collect();
    if recips.is_empty() {
        return Vec::new();
    }
    let base = |i: usize| match &v[i] {
        Ex::Pow(b, _) => (**b).clone(),
        _ => unreachable!("a reciprocal sum"),
    };
    let joined = |inside: Ex, skip: &[usize]| {
        let mut r: Vec<Ex> = v
            .iter()
            .enumerate()
            .filter(|(k, _)| !skip.contains(k))
            .map(|(_, x)| x.clone())
            .collect();
        r.push(pow(inside, Ex::Num(Rat::NEG_ONE), cx));
        mul(r, cx)
    };
    let mut out = Vec::new();
    for (a, &i) in recips.iter().enumerate() {
        for &j in &recips[a + 1..] {
            let pieces = [base(i), base(j)];
            if let Some(inside) = distribute_product(&pieces, cx, true, Law::SearchDistribute) {
                out.push(joined(inside, &[i, j]));
            }
        }
    }
    if let Some(ci) = v.iter().position(|f| matches!(f, Ex::Num(_))) {
        if let Ex::Num(c) = &v[ci] {
            if let Some(inv) = c.checked_inv() {
                for &i in &recips {
                    let pieces = [Ex::Num(inv.clone()), base(i)];
                    if let Some(inside) =
                        distribute_product(&pieces, cx, true, Law::SearchDistribute)
                    {
                        out.push(joined(inside, &[ci, i]));
                    }
                }
            }
        }
    }
    // Any other factor without a zero into one reciprocal sum: `f * A^-1 -> (A/f)^-1`.
    for (fi, f) in v.iter().enumerate() {
        if matches!(f, Ex::Num(_) | Ex::Add(_))
            || recips.contains(&fi)
            || !Law::SearchReciprocalJoin.holds(f, cx)
        {
            continue;
        }
        let f_inv = pow(f.clone(), Ex::Num(Rat::NEG_ONE), cx);
        for &i in &recips {
            let pieces = [f_inv.clone(), base(i)];
            if let Some(inside) = distribute_product(&pieces, cx, true, Law::SearchDistribute) {
                out.push(joined(inside, &[fi, i]));
            }
        }
    }
    out
}

/// Would spreading `others` over the sum `s` (or joining them out of it) move the sign of its
/// zero, where the expression around it reads it? In `f64` a sum that may vanish on a region
/// keeps its sign there (`expr::keeps_zero_sign`): float64's sum is `+0` wherever it cancels, so
/// beside a co-factor that may be negative the product is `-0` there while the spread terms cancel
/// to `+0` (`add.unfactor`'s premise; the joined product of `search.factor` the other way round).
fn sign_moves_over(s: &Ex, others: &[Ex], cx: &Cx) -> bool {
    keeps_zero_sign(s, cx) && !others.iter().all(|f| cx.certainly_nonneg(f))
}

/// AN ADDEND OF A SPREAD: the product of one pick of [`distribute_product`]. A pick of numbers alone
/// (a sum's term that is a number times the product's numbers) is a product strict builds from
/// them (`expr::built_product`), a step with a variable, where the bag of numbers alone would be
/// a fully numeric part kept exact: `0.9998480063522432*(x1 + 4.068682089059823)` spreads to
/// `0.9998480063522432*x1 + 4.0680636752275445`, float64's product, never the exact product's
/// nearest double `4.068063675227544`.
fn spread_addend(p: &[Ex], cx: &Cx) -> Ex {
    let built = mul(p.to_vec(), cx);
    let members: Option<Vec<Rat>> = p
        .iter()
        .map(|f| match f {
            Ex::Num(r) if !r.is_zero() => Some(r.clone()),
            _ => None,
        })
        .collect();
    match (members, &built) {
        (Some(members), Ex::Num(exact)) => {
            let negated = members.iter().filter(|r| **r == Rat::NEG_ONE).count() % 2 == 1;
            let members: Vec<Rat> = members.into_iter().filter(|r| !r.abs().is_one()).collect();
            let magnitude = if negated {
                exact.checked_neg()
            } else {
                Some(exact.clone())
            };
            match magnitude {
                Some(m) if members.len() >= 2 => {
                    let w = crate::ac::expr::built_product(&members, m, cx);
                    Ex::Num(if negated {
                        w.checked_neg().unwrap_or(w)
                    } else {
                        w
                    })
                }
                _ => built,
            }
        }
        _ => built,
    }
}

/// Fully distribute a product over its Add factors: the cartesian expansion
/// `sum over picks of (rest * pick)`, built through the canonical constructors under
/// the caller's certificate context (so licensed collections -- the recollect that
/// makes an expansion worth trying -- happen right here, in the same machinery the
/// chain uses). `None` when there is nothing to distribute or the move is not
/// licensed:
///
/// * VALUE PRESERVATION -- `a*(b+c) = a*b + a*c` can disagree only where an operand
///   is non-finite (e.g. `a = inf, b = 2, c = -1`: `inf*1` vs `inf - inf`), so every
///   factor and every distributed term must carry the finite-a.e. licence
///   (`Cx::fin_licensed` -- the `!`-certificate machinery, blanket-granted in lossy
///   mode exactly like the chain's own collections) -- EXCEPT a piece that spells an
///   infinity, which needs the sound certificate (`Cx::fin_certified`) in every mode.
///   The constructor steps the blanket licenses (opposite-sign cancellation, the zero
///   collapse, an infinity absorbing a term) give a value only where their input has
///   none (NaN); this move runs the other way, and at an infinite piece it turns a
///   defined `+-inf` into NaN on a set of full measure (`-inf*(x1 - 1/2)` becomes
///   `inf - inf*x1`, NaN for every `x1 > 0`). The chain then legitimately fills that NaN
///   (`inf - inf*x1 -> inf`), so the search would accept `inf` for a value that is
///   `-inf` on `x1 > 1/2`. For a piece that spells an infinity the blanket's premise
///   ("finite a.e.") is false everywhere, not on a null set, so the blanket stops there.
/// * `<constant>` INDEPENDENCE -- every `Const` occurrence is an independent fitted
///   constant; distribution DUPLICATES the factors it multiplies in, and duplicating
///   a `Const`-bearing subtree would mint independent copies of one constant (a
///   semantic widening no certificate covers). Any factor or term that would end up
///   in more than one addend must be `Const`-free.
/// * SIZE -- the cartesian width is capped (`EXPAND_TERM_CAP`).
pub(crate) fn distribute_product(factors: &[Ex], cx: &Cx, read: bool, law: Law) -> Option<Ex> {
    let mut adds: Vec<&Vec<Ex>> = Vec::new();
    let mut rest: Vec<Ex> = Vec::new();
    for f in factors {
        match f {
            Ex::Add(v) => adds.push(v),
            other => rest.push(other.clone()),
        }
    }
    if adds.is_empty() {
        return None;
    }
    let count = adds
        .iter()
        .try_fold(1usize, |acc, v| acc.checked_mul(v.len()))
        .filter(|&c| (2..=EXPAND_TERM_CAP).contains(&c))?;
    // Const-independence: refuse duplication of any Const-bearing piece.
    if count > 1 && rest.iter().any(Ex::contains_const) {
        return None;
    }
    for v in &adds {
        // Each term of this Add appears once per pick of the OTHER Adds.
        if count / v.len() > 1 && v.iter().any(|t| t.contains_const()) {
            return None;
        }
    }
    // The premises of the distribution identity: the law's on the pieces that end up in more than
    // one addend, the others in one ([`single_piece`]).
    let shared = |f: &Ex| law.holds(f, cx);
    if !rest.iter().all(shared)
        || !adds.iter().all(|v| {
            if count / v.len() > 1 {
                v.iter().all(shared)
            } else {
                v.iter().all(|f| single_piece(f, cx))
            }
        })
    {
        return None;
    }
    // Where the expression around the product reads its zero's sign (`read`), a sum that holds
    // its sign is not spread by a co-factor that may be negative (`sign_moves_over`).
    if read {
        for (i, v) in adds.iter().enumerate() {
            let mut others: Vec<Ex> = rest.clone();
            others.extend(
                adds.iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, w)| Ex::Add((*w).clone())),
            );
            if sign_moves_over(&Ex::Add((*v).clone()), &others, cx) {
                return None;
            }
        }
    }
    // The cartesian picks, in canonical bag order (deterministic).
    let rest_len = rest.len();
    let mut picks: Vec<Vec<Ex>> = vec![rest];
    for v in &adds {
        let mut next = Vec::with_capacity(picks.len() * v.len());
        for p in &picks {
            for t in v.iter() {
                let mut q = p.clone();
                q.push(t.clone());
                next.push(q);
            }
        }
        picks = next;
    }
    let addends: Vec<Ex> = picks.iter().map(|p| spread_addend(p, cx)).collect();
    // A pole of the pieces that end up in more than one addend ([`splits_a_pole`]), the ones
    // `<constant>` independence asks about above. Over one sum the other factors meet its terms;
    // over several, a piece in more than one addend meets several co-pieces, so where two or more
    // addends hold a pole each of them carries two-signed poles only: `(1/x0 + x1)^2 - x1^2`
    // stays, `+inf` at `x0 = 0`, where `1/x0^2 + 2*x1/x0` is NaN for `x1 < 0`.
    let rest = &picks[0][..rest_len];
    if let [v] = adds.as_slice() {
        let meets: Vec<(&Ex, &Ex)> = v.iter().zip(&addends).collect();
        if splits_a_pole(rest, &meets, cx) {
            return None;
        }
    } else if !cx.permits(crate::ac::expr::Permissive::Agreement) {
        let pieces: Vec<Ex> = rest
            .iter()
            .chain(adds.iter().copied().flatten())
            .cloned()
            .collect();
        let held: Vec<&Vec<Ex>> = picks
            .iter()
            .zip(&addends)
            .filter(|(_, a)| holds_a_pole_of(a, &pieces, cx))
            .map(|(p, _)| p)
            .collect();
        if held.len() > 1
            && !held
                .iter()
                .all(|p| two_signed_poles(&members_of(p.iter()), cx))
        {
            return None;
        }
    }
    Some(add(addends, cx))
}

#[cfg(test)]
mod tests {
    use crate::engine::RuleMode;
    use crate::Engine;

    fn engine() -> Option<Engine> {
        crate::test_engine()
    }

    fn t(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    /// Budget 0 is the no-phase case: byte-identical to the plain chain, both modes,
    /// both projections (the effort=0 semantics at the engine boundary).
    #[test]
    fn d39_budget_zero_is_byte_identical() {
        let Some(e) = engine() else { return };
        let row156 = t(&["*", "x2", "+", "x2", "/", "+", "x1", "1", "x2"]);
        let plain = t(&["+", "x1", "x2"]);
        for toks in [&row156, &plain] {
            for mode in [RuleMode::Strict, RuleMode::Permissive] {
                for form in [
                    crate::engine::AcForm::Tagged,
                    crate::engine::AcForm::Explicit,
                ] {
                    assert_eq!(
                        e.ac_explore_proj(toks, 48, mode, form, 0),
                        e.ac_simplify_proj(toks, 48, mode, form),
                    );
                }
            }
        }
    }

    /// Row 156 (the falsifier row): `x2*(x2 + (x1 + 1)/x2)` nests x2's own powers, which the
    /// product constructor multiplies out, so the greedy chain lands in the valley itself, and
    /// exploration lands there too.
    #[test]
    fn d39_row156_reaches_the_valley() {
        let Some(e) = engine() else { return };
        let row156 = t(&["*", "x2", "+", "x2", "/", "+", "x1", "1", "x2"]);
        let valley = t(&["+", "1", "+", "x1", "pow", "x2", "2"]);
        let hill_fix = e.ac_simplify(&row156, 48, RuleMode::Strict).unwrap();
        let valley_fix = e.ac_simplify(&valley, 48, RuleMode::Strict).unwrap();
        assert_eq!(hill_fix, valley_fix);
        let out = e
            .ac_explore_proj(
                &row156,
                48,
                RuleMode::Strict,
                crate::engine::AcForm::Tagged,
                32,
            )
            .unwrap();
        assert_eq!(out, valley_fix);
    }

    /// A reached valley re-explores to nothing, and two runs are identical
    /// (idempotence + determinism).
    #[test]
    fn d39_idempotent_and_deterministic() {
        let Some(e) = engine() else { return };
        let row156 = t(&["*", "x2", "+", "x2", "/", "+", "x1", "1", "x2"]);
        let form = crate::engine::AcForm::Tagged;
        let out = e
            .ac_explore_proj(&row156, 48, RuleMode::Strict, form, 32)
            .unwrap();
        assert_eq!(
            e.ac_explore_proj(&row156, 48, RuleMode::Strict, form, 32)
                .unwrap(),
            out
        );
        assert_eq!(
            e.ac_explore_proj(&out, 48, RuleMode::Strict, form, 32)
                .unwrap(),
            out
        );
    }

    /// The composite step's proposal: every place that holds a refused rebuild's node, in
    /// pre-order, with the rebuilt node; no place where the node stands nowhere.
    #[test]
    fn the_composite_step_proposes_a_refused_rebuild_where_its_node_stands() {
        use super::refused_sites;
        use crate::ac::expr::Ex;
        use crate::ac::rat::Rat;
        let n = Ex::Pow(Box::new(Ex::Pi), Box::new(Ex::int(3)));
        let r = Ex::Mul(vec![Ex::Num(Rat::int(31)), Ex::E]);
        let e = Ex::Add(vec![n.clone(), Ex::Mul(vec![Ex::E, n.clone()])]);
        let mut sites = Vec::new();
        refused_sites(&e, &[(n.clone(), r.clone())], &mut Vec::new(), &mut sites);
        assert_eq!(sites, vec![(vec![0], r.clone()), (vec![1, 1], r.clone())]);
        let mut none = Vec::new();
        refused_sites(&Ex::E, &[(n, r)], &mut Vec::new(), &mut none);
        assert!(none.is_empty());
    }

    /// The move's licence at a spelled infinity, at the constructor level (no assets): the
    /// lossy blanket distributes `x2 * (x1 - 1/2)` but not `-inf * (x1 - 1/2)`, whose
    /// distributed form `inf - inf*x1` is NaN on `x1 > 0` where the product is `+-inf`
    /// (and which the constructors finish to `inf`, wrong on `x1 > 1/2`).
    #[test]
    fn distribute_refuses_a_spelled_infinity_in_every_mode() {
        use super::distribute_product;
        use crate::ac::expr::{add, Cx, Ex};
        const LAW: crate::ac::laws::Law = crate::ac::laws::Law::SearchDistribute;
        use crate::ac::rat::Rat;
        use crate::operators::{OperatorSpec, Operators};
        use crate::tokens::{TokenOverlay, TokenTable, TokenView};
        let mut order = Vec::new();
        let mut specs: rustc_hash::FxHashMap<String, OperatorSpec> = Default::default();
        for (n, arity) in [
            ("+", 2),
            ("-", 2),
            ("*", 2),
            ("/", 2),
            ("pow", 2),
            ("tanh", 1),
        ] {
            order.push(n.to_string());
            specs.insert(
                n.to_string(),
                OperatorSpec {
                    realization: String::new(),
                    alias: vec![],
                    inverse: None,
                    arity,
                    precedence: None,
                    commutative: n == "+" || n == "*",
                    family: None,
                    slow: false,
                },
            );
        }
        let ops = Operators::from_specs(order.clone(), specs);
        let table = TokenTable::build(&order, &ops);
        let overlay = std::cell::RefCell::new(TokenOverlay::new(table.len()));
        let view = TokenView::new(&table, &overlay);
        let mut lossy = Cx::bare(&view);
        lossy.mode = RuleMode::Permissive;
        let sound = Cx::bare(&view);
        let x1 = Ex::Leaf(view.intern("x1"));
        let x2 = Ex::Leaf(view.intern("x2"));
        let half = Ex::Num(Rat::new(-1, 2).unwrap());
        let sum = add(vec![x1.clone(), half], &lossy);
        assert!(matches!(sum, Ex::Add(_)), "x1 - 1/2 stays a sum: {sum:?}");
        for inf in [Ex::NegInf, Ex::PosInf] {
            for cx in [&lossy, &sound] {
                assert_eq!(
                    distribute_product(&[inf.clone(), sum.clone()], cx, true, LAW),
                    None,
                    "{inf:?} * (x1 - 1/2) must not distribute (lossy = {})",
                    matches!(cx.mode, RuleMode::Permissive)
                );
                // An infinity inside a co-factor is the same piece.
                let carrier = crate::ac::expr::mul(vec![inf.clone(), x2.clone()], cx);
                assert_eq!(
                    distribute_product(&[carrier, sum.clone()], cx, true, LAW),
                    None
                );
            }
        }
        // A finite factor still distributes under the blanket (the move is kept).
        assert!(distribute_product(&[x2.clone(), sum.clone()], &lossy, true, LAW).is_some());
    }

    /// End to end (acj-4): permissive keeps the value of an infinity times a sign-changing
    /// sum at every effort, the repro and its finite-valued relatives included.
    #[test]
    fn permissive_search_keeps_signed_infinity_products() {
        let Some(e) = engine() else { return };
        let form = crate::engine::AcForm::Explicit;
        for (input, wrong) in [
            (
                t(&["*", "float(\"-inf\")", "-", "x1", "/", "1", "2"]),
                t(&["float(\"inf\")"]),
            ),
            (
                t(&[
                    "+",
                    "1",
                    "tanh",
                    "*",
                    "float(\"inf\")",
                    "-",
                    "x1",
                    "/",
                    "1",
                    "2",
                ]),
                t(&["0"]),
            ),
            (
                t(&["*", "float(\"inf\")", "*", "x1", "-", "x2", "1"]),
                t(&["*", "float(\"-inf\")", "x1"]),
            ),
        ] {
            let off = e
                .ac_simplify_proj(&input, 48, RuleMode::Permissive, form)
                .unwrap();
            for budget in [1, 4, usize::MAX] {
                let out = e
                    .ac_explore_proj(&input, 48, RuleMode::Permissive, form, budget)
                    .unwrap();
                assert_ne!(out, wrong, "{input:?} at budget {budget}");
                assert_eq!(
                    out, off,
                    "{input:?} at budget {budget}: the search moved it"
                );
            }
        }
    }
}
