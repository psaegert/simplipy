//! The OFFLINE mining surface of the `Engine`: thin delegates into `crate::eval` /
//! `crate::worker` / `crate::fit`, plus the mine driver's `set_rules` / `mine_one_length` /
//! `prune_explicit`.
//!
//! ONE ACCEPTANCE. Every mint channel -- the batch mine, the proposals' library scan and
//! the hint arms -- asks the same question through the same object: [`MineSpec`] says what
//! the mine mints FOR, [`Engine::mine_mark`] computes the bar a target must beat, and the
//! [`Acceptor`] built from that mark is the only acceptance predicate there is.

use rayon::prelude::*;

use crate::engine::RuleMode;
use crate::rules::CompiledRules;

use super::Engine;

/// One mined rule: (global source index, source, target).
pub type MinedRule = (u64, Vec<String>, Vec<String>);

/// What one mine mints FOR. Everything mode-dependent is derived from `mode`, once, here.
///
/// THE MARK IS THE SERVE ANSWER (`Engine::mine_mark`): a mode's mine asks the engine that
/// will serve its file, `simplify(s, mode, effort=UNBOUNDED)` -- the mode's canon, folds and
/// number domain, its rules so far and the unbounded search (the default's allowance never moves
/// a mark).
///
/// THE NUMERIC ACCEPTANCE PER MODE (`rescue`). A const-free pair agrees relatively,
/// `|s - c| <= rtol*|c|`, so zero agrees only with zero; a FITTED constant keeps the
/// absolute band `atol + rtol*|c|`, the error of its f64 solve (`worker::candidate_matches`).
/// - `Default` (f64): the deployed evaluator's values decide; nothing is re-judged.
/// - `Permissive`: f64 is a pre-filter; a near miss is re-judged at high precision
///   (`hiprec::rescue`), where a zero is a residual that collapses as the precision
///   doubles.
#[derive(Clone, Copy, Debug)]
pub struct MineSpec {
    pub mode: RuleMode,
    pub rtol: f64,
    pub atol: f64,
    pub min_informative: usize,
    pub challenges: usize,
    pub retries: usize,
    /// The interval layer's node budget of this mine's scan (`find_rules(interval_node_budget=)`);
    /// `None`: the process's. Only the scan reads it: the mark is the engine's own answer and
    /// the judge reads the default (`interval::with_default_budget`).
    pub node_budget: Option<u32>,
}

impl MineSpec {
    /// Run `f`, a part of the scan, under this mine's node budget (`node_budget`).
    pub fn scan_budget<R>(&self, f: impl FnOnce() -> R) -> R {
        match self.node_budget {
            Some(budget) => crate::interval::with_node_budget(budget, f),
            None => f(),
        }
    }

    /// Whether a near miss is re-judged by the table: every mode but f64.
    pub fn rescue(&self) -> bool {
        self.lane().rescue()
    }

    /// The mint's lane: the mode it mints for (`worker::Lane`).
    pub fn lane(&self) -> crate::worker::Lane {
        crate::worker::Lane(self.mode)
    }
}

/// The engine's own answer for a source: the bar every target must beat. `mu` is `None`
/// only for a state the measure cannot price; the scan then keeps its token bound.
pub struct Mark {
    tokens: Vec<String>,
    mu: Option<u64>,
}

impl Mark {
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// A single atom: no sound target sits strictly below it (see `Acceptor::new`).
    pub fn is_atomic(&self) -> bool {
        self.tokens.len() == 1
    }
}

/// STAGE 2: the independent rows every NUMERIC pick is re-certified on before it may mint
/// (`judge_pair` on these rows, at a per-pair seed). Fresh rows and fresh constant draws
/// kill data-luck accepts -- agreement within tolerance only on the mine's own rows,
/// saturation plateaus, lucky constant draws -- with the same checker the scan runs.
pub struct ConfirmSet {
    cols: Vec<Vec<f64>>,
    n_rows: usize,
    min_informative: usize,
    seed: u64,
}

impl ConfirmSet {
    pub fn new(
        x_flat: &[f64],
        n_rows: usize,
        n_vars: usize,
        min_informative: usize,
        seed: u64,
    ) -> Result<Self, String> {
        Ok(ConfirmSet {
            cols: crate::worker::x_columns(x_flat, n_rows, n_vars)?,
            n_rows,
            min_informative: min_informative.max(1),
            seed,
        })
    }
}

/// Why the [`Acceptor`] refused a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MineRefusal {
    /// The licence registry (`refusals::mint_refusals`), by its wire name.
    Registry(&'static str),
    /// Not strictly below the mark in the serve ordering.
    NotBelow,
    /// The serve ordering could not compare the two sides (a bug; counted).
    Undecided,
    /// The pole entry: a defined value changes at a constructed exceptional point.
    Pole,
    /// A resolved literal that does not strictly descend or only respells the mark.
    NotStructural,
    /// The rule states a law the engine performs itself (`ac::rules::engine_owned_law`,
    /// the load gate's one predicate).
    EngineOwnedLaw,
    /// The judge loop refused this target for this source (its tier is not the mode's).
    Excluded,
    /// Stage 2: the pair does not certify on the independent rows.
    Unconfirmed,
    /// f64 mode: float64 does not realise the pick (`battery::f64_bar`).
    NotRealised,
    /// A fully numeric pair the ground evaluator does not hold in the mode, or cannot read
    /// (`ground::rule_verdict`, the judge's ground check).
    GroundValue,
    /// A named policy of the licence refuses the pick's written pattern: the load's predicate
    /// (`Engine::load_refusal`) or evidence (`interval::evidence`), by the policy's name.
    Policy(&'static str),
}

impl MineRefusal {
    pub fn name(self) -> &'static str {
        match self {
            MineRefusal::Registry(name) => name,
            MineRefusal::NotBelow => "not_below",
            MineRefusal::Undecided => "undecided",
            MineRefusal::Pole => super::refusals::Refusal::PoleClassChange.name(),
            MineRefusal::NotStructural => "not_structural",
            MineRefusal::EngineOwnedLaw => "engine-owned-law",
            MineRefusal::Excluded => "excluded",
            MineRefusal::Unconfirmed => "unconfirmed",
            MineRefusal::NotRealised => "not_realised",
            MineRefusal::GroundValue => "ground_value",
            MineRefusal::Policy(name) => name,
        }
    }
}

/// The licence's policy (the specification's section 4, `verify.POLICIES`) a load refusal
/// (`Engine::load_refusal`) applies, by its name; `None` for the registry's pole entry, a
/// pre-filter of truth and no policy.
fn load_policy(refusal: &str, lhs_len: usize) -> Option<&'static str> {
    Some(match refusal {
        "pole-class-change" => return None,
        "const-count-increase" => "constant_count",
        "ground-composite" => "ground_composite",
        "not-ordered-below" => "ordering",
        "catch-all-lhs" if lhs_len > 1 => "engine_owned",
        "engine-owned-law" | "subsumed" => "engine_owned",
        "catch-all-lhs" | "unbound-rhs-wildcard" | "unparseable-side" => "well_formed",
        // a gate of the load beyond the named policies: the mode would not serve the rule
        _ => "not_served",
    })
}

/// f64's reading of a pick beyond the rows: the 0.15 heads' f64 bar and the magnitude ladder, the
/// two float64 readings the contract judge makes of every rule (`battery::f64_bar_mint`,
/// `battery::f64_magnitudes_mint`), each read in kind: a change of kind refuses the pick in both
/// of strict's readings, a finite difference is the judge's to decide.
fn realised_in_f64(src: &[String], t: &[String], vars: &[String], eng: &Engine) -> bool {
    crate::battery::f64_bar_mint(src, t, vars, &eng.operators)
        && crate::battery::f64_magnitudes_mint(src, t, vars, &eng.operators)
}

/// THE acceptance predicate (one copy). Built from a source and its [`Mark`]; every mint
/// channel asks it, so a channel cannot accept what another refuses.
pub(crate) struct Acceptor<'a> {
    eng: &'a Engine,
    spec: &'a MineSpec,
    src: &'a [String],
    mark: Mark,
    vars: &'a [String],
    confirm: Option<&'a ConfirmSet>,
    /// The canonical keys (in the mine's mode) of the targets the judge loop refused for
    /// this source (`Refusal::Excluded`): the scan yields to the next candidate of another
    /// class, so another tier's pick can never shadow a licensed one.
    excluded: &'a [Vec<String>],
    /// The source's evidence in the mode's values (the licence's policy, 4.1), read once.
    evidence: std::sync::OnceLock<bool>,
}

impl<'a> Acceptor<'a> {
    /// `None` for an ATOMIC mark: nothing is mintable. When the engine folds the source to a
    /// single atom, no sound target exists strictly below it -- a different atom is a
    /// different VALUE, and the ordering tiebreak happily ranks atoms among themselves
    /// (+inf sits below -inf), so searching mints value-changes (signed-zero finding:
    /// two artifact rows claimed the IEEE value for states the engine's
    /// one-zero convention constructs away).
    pub(crate) fn new(
        eng: &'a Engine,
        spec: &'a MineSpec,
        src: &'a [String],
        mark: Mark,
        vars: &'a [String],
        confirm: Option<&'a ConfirmSet>,
        excluded: &'a [Vec<String>],
    ) -> Option<Self> {
        if mark.is_atomic() {
            return None;
        }
        Some(Acceptor {
            eng,
            spec,
            src,
            mark,
            vars,
            confirm,
            excluded,
            evidence: std::sync::OnceLock::new(),
        })
    }

    /// THE SEARCH BOUND IS THE ACCEPTANCE MARK: the
    /// scan stops at the first mu tier that cannot descend below the mark, so a token
    /// ceiling no longer splits search from acceptance.
    pub(crate) fn scan_bound(&self) -> Option<u64> {
        self.mark.mu
    }

    /// The licence registry, then the serve ordering, then the pole entry. A refused
    /// candidate yields to the next one in the scan. THE acceptance of a numeric match is
    /// `license` and then `confirm`; the exact short-circuit arms answer to `license`.
    ///
    /// The registry (`refusals::mint_refusals`) holds the determined-source Const gate
    /// and the special-absorption count, the latter taken on the MAX of the raw source
    /// and the mark (spelling independence). The ordering is the one the rewrite
    /// pass fires under, so the serving engine never refuses a mined rule. The POLE entry
    /// runs LAST, only on candidates that pass the cheap licences and the ordering: it
    /// constructs the exceptional points of both sides and refuses a candidate that
    /// changes a DEFINED extended-real value there (the a.e. pole-mirror family, otherwise
    /// gate-invisible).
    pub(crate) fn license(&self, t: &[String]) -> Result<(), MineRefusal> {
        // BY CLASS: the library keeps spellings of one class apart where their guards
        // differ (`* 1 x0` beside `x0`), and the judge's verdict is the class's.
        if !self.excluded.is_empty()
            && self
                .excluded
                .contains(&self.eng.excluded_key(t, self.spec.mode))
        {
            return Err(MineRefusal::Excluded);
        }
        if let Some(r) = super::refusals::mint_refusals(self.src, &self.mark.tokens, t, self.vars) {
            return Err(MineRefusal::Registry(r.name()));
        }
        if super::refusals::slow_operator(self.src, t, &self.eng.operators).is_some() {
            return Err(MineRefusal::Policy("slow_operator"));
        }
        // A FULLY NUMERIC PAIR is read by the ground evaluator, as the judge reads it
        // (`ground::rule_verdict`): each mode holds it where its own value of both sides is one,
        // and a side the evaluator cannot read is refused (`ceil(atan(tan(1))) -> 1`: the reals
        // leave the jump unresolved). The f64 file holds only what both modes hold, since f64's
        // fold writes every fully numeric part as the cheapest value it admits.
        let numeric = |e: &[String]| {
            !e.iter()
                .any(|tok| tok == "<constant>" || self.vars.contains(tok))
        };
        if numeric(self.src) && numeric(t) {
            let Some(v) = crate::ground::rule_verdict(self.src, t, &self.eng.operators) else {
                return Err(MineRefusal::GroundValue);
            };
            let strict = v.same_double || v.same_real_in_kind;
            match self.spec.mode {
                RuleMode::Strict if !strict => return Err(MineRefusal::GroundValue),
                RuleMode::Strict if !v.permissive => {
                    return Err(MineRefusal::Policy("engine_owned"))
                }
                RuleMode::Permissive if !v.permissive => return Err(MineRefusal::GroundValue),
                _ => {}
            }
        }
        match self
            .eng
            .ac_ordered_below_in(t, &self.mark.tokens, self.spec.mode)
        {
            Some(true) => {}
            Some(false) => return Err(MineRefusal::NotBelow),
            None => {
                // Candidates and the engine's own result always parse (the core
                // serialization language is config-independent), so an UNDECIDABLE
                // ordering is a bug, never a soft refusal: loud in debug, counted in
                // release.
                debug_assert!(
                    false,
                    "ordering acceptance could not parse {t:?} vs {:?}",
                    self.mark.tokens
                );
                super::stats::ACCEPT_UNDECIDED_REFUSALS
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Err(MineRefusal::Undecided);
            }
        }
        // The law, not a spelling: a mined variable reads as a `?` wildcard (a finite real,
        // what the mine's rows bind), so the predicate the rule load applies to the written
        // rule decides here on the same pattern.
        let pattern = |e: &[String]| -> Vec<String> {
            e.iter()
                .map(|tok| match self.vars.iter().position(|v| v == tok) {
                    Some(i) => format!("?{i}"),
                    None => tok.clone(),
                })
                .collect()
        };
        if self
            .eng
            .law_instance(&pattern(self.src), &pattern(t), self.spec.mode)
            == Some(Some("engine-owned-law"))
        {
            return Err(MineRefusal::EngineOwnedLaw);
        }
        // THE LICENCE'S POLICIES, read where the licence reads them: the load's predicate on the
        // written pattern (`Engine::load_refusal`: the constant count, a ground composite, the
        // ordering of the written sides, what the engine does itself, well-formedness) and the
        // evidence of its left side in the mode (`interval::evidence_in`: permissive's is
        // float64's or the reals'). A pick the
        // licence refuses is refused here, and the scan goes on to the next candidate: in
        // `permissive`, `abs(x0) -> acosh(cosh(x0))` sits below the mark in the mode's reading
        // (the inverse pair cancels) and is not ordered below as written.
        let (p_src, p_t) = (pattern(self.src), pattern(t));
        if let Some(policy) = self
            .eng
            .load_refusal(
                &p_src,
                &p_t,
                self.spec.mode,
                crate::ac::rules::RuleCanon::Mode(self.spec.mode),
            )
            .and_then(|r| load_policy(&r, p_src.len()))
        {
            return Err(MineRefusal::Policy(policy));
        }
        let evidence = *self.evidence.get_or_init(|| {
            crate::interval::evidence_in(self.src, &self.eng.operators, self.spec.mode)
                == Some(true)
        });
        if !evidence {
            return Err(MineRefusal::Policy("evidence"));
        }
        // f64's own file holds only what strict holds: a pick spelled with a 0.15 head answers to
        // the f64 bar (`battery::f64_bar`), the function the contract judge ANDs into strict's
        // readings, and every pick to the judge's magnitude ladder too
        // (`battery::f64_magnitudes_mint`), both read in kind here. A change of kind refuses the
        // pick (`atanh(tanh(x)) -> x`: +inf against x past 19.06); a finite difference
        // (`floor(x + 1) -> floor(x) + 1`, 1 against 0 at x = -1e-17; `sinh(asinh(x)) -> x`, 66
        // units in the last place off at 1e100) is the judge's to decide, which admits it where
        // the rule is true in the reals.
        if matches!(self.spec.mode, RuleMode::Strict)
            && !realised_in_f64(self.src, t, self.vars, self.eng)
        {
            return Err(MineRefusal::NotRealised);
        }
        // permissive's agreement is float resolution (P3), which the pole entry's exact verdict
        // does not read, and the entry refuses a side it cannot evaluate: the judge decides
        if !matches!(self.spec.mode, RuleMode::Permissive)
            && super::refusals::pole_refusal(self.src, t, &self.eng.operators, self.vars).is_some()
        {
            return Err(MineRefusal::Pole);
        }
        Ok(())
    }

    /// Stage 2: `t` must certify on the confirmation rows too (`judge_pair`, at a seed that
    /// hashes both sides, so the verdict depends on nothing else the scan judged). A pick
    /// that does not confirm yields to the next candidate. Without a `ConfirmSet` (a mine
    /// run with `confirm=False`) every pair passes.
    pub(crate) fn confirm(&self, t: &[String]) -> Result<(), MineRefusal> {
        let Some(c) = self.confirm else {
            return Ok(());
        };
        let verdict = crate::worker::judge_pair(
            &self.eng.operators,
            self.src,
            t,
            self.vars,
            &c.cols,
            c.n_rows,
            self.spec.challenges,
            self.spec.retries,
            crate::worker::pair_seed(c.seed, self.src, t),
            self.spec.rtol,
            self.spec.atol,
            c.min_informative,
            self.spec.lane(),
        );
        match verdict {
            Ok(None) => Ok(()),
            // a pair the checker cannot even compile fails closed
            _ => Err(MineRefusal::Unconfirmed),
        }
    }

    /// The additional bar for COMPUTED literals (literal-resolved candidates and the
    /// ground short-circuit's evaluation): STRICT mu descent below the mark (fail closed
    /// on an unmeasurable side), and a literal skeleton different from the mark's.
    ///
    /// Resolution recovers structure whose constant must be computed; it never respells.
    /// Under mu a rounded literal has FEWER BITS than a long exact rational, so strict
    /// descent alone would re-license the f64-respell disease against long-literal marks
    /// (`(0.3333333333333333)^2 * x0`: a mu-descending VALUE CHANGE). A resolved target
    /// skeleton-equal to the mark differs only in literal content. Structure-recovering
    /// resolutions (`/ acos 0 np.pi -> 0.5`) are untouched. A materialized rounding of a
    /// special-bearing state is a long literal against a symbolic mark priced in single
    /// symbols, so strict descent refuses it from every spelling; the standing falsifier
    /// is `tests/test_special_constants.py` (no special-bearing rule with a rounded RHS).
    pub(crate) fn accept_resolved(&self, t: &[String]) -> Result<(), MineRefusal> {
        let tc = self.eng.mine_price(t, self.spec.mode);
        let descends = matches!((tc, self.mark.mu), (Some(tc), Some(mc)) if tc < mc);
        if descends
            && !self
                .eng
                .ac_same_literal_skeleton(t, &self.mark.tokens)
                .unwrap_or(true)
        {
            Ok(())
        } else {
            Err(MineRefusal::NotStructural)
        }
    }

    /// The library scan for this source, under this acceptance: the first candidate in
    /// scan order that the certification and the acceptance both pass.
    pub(crate) fn scan(
        &self,
        lib: &crate::worker::CandidateLibrary,
        max_target: Option<usize>,
        seed: u64,
    ) -> Result<Option<Vec<String>>, String> {
        let spec = self.spec;
        // The exact short-circuit arms answer to the licences; numeric matches to the
        // licences and then confirmation (see `worker::find_rule_with_lib`).
        // each answer is a step of the scan's trace (`worker::traced`), where one is open
        let noted = |t: &[String], answer: Result<(), MineRefusal>, ok: &'static str| {
            crate::worker::note(&[], t, answer.map_or_else(MineRefusal::name, |()| ok));
            answer.is_ok()
        };
        let license = |t: &[String]| noted(t, self.license(t), "licensed");
        let confirm = |t: &[String]| noted(t, self.confirm(t), "confirmed");
        let accept_resolved = |t: &[String]| self.accept_resolved(t).is_ok();
        // The token bound stays at SOURCE length: canon can respell a source shorter
        // without reducing it (`/ 1 exp x0` parses to `inv exp x0`), and tightening by
        // that respelled length would exclude true targets like `exp neg x0` (fewer
        // COMPLEXITY, equal tokens). It binds only when the mark is unpriceable; the mu
        // bound decides otherwise.
        crate::worker::find_rule_with_lib(
            &self.eng.operators,
            self.src,
            self.src.len(),
            max_target,
            self.scan_bound(),
            lib,
            spec.challenges,
            spec.retries,
            seed,
            spec.rtol,
            spec.atol,
            spec.min_informative,
            spec.lane(),
            Some(&license),
            Some(&confirm),
            Some(&accept_resolved),
        )
    }
}

impl Engine {
    /// The MARK for a source in `mode`: the engine's own SERVE answer, priced -- the
    /// entry `simplify(s, mode, effort=UNBOUNDED)` takes (the unbounded search, `usize::MAX`), with
    /// the mode's rules installed so far. `None` on malformed input.
    pub fn mine_mark(&self, src: &[String], mode: RuleMode) -> Option<Mark> {
        let tokens =
            self.ac_explore_proj(src, 48, mode, crate::engine::AcForm::Explicit, usize::MAX)?;
        let mu = self.mine_price(&tokens, mode);
        Some(Mark { tokens, mu })
    }

    /// The measure a mine prices marks, candidates and resolved literals in: the mode's own
    /// certified reading (what `complexity(e, mode)` prices and the mode's simplify
    /// descends), so the scan bound, the library tiers and the strict-descent bar agree.
    pub fn mine_price(&self, tokens: &[String], mode: RuleMode) -> Option<u64> {
        self.ac_complexity_certified(tokens, mode, mode)
    }

    /// THE SOURCES of one length in `mode`: each enumerated spelling's canonical
    /// projection as the mode reads it (`ac_mode_projection`), one per class (the first
    /// enumerated), atomic projections dropped (nothing mintable sits below an atom). What
    /// is certified is what is written. An unparseable spelling is kept as it is.
    pub fn mine_sources(&self, enumerated: &[Vec<String>], mode: RuleMode) -> Vec<Vec<String>> {
        let projected: Vec<Option<(Vec<String>, Vec<String>)>> = enumerated
            .par_iter()
            .map(|e| self.ac_mode_projection(e, mode))
            .collect();
        let mut seen: std::collections::HashSet<Vec<String>> = std::collections::HashSet::new();
        let mut out = Vec::new();
        for (e, p) in enumerated.iter().zip(projected) {
            match p {
                None => out.push(e.clone()),
                Some((explicit, key)) => {
                    if explicit.len() > 1 && seen.insert(key) {
                        out.push(explicit);
                    }
                }
            }
        }
        out
    }

    /// The library scan for ONE source (the proposals' channel): the mark is computed
    /// here, from `spec`, so this channel and the batch mine share one acceptance. An
    /// atomic mark mints nothing. `excluded`: the targets the judge loop refused for this
    /// source, by class, as in [`Engine::mine_one_length`].
    #[allow(clippy::too_many_arguments)]
    pub fn find_rule_lib(
        &self,
        src: &[String],
        lib: &crate::worker::CandidateLibrary,
        max_target: Option<usize>,
        spec: &MineSpec,
        confirm: Option<&ConfirmSet>,
        seed: u64,
        excluded: &[Vec<String>],
    ) -> Result<Option<Vec<String>>, String> {
        let mark = self
            .mine_mark(src, spec.mode)
            .ok_or_else(|| "invalid or malformed prefix expression".to_string())?;
        let excluded = self.excluded_keys(excluded, spec.mode);
        spec.scan_budget(|| {
            match Acceptor::new(self, spec, src, mark, lib.var_names(), confirm, &excluded) {
                None => Ok(None),
                Some(acc) => acc.scan(lib, max_target, seed),
            }
        })
    }

    /// THE HINT ARM: a proposed (source, hint) pair, judged by the same acceptance the scan
    /// uses -- the licences, `judge_pair` on the library's own rows, then stage-2
    /// confirmation. `seed` is the source's scan seed, so the hint is certified exactly as
    /// the scan would certify it as a library candidate. `Ok(None)` is acceptance;
    /// `Ok(Some(reason))` names the first refusal (`atomic_mark` when the engine already
    /// folds the source to an atom; `excluded` when the judge loop refused the hint's class).
    #[allow(clippy::too_many_arguments)]
    pub fn judge_hint(
        &self,
        src: &[String],
        hint: &[String],
        lib: &crate::worker::CandidateLibrary,
        spec: &MineSpec,
        confirm: Option<&ConfirmSet>,
        seed: u64,
        excluded: &[Vec<String>],
    ) -> Result<Option<&'static str>, String> {
        let mark = self
            .mine_mark(src, spec.mode)
            .ok_or_else(|| "invalid or malformed prefix expression".to_string())?;
        let excluded = self.excluded_keys(excluded, spec.mode);
        spec.scan_budget(|| {
            let Some(acc) =
                Acceptor::new(self, spec, src, mark, lib.var_names(), confirm, &excluded)
            else {
                return Ok(Some("atomic_mark"));
            };
            if let Err(r) = acc.license(hint) {
                return Ok(Some(r.name()));
            }
            if let Some(why) = crate::worker::judge_pair(
                &self.operators,
                src,
                hint,
                lib.var_names(),
                lib.cols(),
                lib.n_rows(),
                spec.challenges,
                spec.retries,
                seed,
                spec.rtol,
                spec.atol,
                spec.min_informative,
                spec.lane(),
            )? {
                return Ok(Some(why));
            }
            Ok(acc.confirm(hint).err().map(MineRefusal::name))
        })
    }

    /// The overlap gate's prefilter reading of a constant-free pair on the mine's rows
    /// (`worker::prefilter_agrees`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefilter_agrees(
        &self,
        src: &[String],
        tgt: &[String],
        var_names: &[String],
        x_flat: &[f64],
        n_rows: usize,
        rtol: f64,
        atol: f64,
    ) -> Result<Option<bool>, String> {
        let cols = crate::worker::x_columns(x_flat, n_rows, var_names.len())?;
        Ok(crate::worker::prefilter_agrees(
            src,
            tgt,
            &self.operators,
            var_names,
            &cols,
            n_rows,
            rtol,
            atol,
        ))
    }

    /// The overlap gate's undecided reading (the specification's 4.10): does the mint refuse
    /// `src` as a source it cannot decide (`worker::variable_free_reading`), under the mine's
    /// scan budget (`node_budget`, `MineSpec::scan_budget`; `None`: the process's)? It reads
    /// the predicate the mint's `SourceCtx` reads, and counts nothing: the undecided count is
    /// the mint's.
    pub fn mint_undecided(
        &self,
        src: &[String],
        var_names: &[String],
        node_budget: Option<u32>,
    ) -> bool {
        let read = || crate::worker::variable_free_reading(src, &self.operators, var_names).1;
        match node_budget {
            Some(budget) => crate::interval::with_node_budget(budget, read),
            None => read(),
        }
    }

    /// The pair judgment on caller rows (`worker::judge_pair`) under `spec`'s tolerances.
    #[allow(clippy::too_many_arguments)]
    pub fn judge_pair(
        &self,
        src: &[String],
        tgt: &[String],
        var_names: &[String],
        x_flat: &[f64],
        n_rows: usize,
        spec: &MineSpec,
        seed: u64,
    ) -> Result<Option<&'static str>, String> {
        let cols = crate::worker::x_columns(x_flat, n_rows, var_names.len())?;
        let why = crate::worker::judge_pair(
            &self.operators,
            src,
            tgt,
            var_names,
            &cols,
            n_rows,
            spec.challenges,
            spec.retries,
            seed,
            spec.rtol,
            spec.atol,
            spec.min_informative,
            spec.lane(),
        )?;
        // f64 holds only what float64 realises (`Acceptor::license`'s f64 bar and ladder)
        if why.is_none()
            && matches!(spec.mode, RuleMode::Strict)
            && !realised_in_f64(src, tgt, var_names, self)
        {
            return Ok(Some(MineRefusal::NotRealised.name()));
        }
        Ok(why)
    }

    /// OFFLINE miner kernel: vectorized evaluation of a prefix expression over a batch of
    /// rows. Variable leaves index `var_names` (column order), `<constant>` leaves bind to `params`
    /// left-to-right, numeric/special literals fold to their value. See `crate::eval`.
    pub fn evaluate_batch(
        &self,
        tokens: &[String],
        var_names: &[String],
        x_flat: &[f64],
        n_rows: usize,
        params: &[f64],
    ) -> Result<Vec<f64>, String> {
        crate::eval::evaluate_batch(&self.operators, tokens, var_names, x_flat, n_rows, params)
    }

    /// OFFLINE miner: the full native `find_rule_worker` decision for one source, with the
    /// numeric acceptance of a mode (`lane`, `worker::Lane`: f64 at float resolution,
    /// permissive re-judging near misses by the table). See `crate::worker::find_rule`.
    #[allow(clippy::too_many_arguments)]
    pub fn find_rule_in(
        &self,
        source: &[String],
        simplified_length: usize,
        max_target: Option<usize>,
        candidates: &[Vec<String>],
        var_names: &[String],
        x_flat: &[f64],
        n_rows: usize,
        challenges: usize,
        retries: usize,
        seed: u64,
        rtol: f64,
        atol: f64,
        min_informative: usize,
        lane: crate::worker::Lane,
    ) -> Result<Option<Vec<String>>, String> {
        crate::worker::find_rule(
            &self.operators,
            source,
            simplified_length,
            max_target,
            candidates,
            var_names,
            x_flat,
            n_rows,
            challenges,
            retries,
            seed,
            rtol,
            atol,
            min_informative,
            lane,
        )
    }

    /// OFFLINE miner: build a RESIDENT candidate library (once per mine). Var-free
    /// composites are dropped unconditionally -- the library mirrors the emit guard; see
    /// `crate::worker::CandidateLibrary::build`.
    pub fn build_candidate_library(
        &self,
        candidates: &[Vec<String>],
        var_names: &[String],
        x_flat: &[f64],
        n_rows: usize,
        mode: RuleMode,
    ) -> Result<crate::worker::CandidateLibrary, String> {
        // EACH CANDIDATE AS ITS CLASS WRITES IT (`candidate_class`): a ground part reads as
        // the value the engine writes for it, so `bessely(log(1), x1)` is the candidate
        // `bessely(0, x1)`, one class with the spelling that is already that reading.
        let classes: Vec<Option<(Vec<String>, Vec<String>)>> = candidates
            .iter()
            .map(|c| self.candidate_class(c, mode))
            .collect();
        let written: Vec<&[String]> = candidates
            .iter()
            .zip(&classes)
            .map(|(c, class)| class.as_ref().map_or(c.as_slice(), |(w, _)| w.as_slice()))
            .collect();
        // mu is scored HERE because it is an engine-level measure, and the library builder
        // only has the operator table. It is the measure the marks are priced in
        // (`mine_price`), so the scan bound compares like with like; it depends on no mined
        // rule, so scoring once at build time is stable for the whole mine.
        let mus: Vec<Option<u64>> = written.iter().map(|c| self.mine_price(c, mode)).collect();
        // THE AC-CLASS QUOTIENT. The enumeration spells one
        // canonical class many ways -- commutative orderings, odd-sign twins, inv/abs
        // pairs -- and the scan judged every spelling: 31.6% of the variable-carrying
        // acj-4 library was duplicate classes. Two spellings of one class compute the
        // same function, so they match identically; the one the scan would PICK --
        // cheapest mu tier, then earliest in library order -- makes every later
        // spelling with the SAME variable multiset and `<constant>` count unreachable:
        // it sits in a same-or-later tier, sorts identically in select_best (stable by
        // `<constant>` count), and passes the wildcard-multiplicity and mu-acceptance
        // checks whenever the dropped one would. Spellings whose variable multiset or
        // `<constant>` count differ (`* x0 x0` vs `pow2 x0`) are NEVER dropped: their
        // guard behaviour is not interchangeable, and the byte-identity gate only
        // certifies the dominated class.
        // (class key, sorted variables, `<constant>` count) -> (mu, library index)
        type ClassKey = (Vec<String>, Vec<String>, usize);
        let mut keeper: std::collections::HashMap<ClassKey, (u64, usize)> =
            std::collections::HashMap::new();
        let sig = |c: &[String]| -> (Vec<String>, usize) {
            let mut vars: Vec<String> = c
                .iter()
                .filter(|t| var_names.iter().any(|v| v == *t))
                .cloned()
                .collect();
            vars.sort();
            let n_const = c.iter().filter(|t| t.as_str() == "<constant>").count();
            (vars, n_const)
        };
        let class_key = |i: usize| -> Option<ClassKey> {
            let (_, key) = classes[i].as_ref()?;
            let (vars, n_const) = sig(written[i]);
            Some((key.clone(), vars, n_const))
        };
        for (i, mu) in mus.iter().enumerate() {
            let Some(k) = class_key(i) else {
                continue; // unkeyed spellings are never quotiented
            };
            let mu_i = mu.unwrap_or(u64::MAX);
            keeper
                .entry(k)
                .and_modify(|best| {
                    if (mu_i, i) < *best {
                        *best = (mu_i, i);
                    }
                })
                .or_insert((mu_i, i));
        }
        let mut cands_q: Vec<Vec<String>> = Vec::with_capacity(candidates.len());
        let mut mus_q: Vec<Option<u64>> = Vec::with_capacity(candidates.len());
        for (i, c) in written.iter().enumerate() {
            let keep = class_key(i).is_none_or(|k| keeper.get(&k).is_none_or(|&(_, j)| j == i));
            if keep {
                cands_q.push(c.to_vec());
                mus_q.push(mus[i]);
            }
        }
        crate::worker::CandidateLibrary::build(
            &self.operators,
            &cands_q,
            &mus_q,
            var_names,
            x_flat,
            n_rows,
        )
    }

    /// The registry's pole entry with the engine's own operator table -- the FFI
    /// channel's entry point (`find_rule_lib`'s accept closure); the native mine
    /// path calls `refusals::pole_refusal` directly with the same table.
    pub fn mint_pole_refusal(
        &self,
        src: &[String],
        target: &[String],
        var_names: &[String],
    ) -> bool {
        super::refusals::pole_refusal(src, target, &self.operators, var_names).is_some()
    }

    /// OFFLINE (mine driver): replace the engine's rules (recompile). Used by the mine driver
    /// to GROW the Kruskal-prune rule set length-by-length (the Python outer loop dedups/canonicalizes
    /// the found rules into wildcard patterns, then sets them here before the next length's inner loop).
    /// Takes `&mut self`, so extending the token table with any NEW rule tokens is safe
    /// (append-only; existing ids -- including `bang_cache` keys -- stay valid).
    pub fn set_rules(&mut self, raw: Vec<(Vec<String>, Vec<String>)>) {
        self.set_mode_rules_read_in(
            RuleMode::Strict,
            Some(raw),
            crate::ac::rules::RuleCanon::Mode(RuleMode::Strict),
        );
    }

    /// Install ONE MODE'S OWN COMPLETE RULE SET (`rules_permissive.json`),
    /// or -- with `None` -- retract it so that mode falls back to the default set again.
    ///
    /// `Some(vec![])` is NOT the same call as `None`: it installs an EMPTY set, and that
    /// mode then serves nothing. The distinction is the design (see `Engine::ac_rules_for`)
    /// and it survives every layer up to the config loader.
    ///
    /// `RuleMode::Strict` with `None` installs the empty default set (the default mode
    /// always has one). The `&mut self` token-table extension is append-only, so existing
    /// ids -- including `bang_cache` keys -- stay valid.
    ///
    /// Only the named mode's translation dies. A mode with no set of its own reads the
    /// default translation itself (`Engine::ac_mode_rules`), never its own cell, so
    /// replacing the default set moves its answers without touching its cell, and
    /// installing `permissive` can never move a `default` answer.
    ///
    /// The set is read in its own mode's canon (an in-memory set is stated for the mode it
    /// is installed for); [`Engine::set_mode_rules_read_in`] names another.
    pub fn set_mode_rules(&mut self, mode: RuleMode, raw: Option<Vec<(Vec<String>, Vec<String>)>>) {
        self.set_mode_rules_read_in(mode, raw, crate::ac::rules::RuleCanon::Mode(mode));
    }

    /// [`Engine::set_mode_rules`] with the canon the set was certified in (`RuleCanon`).
    pub fn set_mode_rules_read_in(
        &mut self,
        mode: RuleMode,
        raw: Option<Vec<(Vec<String>, Vec<String>)>>,
        canon: crate::ac::rules::RuleCanon,
    ) {
        let compiled =
            raw.map(|r| CompiledRules::compile(r, canon, &mut self.tokens, &self.operators));
        match mode {
            RuleMode::Strict => {
                self.rules = compiled.unwrap_or_else(|| {
                    CompiledRules::compile(Vec::new(), canon, &mut self.tokens, &self.operators)
                });
                self.ac_rules_cell = std::sync::OnceLock::new();
            }
            RuleMode::Permissive => {
                self.permissive_rules = compiled;
                self.ac_permissive_rules_cell = std::sync::OnceLock::new();
            }
        }
    }

    /// OFFLINE (mine driver): mine ONE source-length IN PARALLEL (rayon, all cores). For each
    /// source: AC-JUDGED Kruskal-prune (`ac_simplify` + semantic complexity, current rules) --
    /// skip if the serving engine already reduces it -- else `find_rule` on it. Returns the found (source -> target) rules. Within a length the rule set is FIXED (the
    /// Python driver `set_rules` between lengths = the order-dependent barrier), so the parallel map is
    /// pure reads (`&self`), safe and deterministic (per-source seed = base seed + index).
    ///
    /// `relaxed_kruskal=true` (the production default): EVERY source is searched with the
    /// mark to beat set to the engine's own result -- the serve-time ordering acceptance
    /// rides the candidate scan, so only targets strictly below that mark are
    /// selectable and a refused candidate yields to the next one (next length included);
    /// such rules fire top-down as one-step shortcuts. With `false` (strict Kruskal), a
    /// source is skipped iff the engine already strictly reduces its STATE in the serve
    /// ordering (walk descent), or the state is atomic (provably nothing to mint). A
    /// RESPELL -- canon spelling the same state shorter, `/ 1 exp x0` -> `inv exp x0` --
    /// is neither and is searched in BOTH modes (one coverage ordering, everywhere): the
    /// historical token-shrink skip silently lost such families to the enumeration
    /// alphabet (the respelled form speaks minted literals/`pow`/`inv`, tokens the ladder
    /// never enumerates). Strict mode still loses one-step shortcuts relative to relaxed
    /// where the walk genuinely descends part-way (degenerate constant collapses like
    /// `C * acos(np.e) -> <constant>`).
    /// The class an excluded target stands for: its class key in `mode` (`candidate_class`,
    /// the library's dedup key), or its spelling when it has none. A refused value so
    /// excludes every spelling that reads as it.
    fn excluded_key(&self, t: &[String], mode: RuleMode) -> Vec<String> {
        self.candidate_class(t, mode)
            .map_or_else(|| t.to_vec(), |(_, key)| key)
    }

    /// THE CLASS OF A CANDIDATE TARGET in `mode`, and the candidate as the library writes it:
    /// the candidate with each ground part -- a composite whose leaves are all numbers or
    /// named constants, inside an expression that is not itself ground -- written as the
    /// engine reads that part (`ground_part_written`), and the canonical key of the result. So
    /// `bessely(log(1), x1)` is written `bessely(0, x1)`, one class with that spelling;
    /// `besselj(inv(2), x0)` reads its order as 1/2 and `besselj(harmonic(2), x0)` as 3/2,
    /// while `sin(1)` and `erfc(10)` stay, their values being dearer as literals. A candidate
    /// with no ground part that reads otherwise is written as it is spelled. One function for
    /// the library's quotient (`build_candidate_library`) and the judge loop's exclusion
    /// (`excluded_key`). `None` where the result has no canonical key.
    pub(crate) fn candidate_class(
        &self,
        c: &[String],
        mode: RuleMode,
    ) -> Option<(Vec<String>, Vec<String>)> {
        let mut parts = self.ground_parts(c).unwrap_or_default();
        parts.sort_unstable();
        let mut written: Vec<String> = Vec::with_capacity(c.len());
        let mut at = 0;
        for (start, end) in parts {
            written.extend_from_slice(&c[at..start]);
            match self.ground_part_written(&c[start..end], mode) {
                Some(reading) => written.extend(reading),
                None => written.extend_from_slice(&c[start..end]),
            }
            at = end;
        }
        written.extend_from_slice(&c[at..]);
        let key = self.ac_canonical_key(&written, mode)?;
        Some((written, key))
    }

    /// The maximal ground parts of the prefix expression `t` (`candidate_class`): the token
    /// spans of its composite subexpressions whose leaves are all numbers or named constants
    /// (`numeric::leaf_value`) and whose parent's are not. A ground `t` has none: its value is
    /// the engine's own fold, not a part of a candidate. `None` for a malformed `t`.
    fn ground_parts(&self, t: &[String]) -> Option<Vec<(usize, usize)>> {
        let mut parts = Vec::new();
        let (end, _) = self.ground_walk(t, 0, &mut parts)?;
        (end == t.len()).then_some(parts)
    }

    /// The subexpression of `t` at `at`: its end and whether it is ground; the ground
    /// composite children of a node that is not ground are pushed to `parts`.
    fn ground_walk(
        &self,
        t: &[String],
        at: usize,
        parts: &mut Vec<(usize, usize)>,
    ) -> Option<(usize, bool)> {
        let token = t.get(at)?;
        let arity = usize::from(self.operators.arity_of(token).unwrap_or(0));
        if arity == 0 {
            return Some((at + 1, crate::numeric::leaf_value(token).is_some()));
        }
        let mut end = at + 1;
        let mut children = Vec::with_capacity(arity);
        for _ in 0..arity {
            let (child_end, ground) = self.ground_walk(t, end, parts)?;
            children.push((end, child_end, ground));
            end = child_end;
        }
        let ground = children.iter().all(|&(_, _, g)| g);
        if !ground {
            parts.extend(
                children
                    .iter()
                    .filter(|&&(start, child_end, g)| g && child_end - start > 1)
                    .map(|&(start, child_end, _)| (start, child_end)),
            );
        }
        Some((end, ground))
    }

    /// THE ENGINE'S READING OF A GROUND PART in `mode`: its own answer for the part, the
    /// value it writes for a fully numeric expression, with no rule consulted (every rule
    /// of the mode suppressed), so the reading does not move with the set being mined.
    /// Memoised per engine. `None` where the part does not parse.
    fn ground_part_written(&self, part: &[String], mode: RuleMode) -> Option<Vec<String>> {
        let key = (matches!(mode, RuleMode::Permissive), part.to_vec());
        let memo = || {
            self.written_ground_parts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        if let Some(hit) = memo().get(&key) {
            return hit.clone();
        }
        let every_rule: rustc_hash::FxHashSet<usize> =
            self.ac_rules_for(mode).src.iter().copied().collect();
        let reading = self.ac_simplify_proj_suppressed(
            part,
            48,
            crate::engine::AcForm::Explicit,
            usize::MAX,
            &every_rule,
            mode,
        );
        memo().insert(key, reading.clone());
        reading
    }

    /// [`Engine::excluded_key`] of each excluded target.
    fn excluded_keys(&self, excluded: &[Vec<String>], mode: RuleMode) -> Vec<Vec<String>> {
        excluded
            .iter()
            .map(|t| self.excluded_key(t, mode))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mine_one_length(
        &self,
        sources: &[Vec<String>],
        lib: &crate::worker::CandidateLibrary,
        max_target: Option<usize>,
        spec: &MineSpec,
        confirm: Option<&ConfirmSet>,
        seed: u64,
        index_offset: u64,
        indices: Option<&[u64]>,
        exclusions: &std::collections::HashMap<u64, Vec<Vec<String>>>,
        relaxed_kruskal: bool,
    ) -> Vec<MinedRule> {
        // Publish the tier size so a driver polling `mine_progress()` sees within-tier progress
        // while this one blocking call runs.
        super::stats::mine_begin(sources.len() as u64);
        let none: Vec<Vec<String>> = Vec::new();
        sources
            .par_iter()
            .enumerate()
            // ONE SOURCE PER STEALABLE JOB. A source's scan costs from microseconds to most of an
            // hour, and the dear ones lie together (one operator's classes are adjacent in the
            // class order). Rayon's default split stops at a few dozen ranges per stolen job and a
            // thread runs its range to the end, so the dear stretch of one range ran on one thread
            // while the others idled (a permissive length-4 mine: 7+ hours on one core of 32).
            // With ranges of one source an idle thread steals the next unstarted source of any
            // range, and the tail is the dearest single source. A source's pick is a function of
            // the source, its global index and the rules alone, and `collect` keeps the order,
            // so the scan's output is unchanged; the split costs microseconds per source.
            .with_max_len(1)
            .filter_map(|(k, src)| {
                // The GLOBAL source index: it seeds the source and keys its exclusions, so a
                // shard (`index_offset`) or a rescan (`indices`) draws exactly the seeds of a
                // one-shot mine.
                let idx = match indices {
                    Some(ix) => ix[k],
                    None => index_offset.wrapping_add(k as u64),
                };
                let excluded = self.excluded_keys(exclusions.get(&idx).unwrap_or(&none), spec.mode);
                // AC-JUDGED Kruskal prune: the arbiter is the engine that will SERVE the
                // rules. A source the AC engine already strictly reduces -- by exact
                // arithmetic, bag collection, or the rules mined so far -- is skipped
                // (strict) or sets the mark to beat (relaxed). FINAL acceptance is the
                // SEMANTIC metric, so every mined rule strictly descends the AC reduction
                // ordering by construction and the serving engine never refuses its own
                // artifact.
                let out = {
                    // Mine sources are engine-enumerated and well-formed by construction;
                    // `None` (the malformed-input signal at the API boundary) cannot occur
                    // here, and treating it as "already reduced" (source unchanged) keeps
                    // this site total without a panic path in the worker threads.
                    let mark = self.mine_mark(src, spec.mode).unwrap_or_else(|| Mark {
                        tokens: src.to_vec(),
                        mu: self.mine_price(src, spec.mode),
                    });
                    // "Already reduced" is judged in the serve-time reduction ordering
                    // (one coverage ordering, everywhere): the walk strictly descended,
                    // or the result is a single atom -- nothing mintable sits strictly
                    // below an atomic state, so canon-owned collapses (`+ x0 0` parses
                    // straight to `x0`) land in that arm. A canon RESPELL (same state,
                    // shorter spelling) is neither and is searched: the token-shrink
                    // arm that used to skip it lost e.g. the `1/exp(t) -> exp(-t)`
                    // family to the enumeration alphabet.
                    let reduced = mark.is_atomic()
                        || match self.ac_ordered_below_in(mark.tokens(), src, spec.mode) {
                            Some(below) => below,
                            None => {
                                // Both spellings are the engine's own language (the
                                // closure invariant); an undecidable ordering is a
                                // bug, never a soft verdict: loud in debug, counted
                                // in release, and the source is SEARCHED, not
                                // skipped on a guess.
                                debug_assert!(
                                    false,
                                    "skip ordering could not parse {src:?} vs {:?}",
                                    mark.tokens()
                                );
                                super::stats::ACCEPT_UNDECIDED_REFUSALS
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                false
                            }
                        };
                    if reduced && !relaxed_kruskal {
                        None
                    } else {
                        // An atomic mark ends the search even under relaxed Kruskal
                        // (`Acceptor::new`). The scan reads the mine's node budget.
                        spec.scan_budget(|| {
                            Acceptor::new(
                                self,
                                spec,
                                src,
                                mark,
                                lib.var_names(),
                                confirm,
                                &excluded,
                            )
                            .and_then(|acc| {
                                match acc.scan(lib, max_target, seed.wrapping_add(idx)) {
                                    Ok(Some(target)) => Some((idx, src.clone(), target)),
                                    _ => None,
                                }
                            })
                        })
                    }
                };
                super::stats::mine_tick(); // count the source whether or not it yielded a rule
                out
            })
            .collect()
    }

    /// OFFLINE miner: native `exist_constants_that_fit` for affine-in-params candidates
    /// (closed-form least squares + allclose). `None` for nonlinear-in-params (LM path).
    #[allow(clippy::too_many_arguments)]
    pub fn exist_constants_fit_linear(
        &self,
        candidate: &[String],
        var_names: &[String],
        x_flat: &[f64],
        n_rows: usize,
        y_target: &[f64],
        rtol: f64,
        atol: f64,
    ) -> Result<Option<bool>, String> {
        crate::fit::exist_constants_fit_linear(
            &self.operators,
            candidate,
            var_names,
            x_flat,
            n_rows,
            y_target,
            rtol,
            atol,
        )
    }

    /// OFFLINE miner: native `exist_constants_that_fit` -- affine candidates
    /// via the closed-form path, nonlinear-in-params via `n_restarts` LM solves. See `crate::fit`.
    #[allow(clippy::too_many_arguments)]
    pub fn exist_constants_fit(
        &self,
        candidate: &[String],
        var_names: &[String],
        x_flat: &[f64],
        n_rows: usize,
        y_target: &[f64],
        rtol: f64,
        atol: f64,
        n_restarts: usize,
        seed: u64,
    ) -> Result<bool, String> {
        crate::fit::exist_constants_fit(
            &self.operators,
            candidate,
            var_names,
            x_flat,
            n_rows,
            y_target,
            rtol,
            atol,
            n_restarts,
            seed,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    /// Every prefix expression of exactly `len` tokens over `leaves`, the unary and the binary
    /// operators, in a fixed order.
    fn expressions(
        len: usize,
        leaves: &[&str],
        unary: &[&str],
        binary: &[&str],
    ) -> Vec<Vec<String>> {
        match len {
            0 => Vec::new(),
            1 => leaves.iter().map(|l| vec![l.to_string()]).collect(),
            _ => {
                let mut out = Vec::new();
                for u in unary {
                    for e in expressions(len - 1, leaves, unary, binary) {
                        out.push(std::iter::once(u.to_string()).chain(e).collect());
                    }
                }
                for b in binary {
                    for left in 1..len - 1 {
                        for l in expressions(left, leaves, unary, binary) {
                            for r in expressions(len - 1 - left, leaves, unary, binary) {
                                out.push(
                                    std::iter::once(b.to_string())
                                        .chain(l.clone())
                                        .chain(r)
                                        .collect(),
                                );
                            }
                        }
                    }
                }
                out
            }
        }
    }

    /// THE SCAN BOUND LOSES NO PICK (`worker::find_rule_with_lib`, a36ebc1): the scan stops at the
    /// first mu tier above the source's mark for a source with constants, and skips the
    /// constant-free candidates of those tiers for every source. Both rest on one premise, pinned
    /// here on the mine's own acceptance: a candidate whose spelling is emitted as it is (any
    /// candidate of a source with constants, which resolves no slot; a constant-free candidate of
    /// any source), priced above the mark in the measure the library's tiers use (`mine_price` of
    /// the spelling its class writes, `build_candidate_library`), is refused by `Acceptor::license`,
    /// in both modes, so no candidate the bound skips could have been picked.
    #[test]
    fn the_acceptance_refuses_every_emitted_spelling_priced_above_the_mark() {
        let cfg = r#"operators:
  "+": {realization: '+', arity: 2, precedence: 1, commutative: true}
  "*": {realization: '*', arity: 2, precedence: 2, commutative: true}
  neg: {realization: simplipy.operators.neg, arity: 1, precedence: 2.5}
  abs: {realization: simplipy.operators.abs, arity: 1, precedence: 3}
  exp: {realization: simplipy.operators.exp, arity: 1, precedence: 3}
  log: {realization: simplipy.operators.log, arity: 1, precedence: 2}
  sin: {realization: simplipy.operators.sin, arity: 1, precedence: 2}
  asin: {realization: simplipy.operators.asin, arity: 1, precedence: 2}
  cosh: {realization: simplipy.operators.cosh, arity: 1, precedence: 2}
  pow: {realization: simplipy.operators.pow, arity: 2, precedence: 3}
  besselj: {realization: simplipy.operators.besselj, arity: 2, precedence: 2, family: bessel, slow: true}
"#;
        let e = Engine::from_strs(cfg, "[]").expect("engine builds");
        let vars = s(&["x0"]);
        let leaves = ["x0", "<constant>", "0", "1", "2"];
        let unary = ["neg", "abs", "exp", "log", "sin", "asin", "cosh"];
        let binary = ["+", "*", "pow", "besselj"];
        let candidates: Vec<Vec<String>> = (1..=3)
            .flat_map(|len| expressions(len, &leaves, &unary, &binary))
            .collect();
        // the sources of lengths 2 to 4 holding the variable: every other one with a constant,
        // every 9th without
        let all: Vec<Vec<String>> = (2..=4)
            .flat_map(|len| expressions(len, &leaves, &unary, &binary))
            .filter(|t| t.iter().any(|x| x == "x0"))
            .collect();
        let has_const = |t: &&Vec<String>| t.iter().any(|x| x == "<constant>");
        let sources: Vec<Vec<String>> = all
            .iter()
            .filter(has_const)
            .step_by(2)
            .chain(all.iter().filter(|t| !has_const(t)).step_by(9))
            .cloned()
            .collect();
        let (mut checked, mut with_constants) = (0usize, 0usize);
        for mode in [RuleMode::Strict, RuleMode::Permissive] {
            let spec = MineSpec {
                mode,
                rtol: 1e-11,
                atol: 1e-12,
                min_informative: 8,
                challenges: 4,
                retries: 4,
                node_budget: None,
            };
            // each candidate as the library holds it: the spelling its class writes, at its price
            let priced: Vec<(Vec<String>, u64)> = candidates
                .iter()
                .map(|c| e.candidate_class(c, mode).map_or(c.clone(), |(w, _)| w))
                .filter(|w| !crate::engine::refusals::ground_composite(w, |t| t == "x0"))
                .map(|w| {
                    let mu = e.mine_price(&w, mode).unwrap_or(u64::MAX);
                    (w, mu)
                })
                .collect();
            for src in &sources {
                let src_has_const = src.iter().any(|t| t == "<constant>");
                let Some(mark) = e.mine_mark(src, mode) else {
                    continue;
                };
                let Some(acc) = Acceptor::new(&e, &spec, src, mark, &vars, None, &[]) else {
                    continue; // an atomic mark: nothing is scanned
                };
                let Some(cap) = acc.scan_bound() else {
                    continue; // an unpriceable mark: the token bound stands, no tier is skipped
                };
                for (w, mu) in &priced {
                    let emitted_as_is = src_has_const || !w.iter().any(|t| t == "<constant>");
                    if *mu > cap && emitted_as_is {
                        assert!(
                            acc.license(w).is_err(),
                            "{mode:?}: {src:?} licenses {w:?}, priced {mu} above its mark {cap}"
                        );
                        checked += 1;
                        with_constants += usize::from(src_has_const);
                    }
                }
            }
        }
        eprintln!("scan bound: {checked} refused above the mark, {with_constants} with constants");
        assert!(
            checked >= 200 && with_constants >= 50,
            "{checked} / {with_constants}"
        );
    }
}
