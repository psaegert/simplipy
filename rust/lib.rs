//! The Rust inline backend for SimpliPy, exposed to Python as `simplipy._core` via PyO3.
//!
//! ## FFI design (load-bearing, per the verified analysis)
//! The ENTIRE simplify fixpoint is ONE FFI unit. A single call into Rust receives the
//! prefix token list and returns the simplified token list; the whole rewrite loop
//! (parse -> canonical constructors -> rule matching -> projection) runs with NO boundary
//! crossings. FFI marshalling stays <1% of wall time; crossing the boundary per matcher
//! call instead would evaporate the speedup. Therefore the PyO3 layer here is deliberately
//! THIN: marshal `list[str]` <-> `Vec<String>`, hold the compiled engine, and delegate the
//! whole unit to the engine.
//!
//! ## One engine line
//! The core implements the contract semantics as a single engine line: numeric constant
//! folding (incl. `1/0 -> float("inf")`, via the `numeric` module's f64 + libm evaluator),
//! the corrected conversions, and atomic inf/nan tokens. Byte-exact reproduction of the
//! historical dev_7-3 engine's behavior is served by installing `simplipy<=0.6.0`.
use pyo3::exceptions::PyValueError;

// See the `mimalloc` entry in Cargo.toml: glibc malloc grows RSS steadily under the miner's
// 28-thread sustained churn, and the glibc knobs cost 11.5x throughput at that thread count.
#[cfg(all(
    feature = "mimalloc-allocator",
    not(all(target_os = "linux", target_arch = "aarch64"))
))]
#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustc_hash::FxHashSet;

/// Reject inputs the recursive kernel cannot safely handle, with a clean `ValueError` BEFORE it runs.
/// Two off-distribution hazards, both of which would otherwise ABORT the interpreter (uncatchable):
///   1. PATHOLOGICALLY LONG input -> the tree recursions (parse / canonicalize / serialize) recurse
///      ~one frame per nesting level and overflow the default stack. Real expressions are tiny
///      (<~100 tokens); cap generously. (Python raises RecursionError in the same regime.)
///   2. MALFORMED prefix (an operator with too few operands) -> the parser would
///      index-underflow-PANIC, and a panic across the GIL-released `detach` boundary can abort.
///      `is_valid` is the (240k-differential-verified) arity check, false exactly on those shapes.
///      Empty input is the one valid case `is_valid` rejects (`simplify([]) == []`), allowed through.
///
/// Both checks are O(n) and only fire off the deployed distribution; valid inputs are unaffected. We
/// deliberately do NOT replicate Python's path-dependent exception TYPE -- one clean `ValueError`.
pub(crate) const MAX_TOKENS: usize = 4096;

/// `interval_value_set_box`'s row: `(has_finite, pos_inf, neg_inf, nan, fin_lo, fin_hi)`.
type ValueSetBox = (bool, bool, bool, bool, f64, f64);

/// The WIRE SPELLING of a rule mode (`ac_simplify_in_mode` and its infix twin), refused
/// loudly on anything else: a mistyped mode must never silently select a different rule
/// set. Same doctrine as `simplify(mode=...)`'s string handling in the Python shim -- a
/// stray string that resolved to a rung by accident is exactly the bug that made
/// `mode='lossy'` run SOUND.
fn parse_rule_mode(name: &str) -> PyResult<engine::RuleMode> {
    engine::RuleMode::parse(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown rule_mode {name:?}: expected 'default' (the strict set) or 'permissive'"
        ))
    })
}

/// The canon a pushed set was certified in (`ac::rules::RuleCanon`): `"legacy"` or a rule
/// mode's name; `None` is the mode the set is installed for.
fn parse_rule_canon(name: Option<&str>, mode: engine::RuleMode) -> PyResult<ac::rules::RuleCanon> {
    match name {
        None => Ok(ac::rules::RuleCanon::Mode(mode)),
        Some(name) => ac::rules::RuleCanon::parse(name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown rule canon {name:?}: expected 'legacy', 'default' or 'permissive'"
            ))
        }),
    }
}

/// The complexity instruments' canon selector: `"mode"` routes the canon through the
/// requested rule mode itself -- that mode's own reading, the measure its simplify descends
/// (what `complexity()` prices); `"default"` pins the canon to the f64 default -- the
/// mode's parse, priced in f64's canon (the cross-mode yardstick,
/// `simplipy.mining.cross_mode_complexity`). Two spellings only, so the knob cannot silently
/// become a third pricing.
fn parse_canon_mode(canon: &str, rule_mode: engine::RuleMode) -> PyResult<engine::RuleMode> {
    match canon {
        "default" => Ok(engine::RuleMode::Strict),
        "mode" => Ok(rule_mode),
        other => Err(PyValueError::new_err(format!(
            "unknown canon {other:?}: expected 'mode' (the mode's own reading) or \
             'default' (f64's reading for every mode, the cross-mode yardstick)"
        ))),
    }
}

/// The `MineSpec` of one scan call: the mode must be the one the library was
/// priced in, and the evidence floor defaults to 1/8 of the library's rows (never 0: an
/// explicit 0 would silently disable the evidence gate).
#[allow(clippy::too_many_arguments)]
fn mine_spec(
    library: &PyCandidateLibrary,
    rule_mode: &str,
    rtol: f64,
    atol: f64,
    min_informative: Option<usize>,
    challenges: usize,
    retries: usize,
    node_budget: Option<u32>,
) -> PyResult<engine::MineSpec> {
    let mode = parse_rule_mode(rule_mode)?;
    if mode != library.mode {
        return Err(PyValueError::new_err(format!(
            "the library was priced for rule_mode {:?}, not {mode:?}",
            library.mode
        )));
    }
    Ok(engine::MineSpec {
        mode,
        rtol,
        atol,
        min_informative: min_informative.unwrap_or(library.inner.n_rows() / 8).max(1),
        challenges,
        retries,
        node_budget,
    })
}

/// Stage 2's rows for one scan call: `None` when the caller confirms nothing (a mine run
/// with `confirm=False`). The evidence floor defaults to 1/8 of the confirmation rows.
fn confirm_set(
    confirm_x: Option<Vec<f64>>,
    confirm_rows: usize,
    n_vars: usize,
    confirm_min_informative: Option<usize>,
    confirm_seed: u64,
) -> PyResult<Option<engine::ConfirmSet>> {
    let Some(x) = confirm_x else {
        return Ok(None);
    };
    let mi = confirm_min_informative.unwrap_or(confirm_rows / 8);
    engine::ConfirmSet::new(&x, confirm_rows, n_vars, mi, confirm_seed)
        .map(Some)
        .map_err(PyValueError::new_err)
}

/// The output projection's wire spelling, factored out of the three FFI entries that
/// accept it so they cannot drift.
fn parse_ac_form(name: &str) -> PyResult<engine::AcForm> {
    match name {
        "tagged" => Ok(engine::AcForm::Tagged),
        "explicit" => Ok(engine::AcForm::Explicit),
        other => Err(PyValueError::new_err(format!(
            "unknown form {other:?}: expected 'tagged' or 'explicit'"
        ))),
    }
}

/// The public `effort=` wire. `None` is the default call: its search explores until a round finds
/// nothing or its work reaches the allowance the input's size sets, and the whole call's work stays
/// under its ceiling (`meter`, THE CALL'S WORK).
/// `Some(usize::MAX)` is the unbounded search (`simplipy.UNBOUNDED`), which ends only where a whole
/// round of the answer's candidates finds nothing, so its answer re-explores to nothing on a
/// second call. `Some(k)` caps it at `k` candidate descents; `Some(0)` never enters it.
fn explore_budget_of(effort: Option<usize>) -> usize {
    effort.unwrap_or(crate::ac::search::BUDGET_ALLOWANCE)
}

/// THE ONE simplify implementation behind the FFI: `ac_simplify_in_mode` lands here, so
/// every mode runs the same code.
///
/// `max_passes` is a safety cap on the rewrite passes: one pass reaches the fixpoint (debug
/// builds assert it). 0 runs no pass at all: the answer is the input's canonical form (the
/// parse-only projection `is_valid` uses).
#[allow(clippy::too_many_arguments)]
fn ac_simplify_impl(
    core: &PyEngine,
    py: Python<'_>,
    tokens: Vec<String>,
    max_passes: usize,
    mode: engine::RuleMode,
    form: engine::AcForm,
    explore_budget: usize,
) -> PyResult<Option<Py<PyList>>> {
    // ONE read guard for the whole call, taken with the GIL released: the validation and the
    // answer read the same engine, and a thread queued behind a waiting push never holds the
    // GIL while it waits.
    let out = py.detach(|| {
        let inner = core.inner();
        // The call's status starts clean (`ac_call_status`).
        crate::ac::rules::take_caps();
        // The documented empty-input contract: `simplify([]) == []` (the one valid
        // case `is_valid` rejects). Restored explicitly after the malformed-input
        // hardening accidentally made it raise.
        if tokens.is_empty() {
            return Ok(Some(Vec::new()));
        }
        ensure_ac_well_formed(&inner, &tokens)?;
        // Budget 0 takes the chain's own entry, so unused exploration is byte-identical
        // BY ROUTING, not by trusting the explore path's early return.
        let out = if explore_budget > 0 {
            inner.ac_explore_proj(&tokens, max_passes, mode, form, explore_budget)
        } else {
            inner.ac_simplify_proj(&tokens, max_passes, mode, form)
        }
        .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))?;
        PyResult::Ok(within_the_limits(&inner, &out).then_some(out))
    })?;
    out.map(|out| Ok(PyList::new(py, out)?.into())).transpose()
}

/// The infix twin of [`ac_simplify_impl`], behind `ac_simplify_infix_in_mode`.
fn ac_simplify_infix_impl(
    core: &PyEngine,
    py: Python<'_>,
    tokens: Vec<String>,
    max_passes: usize,
    mode: engine::RuleMode,
    explore_budget: usize,
) -> PyResult<Option<String>> {
    // One read guard, GIL released, as in `ac_simplify_impl`.
    py.detach(|| {
        let inner = core.inner();
        // The call's status starts clean (`ac_call_status`).
        crate::ac::rules::take_caps();
        // Empty-input contract, as in `ac_simplify`: the empty rendering.
        if tokens.is_empty() {
            return Ok(Some(String::new()));
        }
        ensure_ac_well_formed(&inner, &tokens)?;
        // Same routing doctrine as `ac_simplify_impl`: budget 0 is the chain's own entry.
        let infix = if explore_budget > 0 {
            inner.ac_simplify_infix_explore(&tokens, max_passes, mode, explore_budget)
        } else {
            inner.ac_simplify_infix(&tokens, max_passes, mode)
        }
        .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))?;
        Ok(text_within_the_limits(&inner, &infix).then_some(infix))
    })
}

/// The AC entry accepts BOTH the explicit prefix and the tagged form; `is_valid` only understands
/// the former, so tag-bearing inputs skip the arity scan (the shared AC parser is the
/// authority there -- a malformed tagged input fails the parse, the kernel returns `None`,
/// and the FFI raises the same ValueError as every other malformed input;
/// returning it UNCHANGED would pass garbage silently). The length cap applies to both.
fn ensure_ac_well_formed(inner: &engine::Engine, tokens: &[String]) -> PyResult<()> {
    ensure_tokens_are_tokens(tokens)?;
    ensure_nesting(tokens, inner.operators_ref())?;
    // Tagged-form tokens and the `rootn` built-in live outside `is_valid`'s config
    // vocabulary; the AC parser is the arbiter for such inputs -- a malformed sequence
    // fails the parse and RAISES at the FFI (kernel `None`). Legacy hyper-operator
    // spellings have NO config-independent reading (strictly clean): they parse only
    // under a legacy CONFIG that still declares them, and legacy corpora are CONVERTED
    // once at the boundary instead.
    if tokens
        .iter()
        .any(|t| matches!(t.as_str(), "<add>" | "<mul>" | "<max>" | "<min>" | "rootn"))
    {
        return Ok(()); // capped + alphabet-checked above; the AC parser is the arbiter
    }
    ensure_well_formed(inner, tokens)
}

/// THE NORMATIVE TOKEN GRAMMAR, enforced at every semantic boundary.
/// A well-formed token (non-empty, whitespace-free -- an empty or whitespace-bearing
/// "token" corrupts every space-joined serialization) is one of:
///   1. a NUMERIC LITERAL -- the canonical spellings every layer reads identically: a
///      numeral of the one grammar (`utils::is_numeric_string`: a decimal with optional
///      single sign, one optional `.` and an optional `e`/`E` exponent, or an exact
///      fraction `p/q` with q nonzero), the special spellings `np.pi`/`np.e`/
///      `float("inf")`/`float("-inf")`/`float("nan")`, and their parenthesized forms;
///   2. an OPERATOR of the loaded config (or a tagged-form structural token);
///   3. a FREE SYMBOL -- anything else that NO standard numeric reader interprets
///      (`x0`, `foo`, `_0`); symbol algebra applies, under the contract that a free
///      symbol denotes a finite real;
///   4. a RESERVED NUMERIC SPELLING -- REFUSED here: a token that
///      Python `float()`/literal syntax or Rust `f64` reads as a value but the symbolic
///      core would treat as a free symbol (`inf`, `1_000`, `0x10`; see
///      `utils::reserved_numeric_spelling`). Before this guard the SAME input had two
///      contradictory public answers: `simplify(["-","inf","inf"]) == ["0"]` (symbol
///      algebra) while `evaluate_constant_subtree` said `float("nan")` (value reading).
///      This includes every token that starts like a number but is
///      not a numeral (`1/0`, `1/6.28`, `--5`, `1e5.5`), in every form, tagged included.
///
/// `is_numeric_string` is the numeral grammar itself (the masking predicate and the
/// readers agree), and `is_valid` remains the pure arity oracle (its 240k-differential
/// pin is untouched); alphabet well-formedness and spelling reservation are the
/// boundary's job, enforced here.
fn ensure_tokens_are_tokens(tokens: &[String]) -> PyResult<()> {
    // RECURSION CAP AT THE CHOKE POINT: the recursive walkers behind the
    // instrument surfaces (tape compile, constant-subtree eval, interval descent, rule
    // compile) overflow the stack on ~1e5-deep chains, which ABORTS the process --
    // pyo3 maps panics, not SIGSEGV. The cap lives HERE so every entry that checks its
    // alphabet is depth-bounded by construction; once it lived only on the
    // simplify/AC surfaces and twelve other entries aborted (probed, exit -11).
    if tokens.len() > MAX_TOKENS {
        return Err(PyValueError::new_err(format!(
            "prefix expression too long ({} tokens > {MAX_TOKENS}); refusing to risk a \
             deep-recursion stack overflow",
            tokens.len()
        )));
    }
    for t in tokens {
        if t.is_empty() || t.contains(char::is_whitespace) {
            return Err(PyValueError::new_err(format!(
                "invalid token {t:?}: tokens must be non-empty and whitespace-free"
            )));
        }
        if crate::utils::reserved_numeric_spelling(t) {
            return Err(PyValueError::new_err(format!(
                "invalid token {t:?}: reserved numeric spelling -- a value to Python \
                 (float()/literal syntax) or a malformed numeral, but not a simplipy numeric \
                 literal, so the engine would apply symbol algebra to a value-bearing token. \
                 Use the canonical spelling instead: decimal/exponent literals ('5', \
                 '0.5', '1e-05'), exact fractions of integers ('1/3'), the reciprocal of a \
                 decimal ('1/1.01'), or the non-finite tokens \
                 'float(\"inf\")', 'float(\"-inf\")', 'float(\"nan\")'."
            )));
        }
    }
    Ok(())
}

/// THE NESTING LIMITS (`nesting`): an expression nested deeper than a limit allows is refused
/// with one `ValueError` naming the measure over its limit, before anything walks its tree.
fn ensure_nesting(tokens: &[String], ops: &operators::Operators) -> PyResult<()> {
    match nesting::nesting_refusal(tokens, ops) {
        Some(message) => Err(PyValueError::new_err(message)),
        None => Ok(()),
    }
}

/// THE CLOSURE OF `simplify` AND `prettify`: does every entry read `measured`, the tokens of an
/// answer (at most [`MAX_TOKENS`], within both nesting limits)? Where not, the call's status notes
/// it ([`ac::rules::CAP_NESTING`]) and the entry answers `None`: the caller answers the input as
/// it was written, which every entry read. An answer can pass a limit its input kept within: like
/// terms collected at the deepest leaf (`x1 + x1 + x2` is `2*x1 + x2`), or a factor taken out.
fn within_the_limits(inner: &engine::Engine, measured: &[String]) -> bool {
    noted(
        measured.len() <= MAX_TOKENS
            && nesting::nesting_refusal(measured, inner.operators_ref()).is_none(),
    )
}

/// [`within_the_limits`] for an answer written as infix text: does every entry read it within
/// the limits (`convert::text_within_the_limits`, exact, read only where the text is longer than
/// its length proves)? The text reads as its own tree, which can be deeper than the tokens of the
/// same state: `5*x1/21` puts a `/` over the whole product, and the reader nests `a*b*c` to the
/// left.
fn text_within_the_limits(inner: &engine::Engine, text: &str) -> bool {
    noted(convert::text_within_the_limits(text, inner.operators_ref()))
}

/// `within`, the call's status noting the nesting cap where it is false.
fn noted(within: bool) -> bool {
    if !within {
        crate::ac::rules::note_cap(crate::ac::rules::CAP_NESTING);
    }
    within
}

fn ensure_well_formed(inner: &engine::Engine, tokens: &[String]) -> PyResult<()> {
    ensure_tokens_are_tokens(tokens)?; // alphabet + the MAX_TOKENS recursion cap
    if !tokens.is_empty() && !inner.is_valid(tokens) {
        return Err(PyValueError::new_err(
            "invalid or malformed prefix expression",
        ));
    }
    Ok(())
}

mod ac;
mod battery;
mod counters;

mod convert;
mod defined;
pub mod engine;
mod env_switches;
mod eval;
mod fit;
mod forms;
mod ground;
mod hiprec;
mod interval;
mod meter;
mod named_steps;
mod nesting;
mod numeric;
mod operators;
mod rules;
mod table;
mod tokens;
mod utils;
mod worker;

// The curated rlib surface (Cargo.toml: integration tests / examples link the core directly):
// the engine handle plus the types its pub methods take/return from otherwise-private modules.
pub use convert::Power;
pub use engine::Engine;
/// The 0.15 operators' float64 kernels (scalar functions and element-wise maps), a plain
/// Rust API that the `_core` entries `kernel_unary`/`kernel_binary` wrap.
pub use numeric::kernels;
pub use worker::CandidateLibrary;

/// Test-suite thinning guard: when `SIMPLIPY_TEST_REQUIRE_ASSETS` is set (any value), an
/// asset-gated test that would silently skip must PANIC instead. Roughly half the Rust suite
/// is gated on the acj-4 asset; without this mode a fresh machine (or a CI job whose asset
/// staging broke) reports every one of those tests green while running none of them --
/// `cargo test` has no skip verdict, so the only honest failure mode is a loud one. CI sets
/// the variable right after staging the asset; local verification runs should do the same.
#[cfg(test)]
pub(crate) fn assets_required() -> bool {
    std::env::var_os("SIMPLIPY_TEST_REQUIRE_ASSETS").is_some()
}

/// Test helper: load the `acj-4` engine (the GENERATION-2 test universe: the clean
/// 23-operator vocabulary the engine actually serves), or `None` if the HF asset is not staged
/// in the local cache (e.g. a CI job or fresh checkout that did not download it). The
/// asset-dependent tests early-return on `None` (skip) rather than panic; under
/// `SIMPLIPY_TEST_REQUIRE_ASSETS` the skip path panics instead (see [`assets_required`]).
///
/// HISTORY: this used to load the legacy `dev_7-3`
/// asset, which made the RETIRED hyper-operator vocabulary the universe every rust test ran in
/// -- exactly why the binary-vocabulary certificate holes (division towers) stayed
/// invisible to the suite. Tests that legitimately need a legacy TABLE (the conversion layer's
/// input language) use the in-repo fixture instead (`ac::convert::tests`), never a cached asset.
#[cfg(test)]
pub(crate) fn test_engine() -> Option<Engine> {
    let skip = |why: &str| {
        assert!(
            !assets_required(),
            "SIMPLIPY_TEST_REQUIRE_ASSETS is set but {why}"
        );
        eprintln!("SKIP: {why}");
    };
    let Ok(home) = std::env::var("HOME") else {
        skip("HOME is unset, so the acj-4 asset cache cannot be located");
        return None;
    };
    let cfg = format!("{home}/.cache/simplipy/engines/acj-4/config.yaml");
    if !std::path::Path::new(&cfg).exists() {
        skip("acj-4 HF asset not staged in ~/.cache/simplipy");
        return None;
    }
    let rules = format!("{home}/.cache/simplipy/engines/acj-4/rules.json");
    // acj-4 is a pre-0.15 mine, so every file is read in the legacy canon, as the python
    // loader reads it (`SimpliPyEngine.from_config`, the sidecar records no mode).
    let legacy = ac::rules::RuleCanon::Legacy;
    let mut e = Engine::from_strs_read_in(
        &std::fs::read_to_string(&cfg).expect("config reads"),
        &std::fs::read_to_string(&rules).expect("rules read"),
        legacy,
    )
    .expect("engine loads");
    // Each mode serves ITS OWN complete file (the python loader reads the config's
    // `rules_permissive:` key; the rust core is handed resolved content). Loading only
    // rules.json here would run permissive tests against the default set -- the mode's own
    // rules (e.g. permissive's `/ $0 $0 -> 1`) would silently not be served. Pre-rename artifacts (acj-4 among them) ship the permissive
    // file under its published name; a re-mined cell ships the new one.
    let text = ["rules_permissive.json", "rules_corpus.json"]
        .iter()
        .find_map(|file| {
            std::fs::read_to_string(format!("{home}/.cache/simplipy/engines/acj-4/{file}")).ok()
        })
        .expect("acj-4 ships a permissive file");
    let raw: Vec<(Vec<String>, Vec<String>)> =
        serde_json::from_str(&text).expect("permissive rules file parses");
    e.set_mode_rules_read_in(engine::RuleMode::Permissive, Some(raw), legacy);
    Some(e)
}

/// Test helper: the LEGACY-VOCABULARY table (the dev_7-3 operator set, in-repo fixture,
/// no rules, no asset). The retired hyper-operator spellings are a supported INPUT
/// language for tables that declare them; the conversion-layer tests exercise exactly
/// that and run here. Always available (no skip): the fixture ships with the repo.
#[cfg(test)]
pub(crate) fn legacy_sugar_engine() -> Engine {
    let cfg = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/legacy_vocab_config.yaml"
    );
    let yaml = std::fs::read_to_string(cfg).expect("legacy fixture present in-repo");
    Engine::from_strs(&yaml, "[]").expect("legacy fixture engine builds")
}

/// Opaque, compiled engine handle held on the Python side. Construction (parse config.yaml +
/// rules.json, intern the token table, translate every set the core holds) happens ONCE;
/// `simplify` is the hot path.
///
/// `frozen`: every method takes `&self`, so pyo3 keeps no borrow flag and no call can
/// fail with "Already borrowed". The one mutation, installing a rule set
/// ([`PyEngine::set_mode_rules`]), extends the append-only token table and therefore needs
/// the engine exclusively; the `RwLock` grants that by blocking. Every other call holds a
/// read guard for its duration, and a waiting push blocks new readers (std's `RwLock` on
/// Linux prefers writers), so a push lands once the calls in flight return.
#[pyclass(name = "Engine", module = "simplipy._core", frozen)]
struct PyEngine {
    engine: std::sync::RwLock<engine::Engine>,
    /// A digest of the rules AS PUSHED (from_strs' initial set or the last
    /// `set_rules`), echoed back through [`PyEngine::rules_in_sync`] so the Python
    /// shim's `__getstate__` can refuse to pickle an engine whose rule list and
    /// compiled core have silently diverged. The digest is over the PUSHED
    /// representation (the raw (lhs, rhs) token lists), deliberately not the core's
    /// translated/registry-filtered internal set -- the question is "does the recipe
    /// match what was pushed", not "what did the core keep". Written under the engine's
    /// write lock, together with the push it describes.
    pushed_rules_digest: std::sync::atomic::AtomicU64,
}

impl PyEngine {
    /// Shared access to the engine for one call. A read guard never leaves the engine half
    /// written, and a push replaces each field whole, so a poisoned lock is read through
    /// rather than refused.
    ///
    /// A guard that lives across `py.detach` must be taken INSIDE the detached closure, so
    /// it is released before the thread waits for the GIL again. Taken outside, a reader
    /// could hold the guard while waiting for the GIL, held by a thread queued behind a
    /// waiting push: a deadlock.
    /// The token grammar and the length cap (`ensure_tokens_are_tokens`), then the nesting
    /// limits under this engine's operator table (`ensure_nesting`). The read guard is taken
    /// inside the detached closure, as [`PyEngine::inner`] requires.
    fn ensure_tokens(&self, py: Python<'_>, tokens: &[String]) -> PyResult<()> {
        ensure_tokens_are_tokens(tokens)?;
        py.detach(|| ensure_nesting(tokens, self.inner().operators_ref()))
    }

    fn inner(&self) -> std::sync::RwLockReadGuard<'_, engine::Engine> {
        self.engine
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Translate every rule set `engine` holds, now: the default set and each mode's own set
/// (a mode with no set of its own serves the default one). The core translates what it
/// holds when it receives it, at construction and at every push, so no `simplify` call
/// pays for a translation and the only deferred work is the Python shim's `modes=`
/// selection, which decides which sets are pushed at all.
fn translate_held_sets(engine: &engine::Engine) {
    for mode in [engine::RuleMode::Strict, engine::RuleMode::Permissive] {
        engine.ac_rules_for(mode);
    }
}

/// Deterministic digest of a pushed rule list (std SipHash with fixed keys --
/// `DefaultHasher::new()` -- stable across processes of one build; both storers and
/// the checker share this one function, so representation drift is impossible).
/// One SERVED rule as the FFI hands it out: `(lhs, rhs, artifact index)`.
type ServedRule = (Vec<String>, Vec<String>, usize);

fn pushed_rules_digest(rules: &[(Vec<String>, Vec<String>)]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    rules.hash(&mut h);
    h.finish()
}

/// OFFLINE miner: a resident candidate library (built once per mine), passed back to
/// `find_rule_lib`. Opaque handle; all compute is Rust.
#[pyclass(name = "CandidateLibrary", module = "simplipy._core")]
struct PyCandidateLibrary {
    inner: worker::CandidateLibrary,
    /// The mode the library's mu tiers and classes were priced in.
    mode: engine::RuleMode,
}

#[pymethods]
impl PyCandidateLibrary {
    /// Candidates kept in the library (post fold-filter).
    #[getter]
    fn n_candidates(&self) -> usize {
        self.inner.n_candidates()
    }

    /// Variable-free candidates dropped by the fold-filter (0 when the filter is off or inert).
    #[getter]
    fn n_filtered(&self) -> usize {
        self.inner.n_filtered()
    }
}

#[pymethods]
impl PyEngine {
    /// Build from in-memory config YAML + rules JSON text: the shim's direct
    /// `SimpliPyEngine(operators=..., rules=...)` construction serializes its state and
    /// attaches a core here, filesystem-free (there is no pure-Python fallback).
    /// `canon` is the canon the rules were certified in (`parse_rule_canon`); `None` is the
    /// default mode's own.
    #[staticmethod]
    #[pyo3(signature = (config_yaml, rules_json, canon=None))]
    fn from_strs(
        py: Python<'_>,
        config_yaml: &str,
        rules_json: &str,
        canon: Option<&str>,
    ) -> PyResult<Self> {
        let canon = parse_rule_canon(canon, engine::RuleMode::Strict)?;
        // threatmodel-3: parse and CAP the rules BEFORE the engine build -- rule
        // compile walks each side recursively, and this was the one token-taking
        // FFI entry the depth cap never reached: a ~1e5-deep chain in a hostile or
        // corrupt rules.json aborted the whole process (SIGSEGV, not a Python
        // exception) at plain `load()`. Same cap, same choke-point doctrine.
        let rules: Vec<(Vec<String>, Vec<String>)> = serde_json::from_str(rules_json)
            .map_err(|e| PyValueError::new_err(format!("rules JSON: {e}")))?;
        for (lhs, rhs) in &rules {
            ensure_tokens_are_tokens(lhs)?;
            ensure_tokens_are_tokens(rhs)?;
        }
        let inner = engine::Engine::from_strs_read_in(config_yaml, rules_json, canon)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        py.detach(|| translate_held_sets(&inner));
        // Digest the initial rules exactly as `set_rules` digests later pushes --
        // the same (lhs, rhs) list representation the shim serialized into the JSON.
        Ok(Self {
            engine: std::sync::RwLock::new(inner),
            pushed_rules_digest: std::sync::atomic::AtomicU64::new(pushed_rules_digest(&rules)),
        })
    }

    /// Simplify `tokens` in the rule mode `rule_mode`: `"default"` (the strict set, `Mode.strict`)
    /// or `"permissive"`. Each mode serves ONE DISTINCT, COMPLETE set, and every mode runs one
    /// walk: its chain, then the search.
    ///
    /// The empty input answers empty; a malformed input raises `ValueError`; an answer that
    /// would pass a nesting limit or the token cap is `None` ([`within_the_limits`]). `form` is
    /// the output projection (`"tagged"` or `"explicit"`).
    /// `explore_budget` is the public `effort=`
    /// (see [`explore_budget_of`]: `None`, the default here as in `simplify`, explores until
    /// a round finds nothing). 0 routes to the chain's own entry, byte-identical behaviour.
    #[pyo3(signature = (tokens, max_passes=48, form="tagged", explore_budget=None, *, rule_mode))]
    #[allow(clippy::too_many_arguments)]
    fn ac_simplify_in_mode(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        max_passes: usize,
        form: &str,
        explore_budget: Option<usize>,
        rule_mode: &str,
    ) -> PyResult<Option<Py<PyList>>> {
        ac_simplify_impl(
            self,
            py,
            tokens,
            max_passes,
            parse_rule_mode(rule_mode)?,
            parse_ac_form(form)?,
            explore_budget_of(explore_budget),
        )
    }

    /// `ac_simplify_in_mode` with a SUPPRESSION SET of artifact rule rows: rules at
    /// the given indices of `rule_mode`'s own file -- and the orientation twins minted from
    /// them, which report their source's row -- never fire, so the call answers exactly as an
    /// engine built WITHOUT those rows would (per-rule translation, in-place bucket
    /// filtering; see `PassCtx::suppressed`). The consumer is the promotion refund's
    /// derivability probe, which needs "the engine minus this one rule" tens of
    /// thousands of times per mine and cannot pay a rule-translation rebuild per probe.
    ///
    /// Contracts (empty input, malformed input, forms) are the SAME as
    /// `ac_simplify_in_mode`; an empty `suppressed_rows` is byte-identical to it in the same
    /// `rule_mode`.
    /// `explore_budget` reads as in `ac_simplify_in_mode` ([`explore_budget_of`]).
    #[pyo3(signature = (tokens, max_passes=48, form="tagged", explore_budget=None, suppressed_rows=vec![], *, rule_mode))]
    #[allow(clippy::too_many_arguments)]
    fn ac_simplify_suppressed(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        max_passes: usize,
        form: &str,
        explore_budget: Option<usize>,
        suppressed_rows: Vec<usize>,
        rule_mode: &str,
    ) -> PyResult<Option<Py<PyList>>> {
        let explore_budget = explore_budget_of(explore_budget);
        let mode = parse_rule_mode(rule_mode)?;
        if tokens.is_empty() {
            return Ok(Some(PyList::empty(py).into()));
        }
        let form = parse_ac_form(form)?;
        let suppressed: FxHashSet<usize> = suppressed_rows.into_iter().collect();
        let out = py.detach(|| {
            let inner = self.inner();
            crate::ac::rules::take_caps();
            ensure_ac_well_formed(&inner, &tokens)?;
            let out = inner
                .ac_simplify_proj_suppressed(
                    &tokens,
                    max_passes,
                    form,
                    explore_budget,
                    &suppressed,
                    mode,
                )
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))?;
            PyResult::Ok(within_the_limits(&inner, &out).then_some(out))
        })?;
        out.map(|out| Ok(PyList::new(py, out)?.into())).transpose()
    }

    /// `ac_simplify_in_mode` with the RULE STEPS it took (`Engine::ac_simplify_fires`):
    /// `(answer, [(lhs instance, rhs instance)])`, each fire's rule instance as prefix tokens,
    /// in firing order. Contracts as `ac_simplify_in_mode`.
    #[pyo3(signature = (tokens, max_passes=48, form="explicit", explore_budget=None, *, rule_mode))]
    #[allow(clippy::type_complexity)]
    fn ac_simplify_fires(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        max_passes: usize,
        form: &str,
        explore_budget: Option<usize>,
        rule_mode: &str,
    ) -> PyResult<(Option<Vec<String>>, Vec<(Vec<String>, Vec<String>)>)> {
        let explore_budget = explore_budget_of(explore_budget);
        let mode = parse_rule_mode(rule_mode)?;
        if tokens.is_empty() {
            return Ok((Some(Vec::new()), Vec::new()));
        }
        let form = parse_ac_form(form)?;
        py.detach(|| {
            let inner = self.inner();
            crate::ac::rules::take_caps();
            ensure_ac_well_formed(&inner, &tokens)?;
            let (answer, fires) = inner
                .ac_simplify_fires(&tokens, max_passes, form, explore_budget, mode)
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))?;
            Ok((within_the_limits(&inner, &answer).then_some(answer), fires))
        })
    }

    /// `ac_simplify_fires` with the FOLDS of the call (`Engine::ac_simplify_trace`):
    /// `(answer, [(lhs, rhs)], [(op, [operand], written)])`, each fold the ground rule
    /// `op(operands) -> written` as prefix tokens (`op` is `*`, `+`, `literal` or `ground`), in
    /// the order made. Contracts as `ac_simplify_in_mode`.
    #[pyo3(signature = (tokens, max_passes=48, form="explicit", explore_budget=None, *, rule_mode))]
    #[allow(clippy::type_complexity)]
    fn ac_simplify_trace(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        max_passes: usize,
        form: &str,
        explore_budget: Option<usize>,
        rule_mode: &str,
    ) -> PyResult<(
        Option<Vec<String>>,
        Vec<(Vec<String>, Vec<String>)>,
        Vec<(String, Vec<Vec<String>>, Vec<String>)>,
    )> {
        let explore_budget = explore_budget_of(explore_budget);
        let mode = parse_rule_mode(rule_mode)?;
        if tokens.is_empty() {
            return Ok((Some(Vec::new()), Vec::new(), Vec::new()));
        }
        let form = parse_ac_form(form)?;
        py.detach(|| {
            let inner = self.inner();
            crate::ac::rules::take_caps();
            ensure_ac_well_formed(&inner, &tokens)?;
            let (answer, fires, folds) = inner
                .ac_simplify_trace(&tokens, max_passes, form, explore_budget, mode)
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))?;
            Ok((
                within_the_limits(&inner, &answer).then_some(answer),
                fires,
                folds,
            ))
        })
    }

    /// The search driven directly (a test surface): the deterministic chain runs to its
    /// fixpoint, then the search proposes expansion moves through the same certified
    /// machinery and accepts only endpoints STRICTLY below in the serve ordering
    /// (`ac_ordered_below`'s predicate).
    /// `explore_budget` counts candidate descents; 0 (the default here) never enters the
    /// search, so this entry is then byte-identical to `ac_simplify_in_mode` with
    /// `explore_budget=0`. The public `effort=` rides `ac_simplify_in_mode`'s
    /// `explore_budget` instead. Contracts (empty input, malformed input, forms) exactly as
    /// `ac_simplify_in_mode`.
    #[pyo3(signature = (tokens, max_passes=48, form="tagged", explore_budget=0, *, rule_mode))]
    fn ac_simplify_explore(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        max_passes: usize,
        form: &str,
        explore_budget: usize,
        rule_mode: &str,
    ) -> PyResult<Option<Py<PyList>>> {
        let form = parse_ac_form(form)?;
        let mode = parse_rule_mode(rule_mode)?;
        if tokens.is_empty() {
            return Ok(Some(PyList::empty(py).into()));
        }
        let out = py.detach(|| {
            let inner = self.inner();
            crate::ac::rules::take_caps();
            ensure_ac_well_formed(&inner, &tokens)?;
            let out = inner
                .ac_explore_proj(&tokens, max_passes, mode, form, explore_budget)
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))?;
            PyResult::Ok(within_the_limits(&inner, &out).then_some(out))
        })?;
        out.map(|out| Ok(PyList::new(py, out)?.into())).transpose()
    }

    /// `ac_simplify_in_mode`'s answer as pretty infix text (see `ac_simplify_in_mode`, whose
    /// `explore_budget` this reads the same way).
    #[pyo3(signature = (tokens, max_passes=48, explore_budget=None, *, rule_mode))]
    fn ac_simplify_infix_in_mode(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        max_passes: usize,
        explore_budget: Option<usize>,
        rule_mode: &str,
    ) -> PyResult<Option<String>> {
        ac_simplify_infix_impl(
            self,
            py,
            tokens,
            max_passes,
            parse_rule_mode(rule_mode)?,
            explore_budget_of(explore_budget),
        )
    }

    /// The serve ordering in `rule_mode`: both sides read in the mode's serving context,
    /// certificates on, as the rewrite pass orders a rule's firing.
    #[pyo3(signature = (a, b, *, rule_mode))]
    fn ac_ordered_below_in(
        &self,
        py: Python<'_>,
        a: Vec<String>,
        b: Vec<String>,
        rule_mode: &str,
    ) -> PyResult<bool> {
        self.ensure_tokens(py, &a)?;
        self.ensure_tokens(py, &b)?;
        let mode = parse_rule_mode(rule_mode)?;
        py.detach(|| self.inner().ac_ordered_below_in(&a, &b, mode))
            .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))
    }

    /// Census of the nodes `mu` CHARGES, over the bare canonical forms of a batch.
    /// The unit any symbol-cost table must be derived over -- serialized tokens are not it.
    fn ac_node_census(
        &self,
        py: Python<'_>,
        exprs: Vec<Vec<String>>,
    ) -> PyResult<std::collections::HashMap<String, u64>> {
        py.detach(|| {
            let inner = self.inner();
            for e in &exprs {
                ensure_nesting(e, inner.operators_ref())?;
            }
            Ok(inner.ac_node_census(&exprs))
        })
    }

    /// THE DEDUP KEY (internal): the BARE-CONTEXT canonical serialization of each
    /// expression -- exactly the internal form the rule loader (`AcRules::translate`)
    /// builds for a rule side, in the engine's native tagged projection. Batched: a
    /// ruleset is keyed side-by-side and one shared context serves the whole list.
    /// `None` for an unparseable side, so the caller can fall back to the spelling
    /// instead of failing a whole ruleset on one malformed entry.
    ///
    /// NOT interchangeable with `to_prefix`/`to_tagged`: those run the rewrite pass under
    /// the LOADED RULESET, which can turn a rule's left side into its own right side
    /// (`* (-1) asin _0` into `asin neg _0` under a set holding that rule). See
    /// `Engine::ac_canonical_key`.
    ///
    /// `canon` is the canon the keyed rules were certified in (`set_mode_rules`'s); `None` is
    /// `rule_mode`'s own.
    #[pyo3(signature = (exprs, *, rule_mode, canon=None))]
    fn ac_canonical_keys(
        &self,
        py: Python<'_>,
        exprs: Vec<Vec<String>>,
        rule_mode: &str,
        canon: Option<&str>,
    ) -> PyResult<Vec<Option<Vec<String>>>> {
        for e in &exprs {
            self.ensure_tokens(py, e)?;
        }
        let mode = parse_rule_mode(rule_mode)?;
        let canon = parse_rule_canon(canon, mode)?;
        Ok(py.detach(|| self.inner().ac_canonical_keys(&exprs, canon)))
    }

    /// Masking's collection of degrees of freedom for named constants
    /// (`Engine::ac_collect_parameters`): each ground part holding a named constant used more
    /// than once and a fitted constant used nowhere else becomes one `<constant>`. The tokens
    /// come back in `form`, or as given where no part is collected.
    #[pyo3(signature = (tokens, form="explicit"))]
    fn collect_parameters(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        form: &str,
    ) -> PyResult<Vec<String>> {
        let form = parse_ac_form(form)?;
        py.detach(|| {
            let inner = self.inner();
            ensure_ac_well_formed(&inner, &tokens)?;
            inner
                .ac_collect_parameters(&tokens, form)
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))
        })
    }

    /// OFFLINE miner: the MARK a mine of `rule_mode` sets for `source` -- the mode's serve
    /// answer (`simplify(source, mode, effort=UNBOUNDED)`, with the
    /// mode's rules installed) in the explicit projection (`Engine::mine_mark`).
    #[pyo3(signature = (source, *, rule_mode))]
    fn mine_mark(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        rule_mode: &str,
    ) -> PyResult<Vec<String>> {
        self.ensure_tokens(py, &source)?;
        let mode = parse_rule_mode(rule_mode)?;
        py.detach(|| self.inner().mine_mark(&source, mode))
            .map(|m| m.tokens().to_vec())
            .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))
    }

    /// OFFLINE miner: the CLASS of a candidate target in `rule_mode` and the candidate as the
    /// library writes it: each ground part written as the engine reads it, and the canonical
    /// key of the result (`Engine::candidate_class`). `None` where it has no key.
    #[pyo3(signature = (candidate, *, rule_mode))]
    fn mine_candidate_class(
        &self,
        py: Python<'_>,
        candidate: Vec<String>,
        rule_mode: &str,
    ) -> PyResult<Option<(Vec<String>, Vec<String>)>> {
        self.ensure_tokens(py, &candidate)?;
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py.detach(|| self.inner().candidate_class(&candidate, mode)))
    }

    /// OFFLINE miner: one length's SOURCES in `rule_mode` -- each enumerated spelling's
    /// canonical projection as the mode reads it, one per class, atomic ones dropped
    /// (`Engine::mine_sources`).
    #[pyo3(signature = (enumerated, *, rule_mode))]
    fn mine_sources(
        &self,
        py: Python<'_>,
        enumerated: Vec<Vec<String>>,
        rule_mode: &str,
    ) -> PyResult<Vec<Vec<String>>> {
        for e in &enumerated {
            self.ensure_tokens(py, e)?;
        }
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py.detach(|| self.inner().mine_sources(&enumerated, mode)))
    }

    /// The rules `rule_mode` would serve from `rules` without installing them: the load
    /// path in that mode's reading, as `(lhs, rhs, source_index)` in the explicit
    /// projection (orientation twins included, refused rules absent).
    #[pyo3(signature = (rules, *, rule_mode))]
    fn ac_translate_preview(
        &self,
        py: Python<'_>,
        rules: Vec<(Vec<String>, Vec<String>)>,
        rule_mode: &str,
    ) -> PyResult<Vec<ServedRule>> {
        for (l, r) in &rules {
            self.ensure_tokens(py, l)?;
            self.ensure_tokens(py, r)?;
        }
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py.detach(|| self.inner().ac_translate_preview(&rules, mode)))
    }

    /// Does the rule `lhs -> rhs` state something the engine performs itself, read in
    /// `rule_mode`? `"canon"` (one canonical state), `"engine-owned-law"` (the load gate's
    /// predicate), or None. The miner refuses to mint the law by this same function.
    #[pyo3(signature = (lhs, rhs, *, rule_mode))]
    fn law_instance(
        &self,
        py: Python<'_>,
        lhs: Vec<String>,
        rhs: Vec<String>,
        rule_mode: &str,
    ) -> PyResult<Option<String>> {
        self.ensure_tokens(py, &lhs)?;
        self.ensure_tokens(py, &rhs)?;
        let mode = parse_rule_mode(rule_mode)?;
        py.detach(|| self.inner().law_instance(&lhs, &rhs, mode))
            .map(|v| v.map(str::to_string))
            .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))
    }

    /// `prettify`: the DISPLAY of an expression's canonical state under the digit budget
    /// `digits`, as infix text (`form="infix"`) or tokens (`"explicit"`, `"tagged"`), a float
    /// shown with `precision` significant digits (`None`: the shortest decimal of its float64),
    /// its numbers read in the f64 number domain, written so that the display keeps the
    /// structure. Display only: it applies no rules, and nothing in the engine calls this or
    /// reads what it returns. `check_structure` answers `(display, kept)`: whether the display
    /// reads back to the shape of the state after the display's folds. A display that would pass
    /// a nesting limit or the token cap is `None` ([`within_the_limits`]). `keep_grouping` writes
    /// every sum and product with the grouping of the explicit token form. `rule_mode` is the mode
    /// whose constructors read the expression: a permissive answer read in `"permissive"` keeps the
    /// groups of its shared numbers.
    #[pyo3(signature = (tokens, digits=3, form="infix", precision=None, *, check_structure=false, keep_grouping=false, rule_mode))]
    #[allow(clippy::too_many_arguments)]
    fn prettify(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        digits: usize,
        form: &str,
        precision: Option<usize>,
        check_structure: bool,
        keep_grouping: bool,
        rule_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let mode = parse_rule_mode(rule_mode)?;
        let form = engine::PrettyForm::parse(form).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown form {form:?}: expected 'infix', 'explicit' or 'tagged'"
            ))
        })?;
        if digits == 0 {
            return Err(PyValueError::new_err("digits must be at least 1"));
        }
        if precision == Some(0) {
            return Err(PyValueError::new_err("precision must be at least 1"));
        }
        let (out, kept) = py.detach(|| {
            let inner = self.inner();
            ensure_ac_well_formed(&inner, &tokens)?;
            inner
                .ac_prettify_structure(
                    &tokens,
                    engine::PrettyOptions {
                        digits,
                        precision,
                        form,
                        keep_grouping,
                        mode,
                    },
                    check_structure,
                )
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))
                .map(|(out, kept)| {
                    // What every entry reads: the tokens, or the text as the infix reader reads it
                    // (which refuses text past a limit before converting it).
                    let read = match &out {
                        engine::Pretty::Tokens(t) => within_the_limits(&inner, t),
                        engine::Pretty::Text(s) => text_within_the_limits(&inner, s),
                    };
                    (read.then_some(out), kept)
                })
        })?;
        let shown = match out {
            Some(engine::Pretty::Text(s)) => pyo3::types::PyString::new(py, &s).into_any().unbind(),
            Some(engine::Pretty::Tokens(t)) => PyList::new(py, t)?.into_any().unbind(),
            None => py.None(),
        };
        if !check_structure {
            return Ok(shown);
        }
        Ok((shown, kept).into_pyobject(py)?.into_any().unbind())
    }

    /// `number_form`: the form the display writes the number `tokens` read as, on its own at
    /// `place` (`"coefficient"`, `"alone"` or `"exponent"`) under the digit budget `digits`:
    /// `"exact"`, `"pi"`, `"sum"` or `"float"`, read in `rule_mode` as the display reads its
    /// input; `None` where the tokens read as no number.
    #[pyo3(signature = (tokens, digits=3, place="coefficient", *, rule_mode))]
    fn number_form(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        digits: usize,
        place: &str,
        rule_mode: &str,
    ) -> PyResult<Option<&'static str>> {
        let mode = parse_rule_mode(rule_mode)?;
        let place = match place {
            "coefficient" => ac::convert::NumberPlace::Coefficient { plain: true },
            "alone" => ac::convert::NumberPlace::Alone,
            "exponent" => ac::convert::NumberPlace::Exponent,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown place {place:?}: expected 'coefficient', 'alone' or 'exponent'"
                )))
            }
        };
        if digits == 0 {
            return Err(PyValueError::new_err("digits must be at least 1"));
        }
        let form = py.detach(|| {
            let inner = self.inner();
            ensure_ac_well_formed(&inner, &tokens)?;
            inner
                .ac_number_form(&tokens, digits, place, mode)
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))
        })?;
        Ok(form.map(|f| f.name()))
    }

    /// Bare-canon complexity: the measure `mu` (in milli-bits) of `tokens` read in the
    /// certificate-free context. `canon` selects the reading as in `ac_complexity_certified`.
    #[pyo3(signature = (tokens, canon="default", *, rule_mode))]
    fn ac_complexity(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        canon: &str,
        rule_mode: &str,
    ) -> PyResult<u64> {
        let mode = parse_rule_mode(rule_mode)?;
        let canon_mode = parse_canon_mode(canon, mode)?;
        py.detach(|| {
            let inner = self.inner();
            ensure_ac_well_formed(&inner, &tokens)?;
            inner
                .ac_complexity(&tokens, mode, canon_mode)
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))
        })
    }

    /// Certified-canon complexity (the serve ordering's own pricing; see
    /// `engine::ac::ac_complexity_certified`): `mu(simplify(e)) <= mu(e)` is a
    /// theorem under this pricing, unlike the bare `ac_complexity`. `canon="mode"` routes
    /// the canon through `rule_mode` itself (each mode's own measure, what `complexity()`
    /// prices); `canon="default"` pins it to f64's canon (the mode's parse is kept), the
    /// cross-mode yardstick of `simplipy.mining.cross_mode_complexity`.
    #[pyo3(signature = (tokens, canon="default", *, rule_mode))]
    fn ac_complexity_certified(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        canon: &str,
        rule_mode: &str,
    ) -> PyResult<u64> {
        let mode = parse_rule_mode(rule_mode)?;
        let canon_mode = parse_canon_mode(canon, mode)?;
        py.detach(|| {
            let inner = self.inner();
            ensure_ac_well_formed(&inner, &tokens)?;
            inner
                .ac_complexity_certified(&tokens, mode, canon_mode)
                .ok_or_else(|| PyValueError::new_err("invalid or malformed prefix expression"))
        })
    }

    /// The four translation counts of `rule_mode`'s served set (`"default"` /
    /// `"permissive"`): `(kept, subsumed by arithmetic, dropped, orientation twins)`, where
    /// `kept` is the serving rule count including the minted twins. Forces the named mode's
    /// lazy translation, and only that one.
    #[pyo3(signature = (*, rule_mode))]
    fn ac_rules_info_in_mode(
        &self,
        py: Python<'_>,
        rule_mode: &str,
    ) -> PyResult<(usize, usize, usize, usize)> {
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py.detach(|| self.inner().ac_rules_info_in_mode(mode)))
    }

    /// The rules `rule_mode` actually fires, with `source` indexing THAT MODE'S OWN file.
    /// The judge surface for the mode files.
    #[pyo3(signature = (*, rule_mode))]
    fn ac_served_rules_in_mode(
        &self,
        py: Python<'_>,
        rule_mode: &str,
    ) -> PyResult<Vec<ServedRule>> {
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py.detach(|| self.inner().ac_served_rules_in_mode(mode)))
    }

    /// How many rules this mode's OWN file was loaded with, BEFORE translation -- `None`
    /// when the mode HAS no file of its own and therefore serves the default set.
    ///
    /// `None` vs `Some(0)` is the load-side statement the whole design rests on: "this
    /// mode names no set" vs "this mode names an EMPTY set and serves nothing". Builds no
    /// index -- it is a count of raw loaded pairs.
    #[pyo3(signature = (*, rule_mode))]
    fn mode_rules_len(&self, py: Python<'_>, rule_mode: &str) -> PyResult<Option<usize>> {
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py.detach(|| self.inner().mode_rules_len(mode)))
    }

    /// The canon `rule_mode`'s set is read in (the one it was certified in): `"legacy"` or a
    /// rule mode's name. A mode with no set of its own reports the default set's.
    #[pyo3(signature = (*, rule_mode))]
    fn mode_rules_canon(&self, py: Python<'_>, rule_mode: &str) -> PyResult<&'static str> {
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py.detach(|| self.inner().mode_rules_canon(mode).name()))
    }

    /// The licence registry's load check: rules refused at AC load by the
    /// pole entry (a defined extended-real value changed at a constructed exceptional
    /// point). 0 for every artifact the mint-side registry produced; nonzero means a
    /// stale or foreign artifact carried a violation past its own mine. Forces the
    /// lazy translation.
    fn ac_registry_dropped(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(py.detach(|| self.inner().ac_registry_dropped()))
    }

    /// The per-reason rule-drop census of `rule_mode`'s set as a dict -- what happened to
    /// every non-kept rule of the loaded asset, by reason name.
    #[pyo3(signature = (*, rule_mode))]
    fn ac_rules_drop_census(
        &self,
        py: Python<'_>,
        rule_mode: &str,
    ) -> PyResult<std::collections::HashMap<String, usize>> {
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py
            .detach(|| self.inner().ac_rules_drop_census(mode))
            .into_iter()
            .collect())
    }

    /// The SHADOW CENSUS: every translate-time skip caused by CROSS-RULE state, as
    /// `(victim_row, owner_row, owner_was_twin, kind)` tuples -- `kind` is `"twin-shadow"`
    /// (the victim's orientation twin skipped because the owner already carries the
    /// identical rewrite). Removing an OWNER row from the artifact resurrects its victims'
    /// entries, which is exactly what fire-site suppression (`ac_simplify_suppressed`)
    /// cannot reproduce -- a consumer that needs "the engine without rule i" consults
    /// this census to learn for which rows suppression alone is not a rebuild. Forces
    /// the lazy translation.
    #[pyo3(signature = (*, rule_mode))]
    fn ac_shadow_census(
        &self,
        py: Python<'_>,
        rule_mode: &str,
    ) -> PyResult<Vec<(usize, usize, bool, String)>> {
        let mode = parse_rule_mode(rule_mode)?;
        Ok(py.detach(|| self.inner().ac_shadow_census(mode)))
    }

    /// THE LOAD'S VERDICT on one rule read in `rule_mode` (`Engine::load_refusal`): the
    /// refusing gate's name, or None when the load serves the rule. `canon` is the canon the
    /// rule is read in (`parse_rule_canon`; `None` is the mode's own), as the load reads a file
    /// in the canon it was certified in.
    #[pyo3(signature = (lhs, rhs, *, rule_mode, canon=None))]
    fn load_refusal(
        &self,
        py: Python<'_>,
        lhs: Vec<String>,
        rhs: Vec<String>,
        rule_mode: &str,
        canon: Option<&str>,
    ) -> PyResult<Option<String>> {
        self.ensure_tokens(py, &lhs)?;
        self.ensure_tokens(py, &rhs)?;
        let mode = parse_rule_mode(rule_mode)?;
        let canon = parse_rule_canon(canon, mode)?;
        Ok(py.detach(|| self.inner().load_refusal(&lhs, &rhs, mode, canon)))
    }

    /// THE SLOW-OPERATOR POLICY for one rule (`engine::refusals::slow_operator`): the first
    /// operator its right side brings in that the config declares slow and of whose family its
    /// left side holds no operator, or None.
    fn slow_operator(
        &self,
        py: Python<'_>,
        lhs: Vec<String>,
        rhs: Vec<String>,
    ) -> PyResult<Option<String>> {
        self.ensure_tokens(py, &lhs)?;
        self.ensure_tokens(py, &rhs)?;
        Ok(
            engine::refusals::slow_operator(&lhs, &rhs, self.inner().operators_ref())
                .map(str::to_string),
        )
    }

    /// The licence registry for one would-be rule, as a PROBE: the mint channels
    /// consult the registry through the miner's one acceptance (`judge_hint` for a hint),
    /// never through this entry. Returns the refusal
    /// name (`"const_introduction"` / `"special_absorption"` / `"pole_class_change"`)
    /// or None. `mark` is the engine's endpoint for the source (the special count is
    /// taken on the max of both sides, so it is independent of the spelling); wildcard-shaped
    /// tokens (`_i`/`!i`/`?i`) in the patterns are treated as variables alongside
    /// `var_names`.
    fn registry_mint_refusal(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        mark: Vec<String>,
        target: Vec<String>,
        var_names: Vec<String>,
    ) -> PyResult<Option<String>> {
        py.detach(|| {
            let inner = self.inner();
            for side in [&source, &mark, &target] {
                ensure_nesting(side, inner.operators_ref())?;
            }
            let mut vars = var_names;
            for t in source.iter().chain(target.iter()) {
                let wild = t.len() >= 2
                    && (t.starts_with('_') || t.starts_with('!') || t.starts_with('?'))
                    && t[1..].chars().all(|c| c.is_ascii_digit());
                if wild && !vars.contains(t) {
                    vars.push(t.clone());
                }
            }
            if let Some(r) = engine::refusals::mint_refusals(&source, &mark, &target, &vars) {
                return Ok(Some(r.name().to_string()));
            }
            if inner.mint_pole_refusal(&source, &target, &vars) {
                return Ok(Some(
                    engine::refusals::Refusal::PoleClassChange
                        .name()
                        .to_string(),
                ));
            }
            Ok(None)
        })
    }

    /// The refusal of the rule set `rules` (`"strict"` or `"permissive"`, named `set`) where it
    /// holds a side past a nesting limit (`nesting::rule_set_refusal`), `None` otherwise: the
    /// constructor checks a set with it before it deduplicates the set.
    fn rule_set_refusal(
        &self,
        py: Python<'_>,
        set: &str,
        rules: Vec<(Vec<String>, Vec<String>)>,
    ) -> Option<String> {
        py.detach(|| {
            let sides = rules
                .iter()
                .map(|(lhs, rhs)| (lhs.as_slice(), rhs.as_slice()));
            nesting::rule_set_refusal(set, sides, self.inner().operators_ref())
        })
    }

    /// THE NESTING DEPTHS of a token sequence under this engine's operator table
    /// (`nesting::nesting_depths`): `(explicit, collapsed)`. Measures any sequence, malformed
    /// or too deep included; the limits are checked at the entries.
    fn nesting_depths(&self, py: Python<'_>, tokens: Vec<String>) -> (usize, usize) {
        py.detach(|| {
            let d = nesting::nesting_depths(&tokens, self.inner().operators_ref());
            (d.explicit, d.collapsed)
        })
    }

    /// THE LENGTH GATE on infix text (`convert::text_within_the_limits`): does every entry read
    /// `text` within both nesting limits and the token cap, as the infix reader reads it? The
    /// gate `simplify`'s infix answers and `prettify`'s displays pass; `prettify` asks it of the
    /// infix text its fallback writes from the input.
    fn infix_within_the_limits(&self, py: Python<'_>, text: String) -> bool {
        py.detach(|| convert::text_within_the_limits(&text, self.inner().operators_ref()))
    }

    /// `is_valid`: is the prefix expression syntactically valid?
    /// Part of the drop-in-engine surface; the most-called simplipy method on the per-candidate
    /// inference path.
    fn is_valid(&self, py: Python<'_>, tokens: Vec<String>) -> bool {
        py.detach(|| self.inner().is_valid(&tokens))
    }

    /// `prefix_to_infix`. `power` in {'func','**'} (default 'func');
    /// `realization` toggles realization-name rendering. Raises `ValueError` on a malformed prefix
    /// (mirrors Python). Part of the drop-in-engine surface.
    #[pyo3(signature = (tokens, power="func", realization=false))]
    fn prefix_to_infix(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        power: &str,
        realization: bool,
    ) -> PyResult<String> {
        let power_mode = match power {
            "func" => convert::Power::Func,
            "**" => convert::Power::StarStar,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "power must be 'func' or '**', got {other:?}"
                )))
            }
        };
        self.ensure_tokens(py, &tokens)?;
        py.detach(|| {
            self.inner()
                .prefix_to_infix(&tokens, power_mode, realization)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// `prefix_to_infix` in SINGLE-ASSIGNMENT form (`convert::prefix_to_assignments`): lines
    /// `(name, rendering)` in the order Python evaluates the nested rendering, named `temporary`
    /// and their place in it, and the rendering of the whole; a node whose rendering reaches
    /// `height` levels is a line (2: every operator node). What `as_code` compiles: no line nests
    /// `height` levels, so an expression of any depth the limits admit parses as Python source.
    #[pyo3(signature = (tokens, power="func", realization=false, temporary="_t", height=convert::LINE_HEIGHT))]
    fn prefix_to_assignments(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        power: &str,
        realization: bool,
        temporary: &str,
        height: usize,
    ) -> PyResult<(Vec<(String, String)>, String)> {
        let power_mode = match power {
            "func" => convert::Power::Func,
            "**" => convert::Power::StarStar,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "power must be 'func' or '**', got {other:?}"
                )))
            }
        };
        self.ensure_tokens(py, &tokens)?;
        py.detach(|| {
            convert::prefix_to_assignments(
                &tokens,
                self.inner().operators_ref(),
                power_mode,
                realization,
                temporary,
                height,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// SYNTACTIC prefix -> tagged regrouping (`forms.rs`): the notation half of the
    /// conversion/simplification split. Never consults the ruleset.
    fn to_tagged_syntactic(&self, py: Python<'_>, tokens: Vec<String>) -> PyResult<Py<PyList>> {
        self.ensure_tokens(py, &tokens)?;
        let out = py
            .detach(|| self.inner().to_tagged_syntactic(&tokens))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyList::new(py, out)?.into())
    }

    /// SYNTACTIC tagged -> explicit binary prefix expansion (`forms.rs`).
    fn to_prefix_syntactic(&self, py: Python<'_>, tokens: Vec<String>) -> PyResult<Py<PyList>> {
        self.ensure_tokens(py, &tokens)?;
        let out = py
            .detach(|| self.inner().to_prefix_syntactic(&tokens))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyList::new(py, out)?.into())
    }

    /// THE WRITTEN PRICE of explicit prefix tokens, in milli-bits (`ac::expr::written_complexity`):
    /// the code book applied to the expression exactly as written, no mode, nothing read into a
    /// canonical state. `ValueError` for a tagged sequence, a malformed one, or a head that is
    /// neither an operator nor a defined function of the engine.
    fn written_complexity(&self, py: Python<'_>, tokens: Vec<String>) -> PyResult<u64> {
        self.ensure_tokens(py, &tokens)?;
        py.detach(|| self.inner().written_complexity(&tokens))
            .map_err(PyValueError::new_err)
    }

    /// EXPAND the config's DEFINED FUNCTIONS (`defined.rs`) into their definitions, in either
    /// dialect: what the canonical entries and the evaluators read. The identity on a sequence
    /// with no defined head; a malformed sequence comes back unchanged for its consumer to
    /// refuse.
    fn expand_defined(&self, py: Python<'_>, tokens: Vec<String>) -> PyResult<Py<PyList>> {
        self.ensure_tokens(py, &tokens)?;
        let out = py.detach(|| self.inner().expand_defined(&tokens));
        Ok(PyList::new(py, out)?.into())
    }

    /// Well-formedness in either token dialect; `ValueError` names the malformation.
    fn check_form(&self, py: Python<'_>, tokens: Vec<String>) -> PyResult<()> {
        self.ensure_tokens(py, &tokens)?;
        py.detach(|| self.inner().check_form(&tokens))
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// `infix_to_prefix`. Part of the drop-in-engine surface.
    fn infix_to_prefix(&self, py: Python<'_>, infix_expression: &str) -> PyResult<Py<PyList>> {
        let out = py.detach(|| {
            let inner = self.inner();
            let out = inner
                .infix_to_prefix(infix_expression)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
            ensure_nesting(&out, inner.operators_ref())?;
            Ok::<_, PyErr>(out)
        })?;
        Ok(PyList::new(py, out)?.into())
    }

    /// `convert_expression`. Raises `ValueError` where Python raises
    /// (the exact exception kind differs; failure-parity, not message text).
    fn convert_expression(&self, py: Python<'_>, prefix_expr: Vec<String>) -> PyResult<Py<PyList>> {
        self.ensure_tokens(py, &prefix_expr)?;
        let out = py
            .detach(|| self.inner().convert_expression(&prefix_expr))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyList::new(py, out)?.into())
    }

    /// `parse`. `convert_expression`/`mask_numbers` match the Python
    /// defaults (True/False). Closes the `simplify(str)` + canonicalization path. `strict`
    /// refuses a call of a name no operator declares, naming it (every entry that knows only
    /// declared operators reads this way); the tolerant default is `read_infix`'s reading.
    #[pyo3(signature = (infix_expression, convert_expression=true, mask_numbers=false, strict=false))]
    fn parse(
        &self,
        py: Python<'_>,
        infix_expression: &str,
        convert_expression: bool,
        mask_numbers: bool,
        strict: bool,
    ) -> PyResult<Py<PyList>> {
        let out = py
            .detach(|| {
                self.inner()
                    .parse(infix_expression, convert_expression, mask_numbers, strict)
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyList::new(py, out)?.into())
    }

    /// `operators_to_realizations`.
    fn operators_to_realizations(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
    ) -> PyResult<Py<PyList>> {
        // a token-by-token map, under the nesting limits every entry shares
        let out = py.detach(|| {
            let inner = self.inner();
            ensure_nesting(&tokens, inner.operators_ref())?;
            Ok::<_, PyErr>(inner.operators_to_realizations(&tokens))
        })?;
        Ok(PyList::new(py, out)?.into())
    }

    /// `realizations_to_operators`.
    fn realizations_to_operators(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
    ) -> PyResult<Py<PyList>> {
        // a token-by-token map, under the nesting limits every entry shares
        let out = py.detach(|| {
            let inner = self.inner();
            ensure_nesting(&tokens, inner.operators_ref())?;
            Ok::<_, PyErr>(inner.realizations_to_operators(&tokens))
        })?;
        Ok(PyList::new(py, out)?.into())
    }

    /// Native numeric constant folding. Returns the result token, or `None` if
    /// the subtree cannot be folded (complex result / unparseable leaf / unknown operator) -- matching
    /// Python `_evaluate_constant_subtree`. Validation entry for the differential.
    fn evaluate_constant_subtree(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
    ) -> PyResult<Option<String>> {
        self.ensure_tokens(py, &tokens)?;
        Ok(py.detach(|| self.inner().evaluate_constant_subtree(&tokens)))
    }

    /// The CPython-exact `str(float)` formatter alone (the result-formatting half of numeric folding),
    /// exposed for the float-repr fuzz. Static; does not need engine state.
    /// No caller inside the package: kept for the float-repr differential fuzz, which drives it
    /// through `_core`.
    #[staticmethod]
    fn py_float_repr(x: f64) -> String {
        crate::numeric::py_float_repr(x)
    }

    /// OFFLINE miner kernel: vectorized evaluation of a prefix expression over
    /// `n_rows` rows of row-major `x_flat` (shape `n_rows x len(var_names)`); `<constant>` slots bind
    /// to `params` left-to-right; numeric/special literals fold to their value. Returns the length-
    /// `n_rows` result column. NOT part of the inline (online) surface; replaces the Python
    /// realize->infix->codify->lambda->safe_f residual path inside `find_rule_worker`.
    /// No caller inside the package: kept as an instrument for offline-miner scripts that
    /// drive `_core` directly.
    fn evaluate_batch(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        var_names: Vec<String>,
        x_flat: Vec<f64>,
        n_rows: usize,
        params: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        self.ensure_tokens(py, &tokens)?;
        py.detach(|| {
            self.inner()
                .evaluate_batch(&tokens, &var_names, &x_flat, n_rows, &params)
        })
        .map_err(PyValueError::new_err)
    }

    /// `numpy.allclose(a, b, rtol, atol, equal_nan=True)` -- the miner's accept/reject decision gate.
    /// `b` is the asymmetric reference (second arg), matching the miner's call order. Static.
    /// No caller inside the package: kept as an instrument for offline-miner scripts that
    /// drive `_core` directly.
    #[staticmethod]
    #[pyo3(signature = (a, b, rtol=1e-5, atol=1e-8))]
    fn allclose(a: Vec<f64>, b: Vec<f64>, rtol: f64, atol: f64) -> bool {
        crate::eval::allclose(&a, &b, rtol, atol)
    }

    /// OFFLINE: the `!`-sort certificate -- is the expression DEFINED AND FINITE a.e. over its
    /// variables (within the standalone horizon box)? Fail-closed: every undecided path is
    /// `false`. The same predicate the engine's `!` pattern matching runs behind its cache,
    /// read over the reals as `permissive` reads it (`f64` also reads float64's
    /// constant tails of `tanh` and `atan`). No caller inside the package: kept as a probe of
    /// the certificate layer for scripts that query `_core` directly.
    fn interval_finite_ae(&self, py: Python<'_>, tokens: Vec<String>) -> PyResult<bool> {
        self.ensure_tokens(py, &tokens)?;
        Ok(py.detach(|| crate::interval::finite_ae(&tokens, self.inner().operators_ref(), false)))
    }

    /// OFFLINE: EXACT value-class of an expression by interval analysis (`rust/interval.rs`) --
    /// the deterministic replacement for the sampled pole grid / classify probe. Returns one of
    /// FINITE / POSINF / NEGINF / NAN / MIXED / EMPTY, or ERROR if unevaluable.
    /// No caller inside the package: kept as a probe of the certificate layer for scripts
    /// that query `_core` directly.
    fn interval_class(&self, py: Python<'_>, tokens: Vec<String>) -> PyResult<String> {
        self.ensure_tokens(py, &tokens)?;
        let class =
            py.detach(|| crate::interval::value_class(&tokens, self.inner().operators_ref()));
        Ok(match class {
            Some(c) => format!("{:?}", c).to_uppercase(),
            None => "ERROR".to_string(),
        })
    }

    /// OFFLINE: the raw positive-measure value COMPONENTS of an expression over free constants,
    /// as `(has_finite, pos_inf, neg_inf, nan)` -- the reachability gate's inputs, before `Class`
    /// collapses them. `None` if unevaluable.
    /// No caller inside the package: kept as a probe of the certificate layer for scripts
    /// that query `_core` directly.
    fn interval_value_components(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
    ) -> PyResult<Option<(bool, bool, bool, bool)>> {
        self.ensure_tokens(py, &tokens)?;
        Ok(py.detach(|| {
            crate::interval::value_set(
                &tokens,
                self.inner().operators_ref(),
                &crate::interval::Vs::reals(),
            )
            .map(|v| (v.has_fin, v.pinf, v.ninf, v.nan))
        }))
    }

    /// OFFLINE: how many gate calls fell OUTSIDE the box horizon and were therefore UNDECIDED
    /// (the caller fails closed: rejected, lost recall not lost soundness). The gate is a dyadic
    /// witness search over a BOUNDED box; when an expression's own constants push the interesting
    /// region past the cap, it does not know. This counter is the exposure -- recorded per mine in
    /// the provenance sidecar (`soundness.interval_undecided`), never assumed zero.
    fn interval_horizon_misses(&self) -> u64 {
        crate::interval::HORIZON_MISSES.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// OFFLINE: how many subdivision searches exhausted their node budget with no witness found.
    /// Each is UNDECIDED and the caller fails closed (an exhausted search has not earned the
    /// decided "no witness"). Recorded per mine in the provenance sidecar
    /// (`soundness.interval_undecided`), next to `interval_horizon_misses`.
    fn interval_node_budget_misses(&self) -> u64 {
        crate::interval::NODE_BUDGET_MISSES.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// OFFLINE: how many subdivision searches visited an UNANALYZABLE box (`value_set_p`
    /// fail-closed, e.g. rootn with an expression-position index) and found no witness -- each
    /// returned UNDECIDED and its caller rejected (fail-closed): an abandoned box never reads
    /// as clean, nor the search around it as a decided verdict. Read after a mine, next to the
    /// other two miss counters (`soundness.interval_undecided` in the provenance sidecar).
    fn interval_unanalyzable_misses(&self) -> u64 {
        crate::interval::UNANALYZABLE_MISSES.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// OFFLINE: how many sources the mint could not judge and refused (fail closed, counted):
    /// a source with evidence whose rows fall short of the evidence floor and cannot be topped
    /// up from a certified cell, and a variable-free source the interval layer cannot read
    /// (`worker::MINT_UNDECIDED`). Read after a mine, beside the three interval counters.
    fn mint_undecided_misses(&self) -> u64 {
        crate::worker::MINT_UNDECIDED.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Process-wide count of rewrite steps the step cap refused (`ac::rules::STEP_CAP`). The
    /// reduction ordering is well-founded, so every call is finite, but not short: a binding cap
    /// is a resource limit, and the answer it cut short may not be a fixpoint.
    fn step_cap_binds(&self) -> u64 {
        crate::ac::rules::step_cap_binds()
    }

    /// THE STATUS OF THE LAST SIMPLIFY CALL ON THIS THREAD: the resource caps that bound
    /// in it, as bits (`ac::rules::CAP_STEPS` 1, `CAP_PASSES` 2, `CAP_EFFORT` 4, `CAP_ALLOWANCE` 8),
    /// read and reset.
    /// 0: the call ended where its walk ends, the chain at a fixpoint and the search where a
    /// round found nothing (or at its budget's end only where nothing was left to try).
    fn ac_call_status(&self) -> u8 {
        crate::ac::rules::take_caps()
    }

    /// THE WORK OF THE LAST DEFAULT SIMPLIFY CALL ON THIS THREAD (`effort=None`), in the meter's
    /// units (`meter`, THE CALL'S WORK): a function of that call's input alone, the same with every
    /// cache cold or warm. 0 before the first; calls of any other effort leave it as it was.
    fn ac_call_work(&self) -> u64 {
        crate::meter::last_call_work()
    }

    // (`simplify_counters`/`reset_simplify_counters` are gone:
    // they reported the DELETED binary kernel's hot-path counters, whose bump sites
    // went with the kernel -- an FFI answering all-zeros regardless of build features
    // is a record that misleads, not observability. See `engine::stats`.)

    /// OFFLINE mining progress: `(sources_done, sources_total)` for the length tier currently
    /// being mined by `mine_one_length`. `mine_one_length` is one blocking, rayon-parallel call,
    /// so a driver polls this from another thread to get within-tier progress (rate / ETA)
    /// instead of only the end-of-tier summary. `(0, 0)` before the first tier starts.
    fn mining_progress(&self) -> (u64, u64) {
        crate::engine::stats::mine_progress()
    }

    /// OFFLINE / TEST HOOK: the value set of `tokens` over an explicit per-variable BOX --
    /// variable `i` ranges over `[los[i], his[i]]`. Returns
    /// `(has_finite, pos_inf, neg_inf, nan, fin_lo, fin_hi)`, or `None` if unevaluable.
    ///
    /// Exists so the box path can be validated against an external oracle. The property the whole
    /// domain gate rests on is that this OVER-approximates: every value the expression really takes
    /// on the box must be inside the returned set. Over-approximation is what makes
    /// "no defined value anywhere on this box" conservative, hence a witness always TRUE, hence
    /// the gate unable to reject a sound rule. If this ever under-reports, that proof is void.
    /// `real` reads the reals (permissive's reading), every point by THE TABLE
    /// (`interval::with_real_reading`), where `inv(0)` is undefined; otherwise float64, where it
    /// is +inf.
    #[pyo3(signature = (tokens, los, his, real = false))]
    fn interval_value_set_box(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        los: Vec<f64>,
        his: Vec<f64>,
        real: bool,
    ) -> PyResult<Option<ValueSetBox>> {
        self.ensure_tokens(py, &tokens)?;
        if los.len() != his.len() || los.is_empty() {
            return Ok(None);
        }
        let doms: Vec<crate::interval::Vs> = los
            .iter()
            .zip(his.iter())
            .map(|(lo, hi)| crate::interval::Vs::interval(*lo, *hi, false, false))
            .collect();
        Ok(py.detach(|| {
            crate::interval::with_reading(real, || {
                crate::interval::value_set_p(&tokens, self.inner().operators_ref(), &doms, &[])
            })
            .map(|v| (v.has_fin, v.pinf, v.ninf, v.nan, v.lo, v.hi))
        }))
    }

    /// OFFLINE: witness WIDTH of a positive-measure region where `source` is NaN but `target`
    /// defines a value (0.0 = no domain extension). This is the exact domain-preservation
    /// gate: a rule must never be grossly domain dependent. `None` = UNDECIDED (horizon past
    /// R_MAX, or node budget exhausted with no witness) -- the gate fails closed on it; a
    /// consumer must treat `None` as "extension not ruled out", never as 0.0.
    /// No caller inside the package: kept as a probe of the certificate layer for scripts
    /// that query `_core` directly.
    fn interval_domain_extension(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        target: Vec<String>,
    ) -> PyResult<Option<f64>> {
        // The guard its four sibling probes already run (alphabet + cap).
        self.ensure_tokens(py, &source)?;
        self.ensure_tokens(py, &target)?;
        Ok(py.detach(|| {
            crate::interval::domain_extension(&source, &target, self.inner().operators_ref())
        }))
    }

    /// OFFLINE: `interval_domain_extension` with both sides' `<constant>` leaves BOUND to concrete
    /// values (k-th `<constant>` in prefix order -> `params[k]`). This is the form the miner uses:
    /// the gate runs per instance at the source's drawn constants and the constants the fit chose.
    /// `None` = UNDECIDED (fail-closed), as in `interval_domain_extension`.
    /// No caller inside the package: kept as a probe of the certificate layer for scripts
    /// that query `_core` directly.
    fn interval_domain_extension_p(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        src_params: Vec<f64>,
        target: Vec<String>,
        tgt_params: Vec<f64>,
    ) -> PyResult<Option<f64>> {
        self.ensure_tokens(py, &source)?;
        self.ensure_tokens(py, &target)?;
        Ok(py.detach(|| {
            crate::interval::domain_extension_p(
                &source,
                &src_params,
                &target,
                &tgt_params,
                self.inner().operators_ref(),
            )
        }))
    }

    /// OFFLINE miner: the full native `find_rule_worker` decision for one source --
    /// short-circuit + candidate scan (no-constant test / constant fit) + selection. Returns
    /// the chosen target token list, or None. `candidates` = the candidate library (expressions
    /// up to max_target); for the resident path see `build_candidate_library`/`find_rule_lib`.
    #[pyo3(signature = (source, simplified_length, max_target, candidates, var_names, x_flat, n_rows, challenges=16, retries=16, seed=0, rtol=1e-9, atol=1e-12, min_informative=None, *, rule_mode))]
    #[allow(clippy::too_many_arguments)]
    fn find_rule(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        simplified_length: usize,
        max_target: Option<usize>,
        candidates: Vec<Vec<String>>,
        var_names: Vec<String>,
        x_flat: Vec<f64>,
        n_rows: usize,
        challenges: usize,
        retries: usize,
        seed: u64,
        rtol: f64,
        atol: f64,
        min_informative: Option<usize>,
        rule_mode: &str,
    ) -> PyResult<Option<Vec<String>>> {
        self.ensure_tokens(py, &source)?;
        for c in &candidates {
            self.ensure_tokens(py, c)?;
        }
        // Universal floor: an EXPLICIT 0 would silently disable the evidence gate, and no
        // gate is switched off by a bare numeric argument.
        let mi = min_informative.unwrap_or(n_rows / 8).max(1);
        let lane = crate::worker::Lane(parse_rule_mode(rule_mode)?);
        py.detach(|| {
            self.inner().find_rule_in(
                &source,
                simplified_length,
                max_target,
                &candidates,
                &var_names,
                &x_flat,
                n_rows,
                challenges,
                retries,
                seed,
                rtol,
                atol,
                mi,
                lane,
            )
        })
        .map_err(PyValueError::new_err)
    }

    /// OFFLINE miner: build a RESIDENT candidate library once per mine (precompiles every
    /// candidate's tape + precomputes const-free `y`). Pass the returned handle to
    /// `find_rule_lib` / `mine_one_length`. Var-free candidates of length >= 2 are dropped
    /// unconditionally -- the library mirrors the emit guard; see
    /// `worker::CandidateLibrary::build`. `rule_mode` is required: the library's mu tiers are
    /// priced in the mine's own measure and its classes keyed in the mode's reading, and the
    /// handle remembers the mode, so a scan under another mode is refused rather than run on
    /// a mismatched bound.
    #[pyo3(signature = (candidates, var_names, x_flat, n_rows, *, rule_mode))]
    #[allow(clippy::too_many_arguments)]
    fn build_candidate_library(
        &self,
        py: Python<'_>,
        candidates: Vec<Vec<String>>,
        var_names: Vec<String>,
        x_flat: Vec<f64>,
        n_rows: usize,
        rule_mode: &str,
    ) -> PyResult<PyCandidateLibrary> {
        for c in &candidates {
            self.ensure_tokens(py, c)?;
        }
        let mode = parse_rule_mode(rule_mode)?;
        let inner = py
            .detach(|| {
                self.inner()
                    .build_candidate_library(&candidates, &var_names, &x_flat, n_rows, mode)
            })
            .map_err(PyValueError::new_err)?;
        Ok(PyCandidateLibrary { inner, mode })
    }

    /// OFFLINE miner: the library scan for ONE source (the proposals' channel), over a
    /// resident `CandidateLibrary`. Returns the chosen target, or None. The MARK is the
    /// engine's own (`Engine::mine_mark` under `rule_mode`/`canon`), computed inside, so
    /// this channel and `mine_one_length` share one acceptance: only targets strictly below
    /// the mark are selectable, a refused candidate yields to the next one, and an atomic
    /// mark mints nothing. With `confirm_x` (row-major, `confirm_rows` rows), every numeric
    /// pick must also certify on those rows (stage 2, at a per-pair seed off `confirm_seed`),
    /// and an unconfirmed pick yields to the next candidate.
    /// `exclusions`: targets the judge loop refused for this source (by class).
    #[pyo3(signature = (source, library, max_target=None, challenges=16, retries=16, seed=0, rtol=1e-9, atol=1e-12, min_informative=None, *, rule_mode, confirm_x=None, confirm_rows=0, confirm_min_informative=None, confirm_seed=0, exclusions=vec![], node_budget=None))]
    #[allow(clippy::too_many_arguments)]
    fn find_rule_lib(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        library: PyRef<'_, PyCandidateLibrary>,
        max_target: Option<usize>,
        challenges: usize,
        retries: usize,
        seed: u64,
        rtol: f64,
        atol: f64,
        min_informative: Option<usize>,
        rule_mode: &str,
        confirm_x: Option<Vec<f64>>,
        confirm_rows: usize,
        confirm_min_informative: Option<usize>,
        confirm_seed: u64,
        exclusions: Vec<Vec<String>>,
        node_budget: Option<u32>,
    ) -> PyResult<Option<Vec<String>>> {
        self.ensure_tokens(py, &source)?;
        let spec = mine_spec(
            &library,
            rule_mode,
            rtol,
            atol,
            min_informative,
            challenges,
            retries,
            node_budget,
        )?;
        let lib = &library.inner;
        let confirm = confirm_set(
            confirm_x,
            confirm_rows,
            lib.var_names().len(),
            confirm_min_informative,
            confirm_seed,
        )?;
        py.detach(|| {
            self.inner().find_rule_lib(
                &source,
                lib,
                max_target,
                &spec,
                confirm.as_ref(),
                seed,
                &exclusions,
            )
        })
        .map_err(PyValueError::new_err)
    }

    /// `find_rule_lib` with its trace: `(target, steps)`, each step `(candidate, emitted,
    /// verdict)` -- every candidate the scan considered with the pre-filter that rejected it or
    /// `certified`, and every target the acceptance answered (`licensed`, `confirmed` or the
    /// refusal's name), in scan order (`worker::ScanStep`). A step on the source alone
    /// (`evidence`, `evaluable`) has neither candidate nor target.
    #[pyo3(signature = (source, library, max_target=None, challenges=16, retries=16, seed=0, rtol=1e-9, atol=1e-12, min_informative=None, *, rule_mode, confirm_x=None, confirm_rows=0, confirm_min_informative=None, confirm_seed=0, exclusions=vec![], node_budget=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn find_rule_lib_traced(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        library: PyRef<'_, PyCandidateLibrary>,
        max_target: Option<usize>,
        challenges: usize,
        retries: usize,
        seed: u64,
        rtol: f64,
        atol: f64,
        min_informative: Option<usize>,
        rule_mode: &str,
        confirm_x: Option<Vec<f64>>,
        confirm_rows: usize,
        confirm_min_informative: Option<usize>,
        confirm_seed: u64,
        exclusions: Vec<Vec<String>>,
        node_budget: Option<u32>,
    ) -> PyResult<(
        Option<Vec<String>>,
        Vec<(Vec<String>, Vec<String>, &'static str)>,
    )> {
        self.ensure_tokens(py, &source)?;
        let spec = mine_spec(
            &library,
            rule_mode,
            rtol,
            atol,
            min_informative,
            challenges,
            retries,
            node_budget,
        )?;
        let lib = &library.inner;
        let confirm = confirm_set(
            confirm_x,
            confirm_rows,
            lib.var_names().len(),
            confirm_min_informative,
            confirm_seed,
        )?;
        let (target, steps) = py.detach(|| {
            crate::worker::traced(|| {
                self.inner().find_rule_lib(
                    &source,
                    lib,
                    max_target,
                    &spec,
                    confirm.as_ref(),
                    seed,
                    &exclusions,
                )
            })
        });
        Ok((target.map_err(PyValueError::new_err)?, steps))
    }

    /// OFFLINE miner: THE HINT ARM -- a proposed (source, hint) pair judged by the scan's own
    /// acceptance: the licences against the engine's mark, `judge_pair` on the library's
    /// rows at the source's scan `seed`, then stage 2 on `confirm_x` when given. Returns
    /// `(accepted, reason)`; `reason` is `"accepted"` or the first refusal's name.
    /// `exclusions`: targets the judge loop refused for this source; a hint of their class
    /// reads `"excluded"`.
    #[pyo3(signature = (source, hint, library, challenges=16, retries=16, seed=0, rtol=1e-9, atol=1e-12, min_informative=None, *, rule_mode, confirm_x=None, confirm_rows=0, confirm_min_informative=None, confirm_seed=0, exclusions=vec![], node_budget=None))]
    #[allow(clippy::too_many_arguments)]
    fn judge_hint(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        hint: Vec<String>,
        library: PyRef<'_, PyCandidateLibrary>,
        challenges: usize,
        retries: usize,
        seed: u64,
        rtol: f64,
        atol: f64,
        min_informative: Option<usize>,
        rule_mode: &str,
        confirm_x: Option<Vec<f64>>,
        confirm_rows: usize,
        confirm_min_informative: Option<usize>,
        confirm_seed: u64,
        exclusions: Vec<Vec<String>>,
        node_budget: Option<u32>,
    ) -> PyResult<(bool, String)> {
        self.ensure_tokens(py, &source)?;
        self.ensure_tokens(py, &hint)?;
        let spec = mine_spec(
            &library,
            rule_mode,
            rtol,
            atol,
            min_informative,
            challenges,
            retries,
            node_budget,
        )?;
        let lib = &library.inner;
        let confirm = confirm_set(
            confirm_x,
            confirm_rows,
            lib.var_names().len(),
            confirm_min_informative,
            confirm_seed,
        )?;
        let verdict = py
            .detach(|| {
                self.inner().judge_hint(
                    &source,
                    &hint,
                    lib,
                    &spec,
                    confirm.as_ref(),
                    seed,
                    &exclusions,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok(match verdict {
            None => (true, "accepted".to_string()),
            Some(why) => (false, why.to_string()),
        })
    }

    /// THE OVERLAP GATE'S PREFILTER READING (`worker::prefilter_agrees`): does the f64 mint's
    /// row agreement accept the constant-free pair `source -> target` on the rows `x_flat`
    /// (`n_rows` rows over `var_names`)? `None` for a pair holding a `<constant>` or one the
    /// evaluator cannot read.
    #[pyo3(signature = (source, target, var_names, x_flat, n_rows, *, rtol, atol))]
    #[allow(clippy::too_many_arguments)]
    fn prefilter_agrees(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        target: Vec<String>,
        var_names: Vec<String>,
        x_flat: Vec<f64>,
        n_rows: usize,
        rtol: f64,
        atol: f64,
    ) -> PyResult<Option<bool>> {
        self.ensure_tokens(py, &source)?;
        self.ensure_tokens(py, &target)?;
        py.detach(|| {
            self.inner()
                .prefilter_agrees(&source, &target, &var_names, &x_flat, n_rows, rtol, atol)
        })
        .map_err(PyValueError::new_err)
    }

    /// THE OVERLAP GATE'S UNDECIDED READING (`worker::variable_free_reading`, failing
    /// closed): does the mint refuse the completion source `source` (over the
    /// mine's variables `var_names`) as one it cannot decide, under the mine's scan budget
    /// (`node_budget`; `None`: the process's)? The predicate the mint's scan reads, so the gate
    /// never demands a completion the mint is barred from minting.
    #[pyo3(signature = (source, var_names, *, node_budget=None))]
    fn mint_undecided(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        var_names: Vec<String>,
        node_budget: Option<u32>,
    ) -> PyResult<bool> {
        self.ensure_tokens(py, &source)?;
        Ok(py.detach(|| {
            self.inner()
                .mint_undecided(&source, &var_names, node_budget)
        }))
    }

    /// OFFLINE miner: THE PAIR JUDGMENT -- one (source, target) pair through the scan's
    /// per-candidate certification on the given rows (no library, no token bound, no
    /// short-circuit), then the selection guards. It answers exactly the question asked:
    /// `(accepted, reason)`, with `reason` `"accepted"`, `"uncertified"`,
    /// `"wildcard_multiplicity"` or `"respelled"` (the scan would emit a different
    /// spelling, e.g. a literal resolution). Stage 2 and the hint arms run this.
    #[pyo3(signature = (source, target, var_names, x_flat, n_rows, challenges=16, retries=16, seed=0, rtol=1e-9, atol=1e-12, min_informative=None, *, rule_mode))]
    #[allow(clippy::too_many_arguments)]
    fn judge_pair(
        &self,
        py: Python<'_>,
        source: Vec<String>,
        target: Vec<String>,
        var_names: Vec<String>,
        x_flat: Vec<f64>,
        n_rows: usize,
        challenges: usize,
        retries: usize,
        seed: u64,
        rtol: f64,
        atol: f64,
        min_informative: Option<usize>,
        rule_mode: &str,
    ) -> PyResult<(bool, String)> {
        self.ensure_tokens(py, &source)?;
        self.ensure_tokens(py, &target)?;
        let mode = parse_rule_mode(rule_mode)?;
        let spec = engine::MineSpec {
            mode,
            rtol,
            atol,
            min_informative: min_informative.unwrap_or(n_rows / 8).max(1),
            challenges,
            retries,
            node_budget: None,
        };
        let verdict = py
            .detach(|| {
                self.inner()
                    .judge_pair(&source, &target, &var_names, &x_flat, n_rows, &spec, seed)
            })
            .map_err(PyValueError::new_err)?;
        Ok(match verdict {
            None => (true, "accepted".to_string()),
            Some(why) => (false, why.to_string()),
        })
    }

    /// Install ONE MODE'S OWN COMPLETE RULE SET -- `"permissive"` (`rules_permissive.json`),
    /// a self-contained file carrying the core rules AND that mode's own, never a supplement
    /// to `rules.json`.
    ///
    /// `rules=None` RETRACTS the set, and that mode falls back to the default one.
    /// `rules=[]` is a DIFFERENT call: it installs an EMPTY set, and that mode then
    /// serves nothing. Do not collapse them -- the distinction is what makes "the mode's
    /// set is exactly the file it names" a statement rather than an inference.
    ///
    /// `rule_mode="default"` replaces the default set (the mine grows its Kruskal-prune set
    /// this way, length by length) and keeps the pushed-rules digest (`rules_in_sync`).
    ///
    /// The base-rule digest (`rules_in_sync`) deliberately does NOT cover these sets: it
    /// answers "does the core hold the DEFAULT recipe it was pushed", and the permissive
    /// set is a separate recipe carried by the Python shim's own attribute, which re-pushes
    /// it on every core rebuild.
    ///
    /// Safe while other threads are inside the core: the push waits, with the GIL
    /// released, for the calls in flight to return, and new calls queue behind it. The
    /// pushed set is translated before this returns.
    ///
    /// `canon` is the canon the set was certified in, which it is read in: `"legacy"` for a
    /// file mined before per-mode mines, a rule mode's name for one mined in that mode;
    /// `None` (an in-memory set) is `rule_mode`'s own.
    #[pyo3(signature = (rule_mode, rules, *, canon=None))]
    fn set_mode_rules(
        &self,
        py: Python<'_>,
        rule_mode: &str,
        rules: Option<Vec<(Vec<String>, Vec<String>)>>,
        canon: Option<&str>,
    ) -> PyResult<()> {
        let mode = parse_rule_mode(rule_mode)?;
        let canon = parse_rule_canon(canon, mode)?;
        // Same cap + alphabet as every other token-taking entry, and the nesting limits as the
        // constructor reads them -- rule compile parses each side into a tree, recursively.
        if let Some(rules) = &rules {
            for (lhs, rhs) in rules {
                ensure_tokens_are_tokens(lhs)?;
                ensure_tokens_are_tokens(rhs)?;
            }
            let set = match mode {
                engine::RuleMode::Strict => "strict",
                engine::RuleMode::Permissive => "permissive",
            };
            let sides = rules
                .iter()
                .map(|(lhs, rhs)| (lhs.as_slice(), rhs.as_slice()));
            let refused =
                py.detach(|| nesting::rule_set_refusal(set, sides, self.inner().operators_ref()));
            if let Some(refusal) = refused {
                return Err(PyValueError::new_err(refusal));
            }
        }
        py.detach(|| {
            {
                let mut engine = self
                    .engine
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if mode == engine::RuleMode::Strict {
                    let rules = rules.unwrap_or_default();
                    let digest = pushed_rules_digest(&rules);
                    engine.set_mode_rules_read_in(mode, Some(rules), canon);
                    // Only a set the core now holds is its recipe: the digest follows the
                    // compile, so a push that fails leaves the old digest with the old set.
                    self.pushed_rules_digest
                        .store(digest, std::sync::atomic::Ordering::Relaxed);
                } else {
                    engine.set_mode_rules_read_in(mode, rules, canon);
                }
            }
            // Only the pushed set changed; the others keep their translations (a mode with
            // no set of its own serves the default translation itself).
            self.inner().ac_rules_for(mode);
        });
        Ok(())
    }

    /// Does `rules` match what was last PUSHED into this core (`from_strs` or
    /// `set_mode_rules("default", ..)`)? The Python shim's `__getstate__` calls this with the current
    /// `simplification_rules` and refuses to pickle on a mismatch -- a pickle rebuilds
    /// the worker from the LIST, so a diverged parent would otherwise silently spawn
    /// workers running different rules.
    fn rules_in_sync(&self, rules: Vec<(Vec<String>, Vec<String>)>) -> bool {
        pushed_rules_digest(&rules)
            == self
                .pushed_rules_digest
                .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// OFFLINE (mine driver): mine ONE source-length IN PARALLEL (rayon, all cores) -- Kruskal-
    /// prune each source with the current rules, then `find_rule` on survivors. Returns the found
    /// (source -> target) rules. The Python driver loops lengths, dedups/canonicalizes, and
    /// installs the grown set (`set_mode_rules`) between them (the order-dependent barrier).
    /// GIL released for the parallel work.
    /// `relaxed_kruskal=True` (the default) still searches sources the current rules already
    /// shorten, with the bound tightened to the simplified length (targets must beat what
    /// `simplify` already reaches); `False` skips them (strict Kruskal). See
    /// `Engine::mine_one_length`.
    #[pyo3(signature = (sources, library, max_target=None, challenges=16, retries=16, seed=0, rtol=1e-9, atol=1e-12, min_informative=None, relaxed_kruskal=true, *, rule_mode, index_offset=0, indices=None, exclusions=None, confirm_x=None, confirm_rows=0, confirm_min_informative=None, confirm_seed=0, node_budget=None))]
    #[allow(clippy::too_many_arguments)]
    fn mine_one_length(
        &self,
        py: Python<'_>,
        sources: Vec<Vec<String>>,
        library: PyRef<'_, PyCandidateLibrary>,
        max_target: Option<usize>,
        challenges: usize,
        retries: usize,
        seed: u64,
        rtol: f64,
        atol: f64,
        min_informative: Option<usize>,
        relaxed_kruskal: bool,
        rule_mode: &str,
        index_offset: u64,
        indices: Option<Vec<u64>>,
        exclusions: Option<std::collections::HashMap<u64, Vec<Vec<String>>>>,
        confirm_x: Option<Vec<f64>>,
        confirm_rows: usize,
        confirm_min_informative: Option<usize>,
        confirm_seed: u64,
        node_budget: Option<u32>,
    ) -> PyResult<Vec<engine::MinedRule>> {
        if let Some(ix) = &indices {
            if ix.len() != sources.len() {
                return Err(PyValueError::new_err("indices must parallel sources"));
            }
        }
        let exclusions = exclusions.unwrap_or_default();
        for src in &sources {
            self.ensure_tokens(py, src)?;
        }
        let spec = mine_spec(
            &library,
            rule_mode,
            rtol,
            atol,
            min_informative,
            challenges,
            retries,
            node_budget,
        )?;
        let lib = &library.inner;
        let confirm = confirm_set(
            confirm_x,
            confirm_rows,
            lib.var_names().len(),
            confirm_min_informative,
            confirm_seed,
        )?;
        Ok(py.detach(|| {
            self.inner().mine_one_length(
                &sources,
                lib,
                max_target,
                &spec,
                confirm.as_ref(),
                seed,
                index_offset,
                indices.as_deref(),
                &exclusions,
                relaxed_kruskal,
            )
        }))
    }

    /// OFFLINE miner: native `exist_constants_that_fit` for AFFINE-in-params candidates -- a
    /// closed-form least-squares solve + the `allclose` decision gate (no optimizer,
    /// deterministic). Returns `Some(decision)` for affine candidates, `None` for
    /// nonlinear-in-params ones (the native-LM path). Same accept/reject gate as scipy's path.
    #[pyo3(signature = (candidate, var_names, x_flat, n_rows, y_target, rtol=1e-5, atol=1e-8))]
    #[allow(clippy::too_many_arguments)] // the Python API signature: mirrors the deployed call shape
    fn exist_constants_fit_linear(
        &self,
        py: Python<'_>,
        candidate: Vec<String>,
        var_names: Vec<String>,
        x_flat: Vec<f64>,
        n_rows: usize,
        y_target: Vec<f64>,
        rtol: f64,
        atol: f64,
    ) -> PyResult<Option<bool>> {
        self.ensure_tokens(py, &candidate)?;
        py.detach(|| {
            self.inner().exist_constants_fit_linear(
                &candidate, &var_names, &x_flat, n_rows, &y_target, rtol, atol,
            )
        })
        .map_err(PyValueError::new_err)
    }

    /// OFFLINE miner: native `exist_constants_that_fit`. Affine candidates ->
    /// closed-form (deterministic); nonlinear-in-params -> `n_restarts` LM solves from random N(0,5)
    /// starts (seeded). Accept iff any makes `allclose(y_target, fitted)` pass -- scipy's exact gate.
    /// No caller inside the package: kept as an instrument for offline-miner scripts that
    /// drive `_core` directly.
    #[pyo3(signature = (candidate, var_names, x_flat, n_rows, y_target, rtol=1e-5, atol=1e-8, n_restarts=16, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn exist_constants_fit(
        &self,
        py: Python<'_>,
        candidate: Vec<String>,
        var_names: Vec<String>,
        x_flat: Vec<f64>,
        n_rows: usize,
        y_target: Vec<f64>,
        rtol: f64,
        atol: f64,
        n_restarts: usize,
        seed: u64,
    ) -> PyResult<bool> {
        self.ensure_tokens(py, &candidate)?;
        py.detach(|| {
            self.inner().exist_constants_fit(
                &candidate, &var_names, &x_flat, n_rows, &y_target, rtol, atol, n_restarts, seed,
            )
        })
        .map_err(PyValueError::new_err)
    }
}

/// Set the process's interval node budget (`None`: the default, 400,000) and return the
/// previous one: the budget of work that names none of its own. A mine's scan names its own
/// (`find_rules(interval_node_budget=...)`, the scans' `node_budget`), and the judge reads the
/// default wherever it runs (`interval::with_default_budget`).
#[pyfunction]
#[pyo3(signature = (budget))]
fn set_interval_node_budget(budget: Option<u32>) -> u32 {
    crate::interval::set_max_nodes_budget(budget)
}

/// This process's fail-closed miss counters, as `(horizon, node budget, unanalyzable, mint)`:
/// the totals the `Engine` methods `interval_horizon_misses`, `interval_node_budget_misses`,
/// `interval_unanalyzable_misses` and `mint_undecided_misses` read, without an engine. The
/// judge's workers report what each judgment moved with it.
#[pyfunction]
fn miss_counters() -> (u64, u64, u64, u64) {
    let load = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
    (
        load(&crate::interval::HORIZON_MISSES),
        load(&crate::interval::NODE_BUDGET_MISSES),
        load(&crate::interval::UNANALYZABLE_MISSES),
        load(&crate::worker::MINT_UNDECIDED),
    )
}

/// The search's and the certificates' measurement counters of this thread since the last read, by
/// name, and reset (`counters.rs`; built only with the `search-counters` feature).
#[cfg(feature = "search-counters")]
#[pyfunction]
fn search_counters() -> Vec<(String, u64)> {
    crate::counters::take()
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

/// The threads of the core's pool (rayon's, capped by `RAYON_NUM_THREADS`): the mine certifies
/// a batch of proposals on as many, each certification one call into the core.
#[pyfunction]
fn mine_threads() -> usize {
    rayon::current_num_threads()
}

/// The CORE SERIALIZATION LANGUAGE, exported so Python reads the SAME table the engine
/// does instead of keeping its own copy.
///
/// `{token: {"arity": int, "precedence": float, "realization": str | None}}`. A
/// hand-maintained copy that drifts is not a tidiness problem but a soundness one -- a
/// masking walk that treats an unknown operator as a LEAF lets its operands inherit the
/// enclosing bag's role, so a `pow` exponent can be masked, the exact accident the role API
/// exists to prevent.
#[pyfunction]
fn core_serialization_ops(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    for (tok, arity, precedence, realization) in crate::operators::CORE_SERIALIZATION_OPS {
        let entry = PyDict::new(py);
        entry.set_item("arity", arity)?;
        entry.set_item("precedence", precedence)?;
        entry.set_item("realization", realization)?;
        out.set_item(tok, entry)?;
    }
    Ok(out.into())
}

/// THE NUMERAL GRAMMAR (`utils::is_numeric_string`), the one definition every reader
/// shares; `simplipy.utils.is_numeric_string` calls it.
#[pyfunction]
fn is_numeric_string(token: &str) -> bool {
    crate::utils::is_numeric_string(token)
}

/// The reserved numeric spellings (`utils::reserved_numeric_spelling`): tokens a standard
/// numeric reader takes as a value, or malformed numerals, that are no simplipy numeric
/// literal (`inf`, `1_000`, `0x10`, `1/0`, `--5`). Refused at every semantic boundary;
/// `simplipy.utils.reserved_numeric_spelling` calls it.
#[pyfunction]
fn reserved_numeric_spelling(token: &str) -> bool {
    crate::utils::reserved_numeric_spelling(token)
}

/// THE f64 RANGE EVENT (`numeric::RangeKind`), the one definition the miner's scan and the
/// contract judge share: did the operation `op` on `args` overflow or underflow to `value`?
/// `None` for an operator outside the table, whose points are compared as any other.
/// `simplipy.verify._contract.out_of_range` calls it.
#[pyfunction]
fn range_event(op: &str, args: Vec<f64>, value: f64) -> Option<bool> {
    crate::numeric::range_event(op, &args, value)
}

/// A deployed f64 bar's verdict (`f64_bar`): `(agree, probes, first differing probe)`.
type F64BarVerdict = (bool, usize, Option<Vec<f64>>);

/// THE f64 REALISATION BAR of a rule spelled with a 0.15 head (`battery::f64_bar`), under an
/// operator table of `arity`: `None` when the ordinary realisation axis decides, else the
/// deployed bar's `(agree, probes, first differing probe)`. `simplipy.verify._contract` ANDs it
/// into a rule's `realised`, and the f64 mint applies the same function.
#[pyfunction]
fn f64_bar(
    py: Python<'_>,
    lhs: Vec<String>,
    rhs: Vec<String>,
    var_names: Vec<String>,
    arity: std::collections::BTreeMap<String, u8>,
) -> PyResult<Option<F64BarVerdict>> {
    let ops = arity_table(arity);
    ensure_nesting(&lhs, &ops)?;
    ensure_nesting(&rhs, &ops)?;
    Ok({
        py.detach(|| {
            crate::interval::with_default_budget(|| {
                crate::battery::f64_bar(&lhs, &rhs, &var_names, &ops)
            })
        })
        .map(|d| (d.ok, d.probes, d.first))
    })
}

/// What `f64_bar_sorted` returns: `(agree, probes, first differing probe, range probes)`.
type SortedBar = (bool, usize, Option<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

/// The f64 bar as the contract judge reads it (`battery::f64_bar_sorted`): each variable probed
/// over its slot sort's values (`sorts[i]` one of `?!$_`), and the probes that differ where an
/// operation overflowed or underflowed returned for the judge to read by the true value. With
/// `kinds`, a probe's two sides are read in kind (`battery::Agreement::Kind`, strict's (b)), else
/// within 8 units in the last place (`battery::Agreement::Float64`).
#[pyfunction]
#[pyo3(signature = (lhs, rhs, var_names, sorts, arity, *, kinds = false))]
fn f64_bar_sorted(
    py: Python<'_>,
    lhs: Vec<String>,
    rhs: Vec<String>,
    var_names: Vec<String>,
    sorts: String,
    arity: std::collections::BTreeMap<String, u8>,
    kinds: bool,
) -> PyResult<Option<SortedBar>> {
    let ops = arity_table(arity);
    ensure_nesting(&lhs, &ops)?;
    ensure_nesting(&rhs, &ops)?;
    Ok({
        let sorts: Vec<char> = sorts.chars().collect();
        let agreement = if kinds {
            crate::battery::Agreement::Kind
        } else {
            crate::battery::Agreement::Float64
        };
        py.detach(|| {
            crate::interval::with_default_budget(|| {
                crate::battery::f64_bar_sorted(
                    &lhs, &rhs, &var_names, &sorts, true, agreement, &ops,
                )
            })
        })
        .map(|d| (d.ok, d.probes, d.first, d.range_rows, d.kind_rows))
    })
}

/// What `zero_sign_bar_sorted` returns: `(holds, probes, first refusing probe, its event, first
/// probe where a value that turns on a zero's sign refuses it)`.
type ZeroSignBarOut = (
    bool,
    usize,
    Option<Vec<f64>>,
    Option<String>,
    Option<Vec<f64>>,
);

/// THE ZERO-SIGN BAR as the contract judge reads it (`battery::zero_sign_bar_sorted`): strict's
/// reading of a zero's sign at the deployed bar's probes, each variable over its slot sort's
/// values (`sorts[i]` one of `?!$_`), under an operator table of `arity`. `None` for a fully
/// numeric pair and for a right side with a `<constant>`.
#[pyfunction]
fn zero_sign_bar_sorted(
    py: Python<'_>,
    lhs: Vec<String>,
    rhs: Vec<String>,
    var_names: Vec<String>,
    sorts: String,
    arity: std::collections::BTreeMap<String, u8>,
) -> PyResult<Option<ZeroSignBarOut>> {
    let ops = arity_table(arity);
    ensure_nesting(&lhs, &ops)?;
    ensure_nesting(&rhs, &ops)?;
    Ok({
        let sorts: Vec<char> = sorts.chars().collect();
        py.detach(|| crate::battery::zero_sign_bar_sorted(&lhs, &rhs, &var_names, &sorts, &ops))
            .map(|z| {
                (
                    z.ok,
                    z.probes,
                    z.first,
                    z.event.map(|e| e.name().to_string()),
                    z.turns,
                )
            })
    })
}

/// THE READING OF AN ANSWER'S OWN RANGE EVENT as the contract judge reads it
/// (`battery::answer_range_bar`), strict's alone: the first of the f64 bar's probes (each variable
/// over its slot sort's values, `sorts[i]` one of `?!$_`) and, with `ladder`, the magnitude
/// ladder's, where only the answer left float64's range, to +-inf, 0 or NaN, and its double is not
/// its true value (the used variables' values), or `None`.
#[pyfunction]
#[pyo3(signature = (lhs, rhs, var_names, sorts, arity, *, ladder = false))]
fn answer_range_bar(
    py: Python<'_>,
    lhs: Vec<String>,
    rhs: Vec<String>,
    var_names: Vec<String>,
    sorts: String,
    arity: std::collections::BTreeMap<String, u8>,
    ladder: bool,
) -> PyResult<Option<Vec<f64>>> {
    let ops = arity_table(arity);
    ensure_nesting(&lhs, &ops)?;
    ensure_nesting(&rhs, &ops)?;
    Ok({
        let sorts: Vec<char> = sorts.chars().collect();
        py.detach(|| {
            crate::interval::with_default_budget(|| {
                crate::battery::answer_range_bar(&lhs, &rhs, &var_names, &sorts, ladder, &ops)
            })
        })
    })
}

/// THE DIVISION BY AN EXACT ZERO as the contract judge reads it (`battery::division_bar`),
/// permissive's inclusion of float64 (a rule whose float64 truth rests on one is tier `strict`):
/// the first of the f64 bar's probes (each variable over its slot sort's values, `sorts[i]` one of
/// `?!$_`) and, with `ladder`, the magnitude ladder's, where float64's sides agree, a side divides
/// by an exact zero, and read with that division as no value (a division by zero has no value) the
/// left side has a value the right side does not agree with (the used variables' values), or
/// `None`.
#[pyfunction]
#[pyo3(signature = (lhs, rhs, var_names, sorts, arity, *, ladder = false))]
fn division_bar(
    py: Python<'_>,
    lhs: Vec<String>,
    rhs: Vec<String>,
    var_names: Vec<String>,
    sorts: String,
    arity: std::collections::BTreeMap<String, u8>,
    ladder: bool,
) -> PyResult<Option<Vec<f64>>> {
    let ops = arity_table(arity);
    ensure_nesting(&lhs, &ops)?;
    ensure_nesting(&rhs, &ops)?;
    Ok({
        let sorts: Vec<char> = sorts.chars().collect();
        py.detach(|| crate::battery::division_bar(&lhs, &rhs, &var_names, &sorts, ladder, &ops))
    })
}

/// STRICT'S READING OF A ZERO'S SIGN AT ONE POINT (`battery::zero_sign_refusal`): the event of
/// the sides `lhs` and `rhs` (compiled over one name list) at `env` that refuses the rule, one not
/// isolated along the names at the indices `along` (the data variables and fitted constants), or
/// `None`. The contract judge's f64 lane reads it at every point it reads. With `answer`, a whole
/// answer's reading in its context (`battery::answer_zero_sign_refusal`): a value that turns on a
/// zero's sign wherever the two sides differ, an infinity included, and opposite zeros one value.
#[pyfunction]
#[pyo3(signature = (lhs, rhs, env, along, answer = false))]
fn table_zero_sign_refusal(
    lhs: PyRef<'_, PyTableExpr>,
    rhs: PyRef<'_, PyTableExpr>,
    env: Vec<f64>,
    along: Vec<usize>,
    answer: bool,
) -> Option<String> {
    if answer {
        return crate::battery::answer_zero_sign_refusal(&lhs.inner, &rhs.inner, &env, &along)
            .then(|| crate::battery::ZeroSign::Turns.name().to_string());
    }
    crate::battery::zero_sign_refusal(&lhs.inner, &rhs.inner, &env, &along)
        .map(|e| e.name().to_string())
}

/// A DIVISION BY AN EXACT ZERO AT ONE POINT (`battery::division_refuses`): does float64 as
/// permissive includes it, a division by an exact zero read as no value, refuse the sides `lhs` and
/// `rhs` (compiled over one name list) at `env`? The contract judge's f64 lane reads it at every
/// point it reads. `None` where a side has no f64 kernel.
#[pyfunction]
fn table_division_refuses(
    lhs: PyRef<'_, PyTableExpr>,
    rhs: PyRef<'_, PyTableExpr>,
    env: Vec<f64>,
) -> Option<bool> {
    crate::battery::division_refuses(&lhs.inner, &rhs.inner, &env)
}

/// STRICT'S READING OF A POLE'S SIGN AT ONE POINT (`battery::pole_sign_reading`): `None` where
/// the sides `lhs` and `rhs` (compiled over one name list) do not differ at `env` by the sign of
/// an infinity at a pole alone, else whether that pole is isolated along the names at the
/// indices `along` (the data variables and fitted constants), where the two sides agree. The
/// contract judge's f64 lane reads it at every point where they differ.
#[pyfunction]
fn table_pole_sign(
    lhs: PyRef<'_, PyTableExpr>,
    rhs: PyRef<'_, PyTableExpr>,
    env: Vec<f64>,
    along: Vec<usize>,
) -> Option<bool> {
    crate::battery::pole_sign_reading(&lhs.inner, &rhs.inner, &env, &along)
}

/// Is `env` an ISOLATED TWO-SIGNED POLE of the side `lhs` (`battery::two_signed_pole`): an
/// operation reads an exact zero as a pole there, alone along a name at the indices `along` (the
/// data variables and fitted constants), and takes opposite signs beside it? There strict promises
/// no value of float64's, and the point counts as one where the side has none. The contract
/// judge's f64 lane reads it at every point where the two sides differ.
#[pyfunction]
fn table_two_signed_pole(lhs: PyRef<'_, PyTableExpr>, env: Vec<f64>, along: Vec<usize>) -> bool {
    crate::battery::two_signed_pole(&lhs.inner, &env, &along)
}

/// THE GROUND-COMPOSITE POLICY (`engine::refusals::ground_composite_rule`) on a rule's right
/// side, its slots and dummies the variables: the load's gate.
#[pyfunction]
fn policy_ground_composite(rhs: Vec<String>) -> bool {
    crate::engine::refusals::ground_composite_rule(&rhs)
}

/// THE NO-DUPLICATION POLICY (`worker::violates_wildcard_multiplicity`): does the right side
/// use a `_` slot more often than the left side?
#[pyfunction]
fn policy_duplicates(lhs: Vec<String>, rhs: Vec<String>) -> bool {
    crate::worker::violates_wildcard_multiplicity(&lhs, &rhs)
}

/// THE JUDGE'S MEASURE (clause (b) of the criterion): the volume of the largest certified cell
/// on which `source` (its `<constant>`s bound to `src_params`) is undefined and `target` (bound
/// to `tgt_params`) has a value. The cells partition the real input space, and every cell is
/// read in the mode's values: THE TABLE's real values at every point of a cell
/// (`interval::with_real_reading`), or with `f64` float64's, saturations included, so that
/// `tanh(x) = 1.0` past 19.06 is a cell of positive measure. `0.0`: no positive-measure
/// extension; `None`: undecided (the horizon or the node budget ran out), which the judge reads
/// as a refusal.
#[pyfunction]
#[pyo3(signature = (source, src_params, target, tgt_params, arity, f64 = false))]
fn table_extension_width(
    py: Python<'_>,
    source: Vec<String>,
    src_params: Vec<f64>,
    target: Vec<String>,
    tgt_params: Vec<f64>,
    arity: std::collections::BTreeMap<String, u8>,
    f64: bool,
) -> PyResult<Option<f64>> {
    let ops = arity_table(arity);
    ensure_nesting(&source, &ops)?;
    ensure_nesting(&target, &ops)?;
    Ok({
        let measure = || {
            crate::interval::domain_extension_p(&source, &src_params, &target, &tgt_params, &ops)
        };
        py.detach(|| {
            crate::interval::with_default_budget(|| {
                if f64 {
                    crate::interval::with_reading(false, measure)
                } else {
                    crate::interval::with_real_reading(measure)
                }
            })
        })
    })
}

/// THE ALIGNMENT OF A CONSTANT COLLAPSE (`fit::collapse_spans`, the one the mint's fit reads):
/// where `rhs` is `lhs` with variable-free subtrees that hold a `<constant>` each replaced by a
/// `<constant>`, the two operands of `+`, `*`, `max` and `min` in either order, per right-side
/// `<constant>` in order the left subtree's span `(start, end)` and the index of its first
/// constant among the left side's; `None` where it is no collapse. `var_names` are the tokens
/// that are variables (data variables and slots).
#[pyfunction]
fn collapse_spans(
    lhs: Vec<String>,
    rhs: Vec<String>,
    var_names: Vec<String>,
    arity: std::collections::BTreeMap<String, u8>,
) -> PyResult<Option<Vec<(usize, usize, usize)>>> {
    let ops = arity_table(arity);
    ensure_nesting(&lhs, &ops)?;
    ensure_nesting(&rhs, &ops)?;
    Ok(crate::fit::collapse_spans(&lhs, &rhs, &ops, &var_names))
}

/// THE ENGINE'S NONCONSTANT-ENTIRE CERTIFICATE (`interval::nonconstant_entire`, the one the
/// symbolic-exponent merge reads): is `tokens` a nonconstant entire function of its variables,
/// so that each of its level sets is null, in float64's reading with `f64` (a tail on which it is
/// a non-integer constant refuses) or the reals'? Under the judge's default node budget.
#[pyfunction]
#[pyo3(signature = (tokens, arity, f64 = false))]
fn nonconstant_entire(
    py: Python<'_>,
    tokens: Vec<String>,
    arity: std::collections::BTreeMap<String, u8>,
    f64: bool,
) -> PyResult<bool> {
    let ops = arity_table(arity);
    ensure_nesting(&tokens, &ops)?;
    Ok({
        py.detach(|| {
            crate::interval::with_default_budget(|| {
                crate::interval::nonconstant_entire(&tokens, &ops, f64)
            })
        })
    })
}

/// PERMISSIVE'S OWN SIMPLIFICATIONS, as the core names them (`ac::expr::Permissive`): every step
/// `permissive` takes that the sound modes refuse is one of these.
#[pyfunction]
fn permissive_simplifications() -> Vec<&'static str> {
    crate::ac::expr::Permissive::ALL
        .iter()
        .map(|p| p.name())
        .collect()
}

/// THE SCHEMAS OF PERMISSIVE'S NAMED STEPS (`named_steps::schemas`): `(name, [(lhs, rhs)])` for
/// every entry of `ac::expr::Permissive`, in its declared order, an entry that is a
/// reading with none. The judge rewrites a rule's two sides by them and records the names.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn permissive_schemas() -> Vec<(&'static str, Vec<(Vec<String>, Vec<String>)>)> {
    crate::ac::expr::Permissive::ALL
        .iter()
        .map(|&p| (p.name(), crate::named_steps::schemas(p)))
        .collect()
}

/// THE LAWS the constructors apply as named steps, each carrying its premise per mode
/// (`ac::laws::Law`): `(name, statement)`, in the catalogue's order.
#[pyfunction]
fn laws() -> Vec<(&'static str, &'static str)> {
    crate::ac::laws::Law::ALL
        .iter()
        .map(|l| (l.name(), l.statement()))
        .collect()
}

/// EVIDENCE: is `tokens` finite on a set of positive measure of its variables AND
/// its `<constant>`s (each constant its own dimension), in the mode's values -- float64's with
/// `f64`, else the reals', every point a cell holds read by THE TABLE? `None`: undecided (no
/// evidence, fail closed).
#[pyfunction]
fn table_evidence(
    py: Python<'_>,
    tokens: Vec<String>,
    arity: std::collections::BTreeMap<String, u8>,
    f64: bool,
) -> PyResult<Option<bool>> {
    let ops = arity_table(arity);
    ensure_nesting(&tokens, &ops)?;
    Ok({
        py.detach(|| {
            crate::interval::with_default_budget(|| crate::interval::evidence(&tokens, &ops, f64))
        })
    })
}

/// EVIDENCE IN A MODE (`interval::evidence_in`): float64's for `f64`; for
/// `permissive`, which includes f64, float64's or the reals'. `None`: undecided (no evidence,
/// fail closed).
#[pyfunction]
fn table_mode_evidence(
    py: Python<'_>,
    tokens: Vec<String>,
    arity: std::collections::BTreeMap<String, u8>,
    mode: &str,
) -> PyResult<Option<bool>> {
    let mode = parse_rule_mode(mode)?;
    let ops = arity_table(arity);
    ensure_nesting(&tokens, &ops)?;
    Ok(py.detach(|| {
        crate::interval::with_default_budget(|| crate::interval::evidence_in(&tokens, &ops, mode))
    }))
}

/// PERMISSIVE'S READING AT FLOAT RESOLUTION of `lhs` against `rhs` at one point, each of `names`
/// bound to the table value its spec in `values` gives (`interval::float_resolution`):
/// `("agree", nan, nan)` or `("differ", nan, nan)` from a rigorous enclosure of both sides at the
/// point, `("doubles", a, b)` the doubles nearest to the two sides read at the precision the point
/// demands, or `None` where nothing was read. Running out of precision never reads as equality.
/// With `enclosure_only`, the enclosure's verdict alone (`interval::float_resolution_enclosed`),
/// `None` where it cannot tell.
#[pyfunction]
#[pyo3(signature = (lhs, rhs, names, values, arity, *, enclosure_only = false))]
fn table_float_resolution(
    py: Python<'_>,
    lhs: Vec<String>,
    rhs: Vec<String>,
    names: Vec<String>,
    values: Vec<TableSpec>,
    arity: std::collections::BTreeMap<String, u8>,
    enclosure_only: bool,
) -> PyResult<Option<(String, f64, f64)>> {
    let ops = arity_table(arity);
    ensure_nesting(&lhs, &ops)?;
    ensure_nesting(&rhs, &ops)?;
    Ok({
        let reading = py.detach(|| {
            crate::interval::with_default_budget(|| {
                if enclosure_only {
                    crate::interval::float_resolution_enclosed(&lhs, &rhs, &names, &values, &ops)
                        .unwrap_or(crate::interval::FloatReading::Unread)
                } else {
                    crate::interval::float_resolution(&lhs, &rhs, &names, &values, &ops)
                }
            })
        });
        match reading {
            crate::interval::FloatReading::Agree => Some(("agree".into(), f64::NAN, f64::NAN)),
            crate::interval::FloatReading::Differ => Some(("differ".into(), f64::NAN, f64::NAN)),
            crate::interval::FloatReading::Doubles(a, b) => Some(("doubles".into(), a, b)),
            crate::interval::FloatReading::Unread => None,
        }
    })
}

/// ELIGIBILITY: does `tokens`, its `<constant>`s bound to `params`, owe
/// a witness there, being finite on a set of positive measure of its variables, in the reals'
/// values or with `f64` in float64's? The one evidence function decides it at the tuple
/// (`interval::owes_at`); where it cannot, a witness is owed.
#[pyfunction]
#[pyo3(signature = (tokens, params, arity, f64 = false))]
fn table_owes_at(
    py: Python<'_>,
    tokens: Vec<String>,
    params: Vec<f64>,
    arity: std::collections::BTreeMap<String, u8>,
    f64: bool,
) -> PyResult<bool> {
    let ops = arity_table(arity);
    ensure_nesting(&tokens, &ops)?;
    Ok({
        py.detach(|| {
            crate::interval::with_default_budget(|| {
                crate::interval::owes_at(&tokens, &params, &ops, f64)
            })
        })
    })
}

/// What `table_value_set` returns: `(has_fin, pinf, ninf, nan, lo, hi)`.
type WholeValueSet = (bool, bool, bool, bool, f64, f64);

/// THE INTERVAL ENCLOSURE OVER THE WHOLE DOMAIN: the value set of `tokens` with every variable
/// and every `<constant>` ranging over all finite reals, in the mode's values (float64's with
/// `f64`, else the reals', THE TABLE's values at every point the layer meets): `(has_fin, pinf,
/// ninf, nan, lo, hi)`, or `None` where the layer cannot enclose it. The judge's proved route
/// reads it: a left side whose set is one value and nothing else is that value at every
/// binding (`ceil(1/cosh(x0))` is 1).
#[pyfunction]
fn table_value_set(
    py: Python<'_>,
    tokens: Vec<String>,
    arity: std::collections::BTreeMap<String, u8>,
    f64: bool,
) -> PyResult<Option<WholeValueSet>> {
    let ops = arity_table(arity);
    ensure_nesting(&tokens, &ops)?;
    Ok({
        let whole = || crate::interval::value_set(&tokens, &ops, &crate::interval::Vs::reals());
        py.detach(|| {
            crate::interval::with_default_budget(|| {
                if f64 {
                    crate::interval::with_reading(false, whole)
                } else {
                    crate::interval::with_real_reading(whole)
                }
            })
        })
        .map(|v| (v.has_fin, v.pinf, v.ninf, v.nan, v.lo, v.hi))
    })
}

/// An operator table from a name -> arity map (no realizations: the core's own kernels).
fn arity_table(arity: std::collections::BTreeMap<String, u8>) -> crate::operators::Operators {
    let order: Vec<String> = arity.keys().cloned().collect();
    let specs = arity
        .into_iter()
        .map(|(name, arity)| {
            let spec = crate::operators::OperatorSpec {
                realization: String::new(),
                alias: vec![],
                inverse: None,
                arity,
                precedence: None,
                commutative: name == "+" || name == "*",
                family: None,
                slow: false,
            };
            (name, spec)
        })
        .collect();
    crate::operators::Operators::from_specs(order, specs)
}

/// The data of a float64 buffer, carried across the GIL release. The `PyBuffer` it was read
/// from is held by the calling frame until the call returns, so the memory outlives every use.
#[derive(Clone, Copy)]
struct RawF64 {
    ptr: *mut f64,
    len: usize,
}

// SAFETY: see the type's documentation; the pointer is only dereferenced inside the call.
unsafe impl Send for RawF64 {}

impl RawF64 {
    fn of(buf: &pyo3::buffer::PyBuffer<f64>, what: &str, writable: bool) -> PyResult<RawF64> {
        let ptr = buf.buf_ptr() as *mut f64;
        if !buf.is_c_contiguous() || (ptr as usize) % std::mem::align_of::<f64>() != 0 {
            return Err(PyValueError::new_err(format!(
                "{what} must be an aligned, C-contiguous float64 buffer"
            )));
        }
        if writable && buf.readonly() {
            return Err(PyValueError::new_err(format!("{what} is read-only")));
        }
        Ok(RawF64 {
            ptr,
            len: buf.item_count(),
        })
    }

    fn overlaps(self, other: RawF64) -> bool {
        let size = std::mem::size_of::<f64>();
        let (a, b) = (self.ptr as usize, other.ptr as usize);
        self.len > 0 && other.len > 0 && a < b + other.len * size && b < a + self.len * size
    }

    /// SAFETY: the buffer is alive, aligned and `len` elements long (checked in `of`).
    unsafe fn slice<'a>(self) -> &'a [f64] {
        if self.len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.ptr, self.len)
        }
    }

    /// SAFETY: as `slice`, and no other live reference covers the buffer (the callers refuse
    /// an output that overlaps an operand).
    unsafe fn slice_mut<'a>(self) -> &'a mut [f64] {
        if self.len == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.ptr, self.len)
        }
    }
}

fn kernel_output(out: &pyo3::buffer::PyBuffer<f64>, operands: &[RawF64]) -> PyResult<RawF64> {
    let o = RawF64::of(out, "out", true)?;
    if operands.iter().any(|x| x.overlaps(o)) {
        return Err(PyValueError::new_err("out must not overlap an operand"));
    }
    Ok(o)
}

/// Releasing and retaking the GIL costs about a tenth of a microsecond, so a map shorter than
/// this runs with it held.
const DETACH_MIN: usize = 1024;

/// Run a kernel map, the GIL released when it is long enough to pay for that.
fn run_map<T, F>(py: Python<'_>, n: usize, map: F) -> T
where
    F: FnOnce() -> T + Send,
    T: Send,
{
    if n >= DETACH_MIN {
        py.detach(map)
    } else {
        map()
    }
}

/// `out[i] = name(x[i])` for an operator's float64 kernel (`numeric::kernels`), the GIL
/// released for a long map. `x` and `out` are C-contiguous float64 buffers; `x` has `len(out)` elements or
/// one, which is broadcast. Every realization in `simplipy.operators` evaluates through this
/// and `kernel_binary`, so the deployed value is the engine evaluator's.
#[pyfunction]
fn kernel_unary(
    py: Python<'_>,
    name: &str,
    x: pyo3::buffer::PyBuffer<f64>,
    out: pyo3::buffer::PyBuffer<f64>,
) -> PyResult<()> {
    let xv = RawF64::of(&x, "x", false)?;
    let ov = kernel_output(&out, &[xv])?;
    run_map(py, ov.len, move || {
        // SAFETY: both buffers are held by this frame, and `out` overlaps no operand.
        let (xs, os) = unsafe { (xv.slice(), ov.slice_mut()) };
        numeric::kernels::map_unary(name, xs, os)
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// `name(x)` of one float: the scalar path of `kernel_unary` (the same function).
#[pyfunction]
fn kernel_unary_scalar(name: &str, x: f64) -> PyResult<f64> {
    numeric::kernels::unary(name)
        .map(|f| f(x))
        .ok_or_else(|| PyValueError::new_err(format!("no kernel named {name:?} of this arity")))
}

/// `name(a, b)` of two floats: the scalar path of `kernel_binary` (the same function).
#[pyfunction]
fn kernel_binary_scalar(name: &str, a: f64, b: f64) -> PyResult<f64> {
    numeric::kernels::binary(name)
        .map(|f| f(a, b))
        .ok_or_else(|| PyValueError::new_err(format!("no kernel named {name:?} of this arity")))
}

/// The base-10 logarithm from the elementary-function source (`numeric::elementary`), whose
/// functions the evaluator's transcendentals are: the judge reads the decades a value spans,
/// which set its working precision, from it.
#[pyfunction]
fn elementary_log10(x: f64) -> f64 {
    numeric::elementary::log10(x)
}

/// `out[i] = name(a[i], b[i])` for a binary operator kernel, as `kernel_unary`.
#[pyfunction]
fn kernel_binary(
    py: Python<'_>,
    name: &str,
    a: pyo3::buffer::PyBuffer<f64>,
    b: pyo3::buffer::PyBuffer<f64>,
    out: pyo3::buffer::PyBuffer<f64>,
) -> PyResult<()> {
    let av = RawF64::of(&a, "a", false)?;
    let bv = RawF64::of(&b, "b", false)?;
    let ov = kernel_output(&out, &[av, bv])?;
    run_map(py, ov.len, move || {
        // SAFETY: as in `kernel_unary`.
        let (as_, bs, os) = unsafe { (av.slice(), bv.slice(), ov.slice_mut()) };
        numeric::kernels::map_binary(name, as_, bs, os)
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// A value's interchange spec (`table::val_spec`): `(kind, a, b)`.
type TableSpec = (String, String, String);

/// What `TableExpr.eval_real` returns: the value's spec, then Unresolved, snapped, an infinite
/// intermediate, the largest and smallest nonzero finite intermediates' specs, and the smallest
/// distance to its bound of a bounded function left inside its band (`table::Ctx::band`).
type TableReal = (TableSpec, bool, bool, bool, TableSpec, TableSpec, TableSpec);

/// An expression compiled against THE TABLE (`table`): each mode's values, defined once in the
/// core. The contract judge evaluates every point through it.
#[pyclass(name = "TableExpr", module = "simplipy._core")]
struct PyTableExpr {
    inner: table::Expr,
}

#[pymethods]
impl PyTableExpr {
    /// Compile the prefix `tokens`; a token in `names` is a free name, an operator of `arity` an
    /// operation, anything else a literal (`ValueError` naming one the table cannot read).
    #[new]
    fn new(
        tokens: Vec<String>,
        names: Vec<String>,
        arity: std::collections::BTreeMap<String, u8>,
    ) -> PyResult<Self> {
        ensure_nesting(&tokens, &arity_table(arity.clone()))?;
        let arity: std::collections::HashMap<String, u8> = arity.into_iter().collect();
        table::Expr::compile(&tokens, &names, &arity)
            .map(|inner| PyTableExpr { inner })
            .map_err(PyValueError::new_err)
    }

    /// The free names, in the order `eval_real` and `eval_f64` take their values.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    /// The REAL value at `env` (one interchange spec per name, `table::val_from_spec`) at `dps`
    /// decimal digits: see `TableReal`.
    fn eval_real(&self, py: Python<'_>, env: Vec<TableSpec>, dps: i32) -> PyResult<TableReal> {
        py.detach(|| {
            let mut ctx = table::Ctx::new(dps).ok_or("no constants context")?;
            let mut vals = Vec::with_capacity(env.len());
            for (k, a, b) in &env {
                vals.push(
                    table::val_from_spec(k, a, b, &mut ctx)
                        .ok_or_else(|| format!("unreadable value spec ({k}, {a}, {b})"))?,
                );
            }
            let out = self
                .inner
                .eval_real(&vals, dps)
                .ok_or("no constants context")?;
            let value = match &out.value {
                Some(v) => table::val_spec(v),
                None => ("nan".to_string(), String::new(), String::new()),
            };
            Ok::<TableReal, String>((
                value,
                out.value.is_none(),
                out.snapped,
                out.inf_node,
                table::bf_spec(&out.max_mag),
                table::bf_spec(&out.min_mag),
                table::bf_spec(&out.band),
            ))
        })
        .map_err(PyValueError::new_err)
    }

    /// The REAL value at `env` and `dps` in the float-resolution reading (a saturation inside
    /// the boundary band reads as the working float's value there): a value to round to a
    /// double, never one to compare exactly. `None` where it has none at this precision.
    fn eval_float_resolution(
        &self,
        py: Python<'_>,
        env: Vec<TableSpec>,
        dps: i32,
    ) -> PyResult<Option<TableSpec>> {
        py.detach(|| {
            let mut ctx = table::Ctx::new(dps).ok_or("no constants context")?;
            let mut vals = Vec::with_capacity(env.len());
            for (k, a, b) in &env {
                vals.push(
                    table::val_from_spec(k, a, b, &mut ctx)
                        .ok_or_else(|| format!("unreadable value spec ({k}, {a}, {b})"))?,
                );
            }
            let out = self
                .inner
                .eval_float_resolution(&vals, dps)
                .ok_or("no constants context")?;
            Ok::<Option<TableSpec>, String>(out.value.as_ref().map(table::val_spec))
        })
        .map_err(PyValueError::new_err)
    }

    /// The f64 value at `env` and whether every operation stayed in range (the range standard).
    fn eval_f64(&self, env: Vec<f64>) -> PyResult<(f64, bool)> {
        self.inner
            .eval_f64(&env)
            .ok_or_else(|| PyValueError::new_err("an operator the f64 kernels do not know"))
    }

    /// `eval_f64` at many points: `cols[i]` holds the i-th name's value at each row. Returns
    /// each row's value and whether every operation stayed in range there.
    fn eval_f64_rows(
        &self,
        py: Python<'_>,
        cols: Vec<Vec<f64>>,
    ) -> PyResult<(Vec<f64>, Vec<bool>)> {
        let n = cols.first().map_or(0, Vec::len);
        if cols.len() != self.inner.names.len() || cols.iter().any(|c| c.len() != n) {
            return Err(PyValueError::new_err(
                "one column per name, all of one length",
            ));
        }
        py.detach(|| {
            let mut env = vec![0.0; cols.len()];
            let (mut values, mut in_range) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for r in 0..n {
                for (slot, col) in env.iter_mut().zip(&cols) {
                    *slot = col[r];
                }
                let (v, ok) = self.inner.eval_f64(&env)?;
                values.push(v);
                in_range.push(ok);
            }
            Some((values, in_range))
        })
        .ok_or_else(|| PyValueError::new_err("an operator the f64 kernels do not know"))
    }
}

/// THE TABLE's real reading of a literal token (`table::literal_real`): `(kind, a, b)` or `None`.
#[pyfunction]
fn table_literal_real(token: &str) -> Option<TableSpec> {
    table::literal_real(token)
}

/// THE TABLE's f64 reading of a literal token: the nearest double, or `None`.
#[pyfunction]
fn table_literal_f64(token: &str) -> Option<f64> {
    table::literal_f64(token)
}

/// THE TABLE's quantifier of a slot sort (`table::sort_atoms`): `[(spec, tag)]`, the tag `real`,
/// `atom` (a non-finite binding judged with no excuse) or `isolated` (a binding on the sort's
/// null set: a value there is read, an extension and a zero's sign are not).
#[pyfunction]
fn table_sort_atoms(sort: &str, permissive: bool) -> PyResult<Vec<(TableSpec, String)>> {
    let mut chars = sort.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else {
        return Err(PyValueError::new_err(format!(
            "a sort is one character: {sort:?}"
        )));
    };
    Ok(table::sort_atoms(c, permissive)
        .iter()
        .map(|(leaf, tag)| (table::leaf_spec(leaf), tag.to_string()))
        .collect())
}

/// THE TABLE's class comparison of two values' kinds (`"nan"`, `"+inf"`, `"-inf"`, `"fin"`):
/// `eq`, `EXT`, `SHRINK`, `INF-CHANGE`, or `None` when both are finite.
#[pyfunction]
fn table_compare_classes(left: &str, right: &str) -> Option<&'static str> {
    table::compare_classes(left, right).map(|c| c.name())
}

/// THE TABLE's f64 agreement of two doubles: `eq`, `EXT`, `SHRINK`, `INF-CHANGE` or
/// `REAL-CHANGE`.
#[pyfunction]
fn table_f64_agree(a: f64, b: f64) -> &'static str {
    table::f64_agree(a, b).name()
}

/// THE TABLE's f64 agreement of a fully numeric rewrite: the same double, the sign of a zero
/// included, both NaN agreeing (`table::f64_same`).
#[pyfunction]
fn table_f64_same(a: f64, b: f64) -> bool {
    table::f64_same(a, b)
}

/// A ground check's verdict (`ground_rule_verdict`): `(same_double, same_real_in_kind, reals,
/// permissive)`.
type GroundVerdict = (bool, bool, Option<bool>, bool);

/// THE GROUND CHECK of a fully numeric rule (`ground::rule_verdict`), the one the engine's fold
/// and verify-mine's gate read: `(same_double, same_real_in_kind, reals, permissive)` -- strict's
/// (a), strict's (b), the reals' comparison (`None`: unread), permissive's reading of the table at
/// float resolution. `None` where a side is no ground expression the evaluator reads.
#[pyfunction]
fn ground_rule_verdict(
    py: Python<'_>,
    lhs: Vec<String>,
    rhs: Vec<String>,
    arity: std::collections::BTreeMap<String, u8>,
) -> PyResult<Option<GroundVerdict>> {
    let ops = arity_table(arity);
    ensure_nesting(&lhs, &ops)?;
    ensure_nesting(&rhs, &ops)?;
    Ok({
        py.detach(|| ground::rule_verdict(&lhs, &rhs, &ops))
            .map(|v| (v.same_double, v.same_real_in_kind, v.reals, v.permissive))
    })
}

/// The structural f64 comparison (has the deployed algebra diverged?).
#[pyfunction]
fn table_f64_structural(a: f64, b: f64) -> &'static str {
    table::f64_structural(a, b).name()
}

/// The units in the last place between two doubles (the zeros as one); `None` across a sign
/// change.
#[pyfunction]
fn table_ulp_gap(a: f64, b: f64) -> Option<u64> {
    let g = table::ulp_gap(a, b);
    (g != u64::MAX).then_some(g)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_class::<PyCandidateLibrary>()?;
    m.add_class::<PyTableExpr>()?;
    m.add_function(wrap_pyfunction!(f64_bar_sorted, m)?)?;
    m.add_function(wrap_pyfunction!(zero_sign_bar_sorted, m)?)?;
    m.add_function(wrap_pyfunction!(answer_range_bar, m)?)?;
    m.add_function(wrap_pyfunction!(division_bar, m)?)?;
    m.add_function(wrap_pyfunction!(table_zero_sign_refusal, m)?)?;
    m.add_function(wrap_pyfunction!(table_division_refuses, m)?)?;
    m.add_function(wrap_pyfunction!(table_pole_sign, m)?)?;
    m.add_function(wrap_pyfunction!(table_two_signed_pole, m)?)?;
    m.add_function(wrap_pyfunction!(policy_ground_composite, m)?)?;
    m.add_function(wrap_pyfunction!(policy_duplicates, m)?)?;
    m.add_function(wrap_pyfunction!(table_extension_width, m)?)?;
    m.add_function(wrap_pyfunction!(collapse_spans, m)?)?;
    m.add_function(wrap_pyfunction!(nonconstant_entire, m)?)?;
    m.add_function(wrap_pyfunction!(table_evidence, m)?)?;
    m.add_function(wrap_pyfunction!(table_mode_evidence, m)?)?;
    m.add_function(wrap_pyfunction!(table_float_resolution, m)?)?;
    m.add_function(wrap_pyfunction!(table_value_set, m)?)?;
    m.add_function(wrap_pyfunction!(table_owes_at, m)?)?;
    m.add_function(wrap_pyfunction!(permissive_simplifications, m)?)?;
    m.add_function(wrap_pyfunction!(permissive_schemas, m)?)?;
    m.add_function(wrap_pyfunction!(laws, m)?)?;
    m.add_function(wrap_pyfunction!(table_literal_real, m)?)?;
    m.add_function(wrap_pyfunction!(table_literal_f64, m)?)?;
    m.add_function(wrap_pyfunction!(table_sort_atoms, m)?)?;
    m.add_function(wrap_pyfunction!(table_compare_classes, m)?)?;
    m.add_function(wrap_pyfunction!(table_f64_agree, m)?)?;
    m.add_function(wrap_pyfunction!(table_f64_same, m)?)?;
    m.add_function(wrap_pyfunction!(ground_rule_verdict, m)?)?;
    m.add_function(wrap_pyfunction!(table_f64_structural, m)?)?;
    m.add_function(wrap_pyfunction!(table_ulp_gap, m)?)?;
    m.add("TABLE_REALISED_ULP", table::REALISED_ULP)?;
    m.add("TABLE_BASE_DPS", table::BASE_DPS)?;
    m.add("TABLE_MAX_DPS", table::MAX_DPS)?;
    m.add("TABLE_F64_MAGNITUDES", table::F64_MAGNITUDES.to_vec())?;
    m.add_function(wrap_pyfunction!(core_serialization_ops, m)?)?;
    m.add_function(wrap_pyfunction!(set_interval_node_budget, m)?)?;
    m.add_function(wrap_pyfunction!(miss_counters, m)?)?;
    #[cfg(feature = "search-counters")]
    m.add_function(wrap_pyfunction!(search_counters, m)?)?;
    m.add_function(wrap_pyfunction!(mine_threads, m)?)?;
    m.add_function(wrap_pyfunction!(is_numeric_string, m)?)?;
    m.add_function(wrap_pyfunction!(reserved_numeric_spelling, m)?)?;
    m.add_function(wrap_pyfunction!(range_event, m)?)?;
    m.add_function(wrap_pyfunction!(f64_bar, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_unary, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_binary, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_unary_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_binary_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(elementary_log10, m)?)?;
    m.add("__build__", env!("SIMPLIPY_BUILD"))?;
    // The near-miss gate of the high-precision re-judgement (permissive): the
    // fraction of a pair's points that may fail f64 for it to escalate. Recorded per mine.
    m.add("NEAR_MISS_FRAC", hiprec::NEAR_MISS_FRAC)?;
    m.add(
        "ARTIFACT_ENV_SWITCHES",
        env_switches::ARTIFACT_ENV_SWITCHES.to_vec(),
    )?;
    Ok(())
}
