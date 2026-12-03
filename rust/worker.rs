//! The no-constant equivalence test + rule selection for the OFFLINE miner.
//!
//! This is the constant-FREE candidate branch of `find_rule_worker` plus the
//! winner-selection. It adds NO new numerics -- the only math is
//! `allclose_extends` (bit-exact vs numpy) -- so it is a pure control-flow port. Together with the
//! constant-fit branch (`crate::fit`) these are the two halves of the per-candidate decision,
//! assembled over the candidate library + generation + Kruskal prune into the full native miner.

use crate::eval::{allclose_extends, columns_from_row_major, Tape};
use crate::fit::Rng;
use crate::operators::Operators;

/// The non-increasing wildcard-multiplicity condition: a rule `lhs -> rhs` violates it
/// when any wildcard token (`^_\d+$`) occurs MORE times on the rhs than the lhs (it would duplicate a
/// matched subtree). Faithfully matches `^_\d+$`, so on dummy-variable (`x0`..) mining expressions it
/// is inert exactly as in Python -- selection then reduces to "fewest `<constant>` first".
pub fn violates_wildcard_multiplicity(lhs: &[String], rhs: &[String]) -> bool {
    use rustc_hash::FxHashMap;
    let is_wc = |t: &str| -> bool {
        let b = t.as_bytes();
        b.len() >= 2 && b[0] == b'_' && b[1..].iter().all(|c| c.is_ascii_digit())
    };
    let mut lhs_wc: FxHashMap<&str, i32> = FxHashMap::default();
    for t in lhs {
        if is_wc(t) {
            *lhs_wc.entry(t).or_insert(0) += 1;
        }
    }
    let mut rhs_wc: FxHashMap<&str, i32> = FxHashMap::default();
    for t in rhs {
        if is_wc(t) {
            *rhs_wc.entry(t).or_insert(0) += 1;
        }
    }
    rhs_wc
        .iter()
        .any(|(w, &c)| c > lhs_wc.get(w).copied().unwrap_or(0))
}

/// Sign-combination vectors for the source-constant test grid. `n == 0` -> a single empty
/// combo (so a const-free source still runs once).
///
/// The grid is `{-1, +1}^n` (signed-continuous magnitudes), NOT `{-1, 0, 1}^n`. A `0` entry
/// would be a measure-zero ATOM in the test data: it spuriously certifies rules true only at
/// C=0 (`pow(nan,C)->1`, `pow(x,inf)->0` via a const exponent) AND blocks true multiplicative
/// power laws that fail only at the measure-zero point C=0. By the measure-zero principle no
/// special constant value gets weight (neither 0, the additive neutral, nor C=1, the
/// multiplicative one). Sign coverage `{-1,+1}` is kept (continuous, not an atom):
/// `sqrt`/`log`/`pow` need both signs of C tested for domain reasons.
fn sign_combos(n: usize) -> Vec<Vec<f64>> {
    let signs: &[f64] = &[-1.0, 1.0];
    let mut out = vec![Vec::new()];
    for _ in 0..n {
        let mut next = Vec::with_capacity(out.len() * signs.len());
        for base in &out {
            for &s in signs {
                let mut v = base.clone();
                v.push(s);
                next.push(v);
            }
        }
        out = next;
    }
    out
}

/// Magnitudes straddling the +-1 pole thresholds where a unary op crosses 1 (asin at sin 1 ~= 0.84,
/// atanh at tanh 1 ~= 0.76, mult_k at 1/k, ...), plus small and large tails.
///
/// Retirement was tried and REJECTED: the exact reachability gate does NOT replace this grid.
/// The grid's load-bearing content is not the magnitude sweep at all -- it is the three
/// INTEGER entries {5, 30, 500}. `np.power(negative, C)` is defined iff C is an INTEGER, while
/// `pow1_3`/`pow1_5` are sign-preserving real roots (total on R), so `pow1_3(pow(x, C))` is defined
/// on x<0 exactly when C is an integer, and the rhs constant is pinned to C/k by the x>0 branch and
/// cannot repair it (`pow1_4(pow(x,4))` at x=-2: source +2.0, target -2.0, both DEFINED). That
/// failure set is measure-ZERO in C but positive-measure in x, and the source constant is
/// universally quantified -- so NO continuous sampler can find it (`const_magnitude` hits Z with
/// probability 0) and no value-class analysis sees it either.
///
/// Known costs, kept deliberately until the two fixes below land: the grid rejects some true
/// power laws for FITTER-POWER reasons (at C=+-1000 few rows of `inv(x^C)` carry fittable
/// signal), it catches some artifacts by luck rather than by construction, and it MINTS one
/// artifact of its own -- `pow(div5 C, nan) -> <constant>` exists only because div5(5.0) == 1.0
/// exactly and IEEE says pow(1, nan) = 1.
///
/// To retire it, two exact fixes are needed: (1) INTEGRALITY classes in the source-constant
/// challenge set (integers/parity/k-divisibility -- the grid's only causal content, made principled
/// and complete); (2) a BIDIRECTIONAL reachability gate: it currently checks the candidate reaches
/// every value the source reaches, but not that the candidate stays UNDEFINED where the source is.
const POLE_GRID: [f64; 26] = [
    0.02, 0.1, 0.18, 0.22, 0.24, 0.26, 0.3, 0.34, 0.4, 0.45, 0.49, 0.51, 0.6, 0.7, 0.76, 0.84, 0.9,
    0.95, 0.99, 1.01, 1.2, 1.6, 2.5, 5.0, 30.0, 500.0,
];

/// Per-challenge source-constant MAGNITUDE vectors (multiplied by the sign combos downstream, so
/// only |C| is chosen here). The `POLE_GRID` is swept on EACH constant in turn, with the OTHER
/// constants drawn randomly, so a narrow pole band in ANY single constant is exercised
/// DETERMINISTICALLY (nlc==1 reduces to a plain grid sweep). Missing such a band admits
/// step-function artifacts (`pow(asin(C), inf) -> 0`, and its multi-constant scalings
/// `* C1 pow(asin(C2), inf) -> 0`, which random sampling lands in only ~2%/draw). Fully-random
/// rounds are appended for off-grid decorrelation and joint coverage.
/// The magnitudes swept, beside `POLE_GRID`, on each constant of a source holding a 0.15 head
/// (`battery::holds_new_head`): zero and the integers, where the step heads
/// jump, `harmonic` has its poles (with the negative sign combos), `mod` divides exactly and the
/// Bessel heads have their integer orders, and a half-integer, a Bessel order of elementary
/// functions and the floor/ceil midpoint.
const POLE_GRID_STEP: [f64; 6] = [0.0, 1.0, 1.5, 2.0, 3.0, 4.0];

fn source_const_magnitudes(
    rng: &mut Rng,
    n_const: usize,
    challenges: usize,
    step: bool,
) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    let grid: Vec<f64> = if step {
        POLE_GRID
            .iter()
            .chain(POLE_GRID_STEP.iter())
            .copied()
            .collect()
    } else {
        POLE_GRID.to_vec()
    };
    for j in 0..n_const {
        for &m in grid.iter() {
            let mut v: Vec<f64> = (0..n_const).map(|_| rng.const_magnitude()).collect();
            v[j] = m;
            out.push(v);
        }
    }
    for _ in 0..challenges {
        out.push((0..n_const).map(|_| rng.const_magnitude()).collect());
    }
    out
}

/// DIRAC REFUTER for a LITERAL target. Refuter ONLY: it can subtract a rule, never license
/// one, so it is sound by construction and unsound only if read as a certificate.
///
/// WHY IT EXISTS. A variable-free `<constant>`-bearing source is quantified over its constants (a
/// constant owes a value only where its expression is finite): at every constant where the source
/// is FINITE the target must agree, in the mode's values and by the mode's agreement, and at one
/// where it is not, nothing is owed. The interval classifier answers a MEASURE question ("what is
/// the value class almost everywhere?") and the all-constant short-circuit then republished that
/// answer as an ATTAINABILITY claim ("the source is nan, full stop"). Measured consequences of that
/// republication: `pow (-1) <constant> -> nan` (false at every integer C, where the source is +-1)
/// and the IEEE absorption pairs `pow <constant> acos np.e -> nan` (false at C=1, since pow(1, nan)
/// = 1) and `pow acos np.e <constant> -> nan` (false at C=0, since pow(nan, 0) = 1) -- 22 of which
/// shipped in the queued production artifact.
///
/// A measure abstraction over C subset of R provably cannot express "C is an integer", so this
/// question does not belong to the interval layer at all: it belongs to the EXACT-POINT layer.
/// `battery::SPECIAL_CONSTS` already carries every witness needed (0, +-1, +-2, +-4, +-5, 3,
/// pi/2, pi, e) -- the integer exponents AND both absorption points -- so this adds no new tuned
/// constants, it routes an existing question to the instrument that can decide it.
///
/// SCOPE, deliberately narrow: LITERAL targets only. A `<constant>` target is NOT judged here.
/// Under a strict reading `inv <constant> -> <constant>` would die at the witness C = 0
/// (inv(0) = +inf under the one-zero convention, and +inf is DEFINED), taking the whole
/// `inv`/`log`/`atanh <constant>` family with it. Whether the constant axis inherits the data's
/// null-set tolerance is not a decision for this function.
/// The exact mathematical inverse of each LIVE unary operator, BY NAME. Used only to widen the
/// Dirac refuter's witness set; the engine already implements every one of these, so this is a
/// name mapping and not new numerics. The retired hyper-operator ring (`mult3`, `div4`, `pow2`,
/// `pow1_2`, …) is gone from this map with the vocabulary itself: its generation-2 spellings are
/// BINARY nodes with a determined operand, handled tree-aware by `sections` below. The live odd
/// roots `pow1_3`/`pow1_5` are also NOT here: their inverses have no unary spelling in any live
/// vocabulary and are spelled with binary `pow` in `slot_witnesses`.
///
/// WHY: `battery::SPECIAL_CONSTS` holds the algebraic corner points of a value (0, ±1, π/2, e, …),
/// but a source wraps its slot in operators, so the corner point of the WHOLE expression sits at
/// the INVERSE IMAGE of a corner point, not at a corner point itself. `acosh(sin(C/3))` is finite
/// only where sin(C/3) >= 1, i.e. at C = 3(π/2 + 2kπ) — an isolated set no sweep over the corner
/// points, and no dense sampling, will ever hit. Evaluating instead at 3·(π/2) finds it exactly.
/// The dev-era acceptance gate discovered this family (24 rules) precisely by composing inverses,
/// so the refuter needs the same closure to see what the gate sees.
///
/// NOTE the engine's own operator table cannot serve here: it declares no inverse for `abs`,
/// and its `acosh`/`atanh` entries say `cos`/`tan`, which are wrong.
fn inverse_unary_name(op: &str) -> Option<&'static str> {
    Some(match op {
        "neg" => "neg",
        "inv" => "inv",
        "abs" => "abs", // abs(±s) = s: `abs` itself reaches every attainable value
        "sin" => "asin",
        "cos" => "acos",
        "tan" => "atan",
        "asin" => "sin",
        "acos" => "cos",
        "atan" => "tan",
        "sinh" => "asinh",
        "cosh" => "acosh",
        "tanh" => "atanh",
        "asinh" => "sinh",
        "acosh" => "cosh",
        "atanh" => "tanh",
        "exp" => "log",
        "log" => "exp",
        _ => return None,
    })
}

/// End of the prefix subtree starting at `start` (one past its last token). Saturates at
/// `tokens.len()` on malformed input; the caller checks completeness.
fn prefix_subtree_end(tokens: &[String], start: usize, ops: &Operators) -> usize {
    let mut idx = start;
    let mut need = 1usize;
    while need > 0 && idx < tokens.len() {
        need -= 1;
        need += ops.arity_of(&tokens[idx]).unwrap_or(0) as usize;
        idx += 1;
    }
    idx
}

/// A subtree the engine can fold to one value with no free axis: no `<constant>` slot and
/// `evaluate_constant_subtree` succeeds (which excludes variables and wildcards -- their
/// tokens are not resolvable leaves).
fn determined_operand(tokens: &[String], ops: &Operators) -> bool {
    !tokens.iter().any(|t| t == "<constant>")
        && crate::numeric::evaluate_constant_subtree(tokens, ops).is_some()
}

/// One-operand SECTIONS of the source's binary nodes: a binary node `op(a, b)` with exactly one
/// determined operand is the unary map x ↦ op(x, b̂) (or x ↦ op(â, x)) on its free side. The
/// retired hyper-operator ring spelled exactly these sections as unary NAMES (`mult3(x)` for
/// `* x 3`, `pow2(x)` for `pow x 2`); generation 2 spells them as trees, so the witness closure
/// must read them from the tree. Returns `(op, determined-operand tokens, operand-is-first)`.
fn sections(source: &[String], ops: &Operators) -> Vec<(String, Vec<String>, bool)> {
    let mut out = Vec::new();
    for i in 0..source.len() {
        if ops.arity_of(&source[i]) != Some(2) {
            continue;
        }
        let a0 = i + 1;
        let a1 = prefix_subtree_end(source, a0, ops);
        let b1 = prefix_subtree_end(source, a1, ops);
        if b1 > source.len() || a1 > source.len() {
            continue; // malformed tail: not a section
        }
        let (a, b) = (&source[a0..a1], &source[a1..b1]);
        let (da, db) = (determined_operand(a, ops), determined_operand(b, ops));
        // both determined -> the node folds whole (no free side); neither -> no section
        if da != db {
            let (lit, lit_first) = if da {
                (a.to_vec(), true)
            } else {
                (b.to_vec(), false)
            };
            out.push((source[i].clone(), lit, lit_first));
        }
    }
    out
}

/// Push a finite, not-yet-present witness value.
fn push_witness(w: &mut Vec<f64>, v: f64) {
    if v.is_finite() && !w.contains(&v) {
        w.push(v);
    }
}

/// Evaluate an inverse-image expression with the engine's own numerics; `None` = unevaluable,
/// which simply contributes no witness (witnesses are sound by construction: every pushed value
/// is a legitimate constant instantiation, however it was found).
fn eval_witness(expr: Vec<String>, ops: &Operators) -> Option<f64> {
    crate::numeric::evaluate_constant_subtree(&expr, ops)
        .and_then(|t| crate::numeric::leaf_value(&t))
}

/// Witnesses for one `<constant>` slot: the special constants themselves, PLUS the inverse image
/// of each special constant under every unary operator AND every one-operand binary section that
/// appears in the source. One level of inversion is what the dev-era acceptance gate's `atom`
/// tier used and what closes the observed family.
fn slot_witnesses(source: &[String], ops: &Operators) -> Vec<f64> {
    // CORNER VALUES first, then their inverse images. Keeping the two stages separate is what
    // makes the closure reach `acosh(cos(exp(C)))`, whose witness is log(2*pi): 2*pi is a corner
    // of `cos`, and the witness is that corner pulled back through `exp`. Enriching AFTER the
    // inversion cannot produce it.
    // The trig corners are k*pi/2 -- exactly the zeros and extrema of sin and cos, i.e. the
    // operators' own structure. SPECIAL_CONSTS carries only pi/2 and pi, so `cos` never reaches
    // its +1 corners (2k*pi) without this.
    let mut corners: Vec<f64> = crate::battery::SPECIAL_CONSTS.to_vec();
    for k in -5i32..=5 {
        let c = f64::from(k) * std::f64::consts::FRAC_PI_2;
        if !corners.contains(&c) {
            corners.push(c);
        }
    }
    let mut w: Vec<f64> = corners.clone();
    for tok in source {
        // LIVE odd roots: inverse spelled with BINARY pow (`pow3` is a retired name that no
        // live engine evaluates; `pow s 3` is the same function on every engine).
        let odd_power: Option<&str> = match tok.as_str() {
            "pow1_3" => Some("3"),
            "pow1_5" => Some("5"),
            _ => None,
        };
        if let Some(k) = odd_power {
            for &s in corners.iter() {
                let expr = vec![
                    "pow".to_string(),
                    crate::numeric::py_float_repr(s),
                    k.to_string(),
                ];
                if let Some(v) = eval_witness(expr, ops) {
                    push_witness(&mut w, v);
                }
            }
            continue;
        }
        // The step heads jump at the integers and `harmonic` has its poles at the negative
        // ones: each corner's integer neighbours and their float neighbours are witnesses.
        if matches!(tok.as_str(), "floor" | "ceil" | "harmonic") {
            for &s in corners.iter() {
                if s.is_finite() {
                    for k in [s.floor(), s.ceil()] {
                        push_witness(&mut w, k);
                        push_witness(&mut w, crate::interval::step_down(k));
                        push_witness(&mut w, crate::interval::step_up(k));
                    }
                }
            }
            continue;
        }
        let Some(inv) = inverse_unary_name(tok) else {
            continue;
        };
        for &s in corners.iter() {
            // Evaluate the inverse operator with the engine's own numerics.
            let expr = vec![inv.to_string(), crate::numeric::py_float_repr(s)];
            if let Some(v) = eval_witness(expr, ops) {
                push_witness(&mut w, v);
                // Inverting a PERIODIC operator returns only the principal branch, so add the
                // period shifts too -- again the operator's own structure, not a tuned value.
                let period = match inv {
                    "asin" | "acos" => Some(std::f64::consts::TAU),
                    "atan" => Some(std::f64::consts::PI),
                    _ => None,
                };
                if let Some(p) = period {
                    for k in [1.0f64, -1.0, 2.0] {
                        push_witness(&mut w, v + k * p);
                    }
                }
            }
        }
    }
    // BINARY SECTIONS (the generation-2 spellings of the retired unary ring): pull each corner
    // back through x ↦ op(x, ĉ) / x ↦ op(ĉ, x). The determined operand's tokens are spliced
    // VERBATIM into the inverse expression so the engine evaluates exactly what the source
    // spells (`np.pi`, `neg 2`, folded subtrees -- all resolve natively).
    for (op, lit, lit_first) in sections(source, ops) {
        for &s in corners.iter() {
            let sr = crate::numeric::py_float_repr(s);
            let mut exprs: Vec<Vec<String>> = Vec::new();
            let prefix = |head: &[&str], tail_lit: bool| -> Vec<String> {
                // tail_lit: [head..., lit...] ; else [head[0], lit..., head[1..]...]
                let mut e: Vec<String> = Vec::new();
                if tail_lit {
                    e.extend(head.iter().map(|t| t.to_string()));
                    e.extend(lit.iter().cloned());
                } else {
                    e.push(head[0].to_string());
                    e.extend(lit.iter().cloned());
                    e.extend(head[1..].iter().map(|t| t.to_string()));
                }
                e
            };
            match (op.as_str(), lit_first) {
                // c*x and x*c: preimage s/c
                ("*", _) => exprs.push(prefix(&["/", &sr], true)),
                // x/c: preimage s*c;  c/x: preimage c/s
                ("/", false) => exprs.push(prefix(&["*", &sr], true)),
                ("/", true) => exprs.push(prefix(&["/", &sr], false)),
                // c+x and x+c: preimage s-c
                ("+", _) => exprs.push(prefix(&["-", &sr], true)),
                // x-c: preimage s+c;  c-x: preimage c-s
                ("-", false) => exprs.push(prefix(&["+", &sr], true)),
                ("-", true) => exprs.push(prefix(&["-", &sr], false)),
                // pow(x, c): integer c -> rootn(s, c); non-integer c -> pow(s, 1/c)
                // (whichever arm applies evaluates; the other folds to nan and is dropped)
                ("pow", false) => {
                    exprs.push(prefix(&["rootn", &sr], true));
                    exprs.push(prefix(&["pow", &sr, "/", "1"], true));
                }
                // pow(c, x): preimage log_c(s) = log(s)/log(c)
                ("pow", true) => exprs.push(prefix(&["/", "log", &sr, "log"], true)),
                // rootn(x, c): preimage pow(s, c). (rootn(c, x) needs only INTEGER witnesses
                // -- the index is nan off the integers -- and SPECIAL_CONSTS carries those.)
                ("rootn", false) => exprs.push(prefix(&["pow", &sr], true)),
                // atan2(x, c): preimage c*tan(s);  atan2(c, x): preimage c/tan(s)
                ("atan2", false) => exprs.push(prefix(&["*", "tan", &sr], true)),
                ("atan2", true) => exprs.push(prefix(&["/", "tan", &sr], false)),
                // mod(x, c): preimages s + k*c, the multiples of c among them
                ("mod", false) => {
                    for k in ["-2", "-1", "0", "1", "2"] {
                        exprs.push(prefix(&["+", &sr, "*", k], true));
                    }
                }
                // max/min(x, c) and (c, x): s itself, and the kink at c
                ("max" | "min", _) => {
                    exprs.push(vec![sr.clone()]);
                    exprs.push(lit.clone());
                }
                _ => {}
            }
            for expr in exprs {
                if let Some(v) = eval_witness(expr, ops) {
                    push_witness(&mut w, v);
                    // The even-power/even-root twin preimage: pow(-v, 2k) = pow(v, 2k). For the
                    // other sections -v is merely one more sound probe value.
                    push_witness(&mut w, -v);
                }
            }
        }
    }
    w
}

fn dirac_refutes_literal(
    source: &[String],
    target: &[String],
    ops: &Operators,
    mode: crate::engine::RuleMode,
) -> bool {
    if target.len() != 1 {
        return false;
    }
    let Some(want) = crate::numeric::leaf_value(&target[0]) else {
        return false; // target is not a literal (e.g. `<constant>`): out of scope, see above
    };
    let slots: usize = source.iter().filter(|t| t.as_str() == "<constant>").count();
    // Every `<constant>` occurrence is its own fitted parameter, so the witness set is a product.
    // Capped at 2 slots: 18^2 = 324 folds is already generous for a mint-time refuter.
    if slots == 0 || slots > 2 {
        return false;
    }
    // One slot: the closed witness set (specials + inverse images). Two slots: the closure would
    // be quadratic, so the cross product stays on the plain specials and the closure is applied to
    // the first slot only -- the observed family is single-slot.
    let closed = slot_witnesses(source, ops);
    let w: &[f64] = if slots == 1 {
        &closed
    } else {
        &crate::battery::SPECIAL_CONSTS
    };
    let sp = &crate::battery::SPECIAL_CONSTS;
    let total = if slots == 1 {
        w.len()
    } else {
        w.len() * sp.len()
    };
    for idx in 0..total {
        let (a, b) = if slots == 1 {
            (w[idx], 0.0)
        } else {
            (w[idx % w.len()], sp[idx / w.len()])
        };
        let mut seen = 0usize;
        let mut toks: Vec<String> = Vec::with_capacity(source.len());
        for t in source {
            if t == "<constant>" {
                toks.push(crate::numeric::py_float_repr(if seen == 0 { a } else { b }));
                seen += 1;
            } else {
                toks.push(t.clone());
            }
        }
        // The source's value at the witness in the mode's values: f64's fold (the engine's own
        // kernels), permissive's the reals' value as its nearest double; `None` (unfoldable,
        // unreadable) is no evidence.
        let Some(got) = constant_value(&toks, ops, mode) else {
            continue;
        };
        // Owed only where the source is finite there, and by the mode's agreement (within 8 units
        // in the last place: float64's in f64, the reals' at float resolution in permissive).
        // f64's second reading (`battery::kind_holds`) passes two finite values where the reals
        // give the source a value at the witness (the target is a literal) and agree there.
        let second = || {
            let real = std::cell::OnceCell::new();
            let real = || {
                *real
                    .get_or_init(|| constant_value(&toks, ops, crate::engine::RuleMode::Permissive))
            };
            matches!(mode, crate::engine::RuleMode::Strict)
                && crate::battery::kind_holds(
                    got,
                    want,
                    || real().map(|r| !r.is_nan()),
                    || real().map(|r| crate::table::f64_agree(r, want) == crate::table::Cmp::Eq),
                )
        };
        if got.is_finite()
            && crate::table::f64_agree(got, want) != crate::table::Cmp::Eq
            && !second()
        {
            return true; // one Dirac witness disagrees => REFUTED
        }
    }
    false
}

/// A variable-free expression's value in the mode's values (the Dirac refuter's reading): f64's,
/// the engine's own fold (`numeric::evaluate_constant_subtree`); permissive's, the reals' value
/// rounded to the nearest double, read by the table at two precisions that agree. `None` where it
/// cannot be read.
fn constant_value(
    tokens: &[String],
    ops: &Operators,
    mode: crate::engine::RuleMode,
) -> Option<f64> {
    if matches!(mode, crate::engine::RuleMode::Strict) {
        let tok = crate::numeric::evaluate_constant_subtree(tokens, ops)?;
        return crate::numeric::leaf_value(&tok);
    }
    let arity: std::collections::HashMap<String, u8> = tokens
        .iter()
        .filter_map(|t| ops.arity_of(t).map(|a| (t.clone(), a)))
        .collect();
    let e = crate::table::Expr::compile(tokens, &[], &arity).ok()?;
    let mut seen: Vec<f64> = Vec::with_capacity(2);
    for dps in [50, 120] {
        let v = e.eval_float_resolution(&[], dps)?.value?;
        let mut ctx = crate::table::Ctx::new(dps)?;
        seen.push(match crate::table::class_of(&v) {
            (true, _) => f64::NAN,
            (_, Some(up)) => {
                if up {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            }
            _ => crate::table::nearest_f64(&v, &mut ctx)?,
        });
    }
    (seen[0].to_bits() == seen[1].to_bits() || (seen[0].is_nan() && seen[1].is_nan()))
        .then_some(seen[1])
}

/// DIAGNOSTIC: `SIMPLIPY_GATE_TRACE="<source tokens>"` prints every gate rejection for that
/// source (the instance's source constants, the candidate + its fitted constants, the witness
/// width). Debug only -- unset in any real mine.
fn gate_trace() -> Option<&'static String> {
    static T: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    T.get_or_init(|| std::env::var("SIMPLIPY_GATE_TRACE").ok())
        .as_ref()
}

/// One step of a scan: the candidate considered (empty for a step on the source itself or on
/// an emitted target), the target it emits (empty where it emits none), and the verdict -- the
/// pre-filter that rejected the candidate, `certified`, or the acceptance's answer on the
/// target (`licensed` or the refusal's name).
pub type ScanStep = (Vec<String>, Vec<String>, &'static str);

/// A candidate's refusal by `certify_candidate`: the check that made it, and the target it
/// refused where that is not the candidate itself (a resolved literal), else empty.
type Refused = (&'static str, Vec<String>);

thread_local! {
    static SCAN_TRACE: std::cell::RefCell<Option<Vec<ScanStep>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `f` with this thread's scan recording its steps (`note`), and returns them beside
/// `f`'s result: the pairs a scan considers, each with the verdict that decided it.
pub fn traced<R>(f: impl FnOnce() -> R) -> (R, Vec<ScanStep>) {
    SCAN_TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
    let out = f();
    let steps = SCAN_TRACE
        .with(|t| t.borrow_mut().take())
        .unwrap_or_default();
    (out, steps)
}

/// Records one step of the scan where a trace is open on this thread (`traced`).
pub(crate) fn note(candidate: &[String], target: &[String], verdict: &'static str) {
    SCAN_TRACE.with(|t| {
        if let Some(steps) = t.borrow_mut().as_mut() {
            steps.push((candidate.to_vec(), target.to_vec(), verdict));
        }
    });
}

/// WITNESS SNAPPING (see `battery::snap_candidates`): the shipped rule's
/// exists-witness set contains the integer/half-integer snap of the fitted constants
/// whenever the snap still fits, and deployment realizes the rule AT the snap -- so the
/// gates downstream of the fit must test it too (a raw `pow(x, 2.9999999999999996)` witness is NaN on
/// x < 0 and hides the half-line extension the snapped 3.0 creates). Adoption uses the
/// fit's own accept semantics -- `allclose_extends` with the hiprec rescue on near-miss
/// rows (the raw witness itself was often accepted only through the rescue: saturation
/// rows like `log(pow(x, y))` at f64-overflowing powers) -- with ONE relaxation: an
/// infinity's SIGN never vetoes adoption. Under the contract's ONE-zero doctrine (zero
/// sign erased) `pow(0, -1) = +inf`, and the deployed `-0.0` corner rows' sign residue is
/// a known, accepted gap: `exp(neg(log(-0.0))) = +inf` vs `pow(-0.0, -1.0) = -inf` must
/// not veto the witness -1.0 (observed live: the whole `-> pow(?0, -1)` extension family
/// kept its unsnapped raw witness and slipped the domain gate).
#[allow(clippy::too_many_arguments)]
fn adopt_snapped_witness(
    cand_tape: &Tape,
    cand_tokens: &[String],
    source_tokens: &[String],
    src_params: &[f64],
    ops: &Operators,
    var_names: &[String],
    cols: &[Vec<f64>],
    n_rows: usize,
    y_src: &[f64],
    src_events: Option<&[bool]>,
    fitted: Vec<f64>,
    rtol: f64,
    atol: f64,
    lane: Lane,
) -> Vec<f64> {
    let Some(snapped) = crate::battery::snap_candidates(&fitted) else {
        return fitted;
    };
    let (y_fit, cand_events) = if lane.rescue() {
        (cand_tape.eval_columns(cols, &snapped, n_rows), None)
    } else {
        events_if_any(cand_tape.eval_columns_events(cols, &snapped, n_rows))
    };
    // one-zero relaxation: an (inf, inf) row pair passes regardless of sign -- feed the
    // downstream checks the candidate's own value there so neither vetoes the pair
    let y_adj: Vec<f64> = y_src
        .iter()
        .zip(&y_fit)
        .map(|(&a, &b)| {
            if a.is_infinite() && b.is_infinite() {
                b
            } else {
                a
            }
        })
        .collect();
    let ok = allclose_extends(&y_adj, &y_fit, rtol, atol)
        || if lane.rescue() {
            crate::hiprec::rescue(
                &y_adj,
                &y_fit,
                source_tokens,
                src_params,
                cand_tokens,
                &snapped,
                ops,
                var_names,
                cols,
                rtol,
                atol,
                lane.excuses_isolated_infinity(),
            )
        } else {
            f64_range_rescue(
                &y_adj,
                &y_fit,
                src_events,
                cand_events.as_deref(),
                source_tokens,
                src_params,
                cand_tokens,
                &snapped,
                ops,
                var_names,
                cols,
                rtol,
                atol,
            )
        };
    if ok {
        snapped
    } else {
        fitted
    }
}

/// An evaluation's values with its range-event marks (`Tape::eval_columns_events`), the marks
/// dropped when no row has one: most expressions never leave the range on the mine's rows.
fn events_if_any((y, events): (Vec<f64>, Vec<bool>)) -> (Vec<f64>, Option<Vec<bool>>) {
    let any = events.iter().any(|&e| e);
    (y, any.then_some(events))
}

/// THE f64 RANGE STANDARD on one instance (`hiprec::range_rescue`), the two sides' range events
/// merged: a row where an operation of either side overflowed or underflowed may carry the true
/// value instead of the evaluator's. With no event on either side, f64's own verdict stands.
#[allow(clippy::too_many_arguments)]
fn f64_range_rescue(
    y_src: &[f64],
    y_cand: &[f64],
    src_events: Option<&[bool]>,
    cand_events: Option<&[bool]>,
    source: &[String],
    src_params: &[f64],
    cand_tokens: &[String],
    cand_params: &[f64],
    ops: &Operators,
    var_names: &[String],
    cols: &[Vec<f64>],
    rtol: f64,
    atol: f64,
) -> bool {
    if src_events.is_none() && cand_events.is_none() {
        return false;
    }
    crate::hiprec::range_rescue(
        y_src,
        y_cand,
        src_events,
        cand_events,
        source,
        src_params,
        cand_tokens,
        cand_params,
        ops,
        var_names,
        cols,
        rtol,
        atol,
    )
}

/// Literal resolution: pin a matched Const-bearing candidate's slots to literal
/// tokens, for a const-FREE source (whose slot values are fixed reals, not existential
/// families). The fit's witness only SEEDS the pin -- its last bits are least-squares
/// noise (measured: the log-linear closed form landed ~20 ulp off `e^pi`) -- so the
/// shipped value is found by ROOT-FINDING at the miner's arbiter precision
/// (`hiprec::point_diff`, 1024 bits): on a probe row, `g(c) = target(c) - source` is
/// sign-bisected over the f64 grid (monotone ulp-key space) inside a geometrically
/// expanded bracket around the witness, converging to the adjacent f64 pair straddling
/// the true constant; the smaller-residual side is the correctly-rounded literal. A
/// SECOND probe row must then confirm the choice against both ulp neighbors.
/// Deterministic: a pure function of (witness, candidate, source, X). Fail closed
/// (`None`): a vacuous witness, a non-finite or multi-slot witness (a multi-slot fit on
/// a const-free source carries no per-slot identifiability certificate), no bracketing
/// probe row, or a confirm row that prefers a neighbor.
fn resolve_const_slots(
    cand_tokens: &[String],
    witness: Option<&[f64]>,
    source: &[String],
    ops: &Operators,
    var_names: &[String],
    x_cols: &[Vec<f64>],
    y_src: &[f64],
) -> Option<Vec<String>> {
    let w = witness?;
    let n_slots = cand_tokens
        .iter()
        .filter(|t| t.as_str() == "<constant>")
        .count();
    if n_slots != 1 || w.len() != 1 || !w[0].is_finite() {
        return None;
    }
    let g = |c: f64, row: usize| -> Option<crate::hiprec::ArbFloat> {
        crate::hiprec::point_diff(source, &[], cand_tokens, &[c], ops, var_names, x_cols, row)
    };
    // Try to PIN on one row, CONFIRM on a later one; a row that cannot bracket (target
    // locally insensitive to the slot, or unevaluable) is skipped. At most a handful of
    // rows are consulted -- resolution runs once per accepted candidate.
    const MAX_PIN_ROWS: usize = 8;
    let mut pinned: Option<f64> = None;
    let mut rows_tried = 0usize;
    for (row, ys) in y_src.iter().enumerate() {
        if !ys.is_finite() {
            continue;
        }
        match pinned {
            None => {
                rows_tried += 1;
                if rows_tried > MAX_PIN_ROWS {
                    return None;
                }
                match pin_root_on_row(&g, w[0], row) {
                    Some(c) => pinned = Some(c),
                    None => {
                        if gate_trace().is_some_and(|t| source.join(" ").starts_with(t.as_str())) {
                            eprintln!("RESOLVE-DBG pin failed row={row} w={}", w[0]);
                        }
                    }
                }
            }
            Some(c) => {
                // Confirm: this row must not strictly prefer either ulp neighbor.
                let (r, ru, rd) = (
                    g(c, row)?,
                    g(key_f64(f64_key(c).wrapping_add(1)), row)?,
                    g(key_f64(f64_key(c).wrapping_sub(1)), row)?,
                );
                if crate::hiprec::residual_lt(&ru, &r) || crate::hiprec::residual_lt(&rd, &r) {
                    if gate_trace().is_some_and(|t| source.join(" ").starts_with(t.as_str())) {
                        eprintln!("RESOLVE-DBG confirm refused row={row} c={c}");
                    }
                    return None;
                }
                let tok = crate::numeric::py_float_repr(c);
                return Some(
                    cand_tokens
                        .iter()
                        .map(|t| {
                            if t == "<constant>" {
                                tok.clone()
                            } else {
                                t.clone()
                            }
                        })
                        .collect(),
                );
            }
        }
    }
    None
}

/// Monotone bijection f64 <-> u64 over the finite total order (negative floats' bit
/// patterns order in reverse; flipping them makes ulp arithmetic a plain +-1 on keys).
fn f64_key(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 {
        !b
    } else {
        b | (1u64 << 63)
    }
}

fn key_f64(k: u64) -> f64 {
    if k >> 63 == 1 {
        f64::from_bits(k & !(1u64 << 63))
    } else {
        f64::from_bits(!k)
    }
}

/// Sign-bisection of `g` on one probe row: expand a bracket around the witness key
/// geometrically (1, 2, 4, ... ulp, capped at 2^24 -- least-squares witnesses sit within
/// rtol of the truth, orders of magnitude inside the cap) until the endpoints' signs
/// differ, then bisect the integer key interval to the adjacent f64 pair and return the
/// smaller-residual side. `None`: unevaluable g, a non-finite bracket endpoint, or no
/// sign change inside the cap (this row cannot see the root).
fn pin_root_on_row(
    g: &dyn Fn(f64, usize) -> Option<crate::hiprec::ArbFloat>,
    w: f64,
    row: usize,
) -> Option<f64> {
    let sign = |v: &crate::hiprec::ArbFloat| -> i8 {
        if v.is_zero() {
            0
        } else if v.is_negative() {
            -1
        } else {
            1
        }
    };
    let gw = g(w, row)?;
    if sign(&gw) == 0 {
        return Some(w); // exact at arbiter precision
    }
    let wk = f64_key(w);
    let (mut lo, mut hi): (u64, u64);
    let (mut g_lo, mut g_hi): (crate::hiprec::ArbFloat, crate::hiprec::ArbFloat);
    let mut step = 1u64;
    const MAX_STEP: u64 = 1 << 24;
    loop {
        let (nlo, nhi) = (wk.saturating_sub(step), wk.saturating_add(step));
        let (clo, chi) = (key_f64(nlo), key_f64(nhi));
        if !clo.is_finite() || !chi.is_finite() {
            return None;
        }
        (g_lo, g_hi) = (g(clo, row)?, g(chi, row)?);
        (lo, hi) = (nlo, nhi);
        if sign(&g_lo) == 0 {
            return Some(clo);
        }
        if sign(&g_hi) == 0 {
            return Some(chi);
        }
        if sign(&g_lo) != sign(&g_hi) {
            break;
        }
        if step >= MAX_STEP {
            return None; // no bracket: this row cannot see the root
        }
        step <<= 1;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let gm = g(key_f64(mid), row)?;
        match sign(&gm) {
            0 => return Some(key_f64(mid)),
            s if s == {
                if g_lo.is_negative() {
                    -1
                } else {
                    1
                }
            } =>
            {
                lo = mid;
                g_lo = gm;
            }
            _ => {
                hi = mid;
                g_hi = gm;
            }
        }
    }
    Some(if crate::hiprec::residual_lt(&g_lo, &g_hi) {
        key_f64(lo)
    } else {
        key_f64(hi)
    })
}

/// THE FIT AT ONE INSTANCE of the source's constants (`inst_params`, the source's values `y` on
/// `cols`, its range events `ev_src`): `Some(Some(c))`, the witness the mode accepts at `c`;
/// `Some(None)`, a vacuous fit that determined no constants; `None`, no witness found. A near
/// miss is read as the mode reads one: f64 by its range standard, the other modes by the table
/// at the robust refit. The drawn instances and the special constants are fitted alike. A
/// collapse of the source (`collapse`) is read at its own witness first, the values of the
/// subtrees it replaces, as the search would accept a witness it found. `fits`: the candidate's
/// fits the lanes share (`Fits`), with this instance's index and whether a fit made there by the
/// other lane is this lane's too.
#[allow(clippy::too_many_arguments)]
fn fit_instance(
    cand: &CandEntry,
    cols: &[Vec<f64>],
    n_rows: usize,
    y: &[f64],
    ev_src: Option<&[bool]>,
    source: &[String],
    inst_params: &[f64],
    collapse: Option<&crate::fit::CollapseWitness>,
    ops: &Operators,
    var_names: &[String],
    rtol: f64,
    atol: f64,
    retries: usize,
    seed: u64,
    lane: Lane,
    fits: Option<(&Fits, usize, bool)>,
) -> Option<Option<Vec<f64>>> {
    let rescue = lane.rescue();
    if let Some(d) = collapse
        .filter(|_| y.iter().any(|v| v.is_finite()))
        .and_then(|w| w.at(inst_params))
    {
        let fitted = cand.tape.eval_columns(cols, &d, n_rows);
        if crate::eval::allclose_extends(y, &fitted, rtol, atol) {
            return Some(Some(d));
        }
    }
    let fit = || {
        crate::fit::exist_constants_fit_prepared(
            &cand.tape,
            cand.linearity,
            cols,
            n_rows,
            y,
            rtol,
            atol,
            retries,
            seed,
            cand.loglin.as_ref().map(|(f, t)| (*f, t)),
        )
    };
    let verdict = match fits {
        Some((fits, inst, shared)) => fits.at(inst, shared, fit),
        None => fit(),
    };
    match verdict {
        crate::fit::FitVerdict::Pass(c) => Some(c),
        crate::fit::FitVerdict::Fail => None,
        // f64 does not escalate a near miss: the deployed evaluator's values decide,
        // except at the rows where an operation of either side overflows or
        // underflows, where the true value is accepted at the fitted constants (the
        // f64 range standard, `f64_range_rescue`).
        crate::fit::FitVerdict::NearMiss(c0) if !rescue => {
            let (y_fit, ev_fit) = events_if_any(cand.tape.eval_columns_events(cols, &c0, n_rows));
            if f64_range_rescue(
                y,
                &y_fit,
                ev_src,
                ev_fit.as_deref(),
                source,
                inst_params,
                &cand.tokens,
                &c0,
                ops,
                var_names,
                cols,
                rtol,
                atol,
            ) {
                Some(Some(c0))
            } else {
                None
            }
        }
        // FIT-ARM ESCALATION: a true constant-bearing rule whose SOURCE
        // f64 evaluation is corrupted on a few rows (atanh(tanh(C*x)) -> C*x) fails
        // the fit with CONTAMINATED constants (the corrupted rows pull the least
        // squares), so first recover the majority fit by robust median trimming
        // (`fit::refit_robust`), then re-judge the rows that still fail -- at P bits,
        // at the refit constants (a legitimate "constants exist" witness).
        // `hiprec::rescue` applies its own near-miss cost gate.
        crate::fit::FitVerdict::NearMiss(c0) => {
            match crate::fit::refit_robust(
                &cand.tape,
                cand.linearity,
                cols,
                n_rows,
                y,
                &c0,
                rtol,
                atol,
            ) {
                None => None, // no small-outlier consensus: keep the f64 reject
                Some(c1) => {
                    let y_fit = cand.tape.eval_columns(cols, &c1, n_rows);
                    if crate::hiprec::rescue(
                        y,
                        &y_fit,
                        source,
                        inst_params,
                        &cand.tokens,
                        &c1,
                        ops,
                        var_names,
                        cols,
                        rtol,
                        atol,
                        lane.excuses_isolated_infinity(),
                    ) {
                        Some(Some(c1))
                    } else {
                        None
                    }
                }
            }
        }
    }
}

/// THE WITNESS IN THE REALS of a one-constant target at one instance of the source (its
/// constants `src_params`, its float64 values `y_src` on `cols`): float64's fitted witness pinned
/// at the arbiter precision (`pin_root_on_row` on `hiprec::point_diff`), the double nearest to the
/// root, on the first of a few finite rows that brackets it. `None` for a witness of several
/// constants, or where no row brackets the root.
#[allow(clippy::too_many_arguments)]
fn witness_in_reals(
    cand_tokens: &[String],
    witness: &[f64],
    source: &[String],
    src_params: &[f64],
    ops: &Operators,
    var_names: &[String],
    cols: &[Vec<f64>],
    y_src: &[f64],
) -> Option<Vec<f64>> {
    const MAX_PIN_ROWS: usize = 8;
    let [w] = witness else { return None };
    if !w.is_finite() {
        return None;
    }
    let g = |c: f64, row: usize| -> Option<crate::hiprec::ArbFloat> {
        crate::hiprec::point_diff(
            source,
            src_params,
            cand_tokens,
            &[c],
            ops,
            var_names,
            cols,
            row,
        )
    };
    y_src
        .iter()
        .enumerate()
        .filter(|(_, y)| y.is_finite())
        .take(MAX_PIN_ROWS)
        .find_map(|(row, _)| pin_root_on_row(&g, *w, row))
        .map(|c| vec![c])
}

/// Evaluate both sides of one certified instance on the special battery and apply the
/// special-point row semantics (`battery::rows_consistent`). `true` when there is nothing
/// to check (no battery: variable-free source).
#[allow(clippy::too_many_arguments)]
fn battery_rows_ok(
    src_tape: &Tape,
    source_tokens: &[String],
    src_params: &[f64],
    cand_tape: &Tape,
    cand_tokens: &[String],
    cand_params: &[f64],
    battery: Option<&crate::battery::SpecialBattery>,
    ops: &Operators,
    var_names: &[String],
    rtol: f64,
    atol: f64,
    mode: crate::engine::RuleMode,
) -> bool {
    let Some(sb) = battery else { return true };
    let f64_range = matches!(mode, crate::engine::RuleMode::Strict);
    // f64's range standard (`numeric::RangeKind`): a special point where an operation of
    // either side overflows or underflows may carry the true value.
    let (y_s, y_c, events) = if f64_range {
        let (y_s, e_s) = src_tape.eval_columns_events(&sb.cols, src_params, sb.n_rows);
        let (y_c, e_c) = cand_tape.eval_columns_events(&sb.cols, cand_params, sb.n_rows);
        let events: Vec<bool> = e_s.iter().zip(&e_c).map(|(a, b)| *a || *b).collect();
        (y_s, y_c, Some(events))
    } else {
        (
            src_tape.eval_columns(&sb.cols, src_params, sb.n_rows),
            cand_tape.eval_columns(&sb.cols, cand_params, sb.n_rows),
            None,
        )
    };
    crate::battery::rows_consistent(
        &y_s,
        &y_c,
        events.as_deref(),
        sb,
        source_tokens,
        src_params,
        cand_tokens,
        cand_params,
        ops,
        var_names,
        rtol,
        atol,
        mode,
    )
}

/// Winner selection: among matched candidates prefer the FEWEST `<constant>`s
/// (stable -> discovery-order tiebreak), skip any that violate wildcard multiplicity, and if the
/// chosen target is bare `<constant>` while the source is all-numeric, fold to the literal value.
///
/// `accept` is the CALLER's acceptance criterion (the serve-time reduction ordering in the
/// mine and certify paths), threaded INTO the selection: a refused candidate asks for the
/// next one instead of vetoing the whole selection (the enumeration doctrine
/// applied to candidate selection). It judges the candidate's FINAL spelling,
/// i.e. after the bare-`<constant>` literal fold.
pub fn select_best(
    source: &[String],
    mut matches: Vec<Vec<String>>,
    ops: &Operators,
    accept: Option<AcceptFn<'_>>,
) -> Option<Vec<String>> {
    if matches.is_empty() {
        return None;
    }
    // stable sort by <constant> count (Vec::sort_by_key is stable, matching Python's sorted()).
    matches.sort_by_key(|c| c.iter().filter(|t| t.as_str() == "<constant>").count());
    for cand in matches {
        if violates_wildcard_multiplicity(source, &cand) {
            continue;
        }
        let mut chosen = cand;
        if chosen.len() == 1 && chosen[0] == "<constant>" {
            let leaves: Vec<&String> = source.iter().filter(|t| !ops.is_operator(t)).collect();
            if !leaves.is_empty() && leaves.iter().all(|t| crate::utils::is_numeric_string(t)) {
                if let Some(tok) = crate::numeric::evaluate_constant_subtree(source, ops) {
                    chosen = vec![tok];
                }
            }
        }
        if let Some(f) = accept {
            if !f(&chosen) {
                continue;
            }
        }
        return Some(chosen);
    }
    None
}

/// A caller-supplied target-acceptance predicate (`find_rule_with_lib`'s `accept` /
/// `accept_resolved`).
pub type AcceptFn<'a> = &'a dyn Fn(&[String]) -> bool;

/// A precompiled candidate (an entry of [`CandidateLibrary`]).
struct CandEntry {
    tokens: Vec<String>,
    var_mask: u32,
    n_const: usize,
    linearity: crate::fit::Linearity,
    tape: Tape,
    y_const_free: Option<Vec<f64>>,
    /// The rows of `y_const_free` where an operation overflowed or underflowed
    /// (`numeric::RangeKind`), `None` when there is none: f64's range standard reads them.
    events_const_free: Option<Vec<bool>>,
    /// count_finite(y_const_free) precomputed at library build (0 for const-bearing candidates):
    /// the informativeness gate rejects vacuous (all-NaN/inf) candidates before any comparison.
    finite_y: usize,
    /// Precomputed log-linear plan (form + the const-free `g` tape) for nonlinear
    /// `pow(C,g)` / `pow(g,C)` candidates -> closed-form fit instead of the LM.
    loglin: Option<(crate::fit::LogLinForm, Tape)>,
    /// `interval::value_set` over the reals, computed ONCE at library build: it is a pure
    /// function of (tokens, ops), and the scan used to recompute it per (source,
    /// candidate) -- measured at 14.4% of the scan. Cached, not
    /// removed: the reachability refusal it feeds is a net saving on hot sources.
    reals_vs: Option<crate::interval::Vs>,
    /// mu of this candidate in the BARE context -- the SEARCH ORDER and the SEARCH BOUND.
    /// `u64::MAX` for a candidate the measure cannot score (unparseable): it sorts last and
    /// no finite bound admits it, which matches acceptance, since that also requires a
    /// computable mu (`accept_resolved`'s `Some(tc)`).
    mu: u64,
    /// FNV-1a over the tokens: the ORDER-INDEPENDENT ingredient of the per-(candidate, instance)
    /// fit seed (see `candidate_matches`), so a candidate's LM restart stream depends only on the
    /// source seed and the candidate itself -- never on which OTHER candidates are in the library
    /// or where in the scan it sits. This is what makes the fold-filter parity gate exact:
    /// a filtered and an unfiltered mine draw IDENTICAL fit randomness for every shared candidate.
    hash: u64,
}

impl CandEntry {
    /// Precompile one candidate over the shared X columns: its tape, linearity class,
    /// log-linear plan, const-free values and value set. The library builds every entry
    /// through here, and `judge_pair` builds its single target the same way, so a pair is
    /// judged on exactly the entry the scan would have judged.
    fn compile(
        c: &[String],
        ops: &Operators,
        var_names: &[String],
        cols: &[Vec<f64>],
        n_rows: usize,
        mu: u64,
    ) -> Result<CandEntry, String> {
        let tape = Tape::compile(c, ops, var_names)?;
        let n_const = tape.n_params;
        let (y_const_free, events_const_free) = if n_const == 0 {
            let (y, events) = events_if_any(tape.eval_columns_events(cols, &[], n_rows));
            (Some(y), events)
        } else {
            (None, None)
        };
        let linearity = crate::fit::classify(c, ops)?;
        let loglin = if linearity == crate::fit::Linearity::Nonlinear {
            match crate::fit::detect_log_linear(c, ops) {
                Some((form, g)) => Some((form, Tape::compile(&g, ops, var_names)?)),
                None => None,
            }
        } else {
            None
        };
        let finite_y = y_const_free
            .as_ref()
            .map(|y| crate::eval::count_finite(y))
            .unwrap_or(0);
        Ok(CandEntry {
            tokens: c.to_vec(),
            var_mask: var_mask(c, var_names),
            n_const,
            linearity,
            tape,
            y_const_free,
            events_const_free,
            finite_y,
            loglin,
            hash: token_hash(c),
            reals_vs: crate::interval::value_set(c, ops, &crate::interval::Vs::reals()),
            mu,
        })
    }
}

/// A const-free candidate's values on the rows a source is judged on: the library's cached
/// values when those are the library's own rows, or computed on a source whose evidence
/// decision appended rows (`SourceCtx::augmented`).
struct CandRows<'c> {
    y: Option<std::borrow::Cow<'c, [f64]>>,
    events: Option<std::borrow::Cow<'c, [bool]>>,
    /// `count_finite(y)` (0 for a const-bearing candidate)
    finite_y: usize,
}

impl<'c> CandRows<'c> {
    /// The library's cached values.
    fn cached(cand: &'c CandEntry) -> Self {
        CandRows {
            y: cand.y_const_free.as_deref().map(std::borrow::Cow::Borrowed),
            events: cand
                .events_const_free
                .as_deref()
                .map(std::borrow::Cow::Borrowed),
            finite_y: cand.finite_y,
        }
    }

    /// The values on `sc`'s rows.
    fn on(cand: &'c CandEntry, sc: &SourceCtx<'_>) -> Self {
        if !sc.augmented || cand.n_const > 0 {
            return CandRows::cached(cand);
        }
        let (y, events) = events_if_any(cand.tape.eval_columns_events(&sc.cols, &[], sc.n_rows));
        CandRows {
            finite_y: crate::eval::count_finite(&y),
            y: Some(std::borrow::Cow::Owned(y)),
            events: events.map(std::borrow::Cow::Owned),
        }
    }
}

/// FNV-1a over a token slice, with a separator byte so ["ab","c"] != ["a","bc"].
fn token_hash(tokens: &[String]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for t in tokens {
        for b in t.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Weyl-sequence increment (golden-ratio) used to mix the instance index into the fit seed.
const SEED_GOLDEN: u64 = 0x9E3779B97F4A7C15;

/// Bitmask over `var_names` of the variables appearing in `tokens` (<=32 vars).
fn var_mask(tokens: &[String], var_names: &[String]) -> u32 {
    let mut m = 0u32;
    for (i, v) in var_names.iter().enumerate() {
        if i < 32 && tokens.iter().any(|t| t == v) {
            m |= 1 << i;
        }
    }
    m
}

/// Test one candidate against a source across the challenge/sign-combo loop. Const-free candidates
/// use the `allclose` check (against the precomputed `y_const_free`); constant-bearing candidates
/// use the fit (`exist_constants_fit_prepared`, `retries` restarts) per combo. Rejects on the
/// first failure, naming the check (`finite_rows`, `rows`, `fit`, `domain_gate`, `special_points`,
/// `special_constants`). A match returns the FIRST instance's target witness (`Some(c)` = the fitted
/// constants for the candidate's `<constant>` slots, `None` = a vacuous instance that determined
/// nothing) -- for a const-FREE source there is exactly one instance, so this IS the candidate's
/// witness, which literal resolution (`resolve_const_slots`) pins to tokens.
#[allow(clippy::too_many_arguments)]
fn candidate_matches(
    y_src: &[(Vec<f64>, Vec<f64>)],
    src_owed: &[bool],
    owed_special: &[bool],
    src_events: &[Option<Vec<bool>>],
    cand: &CandEntry,
    cand_rows: &CandRows<'_>,
    source: &[String],
    src_tape: &Tape,
    battery: Option<&crate::battery::SpecialBattery>,
    ops: &Operators,
    var_names: &[String],
    cols: &[Vec<f64>],
    n_rows: usize,
    retries: usize,
    rtol: f64,
    atol: f64,
    min_informative: usize,
    fit_seed: u64,
    lane: Lane,
    fits: Option<(&Fits, &[bool])>,
) -> Result<Option<Vec<f64>>, &'static str> {
    let rescue = lane.rescue();
    // A FULLY NUMERIC SOURCE (no variable, no constant) has one point, read by the ground
    // evaluator (`ground::rule_verdict`): in f64 its candidate is the same double, or the same real
    // value with float64's kinds kept (`exp(sin(np.pi)) -> 1`; `sin(np.pi) -> 0`).
    let ground = !source
        .iter()
        .any(|t| t == "<constant>" || var_names.iter().any(|v| v == t));
    // Fast NECESSARY-condition gate, const-free arm (the candidate is a fixed function): every
    // evidence row needs the candidate finite on it, so finite_y bounds the UNIQUE evidence.
    if cand.n_const == 0 && cand_rows.finite_y < min_informative {
        return Err("finite_rows");
    }
    let collapse = if cand.n_const > 0 {
        crate::fit::CollapseWitness::of(source, &cand.tokens, ops, var_names)
    } else {
        None
    };
    // the certified (instance, target-witness) pairs, for the special-point phase
    let mut certified: Vec<(usize, Option<Vec<f64>>)> = Vec::with_capacity(y_src.len());
    for (inst, (inst_params, y)) in y_src.iter().enumerate() {
        // WITNESS, not just a bool: None = reject; Some(None) = VACUOUS pass (no constants
        // determined -- every row was extendable); Some(Some(c)) = pass AT the constants `c`.
        // The domain gate needs `c` to bind the candidate's `<constant>` leaves.
        // The source's range events on this instance (f64 only; see `f64_range_rescue`).
        let ev_src = src_events.get(inst).and_then(|e| e.as_deref());
        // NOTHING IS OWED WHERE THE SOURCE IS NOT FINITE ON A SET OF POSITIVE MEASURE: an
        // instance of the source's constants at which no row is finite (`pow(0, C)` at C < 0,
        // +inf everywhere), or at which the source is finite on a null set alone (`owed_at`:
        // `log(pow(C, x))` at C < 0, finite at the even integers), binds nothing, as a vacuous
        // instance.
        let vacuous = !inst_params.is_empty()
            && (!src_owed.get(inst).copied().unwrap_or(true) || !y.iter().any(|v| v.is_finite()));
        let ok: Option<Option<Vec<f64>>> = if vacuous {
            Some(None)
        } else if cand.n_const == 0 {
            // GENERIC EQUIVALENCE: source-finite rows must match; source-nonfinite
            // rows may be domain-EXTENDED (x/x -> 1). a = source, b = candidate.
            //
            // - f64 (no rescue): the deployed evaluator's values decide, read by strict's row
            //   agreement (`strict_rows_agree`, `battery::strict_row_agrees`): both sides of the
            //   same kind, and within 8 units in the last place or the mine's tolerances, past
            //   which a difference is refused here (an identity whose rounding a function magnifies
            //   past them stays permissive's; the judge decides what the tolerances pass). A fully
            //   numeric source is read by the ground evaluator: `sin(np.pi) -> 0` holds (the reals
            //   give both sides 0, float64's 1.2e-16 and 0 are both finite), `sin(np.pi) -> 0.1`
            //   does not. At a row where an operation of either side overflows or underflows, the
            //   true value is accepted beside the evaluator's (the f64 range standard,
            //   `f64_range_rescue`), every other row read by the same row agreement:
            //   `rootn(exp(x), 2) -> exp(x/2)` and `log(exp(x)) -> x` certify past exp's overflow,
            //   `atanh(tanh(x)) -> x` does not (tanh saturates in range: +inf against x).
            // - permissive (rescue): A CONST-FREE PAIR AGREES RELATIVELY, `|s - c| <= rtol*|c|`,
            //   so zero agrees only with zero: a band would let any value smaller than it equal
            //   0 (`exp(sinh(-5)) -> 0` is false by 5.9e-33). f64 is a PRE-FILTER, and a
            //   near-miss reject is re-judged at high precision on exactly the failing rows
            //   (`hiprec::rescue`), where a zero is a residual that collapses as the precision
            //   doubles. True
            //   identities whose f64 evaluation loses precision -- atanh(tanh(x)) -> x,
            //   sin(np.pi) -> 0 -- certify; a value that only looks like zero does not.
            let y_cand: &[f64] = cand_rows.y.as_deref().unwrap();
            let hit = if rescue {
                allclose_extends(y, y_cand, rtol, 0.0)
                    || crate::hiprec::rescue(
                        y,
                        y_cand,
                        source,
                        inst_params,
                        &cand.tokens,
                        &[],
                        ops,
                        var_names,
                        cols,
                        rtol,
                        0.0,
                        lane.excuses_isolated_infinity(),
                    )
            } else {
                strict_rows_hold(
                    y,
                    y_cand,
                    ev_src,
                    cand_rows.events.as_deref(),
                    source,
                    inst_params,
                    &cand.tokens,
                    ops,
                    var_names,
                    cols,
                    rtol,
                    atol,
                    ground,
                )
            };
            // A const-free candidate binds nothing, so even a vacuous match has a determined
            // (empty) witness and the gate applies exactly.
            if hit {
                Some(Some(Vec::new()))
            } else {
                None
            }
        } else {
            // ORDER-INDEPENDENT fit seed: a pure function of (per-source seed,
            // candidate tokens, instance index), NOT a draw from the scan-order RNG stream --
            // dropping or reordering OTHER candidates (e.g. the fold-filter) must not change
            // this candidate's LM restarts, or the filtered-vs-unfiltered parity gate would
            // drown in seed-shift noise. `Rng::new(..).next_u64()` is one splitmix64 step,
            // i.e. a full 64-bit mix of the combined key.
            let s = Rng::new(
                fit_seed
                    .wrapping_add(cand.hash)
                    .wrapping_add((inst as u64).wrapping_mul(SEED_GOLDEN)),
            )
            .next_u64();
            fit_instance(
                cand,
                cols,
                n_rows,
                y,
                ev_src,
                source,
                inst_params,
                collapse.as_ref(),
                ops,
                var_names,
                rtol,
                atol,
                retries,
                s,
                lane,
                fits.map(|(f, shared)| (f, inst, shared.get(inst).copied().unwrap_or(false))),
            )
        };
        let fitted = match ok {
            Some(f) => f,
            None => {
                if gate_trace().is_some_and(|t| source.join(" ").starts_with(t.as_str())) {
                    let nf = y.iter().filter(|v| v.is_finite()).count();
                    eprintln!(
                        "TRACE-CM fit-reject inst={inst} cand=[{}] n_finite={nf}",
                        cand.tokens.join(" ")
                    );
                }
                return Err(if cand.n_const == 0 { "rows" } else { "fit" });
            }
        };
        // witness snapping before the domain gate (see `adopt_snapped_witness`)
        let fitted: Option<Vec<f64>> = fitted.map(|c| {
            if c.is_empty() {
                c
            } else {
                adopt_snapped_witness(
                    &cand.tape,
                    &cand.tokens,
                    source,
                    inst_params,
                    ops,
                    var_names,
                    cols,
                    n_rows,
                    y,
                    ev_src,
                    c,
                    rtol,
                    atol,
                    lane,
                )
            }
        });
        // DOMAIN-PRESERVATION gate (exact, interval-analytic), applied PER INSTANCE at the
        // witness the fit chose: a rule may complete a MEASURE-ZERO hole (`x/x -> 1` at 0, a
        // removable singularity) but must never define a value across a POSITIVE-MEASURE region
        // where the source is NaN -- that is a DOMAIN BOUNDARY (`exp(log x) -> x` off x>0) and
        // the rewrite would INVENT a function the source never was. The numeric arms cannot see
        // this: `allclose_extends` skips every NaN row regardless of measure.
        // A VACUOUS instance (`None`) determined no constants, so it pins no target function to
        // test -- and it contributes no evidence either, so `min_informative` still decides.
        // Permissive owes no clause (b): it may give a value where its input has none (its
        // criterion is agreement alone), so no domain gate applies there. Real's gate reads the
        // reals (`interval::with_reading`): the table's values at every point, no saturation.
        // A collapse to a bare `<constant>` of a variable-free source is the collapse licence's
        // (`certify_candidate`), whose evidence decides it: no domain gate.
        let collapse = cand.tokens.len() == 1
            && cand.tokens[0] == "<constant>"
            && !source.iter().any(|t| var_names.contains(t));
        let _reading = crate::interval::ReadingScope::open(rescue);
        if let Some(cand_params) = fitted.as_ref().filter(|_| lane.owes_b() && !collapse) {
            // ONE horizon per gate decision, shared by the extension witness and BOTH deadness
            // measures. Computing them separately lets a source read "dead" off a smaller box
            // than the harm it exempts (its own constants can be smaller than the pair's), a
            // fail-open in the anti-conservative direction. `gate_horizon` counts a horizon
            // miss ONCE per decision.
            //
            // FAIL-CLOSED: every undecided path REJECTS. An undecidable horizon (interesting
            // region past R_MAX) and an exhausted node budget with no witness (`None` from
            // `domain_extension_p_at`) must never read as "no extension" = accept. The
            // counters (`interval_horizon_misses`, `interval_node_budget_misses`) count
            // fail-closed REJECTIONS; a large per-stratum delta in a mine is the flag to
            // raise `find_rules(interval_node_budget=...)` / R_MAX for that stratum and re-run
            // it.
            let (gh_r, gh_d, gh_decidable) =
                crate::interval::gate_horizon(source, inst_params, &cand.tokens, cand_params, ops);
            let verdict = if gh_decidable {
                crate::interval::domain_extension_p_at(
                    source,
                    inst_params,
                    &cand.tokens,
                    cand_params,
                    ops,
                    gh_r,
                    gh_d,
                )
            } else {
                None
            };
            let reject = match verdict {
                // Undecided (horizon or budget): cannot certify "no extension" -- reject.
                None => true,
                // A proven positive-measure extension fires the gate ...
                // ... unless the rule keeps a DEAD source dead. ONE clause, stated once:
                //
                //   fire  <=>  extension  AND NOT (source dead AND target dead)
                //
                // where "dead" = defined on no positive-measure set at these constants. A
                // dead source has no generic graph to preserve, and an existential witness
                // that is ITSELF dead buys the rule no capacity the source lacked --
                // `sqrt(C^x)` at C<0 is NaN a.e. (finite only on the even integers), and the
                // fit's `C' = -sqrt(2)` is equally NaN a.e., so nothing was invented. But
                // resurrecting a dead source into a LIVE target injects fittable capacity
                // from nothing, and that is the artifact.
                //
                // This REPLACES two ad-hoc carve-outs. The first was
                // `cand_params.is_empty()`, justified as "a const-free candidate has no
                // witness to be arbitrary" and as what "keeps the f64 SATURATION artifacts
                // out". It does not: the verdict it produces depends on the target's
                // SPELLING, not its mathematics. `acosh(|tanh x|) -> 0` was rejected while
                // `acosh(|tanh x|) -> <constant>` was ACCEPTED at the identical witness
                // width, and `select_best` prefers fewest constants -- so the miner reached
                // for the rejected form, was refused, and mined the surviving one instead.
                // Deadness is a property of the FUNCTION at its constants, so it cannot be
                // dodged by respelling: a fitted `<constant>` binds to a finite real and is
                // therefore LIVE, exactly like the literal `0` it was standing in for.
                //
                // Deadness must be PROVEN (`Some(0.0)` = a COMPLETED search found no
                // support). An unresolved deadness search (`None`) is treated as live:
                // letting it read "dead" widened the accept exemption, the
                // anti-conservative direction.
                Some(w) if w > 0.0 => {
                    !(crate::interval::defined_measure_p_at(source, inst_params, ops, gh_r, gh_d)
                        == Some(0.0)
                        && crate::interval::defined_measure_p_at(
                            &cand.tokens,
                            cand_params,
                            ops,
                            gh_r,
                            gh_d,
                        ) == Some(0.0))
                }
                // Completed search, no extension: the gate passes.
                Some(_) => false,
            };
            if reject {
                if let Some(t) = gate_trace() {
                    if source.join(" ").starts_with(t.as_str()) {
                        eprintln!(
                            "GATE-REJECT src=[{}] src_c={:?} cand=[{}] cand_c={:?} width={:?} src_measure={:?}",
                            source.join(" "), inst_params, cand.tokens.join(" "), cand_params,
                            verdict,
                            crate::interval::defined_measure_p_at(source, inst_params, ops, gh_r, gh_d));
                    }
                }
                // an undecided gate refuses, counted as undecided (fail closed)
                return Err(if verdict.is_none() {
                    "domain_undecided"
                } else {
                    "domain_gate"
                });
            }
        }
        certified.push((inst, fitted));
    }
    // (THE EVIDENCE GATE is the source's own decision, `evidence_rows`: a source finite only on
    // a null set binds nothing generic, and has no `SourceCtx` to be judged against.)
    // SPECIAL-POINT PHASE (see `rust/battery.rs`): runs only for candidates
    // that certified everything above, so its cost is per accepted (source, candidate) pair.
    // The points read the mode's values at the witness. A mode that reads the reals there
    // (permissive) holds the pair where float64's witness agrees, or where the witness the reals
    // give does (`witness_in_reals`): float64's fit is off the reals' witness by its kernels'
    // error and its own tolerance, which can exceed the agreement the points ask.
    let special_ok = |sp: &[f64], cp: &[f64], y: &[f64]| -> bool {
        let check = |w: &[f64]| {
            battery_rows_ok(
                src_tape,
                source,
                sp,
                &cand.tape,
                &cand.tokens,
                w,
                battery,
                ops,
                var_names,
                rtol,
                atol,
                lane.0,
            )
        };
        check(cp)
            || (rescue
                && witness_in_reals(&cand.tokens, cp, source, sp, ops, var_names, cols, y)
                    .is_some_and(|w| w != cp && check(&w)))
    };
    // 1. Contract points at every certified instance's witness. A vacuous instance pins
    //    no target function and is skipped, exactly like the domain gate above.
    for (inst, fitted) in &certified {
        let Some(cand_params) = fitted else { continue };
        let (inst_params, y) = &y_src[*inst];
        if !special_ok(inst_params, cand_params, y) {
            return Err("special_points");
        }
    }
    // 2. The special source-constant battery: a pattern-bound source constant reaches
    //    0, pi/2, ... in deployment. An instance where the source owes nothing (finite on no
    //    set of positive measure) binds nothing. Where it owes a witness, the target must have
    //    one, as the judge asks: a const-bearing target is fitted there like a drawn instance.
    //    In f64, whose values the fit reads, no witness refuses the pair (`1/C^x -> C^x` at
    //    C = 0, where float64's left side is 0 on x < 0), except at the saturation magnitudes,
    //    which the judge withholds from a target with constants (its fit cannot resolve them).
    //    A mode that reads the reals is not read by a fit in float64 (`exp(x + log(C)) ->
    //    C*exp(x)` at C = 0 has the witness 0 in the reals, where float64's 0*exp(838) is NaN):
    //    there an unfitted instance binds nothing, and the judge decides it. A binding instance
    //    must agree at the contract points. Scoped to single-constant sources -- multi-constant
    //    shapes have no defined special-constant semantics beyond one constant.
    //    A constant collapse (`fit::collapse_spans`) is left out, as the judge reads it: its
    //    witness is the replaced parts' own values, where they are finite the two sides are one
    //    function, and a constant at which a part has none is no member of the family. Read at a
    //    double witness, the reals would part them where the part's double rounds a value the
    //    context magnifies (`besselj(x0, exp(C))` at C = 300).
    let n_src_const = y_src.first().map(|(p, _)| p.len()).unwrap_or(0);
    if n_src_const == 1 && collapse.is_none() {
        for (k, &s) in crate::battery::SPECIAL_CONSTS.iter().enumerate() {
            let sp = vec![s];
            let (y_s, ev_s) = if rescue {
                (src_tape.eval_columns(cols, &sp, n_rows), None)
            } else {
                events_if_any(src_tape.eval_columns_events(cols, &sp, n_rows))
            };
            if crate::eval::count_finite(&y_s) == 0 || !owed_special.get(k).copied().unwrap_or(true)
            {
                continue;
            }
            let cp: Option<Vec<f64>> = if cand.n_const == 0 {
                // const-free target: judged at the contract points below (the
                // source-constant sweep never binds generic X rows)
                Some(Vec::new())
            } else {
                let sseed = Rng::new(
                    fit_seed ^ cand.hash ^ (0xC0DEu64 + k as u64).wrapping_mul(SEED_GOLDEN),
                )
                .next_u64();
                match fit_instance(
                    cand,
                    cols,
                    n_rows,
                    &y_s,
                    ev_s.as_deref(),
                    source,
                    &sp,
                    collapse.as_ref(),
                    ops,
                    var_names,
                    rtol,
                    atol,
                    retries,
                    sseed,
                    lane,
                    None,
                ) {
                    Some(Some(c)) => Some(adopt_snapped_witness(
                        &cand.tape,
                        &cand.tokens,
                        source,
                        &sp,
                        ops,
                        var_names,
                        cols,
                        n_rows,
                        &y_s,
                        ev_s.as_deref(),
                        c,
                        rtol,
                        atol,
                        lane,
                    )),
                    Some(None) => None,
                    None if rescue || crate::battery::SATURATION_CONSTS.contains(&s) => None,
                    None => return Err("special_constants"),
                }
            };
            let Some(cp) = cp else { continue };
            if !special_ok(&sp, &cp, &y_s) {
                return Err("special_constants");
            }
        }
    }
    Ok(certified.into_iter().next().and_then(|(_, w)| w))
}

/// THE MODE A PAIR IS MINTED FOR, which the mint's numeric acceptance reads:
/// - `f64` reads the deployed evaluator's values, agreeing at float resolution (8 units in the
///   last place) under the range standard;
/// - `permissive` pre-filters in f64 and re-judges a near miss by the table
///   (`hiprec::rescue`); it owes no clause (b) (its criterion is agreement alone) and
///   collapses a constant without evidence. Permissive includes f64: a pair f64's lane
///   certifies, with f64's own acceptance, is certified for permissive too (`Lanes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane(pub crate::engine::RuleMode);

impl Lane {
    /// Does the mode include f64, so that a pair f64 certifies is certified in it too (every
    /// mode but f64 itself)?
    pub fn includes_f64(self) -> bool {
        matches!(self.0, crate::engine::RuleMode::Permissive)
    }
    /// Is a near miss re-judged by the table (every mode but f64)?
    pub fn rescue(self) -> bool {
        !matches!(self.0, crate::engine::RuleMode::Strict)
    }
    /// Does the mode owe clause (b), so the domain gate applies (every mode but permissive)?
    pub fn owes_b(self) -> bool {
        !matches!(self.0, crate::engine::RuleMode::Permissive)
    }
    /// Does the mode excuse an infinity of the source at a row of a pair with variables where
    /// the candidate has no value (clause (c), the judge's isolated infinity, which a `?` slot
    /// guards)? Every mode but permissive: permissive binds every slot to any subexpression, so
    /// the infinity is a value it owes (`exp(-log(x)) -> 1/x` at x = 0: +inf against 1/0).
    pub fn excuses_isolated_infinity(self) -> bool {
        !matches!(self.0, crate::engine::RuleMode::Permissive)
    }
}

/// STRICT'S ROW CHECK of a constant-free pair (`candidate_matches`), a prefilter of its judgment
/// (`verify._contract.strict_reading`): every row by the mint's one row agreement
/// (`battery::strict_row_agrees`), which the range standard's re-reading shares
/// (`hiprec::range_rescue`). Strict's judgment has no error bound for a rule true in the reals
/// (its (b)), so the tolerance is the prefilter's alone: `sin(x + pi) -> -sin(x)` passes at x = 0
/// (1.2e-16 against -0), and an identity whose rounding a function magnifies past it
/// (`acos(log(exp(x)))` near -1) is refused here and stays permissive's.
fn strict_rows_agree(
    y_src: &[f64],
    y_cand: &[f64],
    rtol: f64,
    atol: f64,
    valued: impl Fn(usize) -> Option<bool>,
) -> bool {
    use crate::battery::strict_row_agrees;
    // the rows' values first, the reals only where a row's agreement rests on them
    y_src.len() == y_cand.len()
        && y_src
            .iter()
            .zip(y_cand)
            .all(|(&s, &c)| strict_row_agrees(s, c, rtol, atol, false, || Some(true)))
        && y_src
            .iter()
            .zip(y_cand)
            .enumerate()
            .all(|(r, (&s, &c))| strict_row_agrees(s, c, rtol, atol, false, || valued(r)))
}

/// STRICT'S ROWS OF A CONSTANT-FREE PAIR in f64, the scan's acceptance of its rows: a fully
/// numeric pair by the ground evaluator (`ground::rule_verdict`: the same double, or the same real
/// value with float64's kinds kept), any other by the mint's row agreement at every row
/// (`strict_rows_agree`), the true value accepted where an operation of either side overflowed or
/// underflowed and every other row read by the same agreement (`f64_range_rescue`). The scan
/// (`candidate_matches`) and the overlap gate's prefilter reading (`prefilter_agrees`) read it.
#[allow(clippy::too_many_arguments)]
fn strict_rows_hold(
    y: &[f64],
    y_cand: &[f64],
    ev_src: Option<&[bool]>,
    ev_cand: Option<&[bool]>,
    source: &[String],
    src_params: &[f64],
    candidate: &[String],
    ops: &Operators,
    var_names: &[String],
    cols: &[Vec<f64>],
    rtol: f64,
    atol: f64,
    ground: bool,
) -> bool {
    if ground {
        return crate::ground::rule_verdict(source, candidate, ops)
            .is_some_and(|v| v.same_double || v.same_real_in_kind);
    }
    strict_rows_agree(y, y_cand, rtol, atol, |r| {
        crate::hiprec::reals_both_valued(
            source,
            src_params,
            candidate,
            &[],
            ops,
            var_names,
            cols,
            r,
        )
    }) || f64_range_rescue(
        y,
        y_cand,
        ev_src,
        ev_cand,
        source,
        src_params,
        candidate,
        &[],
        ops,
        var_names,
        cols,
        rtol,
        atol,
    )
}

/// THE OVERLAP GATE'S PREFILTER READING of a constant-free pair `source -> target` on the mine's
/// rows `cols`: does the f64 mint's row agreement accept it (`strict_rows_hold`)? An identity
/// whose rounding a function magnifies past the mine's tolerances is refused there, and stays
/// permissive's (`acos(cos(atan(sinh(x))))` against `acos(1/cosh(x))`). `None` for a pair the
/// tapes cannot read or one holding a `<constant>`, which a fit decides.
#[allow(clippy::too_many_arguments)]
pub fn prefilter_agrees(
    source: &[String],
    target: &[String],
    ops: &Operators,
    var_names: &[String],
    cols: &[Vec<f64>],
    n_rows: usize,
    rtol: f64,
    atol: f64,
) -> Option<bool> {
    if source.iter().chain(target).any(|t| t == "<constant>") {
        return None;
    }
    let ts = Tape::compile(source, ops, var_names).ok()?;
    let tc = Tape::compile(target, ops, var_names).ok()?;
    let (ys, es) = events_if_any(ts.eval_columns_events(cols, &[], n_rows));
    let (yc, ec) = events_if_any(tc.eval_columns_events(cols, &[], n_rows));
    let ground = !source.iter().any(|t| var_names.contains(t));
    Some(strict_rows_hold(
        &ys,
        &yc,
        es.as_deref(),
        ec.as_deref(),
        source,
        &[],
        target,
        ops,
        var_names,
        cols,
        rtol,
        atol,
        ground,
    ))
}

/// The source-side challenge instances, evaluated ONCE PER SOURCE and shared across every
/// candidate (re-evaluating inside `candidate_matches` would cost per (candidate, challenge,
/// sign-combo)). A const-free source has exactly one distinct instance, so its challenge count
/// collapses to 1 (identical targets add no evidence and only multiply fit flakiness).
#[allow(clippy::too_many_arguments)]
fn source_instances(
    src_tape: &Tape,
    n_src_const: usize,
    combos: &[Vec<f64>],
    cols: &[Vec<f64>],
    n_rows: usize,
    challenges: usize,
    rng: &mut Rng,
    step: bool,
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let eff_challenges = if n_src_const == 0 { 1 } else { challenges };
    let mags = if n_src_const == 0 {
        vec![vec![]]
    } else {
        source_const_magnitudes(rng, n_src_const, eff_challenges, step)
    };
    let mut out = Vec::with_capacity(mags.len() * combos.len());
    for rc in &mags {
        for combo in combos {
            let p: Vec<f64> = rc.iter().zip(combo).map(|(r, c)| r * c).collect();
            let y = src_tape.eval_columns(cols, &p, n_rows);
            // params are RETAINED alongside the values so the hiprec rescue can
            // re-evaluate the exact same instance at high precision.
            out.push((p, y));
        }
    }
    out
}

/// THE ELIGIBILITY at one instance of a source's constants (`params`): is a
/// witness owed there -- the source finite on a set of positive measure of its variables, in the
/// mode's values? Nothing else is asked of an instance: one that owes nothing binds nothing,
/// whatever its rows hold. The one evidence function decides it at the tuple
/// (`interval::owes_at`, the function the judge's eligibility reads); where it cannot decide, the
/// instance owes (fail closed). At C = -0.02, `log(pow(C, x))` is finite at the even integers
/// alone and owes nothing, so the domain gate never reads it there. A source without constants
/// is always owed.
fn owed_at(
    source: &[String],
    params: &[f64],
    ops: &Operators,
    mode: crate::engine::RuleMode,
) -> bool {
    if params.is_empty() {
        return true;
    }
    crate::interval::owes_at(
        source,
        params,
        ops,
        matches!(mode, crate::engine::RuleMode::Strict),
    )
}

/// THE MINT'S READING OF A VARIABLE-FREE SOURCE: `(reach, undecided)`. `reach` is the interval
/// layer's value set of the source with every `<constant>` ranging over the reals, which the
/// REACHABILITY gate reads (the finite values the source owes over its constants must be
/// reachable by the candidate over its own, `interval::reaches_finite_of`); `None` for a source
/// with a variable (the class the interval engine is validated on is the variable-free one) and
/// where the layer cannot enclose it. `undecided` flags such a source, which the mint cannot judge:
/// variable-free, no value set, and a head whose arm may refuse (`interval::holds_partial_head`),
/// so its reachability and class gates cannot run and the mint refuses every candidate of it, fail
/// closed (`SourceCtx::blind`, counted in `MINT_UNDECIDED`). The one definition: the mint
/// reads it per source, and the overlap gate reads it for a completion's source
/// (`Engine::mint_undecided`), so a completion the mint cannot decide is left undecided there
/// and never demanded. `besselj(<constant>, acos(0)) -> <constant>` holds, and the layer
/// encloses `besselj` with a free order in neither reading.
pub fn variable_free_reading(
    source: &[String],
    ops: &Operators,
    var_names: &[String],
) -> (Option<crate::interval::Vs>, bool) {
    let var_free = !source.iter().any(|t| var_names.contains(t));
    let reach = if var_free {
        crate::interval::value_set(source, ops, &crate::interval::Vs::reals())
    } else {
        None
    };
    let undecided = var_free && reach.is_none() && crate::interval::holds_partial_head(source, ops);
    (reach, undecided)
}

/// The sources the mint could not judge and refused, fail closed: a source with evidence whose rows
/// fall short of the evidence floor and cannot be topped up from a certified cell
/// (`evidence_rows`), and a variable-free source the interval layer cannot read
/// (`SourceCtx::blind`). Counted, never read as a judgment; the mine records the count.
pub static MINT_UNDECIDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Witness cells collected for an evidence top-up (`evidence_rows`): enough that the drawn
/// rows spread over the certified finite set, not only over its widest cell.
const TOPUP_CELLS: usize = 32;
/// Draws per missing row before a top-up gives up (fail closed): every draw lies in a
/// certified finite cell, so only a disagreement between the certificate and the evaluator
/// can reject one.
const TOPUP_DRAWS_PER_ROW: usize = 4;
/// Salt of the top-up stream, so it never coincides with the instance stream of the same seed.
const TOPUP_SALT: u64 = 0xE71D_E0CE_5EED_0F01;

/// THE EVIDENCE DECISION for one source on the rows it is judged on: `None` when the source is
/// UNINFORMATIVE, else the rows to append to `cols` (one vector per column, possibly empty).
///
/// A mine certifies a rewrite on the rows where the source is finite (`allclose_extends`
/// binds those and extends the rest), so a source finite only on a null set -- `asin(cosh x)`,
/// finite at 0 alone -- has no evidence and cannot be rewritten from its corner values. That
/// is decided HERE, from the source's domain and never from a count of sampled rows: the source
/// is informative iff `interval::finite_cells` certifies, at one of its instances, a cell of the
/// horizon box on which it is finite everywhere, in the mode's own semantics (`f64`: float64's,
/// tails included; otherwise the reals', which `permissive` judges in). Fail closed:
/// an undecided search certifies nothing.
///
/// An informative source then needs `min_informative` rows where some instance is finite,
/// and the rows it is given are a random sample: `atanh(floor x)` is finite on [0, 1) alone,
/// which holds about 13% of the mine's mixture, so the 64-row floor of a 512-row matrix was met
/// at one seed and missed at another. When the given rows fall short, the missing ones are
/// DRAWN from the certified cells -- a cell chosen in proportion to its volume, a point uniform in
/// it, columns the source does not read uniform on the horizon -- from a stream fixed by `seed`,
/// until the floor is met; the rows already there are kept. A draw whose value in the mode is
/// not finite (permissive's read by the table where float64 reads a rounded pole,
/// `hiprec::table_classes`) is skipped, and a top-up that exhausts its draws fails closed. First
/// of all the source must have evidence (`interval::evidence`, the function the judge's policy
/// reads): in the reals `tan(atan2(x, 0))` has none, its value undefined off x = 0, though the
/// enclosure certifies cells of x > 0 (their points refute them).
#[allow(clippy::too_many_arguments)]
fn evidence_rows(
    source: &[String],
    tape: &Tape,
    ops: &Operators,
    var_names: &[String],
    y: &[(Vec<f64>, Vec<f64>)],
    n_rows: usize,
    min_informative: usize,
    seed: u64,
    mode: crate::engine::RuleMode,
) -> Option<Vec<Vec<f64>>> {
    let f64 = matches!(mode, crate::engine::RuleMode::Strict);
    // EVIDENCE IS ONE FUNCTION (`interval::evidence`, which the judge's policy reads too): a
    // source without it over its variables and constants, in the mode's values, holds no witness
    // in any instance. A variable-free source of constants reads the collapse licence, the same
    // function in the mode (`interval::collapse_licence`: permissive collapses a constant
    // without evidence, one of its own named simplifications).
    let constants_only =
        !source.iter().any(|t| var_names.contains(t)) && source.iter().any(|t| t == "<constant>");
    let licensed = if constants_only {
        crate::interval::collapse_licence(source, ops, mode)
    } else {
        crate::interval::evidence(source, ops, f64) == Some(true)
    };
    if !licensed {
        return None;
    }
    // A source with evidence is owed a judgment: rows it cannot be given are undecided, counted.
    let rows = evidence_topup(
        source,
        tape,
        ops,
        var_names,
        y,
        n_rows,
        min_informative,
        seed,
        f64,
    );
    if rows.is_none() {
        MINT_UNDECIDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    rows
}

/// The rows of `evidence_rows` for a source with evidence: none to add where its given rows hold
/// `min_informative` finite ones, else rows drawn from its certified finite cells; `None` where
/// no instance has a certified cell or the draws run out.
#[allow(clippy::too_many_arguments)]
fn evidence_topup(
    source: &[String],
    tape: &Tape,
    ops: &Operators,
    var_names: &[String],
    y: &[(Vec<f64>, Vec<f64>)],
    n_rows: usize,
    min_informative: usize,
    seed: u64,
    f64: bool,
) -> Option<Vec<Vec<f64>>> {
    let mut evidence = vec![false; n_rows];
    for (_, yi) in y {
        for (e, v) in evidence.iter_mut().zip(yi) {
            *e |= v.is_finite();
        }
    }
    let have = evidence.iter().filter(|&&e| e).count();
    // The instances are searched most-evidenced first: whether SOME instance holds a witness
    // does not depend on the order, which only lets the common case stop at the first.
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(crate::eval::count_finite(&y[k].1)));
    let witness = order.iter().find_map(|&k| {
        let p = &y[k].0;
        crate::interval::finite_cells(source, p, ops, 1, f64)
            .filter(|fc| !fc.cells.is_empty())
            .map(|_| p)
    })?;
    let mut extra: Vec<Vec<f64>> = vec![Vec::new(); var_names.len()];
    if have >= min_informative {
        return Some(extra);
    }
    let fc = crate::interval::finite_cells(source, witness, ops, TOPUP_CELLS, f64)?;
    if fc.cells.is_empty() {
        return None;
    }
    // the column each box dimension samples, and the horizon the other columns sample
    let dims: Vec<Option<usize>> = fc
        .vars
        .iter()
        .map(|v| var_names.iter().position(|w| w == v))
        .collect();
    let r = fc.r;
    let volume = |c: &Vec<(f64, f64)>| c.iter().map(|&(lo, hi)| hi - lo).product::<f64>();
    let total: f64 = fc.cells.iter().map(volume).sum();
    let need = min_informative - have;
    let mut rng = Rng::new(seed ^ TOPUP_SALT);
    let mut got = 0usize;
    for _ in 0..need * TOPUP_DRAWS_PER_ROW {
        if got == need {
            break;
        }
        let mut u = rng.next_f64() * total;
        let cell = fc
            .cells
            .iter()
            .find(|c| {
                u -= volume(c);
                u < 0.0
            })
            .unwrap_or(&fc.cells[fc.cells.len() - 1]);
        let mut row: Vec<f64> = (0..var_names.len())
            .map(|_| -r + 2.0 * r * rng.next_f64())
            .collect();
        for (d, &(lo, hi)) in cell.iter().enumerate() {
            if let Some(Some(c)) = dims.get(d) {
                row[*c] = lo + (hi - lo) * rng.next_f64();
            }
        }
        let cols1: Vec<Vec<f64>> = row.iter().map(|&v| vec![v]).collect();
        if y.iter().any(|(p, _)| {
            let mut v = tape.eval_columns(&cols1, p, 1);
            if !f64 {
                crate::hiprec::table_classes(&mut v, source, p, ops, var_names, &cols1);
            }
            v[0].is_finite()
        }) {
            for (col, v) in extra.iter_mut().zip(&row) {
                col.push(*v);
            }
            got += 1;
        }
    }
    (got == need).then_some(extra)
}

/// A RESIDENT candidate library: every candidate precompiled to a tape and indexed by length,
/// with each const-free candidate's `y` evaluated ONCE (not per source). Built once per mine;
/// reused by `find_rule_with_lib` for every source -- this removes the per-source rebuild that
/// the per-call `find_rule` path pays.
pub struct CandidateLibrary {
    var_names: Vec<String>,
    cols: Vec<Vec<f64>>,
    n_rows: usize,
    by_len: Vec<Vec<CandEntry>>, // index = candidate length
    /// mu TIERS, ascending: (mu, [(length, index into by_len[length])]). The scan walks these
    /// while mu < the caller's mark, so the search bound IS the acceptance predicate rather
    /// than a token-length proxy for it.
    by_mu: Vec<(u64, Vec<(usize, usize)>)>,
    /// Highest mu tier holding a Const-BEARING candidate. Those are priced by what they
    /// RESOLVE to, not by their own mu (`<constant>` is the priciest atom, yet it resolves
    /// to `1/2`), so the scan bound cannot refuse them on their unresolved mu -- it must
    /// keep walking to here and let `accept_resolved` price the resolved spelling.
    max_const_mu: u64,
    /// candidates kept in the library (post-filter)
    n_candidates: usize,
    /// variable-free candidates dropped by the fold-filter (0 when the filter is off/inert)
    n_filtered: usize,
}

impl CandidateLibrary {
    /// Row count of the library's shared X (for resolving informativeness-gate defaults).
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The variable vocabulary the library was built over (for var-freeness tests on
    /// sources, e.g. the mining acceptance's determined-source clause).
    pub fn var_names(&self) -> &[String] {
        &self.var_names
    }

    /// The library's X, per variable column.
    pub fn cols(&self) -> &[Vec<f64>] {
        &self.cols
    }

    /// Candidates kept in the library (post-filter).
    pub fn n_candidates(&self) -> usize {
        self.n_candidates
    }

    /// Variable-free candidates dropped by the fold-filter.
    pub fn n_filtered(&self) -> usize {
        self.n_filtered
    }

    /// Build the resident library. VARIABLE-FREE candidates of length >= 2 are dropped,
    /// unconditionally: the library filter MIRRORS THE EMIT GUARD. The shared scan
    /// refuses every var-free composite TARGET at the mint (`find_rule_with_lib`, "THE
    /// EMITTED TARGET IS WHAT SHIPS"), and every target a var-free candidate can produce
    /// is var-free -- its own tokens, or `resolve_const_slots`' literal respelling of
    /// them -- so a var-free composite in the library is judged, fitted and battery-swept
    /// only to be refused at the end, on every path. Building it is pure waste: measured
    /// over two independent 400-source length-4 slices, dropping the class cut
    /// the scan from 101.5 s to 3.2 s (and 59.7 s to 2.2 s) with BYTE-IDENTICAL mined
    /// rules, and the shipped acj-4-3 artifact has 0 of 5,319 rules with a var-free
    /// composite RHS. Var-free LEAVES (`0`, `np.pi`) stay: admitting foldable sources to
    /// a nameable leaf is the point, and the emit guard admits them too.
    ///
    /// (History: a `folds_to_leaf` exemption used to admit var-free composites the
    /// constructor folds to a single leaf, guarding against `<constant>`-respelling of
    /// exact leaves -- `exp 1` -> the rounded literal 2.718... That concern died when the
    /// emit guard landed: the leaf itself is always a candidate, so the composite
    /// spelling adds nothing it can ever emit. The exemption admitted exactly the class
    /// the emit guard refuses; the two were never reconciled.)
    pub fn build(
        ops: &Operators,
        candidates: &[Vec<String>],
        mus: &[Option<u64>],
        var_names: &[String],
        x_flat: &[f64],
        n_rows: usize,
    ) -> Result<Self, String> {
        if mus.len() != candidates.len() {
            return Err("mus/candidates length mismatch".to_string());
        }
        let n_vars = var_names.len();
        if x_flat.len() != n_rows * n_vars {
            return Err("x_flat shape mismatch".to_string());
        }
        let cols = columns_from_row_major(x_flat, n_rows, n_vars);
        let max_len = candidates.iter().map(|c| c.len()).max().unwrap_or(0);
        let mut by_len: Vec<Vec<CandEntry>> = (0..=max_len).map(|_| Vec::new()).collect();
        let mut n_candidates = 0usize;
        let mut n_filtered = 0usize;
        for (ci, c) in candidates.iter().enumerate() {
            let len = c.len();
            if len == 0 {
                continue;
            }
            // Filter decision NOT via `vm == 0`: the scan mask truncates at 32 variables, so a
            // candidate whose only variables have index >= 32 would be misclassified as
            // var-free and wrongly dropped. The filter checks ALL var_names.
            if crate::engine::refusals::ground_composite(c, |t| var_names.iter().any(|v| v == t)) {
                // The emit-guard mirror (see `build`'s doc). Beyond the waste, a var-free
                // composite can be a UNIVERSAL ABSORBER: `log <constant>` ranges over
                // every real AND nan, so under the rule semantics (for every source
                // constant there EXISTS a target constant) it "matches" any
                // constant-family source -- `cosh asin <constant> -> log <constant>` is
                // formally sound and completely vacuous. An experiment that kept the
                // non-`Finite`-class ones promptly shipped exactly that rule.
                n_filtered += 1;
                continue;
            }
            by_len[len].push(CandEntry::compile(
                c,
                ops,
                var_names,
                &cols,
                n_rows,
                mus[ci].unwrap_or(u64::MAX),
            )?);
            n_candidates += 1;
        }
        // The mu tiers, built once: every candidate keyed by its mu, ascending.
        let mut tiers: std::collections::BTreeMap<u64, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();
        for (len, bucket) in by_len.iter().enumerate() {
            for (idx, e) in bucket.iter().enumerate() {
                tiers.entry(e.mu).or_default().push((len, idx));
            }
        }
        let by_mu: Vec<(u64, Vec<(usize, usize)>)> = tiers.into_iter().collect();
        let max_const_mu = by_len
            .iter()
            .flatten()
            .filter(|e| e.n_const > 0)
            .map(|e| e.mu)
            .max()
            .unwrap_or(0);
        Ok(CandidateLibrary {
            var_names: var_names.to_vec(),
            cols,
            n_rows,
            by_len,
            by_mu,
            max_const_mu,
            n_candidates,
            n_filtered,
        })
    }
}

/// One certification's verdict on a candidate: the spelling it would EMIT (the candidate's
/// own tokens, or their literal resolution) and whether that spelling is a resolution.
struct Certified {
    tokens: Vec<String>,
    resolved: bool,
}

/// One SOURCE's certification context: its tape, its challenge instances (drawn once, from
/// the source's own seed), its evidence decision and rows, its reachability set and its
/// special-point battery. The scan builds it once and judges every candidate against it;
/// `judge_pair` builds it for one pair. Rows are the caller's X (`cols`), borrowed, unless the
/// evidence decision appended rows to them (`evidence_rows`). Only an INFORMATIVE source has
/// one: `new` returns `None` for the rest, before any of the per-source work below.
struct SourceCtx<'s> {
    source: &'s [String],
    tape: Tape,
    n_const: usize,
    mask: u32,
    /// The rows every candidate is judged on: the caller's, or the caller's with the evidence
    /// top-up appended.
    cols: std::borrow::Cow<'s, [Vec<f64>]>,
    n_rows: usize,
    /// Rows were appended, so a library candidate's cached values do not cover them.
    augmented: bool,
    y: Vec<(Vec<f64>, Vec<f64>)>,
    /// Per instance of `y`, whether a witness is owed there (`owed_at`): the source finite on a
    /// set of positive measure at that instance, the judge's own certificate.
    owed: Vec<bool>,
    /// Per special source constant (`battery::SPECIAL_CONSTS`) of a single-constant source,
    /// whether a witness is owed there; empty for any other source.
    owed_special: Vec<bool>,
    /// Per instance of `y`, the rows where an operation overflowed or underflowed
    /// (`numeric::RangeKind`), `None` where none did; read by f64's range standard only, and
    /// computed only for it.
    events: Vec<Option<Vec<bool>>>,
    reach: Option<crate::interval::Vs>,
    /// A variable-free source the interval layer could not analyze because it holds a head
    /// whose arm may refuse (`interval::holds_partial_head`): its reachability and class gates
    /// cannot run, so every candidate is refused (fail closed). `variable_free_reading`'s
    /// `undecided`, the one definition the overlap gate reads too.
    blind: bool,
    battery: Option<crate::battery::SpecialBattery>,
}

impl<'s> SourceCtx<'s> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ops: &Operators,
        source: &'s [String],
        var_names: &[String],
        cols: &'s [Vec<f64>],
        n_rows: usize,
        challenges: usize,
        seed: u64,
        mode: crate::engine::RuleMode,
        min_informative: usize,
    ) -> Result<Option<Self>, String> {
        let f64_range = matches!(mode, crate::engine::RuleMode::Strict);
        let tape = Tape::compile(source, ops, var_names)?;
        let n_const = tape.n_params;
        let combos = sign_combos(n_const);
        let mut rng = Rng::new(seed);
        // Source instances shared across the whole candidate scan (see `source_instances`).
        let mut y = source_instances(
            &tape,
            n_const,
            &combos,
            cols,
            n_rows,
            challenges,
            &mut rng,
            crate::battery::holds_new_head(source, ops),
        );
        // Real's and permissive's rows read the table where float64 reads definedness off a
        // rounded pole or an exact zero (`hiprec::table_classes`): `tan(asin(ceil(x)))` has no
        // value at ceil(x) = 1, where float64 gives 1.633e16. Before the evidence decision, which
        // counts the rows in the mode's values.
        if !f64_range {
            for (p, yi) in y.iter_mut() {
                crate::hiprec::table_classes(yi, source, p, ops, var_names, cols);
            }
        }
        // THE EVIDENCE DECISION, and the rows it needs (`evidence_rows`). An uninformative
        // source certifies no candidate (the evidence gate is the source's, the same for every
        // candidate), so nothing below is built for it: no range events, value set or battery,
        // and its scan judges nothing -- no domain gate, no high-precision rescue.
        let Some(extra) = evidence_rows(
            source,
            &tape,
            ops,
            var_names,
            &y,
            n_rows,
            min_informative,
            seed,
            mode,
        ) else {
            return Ok(None);
        };
        let n_extra = extra.first().map_or(0, Vec::len);
        let (cols, n_rows): (std::borrow::Cow<'s, [Vec<f64>]>, usize) = match extra {
            extra if n_extra > 0 => {
                // rows evaluate independently, so the instances' values on the appended rows
                // are appended to their values on the given ones, read in the mode's values
                for (p, yi) in y.iter_mut() {
                    let mut appended = tape.eval_columns(&extra, p, n_extra);
                    if !f64_range {
                        crate::hiprec::table_classes(
                            &mut appended,
                            source,
                            p,
                            ops,
                            var_names,
                            &extra,
                        );
                    }
                    yi.extend(appended);
                }
                let joined: Vec<Vec<f64>> = cols
                    .iter()
                    .zip(&extra)
                    .map(|(c, e)| c.iter().chain(e).copied().collect())
                    .collect();
                (std::borrow::Cow::Owned(joined), n_rows + n_extra)
            }
            _ => (std::borrow::Cow::Borrowed(cols), n_rows),
        };
        let events = if f64_range {
            y.iter()
                .map(|(p, _)| events_if_any(tape.eval_columns_events(&cols, p, n_rows)).1)
                .collect()
        } else {
            Vec::new()
        };
        let owed: Vec<bool> = y
            .iter()
            .map(|(p, _)| owed_at(source, p, ops, mode))
            .collect();
        let owed_special: Vec<bool> = if n_const == 1 {
            crate::battery::SPECIAL_CONSTS
                .iter()
                .map(|&s| owed_at(source, &[s], ops, mode))
                .collect()
        } else {
            Vec::new()
        };
        // REACHABILITY gate (exact, interval-analytic) for a VARIABLE-FREE source, and its
        // undecided case (`variable_free_reading`). Computed ONCE per source, outside the scan.
        let (reach, blind) = variable_free_reading(source, ops, var_names);
        if blind {
            MINT_UNDECIDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Special-point battery over THIS source's variable set (None for a variable-free
        // source), shared across the whole candidate scan; see `rust/battery.rs`.
        let battery = crate::battery::SpecialBattery::build(
            var_names.len(),
            &crate::battery::used_variables(source, var_names),
        );
        Ok(Some(SourceCtx {
            source,
            tape,
            n_const,
            mask: var_mask(source, var_names),
            cols,
            n_rows,
            augmented: n_extra > 0,
            y,
            owed,
            owed_special,
            events,
            reach,
            blind,
            battery,
        }))
    }
}

/// F64'S ACCEPTANCE BEYOND THE ROWS, for a pair f64's lane certified on behalf of a mode that
/// includes f64: float64 realises it with the two zeros one value, as the mode reads float64 (the
/// 0.15 heads' bar and the magnitude ladder, `battery::f64_bar_mint_one_zero`,
/// `battery::f64_magnitudes_mint`; a zero's sign is strict's alone, `battery::f64_bar_mint`) and
/// the pole entry does not refuse it (`refusals::pole_refusal`) -- what f64's own acceptance
/// applies to every pick (`engine::miner::Acceptor::license`) -- and float64 so read with a
/// division by an exact zero as no value (`battery::division_bar`: a rule whose float64 truth rests
/// on one is tier `strict`) does not refuse it either: `exp(-inf/x) -> 0^(1/x)` is +inf against no
/// value at x = -1. The refusal's name, as f64's acceptance names it, or `None`.
fn f64_refusal(
    source: &[String],
    target: &[String],
    var_names: &[String],
    ops: &Operators,
) -> Option<&'static str> {
    let sorts = vec!['?'; var_names.len()];
    if !(crate::battery::f64_bar_mint_one_zero(source, target, var_names, ops)
        && crate::battery::f64_magnitudes_mint(source, target, var_names, ops))
        || crate::battery::division_bar(source, target, var_names, &sorts, true, ops).is_some()
    {
        return Some("not_realised");
    }
    crate::engine::refusals::pole_refusal(source, target, ops, var_names)
        .map(|_| crate::engine::refusals::Refusal::PoleClassChange.name())
}

/// Does the Dirac refuter refute a literal target in the lane's mode? A mode that includes f64
/// refutes it only where f64 does too.
fn lane_refutes_literal(source: &[String], target: &[String], ops: &Operators, lane: Lane) -> bool {
    dirac_refutes_literal(source, target, ops, lane.0)
        && (!lane.includes_f64()
            || dirac_refutes_literal(source, target, ops, crate::engine::RuleMode::Strict))
}

/// ONE CANDIDATE'S CONSTANT FITS, by instance, as the lanes of `Lanes::certify` make them. A fit
/// (`fit::exist_constants_fit_prepared`) is a function of the candidate, the rows, the instance's
/// values and its seed alone, and the seed is the instance's in either lane, so where f64's context
/// fits on the same rows and values as the mode's own (`Lanes::shared_fits`), f64's lane reads the
/// fit the mode's own lane made instead of making it again. Each lane reads the fit in its own
/// values (`fit_instance`).
#[derive(Default)]
struct Fits(std::cell::RefCell<Vec<(usize, crate::fit::FitVerdict)>>);

impl Fits {
    /// The fit at instance `inst`: the one made there before where `shared` says it is this
    /// lane's too, else `fit()`'s, kept.
    fn at(
        &self,
        inst: usize,
        shared: bool,
        fit: impl FnOnce() -> crate::fit::FitVerdict,
    ) -> crate::fit::FitVerdict {
        if shared {
            if let Some((_, made)) = self.0.borrow().iter().find(|(i, _)| *i == inst) {
                return made.clone();
            }
        }
        let made = fit();
        self.0.borrow_mut().push((inst, made.clone()));
        made
    }
}

/// Bit-identical values.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// ONE SOURCE'S CERTIFICATION IN A MODE: its own context (`SourceCtx`, in the mode's values) and,
/// for a mode that includes f64 (permissive), f64's context, built on the first candidate the
/// mode's own check refuses. A pair is certified where the mode's own check certifies it, or
/// where f64's lane does and f64's own acceptance takes it (`f64_refusal`): permissive serves
/// every rule f64 holds as permissive reads float64 (one zero, and no value for a division by an
/// exact zero). `ceil(abs(cos(x)))`'s collapse to 1 is refused in the reals (0 at
/// pi/2) and certified in float64, where `cos(asin(1.0))` is 6.1e-17.
struct Lanes<'s> {
    lane: Lane,
    own: Option<SourceCtx<'s>>,
    f64: std::cell::OnceCell<Option<SourceCtx<'s>>>,
    /// Per instance, whether f64's context fits on the mode's own rows and values (`Fits`).
    shared: std::cell::OnceCell<Vec<bool>>,
    ops: &'s Operators,
    source: &'s [String],
    var_names: &'s [String],
    cols: &'s [Vec<f64>],
    n_rows: usize,
    challenges: usize,
    seed: u64,
    min_informative: usize,
}

impl<'s> Lanes<'s> {
    /// `None` where the source has no context in any lane (no evidence in the mode: nothing
    /// certifies).
    #[allow(clippy::too_many_arguments)]
    fn new(
        ops: &'s Operators,
        source: &'s [String],
        var_names: &'s [String],
        cols: &'s [Vec<f64>],
        n_rows: usize,
        challenges: usize,
        seed: u64,
        lane: Lane,
        min_informative: usize,
    ) -> Result<Option<Self>, String> {
        let own = SourceCtx::new(
            ops,
            source,
            var_names,
            cols,
            n_rows,
            challenges,
            seed,
            lane.0,
            min_informative,
        )?;
        let lanes = Lanes {
            lane,
            own,
            f64: std::cell::OnceCell::new(),
            shared: std::cell::OnceCell::new(),
            ops,
            source,
            var_names,
            cols,
            n_rows,
            challenges,
            seed,
            min_informative,
        };
        if lanes.own.is_none() && lanes.f64_ctx().is_none() {
            return Ok(None);
        }
        Ok(Some(lanes))
    }

    /// f64's context of the source, for a mode that includes f64 (built once, on first use).
    fn f64_ctx(&self) -> Option<&SourceCtx<'s>> {
        if !self.lane.includes_f64() {
            return None;
        }
        self.f64
            .get_or_init(|| {
                SourceCtx::new(
                    self.ops,
                    self.source,
                    self.var_names,
                    self.cols,
                    self.n_rows,
                    self.challenges,
                    self.seed,
                    crate::engine::RuleMode::Strict,
                    self.min_informative,
                )
                .ok()
                .flatten()
            })
            .as_ref()
    }

    /// Per instance of the source, whether f64's context fits on the same rows and values as the
    /// mode's own (`Fits`): the rows differ only where an evidence decision appended some, the
    /// values where the mode's own reading differs from float64's (`hiprec::table_classes`).
    /// Read once f64's context is built.
    fn shared_fits(&self) -> &[bool] {
        self.shared
            .get_or_init(|| match (self.own.as_ref(), self.f64_ctx()) {
                (Some(own), Some(f64))
                    if own.n_rows == f64.n_rows
                        && own.cols.len() == f64.cols.len()
                        && own
                            .cols
                            .iter()
                            .zip(f64.cols.iter())
                            .all(|(a, b)| same_bits(a, b)) =>
                {
                    own.y
                        .iter()
                        .zip(&f64.y)
                        .map(|((_, a), (_, b))| same_bits(a, b))
                        .collect()
                }
                _ => Vec::new(),
            })
    }

    /// The pair's certification in the mode (see the type). Where every lane refuses, the
    /// refusal is the mode's own check's, or, where the source has no context in the mode's own
    /// reading, `evidence`: the one route left, f64's, refused the pair, and the mode's own
    /// route has no evidence (a policy).
    #[allow(clippy::too_many_arguments)]
    fn certify(
        &self,
        cand: &CandEntry,
        retries: usize,
        rtol: f64,
        atol: f64,
        min_informative: usize,
        seed: u64,
        accept_resolved: Option<AcceptFn<'_>>,
    ) -> Result<Certified, Refused> {
        // the fits f64's lane may read, kept where it may run
        let fits = Fits::default();
        let own = self.own.as_ref().map(|sc| {
            certify_candidate(
                sc,
                cand,
                self.ops,
                self.var_names,
                retries,
                rtol,
                atol,
                min_informative,
                seed,
                self.lane,
                accept_resolved,
                self.lane.includes_f64().then_some((&fits, &[][..])),
            )
        });
        // permissive's own reading answers to its magnitude ladder in the reals too
        // (`battery::permissive_magnitudes_mint`); where the ladder refutes, f64's lane may still
        // certify the pair below
        let own = match own {
            Some(Ok(c))
                if matches!(self.lane.0, crate::engine::RuleMode::Permissive)
                    && !crate::battery::permissive_magnitudes_mint(
                        self.source,
                        &c.tokens,
                        self.var_names,
                        self.ops,
                    ) =>
            {
                Some(Err(("magnitudes", c.tokens)))
            }
            other => other,
        };
        if let Some(Ok(c)) = own {
            return Ok(c);
        }
        let in_f64 = self.f64_ctx().map(|sc64| {
            certify_candidate(
                sc64,
                cand,
                self.ops,
                self.var_names,
                retries,
                rtol,
                atol,
                min_informative,
                seed,
                Lane(crate::engine::RuleMode::Strict),
                accept_resolved,
                Some((&fits, self.shared_fits())),
            )
            .and_then(|c| {
                match f64_refusal(self.source, &c.tokens, self.var_names, self.ops) {
                    None => Ok(c),
                    Some(why) => Err((why, c.tokens)),
                }
            })
        });
        match (own, in_f64) {
            (_, Some(Ok(c))) => Ok(c),
            (Some(refused), _) => refused,
            (None, _) => Err(("evidence", Vec::new())),
        }
    }
}

/// THE per-candidate certification: every check one (source, candidate) pair must pass,
/// in one place -- the variable-subset and Const-count prefilters, reachability, the
/// numeric match (`candidate_matches`: equivalence or fit, the domain gate, the special
/// battery), literal resolution, the Dirac refuter, the var-free-composite emit guard, the
/// collapse licence and evaluability. The scan calls it per candidate; `judge_pair` calls it
/// once. `Err` is a refusal, naming the check that made it; the scan then moves to the next
/// candidate.
#[allow(clippy::too_many_arguments)]
fn certify_candidate(
    sc: &SourceCtx<'_>,
    cand: &CandEntry,
    ops: &Operators,
    var_names: &[String],
    retries: usize,
    rtol: f64,
    atol: f64,
    min_informative: usize,
    seed: u64,
    lane: Lane,
    accept_resolved: Option<AcceptFn<'_>>,
    fits: Option<(&Fits, &[bool])>,
) -> Result<Certified, Refused> {
    let source = sc.source;
    // the rows this source is judged on (`SourceCtx::cols`)
    let cols: &[Vec<f64>] = &sc.cols;
    let n_rows = sc.n_rows;
    if cand.var_mask & !sc.mask != 0 {
        return Err(("variable_mask", Vec::new())); // candidate uses a variable the source lacks
    }
    // THE SLOW-OPERATOR POLICY (`engine::refusals::slow_operator`): a candidate bringing in a slow
    // operator whose family the source does not hold is refused unfitted.
    if crate::engine::refusals::slow_operator(source, &cand.tokens, ops).is_some() {
        return Err(("slow_operator", Vec::new()));
    }
    // The Const-count invariant at the mint (its serve twin is the translate-time
    // count gate; one invariant, both layers): a fire may never INCREASE the number
    // of `<constant>` placeholders. For a const-BEARING source, a candidate with
    // more slots than the source could only mint a count-increasing rule -- its
    // slot values are per-challenge functions of the drawn source constants, not
    // fixed reals, so literal resolution cannot apply either. For a const-FREE
    // source, Const-bearing candidates stay IN the scan: their slots are fixed
    // reals, resolved to literal tokens below.
    if sc.n_const > 0 && cand.n_const > sc.n_const {
        return Err(("constant_count", Vec::new()));
    }
    if sc.blind {
        return Err(("blind", Vec::new()));
    }
    // A collapse to a bare `<constant>` owes a witness only where the source is finite:
    // it need not reach the source's infinities (`pow(0, C)` is +inf on C < 0), and the
    // collapse licence below decides it.
    let collapse = sc.n_const > 0
        && cand.tokens.len() == 1
        && cand.tokens[0] == "<constant>"
        && !source.iter().any(|t| var_names.contains(t));
    if let Some(sv) = sc.reach.as_ref().filter(|_| !collapse) {
        if let Some(cv) = &cand.reals_vs {
            if !crate::interval::reaches_finite_of(cv, sv) {
                return Err(("reach", Vec::new())); // cannot reach a value the source owes: FALSE, no sampling
            }
        }
    }
    let witness = candidate_matches(
        &sc.y,
        &sc.owed,
        &sc.owed_special,
        &sc.events,
        cand,
        &CandRows::on(cand, sc),
        source,
        &sc.tape,
        sc.battery.as_ref(),
        ops,
        var_names,
        cols,
        n_rows,
        retries,
        rtol,
        atol,
        min_informative,
        seed,
        lane,
        fits,
    )
    .map_err(|why| (why, Vec::new()))?;
    // (the domain gate runs INSIDE `candidate_matches`, per instance, where the
    // source's drawn constants and the fit's chosen constants are both in scope)
    // LITERAL RESOLUTION (the Const-count invariant's constructive arm): a
    // const-FREE source that matched a Const-bearing candidate did so at FIXED
    // slot values -- abstraction manufactured at mint time, which is masking's
    // job downstream, never the miner's. The slots are pinned to literal tokens
    // (fail closed: an unpinnable slot skips the candidate and the scan
    // continues), so the minted rule carries the VALUE, not a mask. The
    // downstream guards and the caller's ordering acceptance then judge the
    // RESOLVED spelling -- a resolution the engine already reaches natively
    // (the fold family) lands on the mark's own state and is refused there.
    let is_resolution = sc.n_const == 0 && cand.n_const > 0;
    let target: Vec<String> = if is_resolution {
        let refuse = |why: &'static str, resolved: Vec<String>| {
            if let Some(t) = gate_trace() {
                if source.join(" ").starts_with(t.as_str()) {
                    eprintln!(
                        "RESOLVE-FAIL {why} src=[{}] cand=[{}] witness={witness:?}",
                        source.join(" "),
                        cand.tokens.join(" ")
                    );
                }
            }
            Err((why, resolved))
        };
        let Some(resolved) = sc.y.first().and_then(|inst| {
            resolve_const_slots(
                &cand.tokens,
                witness.as_deref(),
                source,
                ops,
                var_names,
                cols,
                &inst.1,
            )
        }) else {
            return refuse("resolution", Vec::new());
        };
        if accept_resolved.is_some_and(|f| !f(&resolved)) {
            return refuse("not_structural", resolved);
        }
        // ONE VERDICT FOR "THIS TARGET EQUALS THIS SOURCE". The fit certified the slot at
        // its fitted f64 value; the rule ships the RESOLVED literal, a const-free target.
        // It is certified as one, by the same const-free check `judge_pair` runs, so a
        // resolution can never ship a literal the pair judgment refuses (`atanh tanh 8`:
        // the fit absorbs f64's 7.99999999997, the literal `8` is f64-false and true).
        let certified = CandEntry::compile(&resolved, ops, var_names, cols, n_rows, u64::MAX)
            .is_ok_and(|entry| {
                candidate_matches(
                    &sc.y,
                    &sc.owed,
                    &sc.owed_special,
                    &sc.events,
                    &entry,
                    &CandRows::cached(&entry),
                    source,
                    &sc.tape,
                    sc.battery.as_ref(),
                    ops,
                    var_names,
                    cols,
                    n_rows,
                    retries,
                    rtol,
                    atol,
                    min_informative,
                    seed,
                    lane,
                    None,
                )
                .is_ok()
            });
        if !certified {
            return refuse("resolved_rows", resolved);
        }
        resolved
    } else {
        cand.tokens.clone()
    };
    // The scan reaches literal targets the short-circuit never sees: `finite_leaf`
    // excludes any source carrying an inf/nan literal from the short-circuit
    // entirely, so guarding only the arms would leave that whole family unjudged.
    // Judged on the RESOLVED spelling: a resolved bare literal is exactly the
    // single-token collapse this refuter exists for.
    if dirac_refutes_literal(source, &target, ops, lane.0) {
        return Err(("dirac", target));
    }
    // THE EMITTED TARGET IS WHAT SHIPS. The library's fold filter
    // asks what the CONSTRUCTOR folds a candidate to, but the scan emits the
    // candidate's OWN token form -- so a candidate admitted because it folds to
    // a leaf (`pow 1 <constant>` -> `1`) was still written out composite:
    // `rootn 1 <constant> -> pow 1 <constant>`. Filtering the LIBRARY cannot
    // close the class; only a guard on the emitted spelling can, and it belongs
    // HERE, in the shared scan, because `find_rule_lib` and the resident mine
    // carry separate acceptance closures and a guard in either alone is a hole.
    //
    // A var-free LEAF target (`0`, `np.pi`) stays legal -- admitting foldable
    // candidates is the point. A var-free COMPOSITE never does.
    if target.len() >= 2
        && !target.iter().any(|t| {
            var_names.iter().any(|v| v == t)
                || t.starts_with('_')
                || t.starts_with('$')
                || t.starts_with('?')
                || t.starts_with('!')
        })
    {
        return Err(("ground_composite", target));
    }
    // A COLLAPSE TO `<constant>` of a variable-free source answers to THE COLLAPSE LICENCE
    // (`interval::collapse_licence`, in the lane's mode): the target constant is fitted, and a
    // source constant at which the source is NaN or infinite is never the fit, so the collapse
    // owes a witness exactly where the source is finite, and it needs evidence (a cell of the
    // constants on which the source is finite). `atan atanh <constant>`, `acos <constant>` and
    // `pow 0 <constant>` collapse; `pow (-1) <constant>`, finite only at the integers, does
    // not. The engine's fold (`engine/ac.rs::ac_fold`) reads the same function, so what the
    // mint would collapse the engine already does, and the mine never writes it. A literal
    // target owes the source's value where the source is finite and nothing elsewhere:
    // the reach of the finite part above, the rows, the special constants and the Dirac
    // refuter decide it, and the source's value CLASS beyond its finite part is no obligation.
    let var_free = !source.iter().any(|t| var_names.contains(t));
    if var_free
        && sc.n_const > 0
        && target.len() == 1
        && target[0] == "<constant>"
        && !crate::interval::collapse_licence(source, ops, lane.0)
    {
        return Err(("collapse_licence", target));
    }
    // A head the high-precision evaluators do not know has no contract verdict, so the judge
    // refuses its rule (UNSUPPORTED-SHAPE): the mint refuses it too.
    if !(crate::hiprec::evaluable(source, ops) && crate::hiprec::evaluable(&target, ops)) {
        return Err(("evaluable", target));
    }
    Ok(Certified {
        tokens: target,
        resolved: is_resolution,
    })
}

/// The full native `find_rule_worker` decision over a RESIDENT library:
/// guard -> all-numeric short-circuit -> scan candidates shortest-first (variable-subset filtered),
/// dispatch const-free -> the no-constant test / const-bearing -> the constant fit, stop at the
/// first length with an ACCEPTED match, `select_best`.
///
/// `accept` (optional) is the caller's acceptance criterion, threaded into the scan: when every
/// match at a length is refused, the scan CONTINUES to the next length -- token count is not the
/// reduction ordering, so a longer spelling can still sit strictly below the caller's mark
/// (returning one representative would let the caller veto the whole search).
///
/// `accept_resolved` (optional) is an ADDITIONAL criterion for COMPUTED-literal targets:
/// literal-RESOLVED candidates (see `resolve_const_slots`) and the evaluate
/// short-circuit's f64 answer alike. Mining passes strict-semantic-complexity-below-mark:
/// both channels exist to recover values that must be computed
/// (`exp(pi*x) -> pow(23.14..., x)`), never to respell literals -- without the strict
/// gate the full lex ordering's literal tiers accept 1-ulp respells of the engine's own
/// fold results (the arbiter's correctly-rounded constant can differ from the fold's
/// libm value and happen to print SHORTER; the f64 evaluation of a source the engine
/// folds by exact rational arithmetic can differ the same way, `+ 1 exp (-1)`) and
/// reciprocal respells (`x * acos(0) -> x / 0.6366...`, whose canonical coefficient is
/// a giant exact rational). Resolved targets are also DEFERRED behind same-length
/// symbolic matches: when an exact spelling certifies
/// (`abs(pow(x, np.e)) -> pow(x, np.e)`), it is preferred over materializing the
/// constant.
#[allow(clippy::too_many_arguments)]
pub fn find_rule_with_lib(
    ops: &Operators,
    source: &[String],
    simplified_length: usize,
    max_target: Option<usize>,
    max_mu: Option<u64>,
    lib: &CandidateLibrary,
    challenges: usize,
    retries: usize,
    seed: u64,
    rtol: f64,
    atol: f64,
    min_informative: usize,
    lane: Lane,
    accept: Option<AcceptFn<'_>>,
    confirm: Option<AcceptFn<'_>>,
    accept_resolved: Option<AcceptFn<'_>>,
) -> Result<Option<Vec<String>>, String> {
    // GUARD FIRST (BEFORE the all-constant short-circuit).
    let max_cand_len = match max_target {
        Some(mt) => simplified_length.min(mt + 1),
        None => simplified_length,
    };
    if max_cand_len <= 1 {
        return Ok(None);
    }
    // Every return path honors the caller's acceptance -- the short-circuits included: a
    // refused short-circuit target falls through to the candidate scan instead of being
    // returned for the caller to veto (there is no caller-side veto anymore).
    // A source spelled with a head the high-precision evaluators do not know has no contract
    // verdict on any path, the ground arms below included: nothing is accepted for it.
    if !crate::hiprec::evaluable(source, ops) {
        note(&[], &[], "evaluable");
        return Ok(None);
    }
    let accepted = |t: &[String]| match accept {
        Some(f) => f(t),
        None => true,
    };
    // all-constant short-circuit, reached only after the guard passes.
    // A leaf counts as constant when `leaf_value` resolves it to a FINITE value: numeric
    // literals AND the special constants (`np.pi`, `np.e`, `(-1)`). The previous
    // `is_numeric_string`-only gate sent e.g. `/ (-1) <constant>` to the library scan
    // (inf/nan literals stay excluded -- non-finite algebra is the explicit rules' domain,
    // e.g. `+ float("-inf") <constant> -> float("-inf")`, not absorption).
    let finite_leaf = |t: &str| crate::numeric::leaf_value(t).is_some_and(f64::is_finite);
    // A GROUND EVALUATION answers to the resolved-literal bar like every computed
    // literal: strict mu descent below the mark and a different literal skeleton. That bar
    // is what refuses a ROUNDING of an exact symbolic value (`rootn np.e (-1) ->
    // 0.36787944117144233`, `acos (-1) -> 3.141592653589793`): the 17-digit literal is far
    // costlier than the symbolic mark it would replace, from every spelling of the special
    // (`np.pi`, `exp 1`, `acos (-1)`, pi/2, 2 pi). Exact finite hits that print short
    // (`cos np.pi -> (-1)`) descend and mint, here or through the scan. The standing
    // falsifier is `tests/test_special_constants.py`: no special-bearing rule with a
    // rounded decimal RHS.
    let src_has_const = source.iter().any(|t| t == "<constant>");
    if source.len() > 1
        && source
            .iter()
            .all(|t| t == "<constant>" || ops.is_operator(t) || finite_leaf(t))
    {
        let non_ops: Vec<&String> = source.iter().filter(|t| !ops.is_operator(t)).collect();
        if !non_ops.is_empty() && non_ops.iter().all(|t| finite_leaf(t)) {
            if let Some(tok) = crate::numeric::evaluate_constant_subtree(source, ops) {
                // A NON-FINITE f64 verdict must be corroborated by the honest interval
                // CLASS: f64 evaluation cannot distinguish an
                // exact boundary hit from a true domain escape -- `acosh(acos(cos 1))`
                // evaluates nan at EVERY float precision (the argument rounds below 1)
                // while its exact value is acosh(1) = 0. Under the old point-precision
                // interval arms the engine's class fold unsoundly collapsed such grounds
                // itself, so they never reached this short-circuit; the outward-rounded
                // arms refuse (MIXED), the sources arrive here, and without this gate the
                // same lie re-minted as sixteen explicit nan rules. On a class mismatch
                // the source falls through: the class arms below cannot speak either
                // (not a clean class), and the candidate scan's class-preservation guard
                // refuses the literal -- fail closed, the ground stays symbolic.
                let corroborated = match crate::numeric::leaf_value(&tok).filter(|x| !x.is_finite())
                {
                    None => true, // finite verdicts keep the existing channel semantics
                    Some(x) => match crate::interval::value_class(source, ops) {
                        // UNANALYZABLE: the honest layer has NO opinion (rootn's
                        // non-integer-index nan family lives here) -- the channel keeps
                        // its pre-outward-rounding semantics. A registered residual, strictly no
                        // wider than the ungated channel ever was.
                        None => true,
                        // An analyzed class must AGREE. Mismatches are exactly the two
                        // defect families: MIXED boundary grazes (`acosh(acos(cos 1))`
                        // is 0, not the f64 nan) and rendered-overflow poles
                        // (`cosh(tan(acos 0))` composes through tan's exact pole --
                        // undefined -- while f64 renders tan(f64(pi/2)) as a huge
                        // finite and overflows cosh to inf).
                        Some(cls) => {
                            (x.is_nan() && cls == crate::interval::Class::Nan)
                                || (x == f64::INFINITY && cls == crate::interval::Class::PosInf)
                                || (x == f64::NEG_INFINITY && cls == crate::interval::Class::NegInf)
                        }
                    },
                };
                if corroborated {
                    let t = vec![tok];
                    // An f64-EVALUATED literal is a COMPUTED value, not an alphabet
                    // spelling, so it answers to the caller's resolved-target criterion
                    // exactly like the resolution channel below (mining passes
                    // strict-semantic-complexity-below-mark). Without this, the full
                    // ordering's literal tie tiers minted 1-ulp respells of the engine's
                    // own fold results: the engine reduces `+ 1 exp (-1)` by EXACT
                    // decimal-rational arithmetic to `1.36787944117144233`, f64
                    // arithmetic gives the DIFFERENT value `1.3678794411714423`, and the
                    // shorter print won the lit_size tier -- measured at
                    // ~1.4k mint-then-drop rules per canonical mine, contained only by
                    // sort promotion's UNSUPPORTED bucket (and `promote_sorts` defaults
                    // to OFF, where they shipped as serve-time rounding rewrites).
                    // Callers without the criterion (the per-call query path) keep the
                    // short-circuit as-is.
                    let resolved_ok = match accept_resolved {
                        Some(f) => f(&t),
                        None => true,
                    };
                    if resolved_ok && accepted(&t) {
                        return Ok(Some(t));
                    }
                }
            }
        }
        // A variable-free <constant>-bearing source collapses to a single leaf ONLY when that
        // leaf reproduces it a.e. Classified EXACTLY by interval analysis (`rust/interval.rs`),
        // not by sampling: a POLE -- a finite region together with an inf region, e.g.
        // `pow(0, C)` = 0 for C>0 and +inf for C<0, or `* <constant> inv 0` = C*inf -- is NOT a
        // constant, so returning `<constant>` there is an artifact. Finite -> `<constant>` (nan
        // rows extend); all-NaN -> nan (`* <constant> acos(np.e)`); a.e. +-inf -> that inf literal
        // (`inv(pow(0, exp C))` = +inf everywhere); a mixed pole -> fall through to the candidate
        // scan. The sampled classifier this replaces could only ever be as good as its grid.
        match crate::interval::value_class(source, ops) {
            // A special vanishing into a fitted constant is the absorption the licence
            // registry refuses (`mint_refusals`, counted on the source and its mark), and
            // the caller's acceptance carries the registry, so this arm needs no special
            // gate of its own: a refused `<constant>` falls through to the scan.
            //
            // The arm is gated on `<constant>`-BEARING sources -- the arm's contract as
            // documented above ("a variable-free `<constant>`-bearing source"): a
            // DETERMINED source (var-free, Const-free, all leaves finite literals) is
            // its own reduction -- the engine folds it to its exact value and never
            // absorbs a determined value into a mask -- so `<constant>` is not an
            // answer for it. Determined sources only ever reached this arm shadowed:
            // the evaluate short-circuit answered first (value-agreeing sources fell
            // through when their answer equaled the mark; value-disagreeing ones fell
            // through once the strict resolved-target gate closed the respell leak),
            // and the arm minted `+ 1 exp (-1) -> <constant>` -- a Const-INTRODUCING
            // ground rule that died only because confirmation's answer-shape differs
            // (measured on the canonical mine). The mining acceptance
            // carries the matching refusal so the candidate scan cannot re-mint what
            // this arm no longer answers.
            Some(crate::interval::Class::Finite) => {
                if src_has_const {
                    let t = vec!["<constant>".to_string()];
                    if accepted(&t) {
                        return Ok(Some(t));
                    }
                }
            }
            // The three LITERAL arms publish a measure verdict as an attainability claim, so each
            // is checked against the exact-point layer before it may speak. A disagreement does
            // not just drop the literal -- it FALLS THROUGH to the candidate scan, where the same
            // refuter guards whatever the scan proposes.
            Some(crate::interval::Class::Nan) => {
                let t = vec!["float(\"nan\")".to_string()];
                if !lane_refutes_literal(source, &t, ops, lane) && accepted(&t) {
                    return Ok(Some(t));
                }
            }
            Some(crate::interval::Class::PosInf) => {
                let t = vec!["float(\"inf\")".to_string()];
                if !lane_refutes_literal(source, &t, ops, lane) && accepted(&t) {
                    return Ok(Some(t));
                }
            }
            Some(crate::interval::Class::NegInf) => {
                let t = vec!["float(\"-inf\")".to_string()];
                if !lane_refutes_literal(source, &t, ops, lane) && accepted(&t) {
                    return Ok(Some(t));
                }
            }
            _ => {} // Mixed / Empty / unevaluable -> not a clean collapse: candidate scan below
        }
    }
    // THE EVIDENCE GUARD: an uninformative source certifies no candidate, so its scan would
    // return `None` after judging the whole library; it returns here, before the per-source
    // context and every candidate's gates. (In a mode that includes f64, a source informative
    // in float64's values is scanned in f64's lane, `Lanes`.)
    let Some(lanes) = Lanes::new(
        ops,
        source,
        &lib.var_names,
        &lib.cols,
        lib.n_rows,
        challenges,
        seed,
        lane,
        min_informative,
    )?
    else {
        note(&[], &[], "evidence");
        return Ok(None);
    };
    // THE SEARCH BOUND. `max_mu` (the caller's mark, i.e. mu of the engine's own endpoint
    // for this source) makes the search bound the SAME predicate as the acceptance gate:
    // walk mu tiers ascending and stop at the first tier that cannot descend. The token
    // ceiling is then NOT applied -- it is retired as a criterion, which is the point. A
    // longer target can be strictly cheaper (`1/5` -> `0.2`, `pow(inf,x)` -> `exp(inf*x)`)
    // and the length bound was silently refusing exactly those.
    // With `max_mu = None` (the per-call FFI and its tests) the legacy token bound stands.
    let scan_max = max_cand_len.min(lib.by_len.len());
    for (tier_mu, members) in lib.by_mu.iter() {
        // Beyond the mark only Const-BEARING candidates remain eligible (see `max_const_mu`):
        // their price is the RESOLVED spelling's, which `accept_resolved` checks in strict mu.
        let mut resolvable_only = false;
        if let Some(cap) = max_mu {
            // `>`, NOT `>=`. The acceptance predicate is `ordered_below`, which is mu
            // comparison with a CANONICAL TIE-BREAK: at equal mu it still accepts when
            // `cmp_ex(t, mark) == Less`. Breaking at the equal tier would prune targets
            // acceptance would have taken -- the bound must be exactly as permissive as
            // the gate it stands in for, or it is just a different arbitrary criterion.
            // Strictly-greater tiers are refused by `ordered_below` outright, so stopping
            // there loses nothing.
            if *tier_mu > cap {
                // A source with constants resolves no slot (`certify_candidate`): each of its
                // candidates emits its own spelling at its own mu, so beyond the mark none of
                // them remains eligible.
                if src_has_const || *tier_mu > lib.max_const_mu {
                    break; // tiers ascend: no resolvable candidate remains either
                }
                resolvable_only = true;
            }
        }
        let length = *tier_mu; // for the trace below
        let mut matches: Vec<Vec<String>> = Vec::new();
        // Resolved-literal matches rank BEHIND every symbolic match of the same length
        // (appended after the loop): materializing a constant is the fallback, never
        // preferred over an exact spelling that also certifies.
        let mut resolved_matches: Vec<Vec<String>> = Vec::new();
        for &(clen, cidx) in members.iter() {
            if max_mu.is_none() && (clen < 1 || clen >= scan_max) {
                continue; // legacy token bound, only when no mu mark was given
            }
            let cand = &lib.by_len[clen][cidx];
            if resolvable_only && cand.n_const == 0 {
                continue; // its own mu is its price, and it is already above the mark
            }
            let c = match lanes.certify(
                cand,
                retries,
                rtol,
                atol,
                min_informative,
                seed,
                accept_resolved,
            ) {
                Ok(c) => c,
                Err((why, target)) => {
                    note(&cand.tokens, &target, why);
                    continue;
                }
            };
            note(&cand.tokens, &c.tokens, "certified");
            if c.resolved {
                resolved_matches.push(c.tokens);
            } else {
                matches.push(c.tokens);
            }
        }
        matches.extend(resolved_matches);
        if !matches.is_empty() {
            if let Some(t) = gate_trace() {
                if source.join(" ").starts_with(t.as_str()) {
                    eprintln!(
                        "TRACE src=[{}] simplified_len={} cand_mu={} matches={:?}",
                        source.join(" "),
                        simplified_length,
                        length,
                        matches.iter().map(|m| m.join(" ")).collect::<Vec<_>>()
                    );
                }
            }
            // CHEAPEST ACCEPTED mu tier wins. When select_best refuses every match in this
            // tier (wildcard multiplicity, the caller's acceptance or its confirmation), the
            // scan continues: a costlier spelling can still sit strictly below the caller's
            // mark, and an unconfirmed pick yields to the next candidate.
            //
            // CONFIRMATION re-tests a NUMERIC certificate on independent rows, so it rides
            // only this channel. The short-circuit arms above answer from exact sources --
            // the interval class and the source's own evaluation -- which fresh rows cannot
            // re-test.
            let accept_confirmed = |t: &[String]| accepted(t) && confirm.is_none_or(|f| f(t));
            if let Some(best) = select_best(source, matches, ops, Some(&accept_confirmed)) {
                return Ok(Some(best));
            }
        }
    }
    if let Some(t) = gate_trace() {
        if source.join(" ").starts_with(t.as_str()) {
            eprintln!(
                "TRACE src=[{}] simplified_len={} -> NO MATCH",
                source.join(" "),
                simplified_length
            );
        }
    }
    Ok(None)
}

/// Per-call convenience: build a `CandidateLibrary` then delegate. Kept for the per-call FFI /
/// tests; the mine uses the resident-library path.
#[allow(clippy::too_many_arguments)]
pub fn find_rule(
    ops: &Operators,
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
    lane: Lane,
) -> Result<Option<Vec<String>>, String> {
    // Per-call path: no engine here to score mu, so the library is unscored and the legacy
    // token bound stands (`max_mu = None`). The MINE goes through the resident-library path.
    let mus = vec![None; candidates.len()];
    let lib = CandidateLibrary::build(ops, candidates, &mus, var_names, x_flat, n_rows)?;
    find_rule_with_lib(
        ops,
        source,
        simplified_length,
        max_target,
        None,
        &lib,
        challenges,
        retries,
        seed,
        rtol,
        atol,
        min_informative,
        lane,
        None,
        None,
        None,
    )
}

/// THE PAIR JUDGMENT: one (source, target) pair through `certify_candidate` on the given
/// rows -- no library, no token bound, no short-circuit -- and then `select_best`'s guards
/// (wildcard multiplicity, the bare-`<constant>` fold). The pair passes iff the spelling
/// the scan would EMIT for it is the target asked about: a target that needs literal
/// resolution would emit a different rule, so it is refused here.
///
/// This is stage-2 confirmation (on the independent rows) and the hint arms' numeric test
/// (on the mine's own rows): one implementation, the same one the scan runs per candidate.
/// `Ok(None)` is acceptance; `Ok(Some(reason))` a refusal.
#[allow(clippy::too_many_arguments)]
pub fn judge_pair(
    ops: &Operators,
    source: &[String],
    target: &[String],
    var_names: &[String],
    cols: &[Vec<f64>],
    n_rows: usize,
    challenges: usize,
    retries: usize,
    seed: u64,
    rtol: f64,
    atol: f64,
    min_informative: usize,
    lane: Lane,
) -> Result<Option<&'static str>, String> {
    let Some(lanes) = Lanes::new(
        ops,
        source,
        var_names,
        cols,
        n_rows,
        challenges,
        seed,
        lane,
        min_informative,
    )?
    else {
        // uninformative: no candidate certifies
        return Ok(Some("uncertified"));
    };
    // compiled on the caller's rows, as the library compiles its candidates; a context whose
    // evidence decision appended rows reads the candidate on them (`CandRows::on`)
    let cand = CandEntry::compile(target, ops, var_names, cols, n_rows, u64::MAX)?;
    let Ok(c) = lanes.certify(&cand, retries, rtol, atol, min_informative, seed, None) else {
        return Ok(Some("uncertified"));
    };
    match select_best(source, vec![c.tokens], ops, None) {
        None => Ok(Some("wildcard_multiplicity")),
        Some(t) if t != target => Ok(Some("respelled")),
        Some(_) => Ok(None),
    }
}

/// An order-free seed for one (source, target) pair: the base plus a hash of BOTH sides,
/// so a pair's verdict never depends on what else was judged or in which order.
pub fn pair_seed(base: u64, source: &[String], target: &[String]) -> u64 {
    base.wrapping_add(token_hash(source).rotate_left(17) ^ token_hash(target))
}

/// Row-major X to the per-variable columns every evaluation here reads.
pub fn x_columns(x_flat: &[f64], n_rows: usize, n_vars: usize) -> Result<Vec<Vec<f64>>, String> {
    if x_flat.len() != n_rows * n_vars {
        return Err("x_flat shape mismatch".to_string());
    }
    Ok(columns_from_row_major(x_flat, n_rows, n_vars))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Strict's row check reads kinds and the mine's tolerances beside float64's agreement: a
    /// rounding past 8 units passes (sin(0 + pi) is 1.2e-16 against -0), a difference past the
    /// tolerances and a change of kind do not, and a row where the source is undefined may be
    /// extended.
    #[test]
    fn strict_rows_read_kinds_within_the_tolerances() {
        let (rtol, atol) = (1e-11, 1e-12);
        let valued = |_: usize| Some(true);
        assert!(strict_rows_agree(
            &[1.2246467991473532e-16, 1.0],
            &[-0.0, 1.0 + 1e-15],
            rtol,
            atol,
            valued
        ));
        assert!(strict_rows_agree(
            &[f64::NAN, 2.0],
            &[3.0, 2.0],
            rtol,
            atol,
            valued
        ));
        assert!(strict_rows_agree(
            &[f64::INFINITY],
            &[f64::INFINITY],
            rtol,
            atol,
            valued
        ));
        assert!(!strict_rows_agree(&[1.0], &[0.0], rtol, atol, valued));
        assert!(!strict_rows_agree(
            &[1.0],
            &[1.0 + 1e-9],
            rtol,
            atol,
            valued
        ));
        assert!(!strict_rows_agree(
            &[f64::INFINITY],
            &[1e300],
            rtol,
            atol,
            valued
        ));
        assert!(!strict_rows_agree(&[1.0], &[f64::NAN], rtol, atol, valued));
        // strict's second reading holds a row only where the reals give both sides a value; at
        // any other row the two agree within 8 units in the last place
        let unvalued = |_: usize| Some(false);
        let unread = |_: usize| None;
        assert!(!strict_rows_agree(
            &[1.2246467991473532e-16],
            &[-0.0],
            rtol,
            atol,
            unvalued
        ));
        assert!(!strict_rows_agree(
            &[1.2246467991473532e-16],
            &[-0.0],
            rtol,
            atol,
            unread
        ));
        assert!(strict_rows_agree(
            &[1.0, 2.0],
            &[1.0, 2.0],
            rtol,
            atol,
            unvalued
        ));
    }

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    /// The generation-2 witness closure: the retired hyper-operator ring spelled fixed
    /// scalings/shifts/powers as UNARY names (`mult3`, `div4`, `pow2`); generation 2 spells
    /// them as BINARY nodes with a determined operand, so the pullback must read the TREE.
    /// Every expected value below is computed with the engine's own numerics, so the
    /// assertions cannot drift from the evaluator.
    #[test]
    fn slot_witnesses_generation2_sections() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let ev = |expr: &[&str]| {
            crate::numeric::evaluate_constant_subtree(&s(expr), ops)
                .and_then(|t| crate::numeric::leaf_value(&t))
                .unwrap()
        };
        let has = |w: &[f64], v: f64| w.contains(&v);
        let pi2 = std::f64::consts::FRAC_PI_2;
        let pi2r = crate::numeric::py_float_repr(pi2);

        // `* <constant> 4`: the corner pi/2 pulls back to (pi/2)/4 (exact: power-of-two scale)
        let w = slot_witnesses(&s(&["sin", "*", "<constant>", "4"]), ops);
        assert!(has(&w, pi2 / 4.0), "*-section pullback missing");
        // `/ <constant> 4`: pulls back to (pi/2)*4
        let w = slot_witnesses(&s(&["sin", "/", "<constant>", "4"]), ops);
        assert!(has(&w, pi2 * 4.0), "/-section pullback missing");
        // `+ <constant> 1`: pulls back to pi/2 - 1
        let w = slot_witnesses(&s(&["sin", "+", "<constant>", "1"]), ops);
        assert!(has(&w, pi2 - 1.0), "+-section pullback missing");
        // `- <constant> 1`: pulls back to pi/2 + 1
        let w = slot_witnesses(&s(&["sin", "-", "<constant>", "1"]), ops);
        assert!(has(&w, pi2 + 1.0), "--section pullback missing");
        // `pow <constant> 3`: pulls back to rootn(pi/2, 3)
        let w = slot_witnesses(&s(&["sin", "pow", "<constant>", "3"]), ops);
        assert!(
            has(&w, ev(&["rootn", &pi2r, "3"])),
            "pow-section pullback missing"
        );
        // `rootn <constant> 3`: pulls back to pow(pi/2, 3)
        let w = slot_witnesses(&s(&["sin", "rootn", "<constant>", "3"]), ops);
        assert!(
            has(&w, ev(&["pow", &pi2r, "3"])),
            "rootn-section pullback missing"
        );
        // exponent-side `pow 2 <constant>`: pulls back to log2(pi/2)
        let w = slot_witnesses(&s(&["sin", "pow", "2", "<constant>"]), ops);
        assert!(
            has(&w, ev(&["/", "log", &pi2r, "log", "2"])),
            "exponent-side pow-section pullback missing"
        );
        // LIVE odd root `pow1_3` (not retired): its inverse has no unary spelling in any
        // live vocabulary and must be spelled with BINARY pow.
        let w = slot_witnesses(&s(&["sin", "pow1_3", "<constant>"]), ops);
        assert!(
            has(&w, ev(&["pow", &pi2r, "3"])),
            "pow1_3 live-spelled inverse missing"
        );
    }

    /// End-to-end: `acosh(sin(4C))` is defined ONLY on the isolated set sin(4C) = 1
    /// (value 0 there), so its a.e. class is nan -- but `-> nan` is REFUTED at the
    /// witness C = (pi/2)/4, which only the *-section pullback reaches. Deterministic
    /// in f64: the power-of-two scale round-trips exactly and sin(f64 pi/2) saturates
    /// to 1.0, so acosh evaluates to 0.0 != nan.
    #[test]
    fn dirac_refuter_sees_generation2_spellings() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        assert!(dirac_refutes_literal(
            &s(&["acosh", "sin", "*", "<constant>", "4"]),
            &s(&["float(\"nan\")"]),
            ops,
            crate::engine::RuleMode::Strict,
        ));
        // owed only where the source is finite: `log(pow(0, C))` is 0 at C = 0 and an infinity
        // at every other constant, where `0` owes nothing; `pow(0, C)` is 1 at C = 0
        assert!(dirac_refutes_literal(
            &s(&["pow", "0", "<constant>"]),
            &s(&["0"]),
            ops,
            crate::engine::RuleMode::Strict,
        ));
        for mode in [
            crate::engine::RuleMode::Strict,
            crate::engine::RuleMode::Permissive,
        ] {
            assert!(!dirac_refutes_literal(
                &s(&["log", "pow", "0", "<constant>"]),
                &s(&["0"]),
                ops,
                mode,
            ));
        }
    }

    #[test]
    fn wildcard_multiplicity() {
        // inert on dummy vars (no _j tokens)
        assert!(!violates_wildcard_multiplicity(
            &s(&["+", "x0", "x0"]),
            &s(&["x0"])
        ));
        // _0 twice on rhs, once on lhs -> violates
        assert!(violates_wildcard_multiplicity(
            &s(&["_0"]),
            &s(&["+", "_0", "_0"])
        ));
        // _0 once each -> ok
        assert!(!violates_wildcard_multiplicity(
            &s(&["+", "_0", "_1"]),
            &s(&["_0"])
        ));
    }

    /// The mint's pair judgment in `mode` (`Engine::judge_pair`): `true` where it accepts
    /// `src -> tgt` on the rows.
    #[allow(clippy::too_many_arguments)]
    fn pair_accepted(
        e: &crate::engine::Engine,
        src: &[String],
        tgt: &[String],
        vars: &[String],
        xf: &[f64],
        n: usize,
        mode: crate::engine::RuleMode,
        rtol: f64,
        atol: f64,
        min_informative: usize,
        seed: u64,
    ) -> bool {
        let spec = crate::engine::MineSpec {
            mode,
            rtol,
            atol,
            min_informative,
            challenges: 16,
            retries: 16,
            node_budget: None,
        };
        e.judge_pair(src, tgt, vars, xf, n, &spec, seed)
            .unwrap()
            .is_none()
    }

    const LANES: [crate::engine::RuleMode; 2] = [
        crate::engine::RuleMode::Strict,
        crate::engine::RuleMode::Permissive,
    ];

    /// PERMISSIVE READS ITS WITNESS IN THE REALS at the special points: a witness off the reals'
    /// one by more than the points' agreement (float64's fit is off by its kernels' error and its
    /// own tolerance) refuses `besselj(cos(1), C) -> C` at C = 0.1, where the interval layer
    /// cannot decide the point and the table's readings do; the witness pinned in the reals
    /// agrees there.
    #[test]
    fn permissive_special_points_read_the_witness_in_the_reals() {
        let ops = {
            let arity = [("besselj", 2u8), ("cos", 1u8)];
            let specs: rustc_hash::FxHashMap<String, crate::operators::OperatorSpec> = arity
                .iter()
                .map(|(name, a)| {
                    let spec = crate::operators::OperatorSpec {
                        realization: String::new(),
                        alias: vec![],
                        inverse: None,
                        arity: *a,
                        precedence: None,
                        commutative: false,
                        family: None,
                        slow: false,
                    };
                    (name.to_string(), spec)
                })
                .collect();
            Operators::from_specs(arity.iter().map(|(n, _)| n.to_string()).collect(), specs)
        };
        let ops = &ops;
        let vars = s(&["x0"]);
        let n = 64usize;
        let cols = vec![grid_1var(n)];
        let src = s(&["besselj", "cos", "1", "<constant>"]);
        let tgt = s(&["<constant>"]);
        let src_tape = Tape::compile(&src, ops, &vars).unwrap();
        let tgt_tape = Tape::compile(&tgt, ops, &vars).unwrap();
        let sp = [0.1];
        let y = src_tape.eval_columns(&cols, &sp, n);
        let off = [y[0] * (1.0 + 1e-10)];
        let battery = crate::battery::SpecialBattery::build(
            vars.len(),
            &crate::battery::used_variables(&src, &vars),
        );
        let ok = |w: &[f64]| {
            battery_rows_ok(
                &src_tape,
                &src,
                &sp,
                &tgt_tape,
                &tgt,
                w,
                battery.as_ref(),
                ops,
                &vars,
                1e-11,
                1e-12,
                crate::engine::RuleMode::Permissive,
            )
        };
        assert!(!ok(&off), "a witness off the reals' one refuses");
        let w = witness_in_reals(&tgt, &off, &src, &sp, ops, &vars, &cols, &y).unwrap();
        assert!(ok(&w), "the witness in the reals agrees: {w:?}");
        // several constants: no witness in the reals is pinned
        assert!(witness_in_reals(&tgt, &[1.0, 2.0], &src, &sp, ops, &vars, &cols, &y).is_none());
    }

    #[test]
    fn no_const_equiv() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let vars = s(&["x0", "x1"]);
        let n = 64usize;
        let mut xf = Vec::with_capacity(n * 2);
        for r in 0..n {
            xf.push((r as f64) * 0.1 - 3.0);
            xf.push((r as f64) * -0.05 + 1.5);
        }
        for mode in LANES {
            let ok = |src: &[&str]| {
                pair_accepted(
                    &e,
                    &s(src),
                    &s(&["x0"]),
                    &vars,
                    &xf,
                    n,
                    mode,
                    1e-5,
                    1e-8,
                    8,
                    0,
                )
            };
            // neg(neg(x0)) == x0 (const-free both) -> equivalent
            assert!(ok(&["neg", "neg", "x0"]), "{mode:?}");
            // + <constant> x0 vs x0 holds ONLY for constant 0 -> resampling rejects
            assert!(!ok(&["+", "<constant>", "x0"]), "{mode:?}");
            // * <constant> x0 vs x0 holds only for constant 1 -> rejected
            assert!(!ok(&["*", "<constant>", "x0"]), "{mode:?}");
        }
    }

    #[test]
    fn find_rule_basic() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let vars = s(&["x0", "x1"]);
        let n = 64usize;
        let mut xf = Vec::with_capacity(n * 2);
        for r in 0..n {
            xf.push((r as f64) * 0.1 - 3.0);
            xf.push((r as f64) * -0.05 + 1.5);
        }
        let lib = vec![s(&["x0"]), s(&["x1"]), s(&["neg", "x0"]), s(&["abs", "x0"])];
        // neg(neg(x0)) (len 3) simplifies to x0 -> find_rule should return ["x0"]
        let r = e
            .find_rule_in(
                &s(&["neg", "neg", "x0"]),
                3,
                Some(2),
                &lib,
                &vars,
                &xf,
                n,
                16,
                16,
                0,
                1e-5,
                1e-8,
                8,
                Lane(crate::engine::RuleMode::Permissive),
            )
            .unwrap();
        assert_eq!(r, Some(s(&["x0"])));
        // sin(x0) (len 2) has no shorter equivalent in the library -> None
        let r2 = e
            .find_rule_in(
                &s(&["sin", "x0"]),
                2,
                Some(2),
                &lib,
                &vars,
                &xf,
                n,
                16,
                16,
                0,
                1e-5,
                1e-8,
                8,
                Lane(crate::engine::RuleMode::Permissive),
            )
            .unwrap();
        assert_eq!(r2, None);
    }

    /// REGRESSION (the lesson that removed mine-time accept-certification):
    /// `pow(np.e, x) -> exp(x)` must be minable. np.e is an f64 LITERAL, so the identity
    /// holds to ~|x| * 1e-16 -- true at the mine tolerance. A checker judging finer than
    /// the mine tolerance vetoes this class of true rules while catching nothing.
    #[test]
    fn f64_literal_identities_stay_minable() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let vars = s(&["x0"]);
        let n = 64usize;
        let xf: Vec<f64> = (0..n).map(|i| -8.0 + 0.25 * i as f64).collect();
        let lib = vec![s(&["x0"]), s(&["exp", "x0"]), s(&["neg", "cos", "x0"])];
        let r = e
            .find_rule_in(
                &s(&["pow", "np.e", "x0"]),
                3,
                Some(2),
                &lib,
                &vars,
                &xf,
                n,
                16,
                16,
                0,
                1e-9,
                1e-12,
                8,
                Lane(crate::engine::RuleMode::Permissive),
            )
            .unwrap();
        assert_eq!(
            r,
            Some(s(&["exp", "x0"])),
            "pow(np.e, x) -> exp(x) must be mined"
        );
        let r2 = e
            .find_rule_in(
                &s(&["cos", "+", "np.pi", "x0"]),
                4,
                Some(3),
                &lib,
                &vars,
                &xf,
                n,
                16,
                16,
                0,
                1e-9,
                1e-12,
                8,
                Lane(crate::engine::RuleMode::Permissive),
            )
            .unwrap();
        assert_eq!(
            r2,
            Some(s(&["neg", "cos", "x0"])),
            "cos(np.pi + x) -> -cos(x) must be mined"
        );
    }

    #[test]
    fn library_filter_mirrors_the_emit_guard() {
        // The library must drop EVERY var-free candidate of length >= 2, unconditionally:
        // the shared scan refuses every var-free composite TARGET at the mint, so such a
        // candidate can never emit and building it is pure waste (two
        // 400-source byte-identity controls). Leaves -- variables, `<constant>`, literals
        // -- always stay.
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let vars = s(&["x0"]);
        let n = 128usize;
        let xf: Vec<f64> = (0..n).map(|r| (r as f64) * 0.11 - 7.0).collect();
        let cands = vec![
            s(&["x0"]),
            s(&["<constant>"]),
            s(&["sin", "<constant>"]),      // var-free composite: dropped
            s(&["pow", "<constant>", "2"]), // var-free composite: dropped
            s(&["exp", "1"]),               // var-free composite: dropped, even though
            // the constructor folds it to the leaf `np.e` -- the leaf itself is the
            // candidate that emits; the composite spelling never can (emit guard).
            s(&["neg", "x0"]),
            s(&["*", "<constant>", "x0"]),
        ];
        let lib =
            CandidateLibrary::build(ops, &cands, &vec![None; cands.len()], &vars, &xf, n).unwrap();
        assert_eq!(lib.n_filtered(), 3); // sin(<c>), pow(<c>, 2), exp(1)
        assert_eq!(lib.n_candidates(), 4);
        // and the drop is unconditional: no bare `<constant>` guard token, same result
        let no_bare: Vec<Vec<String>> = cands
            .iter()
            .filter(|c| !(c.len() == 1 && c[0] == "<constant>"))
            .cloned()
            .collect();
        let lib2 =
            CandidateLibrary::build(ops, &no_bare, &vec![None; no_bare.len()], &vars, &xf, n)
                .unwrap();
        assert_eq!(lib2.n_filtered(), 3);
        assert_eq!(lib2.n_candidates(), 3);
        // the fold filter's decisions hold on the filtered library
        for (src, want) in [
            (s(&["+", "x0", "np.pi"]), None),
            (s(&["neg", "neg", "x0"]), Some(s(&["x0"]))),
        ] {
            let got = find_rule_with_lib(
                ops,
                &src,
                src.len(),
                Some(2),
                None,
                &lib,
                16,
                16,
                7,
                1e-9,
                1e-12,
                16,
                Lane(crate::engine::RuleMode::Permissive),
                None,
                None,
                None,
            )
            .unwrap();
            assert_eq!(got, want, "decision moved on {src:?}");
        }
    }

    #[test]
    fn library_filter_keeps_var_dependent_candidates_beyond_32_vars() {
        // Regression: the scan var_mask truncates at 32
        // variables, so a candidate whose only variable has index >= 32 has var_mask == 0; the
        // filter must NOT treat it as var-free (it checks all var_names directly).
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let vars: Vec<String> = (0..33).map(|i| format!("x{i}")).collect();
        let n = 16usize;
        let xf: Vec<f64> = (0..n * 33).map(|i| (i as f64) * 0.01 - 2.0).collect();
        let cands = vec![
            s(&["<constant>"]),
            s(&["sin", "x32"]), // var-DEPENDENT, but var_mask == 0 (index >= 32)
            s(&["sin", "x0"]),
            s(&["exp", "<constant>"]), // genuinely var-free -> filtered
        ];
        let lib =
            CandidateLibrary::build(ops, &cands, &vec![None; cands.len()], &vars, &xf, n).unwrap();
        assert_eq!(lib.n_filtered(), 1, "only exp(<constant>) may be dropped");
        assert_eq!(lib.n_candidates(), 3);
    }

    #[test]
    fn select_prefers_fewest_constants() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let src = s(&["+", "*", "<constant>", "x0", "<constant>"]);
        // two matches: one with a constant, one without -> pick the const-free
        let m = vec![s(&["*", "<constant>", "x0"]), s(&["x0"])];
        assert_eq!(select_best(&src, m, ops, None), Some(s(&["x0"])));
    }

    /// The caller's acceptance rides the selection -- a refused candidate
    /// yields to the NEXT one instead of vetoing the whole selection (the old shape
    /// returned one representative and let the caller throw the search away).
    #[test]
    fn select_acceptance_moves_to_the_next_candidate() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let src = s(&["*", "exp", "x0", "exp", "x0"]);
        let m = vec![s(&["pow", "exp", "x0", "2"]), s(&["exp", "+", "x0", "x0"])];
        // no acceptance: discovery order wins (both const-free, stable sort)
        assert_eq!(
            select_best(&src, m.clone(), ops, None),
            Some(s(&["pow", "exp", "x0", "2"]))
        );
        // acceptance refuses the first: the second is selected, not None
        let not_pow = |t: &[String]| t[0] != "pow";
        assert_eq!(
            select_best(&src, m.clone(), ops, Some(&not_pow)),
            Some(s(&["exp", "+", "x0", "x0"]))
        );
        // acceptance refuses everything: None, honestly
        let nothing = |_: &[String]| false;
        assert_eq!(select_best(&src, m, ops, Some(&nothing)), None);
        // the bare-<constant> literal fold happens BEFORE the acceptance judges: the
        // acceptance sees the FINAL spelling (the folded literal), never the raw token
        let all_num = s(&["+", "1", "1"]);
        let folded = select_best(
            &all_num,
            vec![s(&["<constant>"])],
            ops,
            Some(&|t: &[String]| t == ["2.0"] || t == ["2"]),
        );
        assert!(
            folded.is_some(),
            "acceptance must judge the folded literal, not bare <constant>"
        );
    }

    /// The across-length half: when every match at the shortest matching
    /// length is refused, the scan CONTINUES -- token count is not the reduction
    /// ordering, so a longer spelling can sit strictly below the caller's mark.
    #[test]
    fn scan_continues_past_a_fully_refused_length() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let vars = s(&["x0"]);
        let n = 64usize;
        let xf = grid_1var(n);
        // Both candidates are numerically equivalent to the source x0+x0+x0 = 3*x0:
        // `* 3 x0` at length 3, `neg * -3 x0` at length 4.
        let cands = vec![s(&["*", "3", "x0"]), s(&["neg", "*", "-3", "x0"])];
        let lib =
            CandidateLibrary::build(ops, &cands, &vec![None; cands.len()], &vars, &xf, n).unwrap();
        let src = s(&["+", "+", "x0", "x0", "x0"]);
        // Without acceptance the length-3 spelling wins.
        let free = find_rule_with_lib(
            ops,
            &src,
            src.len(),
            None,
            None,
            &lib,
            16,
            16,
            7,
            1e-9,
            1e-12,
            16,
            Lane(crate::engine::RuleMode::Permissive),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(free, Some(s(&["*", "3", "x0"])));
        // With an acceptance that refuses the length-3 spelling, the scan must
        // continue and take the length-4 one.
        let not_star_head = |t: &[String]| t[0] != "*";
        let deep = find_rule_with_lib(
            ops,
            &src,
            src.len(),
            None,
            None,
            &lib,
            16,
            16,
            7,
            1e-9,
            1e-12,
            16,
            Lane(crate::engine::RuleMode::Permissive),
            Some(&not_star_head),
            None,
            None,
        )
        .unwrap();
        assert_eq!(deep, Some(s(&["neg", "*", "-3", "x0"])));
    }

    /// Stage 2 inside the scan: an UNCONFIRMED pick yields to the next candidate instead of
    /// leaving the source without a rule, and confirmation rides only the numeric scan --
    /// the exact ground evaluation answers without it.
    #[test]
    fn an_unconfirmed_pick_yields_to_the_next_candidate() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let vars = s(&["x0"]);
        let n = 64usize;
        let xf = grid_1var(n);
        let cands = vec![s(&["*", "3", "x0"]), s(&["neg", "*", "-3", "x0"])];
        let lib =
            CandidateLibrary::build(ops, &cands, &vec![None; cands.len()], &vars, &xf, n).unwrap();
        let scan = |src: &[String], confirm: AcceptFn<'_>| {
            find_rule_with_lib(
                ops,
                src,
                src.len(),
                None,
                None,
                &lib,
                16,
                16,
                7,
                1e-9,
                1e-12,
                16,
                Lane(crate::engine::RuleMode::Permissive),
                None,
                Some(confirm),
                None,
            )
            .unwrap()
        };
        let src = s(&["+", "+", "x0", "x0", "x0"]);
        let not_star_head = |t: &[String]| t[0] != "*";
        assert_eq!(
            scan(&src, &not_star_head),
            Some(s(&["neg", "*", "-3", "x0"])),
            "the unconfirmed first pick must yield to the next candidate"
        );
        let nothing = |_: &[String]| false;
        assert_eq!(scan(&src, &nothing), None, "nothing confirms: no rule");
        assert_eq!(
            scan(&s(&["+", "1", "2"]), &nothing),
            Some(s(&["3"])),
            "the exact ground evaluation is not re-tested on fresh rows"
        );
    }

    /// Signed, mixed-magnitude 1-var grid: negatives probe domain extensions, positives feed
    /// the constant fit.
    fn grid_1var(n: usize) -> Vec<f64> {
        (0..n)
            .map(|r| {
                let t = (r as f64 + 0.5) / n as f64;
                let m = 10f64.powf(-2.0 + 3.0 * t); // 1e-2 .. 10
                if r % 2 == 0 {
                    m
                } else {
                    -m
                }
            })
            .collect()
    }

    /// `adopt_snapped_witness`: adopt when the snap still fits (incl. the one-zero
    /// infinity-sign relaxation), keep the raw witness when the snap is a genuinely
    /// different function.
    #[test]
    fn snapped_witness_adoption() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let vars = s(&["x0"]);
        let toks = s(&["pow", "x0", "<constant>"]);
        let tape = Tape::compile(&toks, ops, &vars).unwrap();
        // -0.0 corner row included: exp(neg(log(-0.0))) = +inf vs pow(-0.0, -1) = -inf is
        // the known accepted zero-sign residue and must NOT veto the snap to -1.0
        let mut xs: Vec<f64> = (1..40).map(|i| 0.3 * i as f64).collect();
        xs.push(-0.0);
        let cols = vec![xs];
        let n = cols[0].len();
        let src = s(&["exp", "neg", "log", "x0"]);
        let y: Vec<f64> = cols[0]
            .iter()
            .map(|&x| (-(x.ln())).exp()) // +inf at -0.0 (log(-0.0) = -inf)
            .collect();
        let a = adopt_snapped_witness(
            &tape,
            &toks,
            &src,
            &[],
            ops,
            &vars,
            &cols,
            n,
            &y,
            None,
            vec![-0.999_999_999_997_003_7],
            1e-9,
            1e-12,
            Lane(crate::engine::RuleMode::Permissive),
        );
        assert_eq!(a, vec![-1.0]);
        // y genuinely x^2.9999997: within snap range of 3 but pow(x, 3) misses by ~1e-7
        // rel > rtol on every row -- keep the raw witness
        let yb: Vec<f64> = cols[0].iter().map(|&x| x.powf(2.999_999_7)).collect();
        let b = adopt_snapped_witness(
            &tape,
            &toks,
            &s(&["pow", "x0", "<constant>"]),
            &[2.999_999_7],
            ops,
            &vars,
            &cols,
            n,
            &yb,
            None,
            vec![2.999_999_7],
            1e-9,
            1e-12,
            Lane(crate::engine::RuleMode::Permissive),
        );
        assert_eq!(b, vec![2.999_999_7]);
    }

    /// A constant owes a value only where its expression is finite, read at an instance
    /// (`owed_at`): `log(C^x)` at C = -1.5 is finite at the integers alone and owes nothing, in
    /// either mode's values; at C = 2.5 it is owed, and a source without constants always is.
    #[test]
    fn a_constant_finite_on_a_null_set_owes_nothing() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let ops = e.operators_ref();
        let src = s(&["log", "pow", "<constant>", "x0"]);
        for mode in LANES {
            assert!(!owed_at(&src, &[-1.5], ops, mode), "{mode:?}");
            assert!(owed_at(&src, &[2.5], ops, mode), "{mode:?}");
            assert!(owed_at(&s(&["sin", "x0"]), &[], ops, mode), "{mode:?}");
        }
    }

    /// The certification gaps closed by witness snapping + the special-point phase
    /// (`rust/battery.rs`); each case is a family observed live in (4,3) mining runs, judged in
    /// each lane by what it owes: f64 the deployed evaluator's values and clause (b), permissive
    /// the reals' values (the rescue) and agreement alone.
    #[test]
    fn special_phase_closes_certification_gaps() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let vars = s(&["x0"]);
        let n = 512usize;
        let xf = grid_1var(n);
        for mode in LANES {
            let f64 = mode == crate::engine::RuleMode::Strict;
            let fr = |src: &[&str], cand: &[&str]| {
                let src = s(src);
                let cand = s(cand);
                let slen = src.len();
                let mt = cand.len();
                e.find_rule_in(
                    &src,
                    slen,
                    Some(mt),
                    &[cand],
                    &vars,
                    &xf,
                    n,
                    16,
                    16,
                    7,
                    1e-9,
                    1e-12,
                    32,
                    Lane(mode),
                )
                .unwrap()
            };
            // 1. WITNESS SNAPPING + domain gate: exp(log(x^3)) is defined only on x > 0; the
            //    raw fit (2.9999999999999996) is NaN on x < 0 and hides the extension, the
            //    snapped 3.0 is total on R -- a positive-measure domain extension, which f64
            //    refuses (clause (b)) and permissive allows.
            assert_eq!(
                fr(
                    &["exp", "log", "pow", "x0", "3"],
                    &["pow", "x0", "<constant>"]
                )
                .is_some(),
                !f64,
                "{mode:?}"
            );
            // 2. a domain-PRESERVING constant witness stays minable: exp(log(x)/3) = x^(1/3)
            //    on x > 0, and the fitted 1/3 is far from every snap target -- pow(x, 1/3) is
            //    NaN on x < 0 exactly like the source (a certified live rule).
            assert!(
                fr(
                    &["exp", "/", "log", "x0", "3"],
                    &["pow", "x0", "<constant>"]
                )
                .is_some(),
                "{mode:?}"
            );
            // 3. null-set completion stays allowed (x/x -> 1 at 0: the limit-completion
            //    doctrine).
            assert!(fr(&["/", "x0", "x0"], &["1"]).is_some(), "{mode:?}");
            // 4. contract point x = pi/2: f64 sin(pi/2) is EXACTLY 1.0 and pow(1, inf) = 1,
            //    not 0, of one kind with 0, and in the reals sin of pi/2's double is below 1, so
            //    the left side is 0 there: f64 mints it by strict's second reading. In the reals'
            //    values the left side is 0 wherever it has one: permissive mints it.
            assert!(
                fr(&["pow", "sin", "x0", "float(\"inf\")"], &["0"]).is_some(),
                "{mode:?}"
            );
            // 5. pow-of-cos in CONSTANT space: in float64 pow(cos c, inf) = 1 at c = 0 -- the
            //    special source-constant battery reaches what no random draw does. In the reals
            //    pow(1, inf) has no value, so f64 owes float64's agreement there (strict's second
            //    reading reads kind only where the reals give both sides a value) and refuses 1
            //    against 0; nothing is owed in the reals at c = 0 and the left side is 0 wherever
            //    it has one: permissive mints it, as its judge admits.
            assert_eq!(
                fr(&["pow", "cos", "<constant>", "float(\"inf\")"], &["0"]).is_some(),
                !f64,
                "{mode:?}"
            );
            // 6. atanh(tanh(tan x)) diverges from tan x by ~3e-7 at x = +-1.5 in f64 (a live
            //    (4,3) family), and the reals' values agree: permissive's rescue certifies it,
            //    f64 refuses it (tan passes 19.06 on the grid, where float64's left side is
            //    +inf). atanh(tanh(x)) -> x is within the tolerance on this grid (|x| <= 10),
            //    which f64's rows read: the change of kind lies past 19.06, where the magnitude
            //    ladder of the scan's f64 acceptance (and the judge) refuses it.
            assert_eq!(
                fr(&["atanh", "tanh", "tan", "x0"], &["tan", "x0"]).is_some(),
                !f64,
                "{mode:?}"
            );
            assert!(fr(&["atanh", "tanh", "x0"], &["x0"]).is_some(), "{mode:?}");
        }
        assert!(!crate::battery::f64_magnitudes_mint(
            &s(&["atanh", "tanh", "x0"]),
            &s(&["x0"]),
            &vars,
            e.operators_ref()
        ));
    }

    /// The unresolvable-seam class: a removable
    /// singularity whose cancellation is spelled through DIFFERENT subexpressions cancels
    /// exactly in f64 but leaves a precision-roulette residue at the precision rungs. The
    /// contract cannot decide the point, and in the reals' lane (permissive's) that is no
    /// refutation: the rule completes a null set; f64's divergence check is f64's.
    #[test]
    fn seam_class_and_stable_null_completion_kept_in_the_reals() {
        let Some(e) = crate::test_engine() else {
            return;
        };
        let vars = s(&["x0", "x1"]);
        let n = 256usize;
        let mut xf = Vec::with_capacity(n * 2);
        for r in 0..n {
            let t = (r as f64 + 0.5) / n as f64;
            let m = 10f64.powf(-1.0 + 2.0 * t);
            xf.push(if r % 2 == 0 { m } else { -m });
            let u = 10f64.powf(-1.0 + 2.0 * ((r as f64 * 0.37) % 1.0));
            xf.push(if r % 3 == 0 { -u } else { u });
        }
        // (x^3 + x^2 y)/(x + y) -> x^2: nan at (pi/2, -pi/2) in f64 (both spellings of x^3
        // round identically) but residue/0 = inf at 50 decimal digits: a precision seam.
        let seam = s(&[
            "/", "+", "pow", "x0", "3", "*", "pow", "x0", "2", "x1", "+", "x0", "x1",
        ]);
        assert!(pair_accepted(
            &e,
            &seam,
            &s(&["pow", "x0", "2"]),
            &vars,
            &xf,
            n,
            crate::engine::RuleMode::Permissive,
            1e-9,
            1e-12,
            32,
            7
        ));
        // (x+y)^3/(x+y)^2 -> x+y: the cancellation is spelled ONCE, cancels exactly at every
        // precision, 0/0 = nan stably -- the null-set-completion class stays.
        let stable = s(&[
            "/", "pow", "+", "x0", "x1", "3", "pow", "+", "x0", "x1", "2",
        ]);
        assert!(pair_accepted(
            &e,
            &stable,
            &s(&["+", "x0", "x1"]),
            &vars,
            &xf,
            n,
            crate::engine::RuleMode::Permissive,
            1e-9,
            1e-12,
            32,
            7
        ));
    }

    /// The arithmetic, `log`, `exp`, `pow` and the three Bessel functions the 0.15 mines read.
    fn bessel_engine() -> crate::engine::Engine {
        let cfg = r#"operators:
  "+": {realization: '+', arity: 2, precedence: 1, commutative: true}
  "*": {realization: '*', arity: 2, precedence: 2, commutative: true}
  neg: {realization: simplipy.operators.neg, arity: 1, precedence: 2.5}
  log: {realization: simplipy.operators.log, arity: 1, precedence: 2}
  exp: {realization: simplipy.operators.exp, arity: 1, precedence: 3}
  pow: {realization: simplipy.operators.pow, arity: 2, precedence: 3}
  besselj: {realization: simplipy.operators.besselj, arity: 2, precedence: 2}
  bessely: {realization: simplipy.operators.bessely, arity: 2, precedence: 2}
  besselk: {realization: simplipy.operators.besselk, arity: 2, precedence: 2}
"#;
        crate::engine::Engine::from_strs(cfg, "[]").expect("engine builds")
    }

    /// A source with constants resolves no slot, so beyond its mark the scan certifies nothing of
    /// it: the candidate above the mark is never considered, and the pick is the one an
    /// acceptance that refuses every target above the mark gives. A constant-free source still
    /// tries the constant-bearing candidate there (its slot may resolve to a cheap literal).
    #[test]
    fn a_source_with_constants_scans_no_tier_above_its_mark() {
        let e = bessel_engine();
        let ops = e.operators_ref();
        let vars = s(&["x0"]);
        let n = 64usize;
        let xf = grid_1var(n);
        let cands = vec![s(&["neg", "x0"]), s(&["*", "<constant>", "x0"])];
        let lib =
            CandidateLibrary::build(ops, &cands, &[Some(3), Some(10)], &vars, &xf, n).unwrap();
        let mu = |t: &[String]| if t == cands[1].as_slice() { 10 } else { 3 };
        let below = |t: &[String]| mu(t) <= 5;
        for (source, beyond) in [
            (&["*", "<constant>", "neg", "x0"][..], false),
            (&["*", "2", "neg", "x0"], true),
        ] {
            let src = s(source);
            let (got, steps) = traced(|| {
                find_rule_with_lib(
                    ops,
                    &src,
                    src.len(),
                    None,
                    Some(5),
                    &lib,
                    8,
                    8,
                    7,
                    1e-11,
                    1e-12,
                    8,
                    Lane(crate::engine::RuleMode::Strict),
                    Some(&below),
                    None,
                    None,
                )
            });
            if !beyond {
                assert_eq!(got.unwrap(), None, "{source:?}");
            }
            assert_eq!(
                steps.iter().any(|(c, _, _)| c == &cands[1]),
                beyond,
                "{source:?}: {steps:?}"
            );
        }
    }

    /// One candidate's fits: a lane that may not read another's fit makes its own and keeps it, a
    /// lane that may reads the fit kept at the instance, and makes one where none is kept. A
    /// constant-free source's lanes in permissive fit on the same rows and values.
    #[test]
    fn fits_are_read_across_lanes_where_the_inputs_agree() {
        use crate::fit::FitVerdict;
        let made = std::cell::Cell::new(0);
        let fit = |c: f64| {
            made.set(made.get() + 1);
            FitVerdict::Pass(Some(vec![c]))
        };
        let fits = Fits::default();
        assert_eq!(
            fits.at(0, false, || fit(1.5)),
            FitVerdict::Pass(Some(vec![1.5]))
        );
        assert_eq!(
            fits.at(0, true, || fit(9.0)),
            FitVerdict::Pass(Some(vec![1.5]))
        );
        assert_eq!(
            fits.at(1, true, || fit(2.5)),
            FitVerdict::Pass(Some(vec![2.5]))
        );
        assert_eq!(
            fits.at(0, false, || fit(3.5)),
            FitVerdict::Pass(Some(vec![3.5]))
        );
        assert_eq!(made.get(), 3);
        let e = bessel_engine();
        let ops = e.operators_ref();
        let vars = s(&["x0"]);
        let n = 64usize;
        let cols = vec![grid_1var(n).iter().map(|x| x.abs()).collect::<Vec<f64>>()];
        let src = s(&["+", "x0", "1"]);
        let lanes = Lanes::new(
            ops,
            &src,
            &vars,
            &cols,
            n,
            8,
            7,
            Lane(crate::engine::RuleMode::Permissive),
            8,
        )
        .unwrap()
        .unwrap();
        assert_eq!(lanes.shared_fits(), &[true]);
    }

    /// The scan never fits a candidate that brings in a slow operator whose family its source
    /// lacks: it is refused by the policy before any check of its values, and a source holding a
    /// sibling has it judged as any other candidate.
    #[test]
    fn a_slow_operator_without_its_family_is_never_fitted() {
        let cfg = r#"operators:
  "+": {realization: '+', arity: 2, precedence: 1, commutative: true}
  log: {realization: simplipy.operators.log, arity: 1, precedence: 2}
  besselj: {realization: simplipy.operators.besselj, arity: 2, precedence: 2, family: bessel, slow: true}
  besselk: {realization: simplipy.operators.besselk, arity: 2, precedence: 2, family: bessel, slow: true}
"#;
        let e = crate::engine::Engine::from_strs(cfg, "[]").expect("engine builds");
        let ops = e.operators_ref();
        let vars = s(&["x0"]);
        let n = 64usize;
        let xf = grid_1var(n);
        let cand = s(&["besselj", "<constant>", "x0"]);
        let lib = CandidateLibrary::build(ops, std::slice::from_ref(&cand), &[None], &vars, &xf, n)
            .unwrap();
        for (source, refused) in [(&["log", "x0"][..], true), (&["besselk", "0", "x0"], false)] {
            let src = s(source);
            let (_, steps) = traced(|| {
                find_rule_with_lib(
                    ops,
                    &src,
                    4,
                    None,
                    None,
                    &lib,
                    8,
                    8,
                    7,
                    1e-11,
                    1e-12,
                    8,
                    Lane(crate::engine::RuleMode::Strict),
                    None,
                    None,
                    None,
                )
            });
            let verdicts: Vec<&str> = steps
                .iter()
                .filter(|(c, _, _)| c == &cand)
                .map(|s| s.2)
                .collect();
            assert_eq!(
                verdicts == ["slow_operator"],
                refused,
                "{source:?}: {verdicts:?}"
            );
        }
    }

    /// The premise of the shared fits (772f381), on the lanes themselves: at an instance where
    /// permissive's two contexts fit on bit-identical rows and values (`Lanes::shared_fits`), the
    /// fit permissive's own lane made there is the one f64's lane makes alone, and f64's lane gives
    /// every candidate the verdict it gives fitting every constant itself. (A Bessel source holds
    /// the same premise and is left out: a debug build judges `besselj(C, x0)` in about 95 s.)
    #[test]
    fn the_f64_lane_reads_a_shared_fit_as_it_would_make_it() {
        let e = bessel_engine();
        let ops = e.operators_ref();
        let vars = s(&["x0"]);
        let n = 64usize;
        let xf = grid_1var(n);
        let cands: Vec<Vec<String>> = [
            &["<constant>"][..],
            &["*", "<constant>", "x0"],
            &["neg", "x0"],
            &["*", "<constant>", "exp", "x0"],
            &["exp", "*", "<constant>", "x0"],
            &["pow", "<constant>", "x0"],
            &["pow", "x0", "<constant>"],
            &["log", "*", "<constant>", "x0"],
            &["exp", "+", "x0", "<constant>"],
            &["+", "x0", "<constant>"],
        ]
        .iter()
        .map(|c| s(c))
        .collect();
        let lib =
            CandidateLibrary::build(ops, &cands, &vec![None; cands.len()], &vars, &xf, n).unwrap();
        let sources: [&[&str]; 5] = [
            &["*", "<constant>", "exp", "x0"],
            &["exp", "+", "x0", "<constant>"],
            &["exp", "*", "<constant>", "x0"],
            &["log", "*", "<constant>", "x0"],
            &["neg", "*", "<constant>", "x0"],
        ];
        let (retries, rtol, atol, min_inf, seed) = (4usize, 1e-11, 1e-12, 8usize, 7u64);
        let (mut compared, mut read) = (0usize, 0usize);
        for source in sources {
            let src = s(source);
            let Some(lanes) = Lanes::new(
                ops,
                &src,
                &vars,
                &lib.cols,
                n,
                4,
                seed,
                Lane(crate::engine::RuleMode::Permissive),
                min_inf,
            )
            .unwrap() else {
                continue;
            };
            let (Some(own), Some(f64_ctx)) = (lanes.own.as_ref(), lanes.f64_ctx()) else {
                continue;
            };
            let shared = lanes.shared_fits();
            let f64_lane = Lane(crate::engine::RuleMode::Strict);
            for cand in lib.by_len.iter().flatten() {
                // the own lane's fits, as `Lanes::certify` keeps them
                let fits = Fits::default();
                let _ = certify_candidate(
                    own,
                    cand,
                    ops,
                    &vars,
                    retries,
                    rtol,
                    atol,
                    min_inf,
                    seed,
                    lanes.lane,
                    None,
                    Some((&fits, &[][..])),
                );
                // f64's lane fitting every constant itself, its own fits kept apart
                let alone_fits = Fits::default();
                let alone = certify_candidate(
                    f64_ctx,
                    cand,
                    ops,
                    &vars,
                    retries,
                    rtol,
                    atol,
                    min_inf,
                    seed,
                    f64_lane,
                    None,
                    Some((&alone_fits, &[][..])),
                );
                for (inst, made) in fits.0.borrow().iter() {
                    if !shared.get(*inst).copied().unwrap_or(false) {
                        continue;
                    }
                    if let Some((_, own_fit)) =
                        alone_fits.0.borrow().iter().find(|(i, _)| i == inst)
                    {
                        assert_eq!(
                            made, own_fit,
                            "{src:?} / {:?} at instance {inst}",
                            cand.tokens
                        );
                        read += 1;
                    }
                }
                let with = certify_candidate(
                    f64_ctx,
                    cand,
                    ops,
                    &vars,
                    retries,
                    rtol,
                    atol,
                    min_inf,
                    seed,
                    f64_lane,
                    None,
                    Some((&fits, shared)),
                );
                let verdict = |r: &Result<Certified, Refused>| match r {
                    Ok(c) => Ok((c.tokens.clone(), c.resolved)),
                    Err(why) => Err(why.clone()),
                };
                assert_eq!(
                    verdict(&with),
                    verdict(&alone),
                    "{src:?} / {:?}",
                    cand.tokens
                );
                compared += 1;
            }
        }
        eprintln!("shared fits: {compared} verdicts compared, {read} shared fits read");
        assert!(
            compared >= 30 && read >= 5,
            "{compared} verdicts, {read} shared fits"
        );
    }
}
