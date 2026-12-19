//! The boundary between the AC core and the prefix token language.
//!
//! [`from_prefix`] DESUGARS the full legacy grammar -- `-`, `/`, `neg`, `inv`, and the
//! DELETED hyper-operator family `mult{k}`/`div{k}`/`pow{k}`/`pow1_{k}` -- plus every
//! numeric literal form into the core. Legacy tokens are accepted
//! on INPUT ONLY, so old artifacts and corpora stay readable; `pow1_3`/`pow1_5` desugar to
//! `rootn` (the general signed root -- a real odd root differs from the rational power on
//! `x < 0`).
//!
//! [`to_prefix`] serializes into binary chains with literal coefficients and exponents
//! (`* 7 x`, `pow x 3`) and the `rootn` built-in emitted natively; negatives/inverses use
//! `-` / `/` / `neg` / `inv`. No hyper-operator is ever emitted.
//!
//! Exactness at the boundary: numeric tokens parse as DECIMALS into exact rationals (`"0.2"`
//! means one fifth, exactly). EVERY NUMBER IS ONE TOKEN, in both token forms: the codeword the
//! measure prices it at (`mu_rat_exact`, the argmin of the fraction, decimal and reciprocal
//! codewords), so the print follows the cost -- an integer, the decimal where its code is the
//! cheaper (`1/5` is `0.2`, every power of ten), the reciprocal codeword `1/c` (`1/1.01`), else
//! the fraction `p/q` (`1/2`, `4/9`). A product's coefficient is the one literal of its product
//! (`literal_coefficient`). String-level round-trip
//! `to_prefix . from_prefix . to_prefix == to_prefix` holds by construction.

use crate::tokens::{Tok, TokenView};

use super::expr::{
    add, atan2_of, canon, fun, inverts_a_signed_zero, lattice_head, mul, mul_undecided, pow,
    pow_member, pow_spelled, raised_members, signed_zero_product, Cx, Ex, FlipScope, GroundAsk,
    NEG_ZERO,
};
use super::rat::Rat;
use num_bigint::BigInt;
use num_traits::{One, Zero};

/// Parse a prefix token sequence into a canonical AC expression. `None` on malformed input
/// (arity underflow / trailing tokens).
pub fn from_prefix(tokens: &[Tok], cx: &Cx) -> Option<Ex> {
    let e = prefix_read(tokens, cx);
    // the differential gate (feature `sum-rebuild-differential`): the sum chains read binary, against
    #[cfg(feature = "sum-rebuild-differential")]
    if SUM_CHAINS.with(std::cell::Cell::get) {
        SUM_CHAINS.with(|c| c.set(false));
        let binary = prefix_read(tokens, cx);
        SUM_CHAINS.with(|c| c.set(true));
        crate::counters::bump("sum_chain_diff_checked", 1);
        if binary != e {
            crate::counters::bump("sum_chain_diff_mismatch", 1);
            eprintln!(
                "SUM CHAIN DIFFERENTIAL MISMATCH {:?}\n  at once: {e:?}\n  binary: {binary:?}",
                tokens
                    .iter()
                    .map(|&t| cx.view.resolve_owned(t))
                    .collect::<Vec<_>>()
            );
            if cfg!(test) {
                panic!(
                    "sum chain differential mismatch: the reading at once is not the binary one"
                );
            }
        }
    }
    e
}

/// [`from_prefix`]'s reading.
fn prefix_read(tokens: &[Tok], cx: &Cx) -> Option<Ex> {
    // Literals parse in the thread's number domain (`rat::number_domain`): in the f64 domain a
    // literal that is not admissible (subnormal, beyond float64's range) stays a leaf as written.
    // One scope for the whole parse: a product met again is decided once (`FlipScope`).
    let _memo = FlipScope::open();
    let view = cx.view;
    // GROUND FIRST: the fully numeric parts, found on the tokens as written, are valued before
    // any constructor builds them (`Cx::ground_first`).
    let _parts = GroundParts::open(cx.ground_first.map(|_| ground_parts(tokens, view)));
    // THE LITERALS READ AS WRITTEN beside an arbitrary number (`withheld_literals`).
    let _withheld = Withheld::open(cx.recognise_literals.then(|| withheld_literals(tokens, cx)));
    let (e, next) = parse_one(tokens, 0, cx)?;
    if next != tokens.len() {
        return None;
    }
    Some(e)
}

thread_local! {
    /// The maximal fully numeric parts of the sequence `from_prefix` reads: at a part's first
    /// token, the index after its last, 0 elsewhere. Empty where no evaluator reads the parse.
    static GROUND_PARTS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The scope of one parse's ground parts (`GROUND_PARTS`), restoring the enclosing parse's.
struct GroundParts(Vec<u32>);

impl GroundParts {
    fn open(parts: Option<Vec<u32>>) -> GroundParts {
        GroundParts(GROUND_PARTS.with(|g| g.replace(parts.unwrap_or_default())))
    }
}

impl Drop for GroundParts {
    fn drop(&mut self) {
        let prev = std::mem::take(&mut self.0);
        GROUND_PARTS.with(|g| *g.borrow_mut() = prev);
    }
}

thread_local! {
    /// The literals of the sequence `from_prefix` reads that the parse reads as written though
    /// they are on the recognition list (`withheld_literals`): at each index, whether the literal
    /// there is one. Empty where the parse recognises no literal.
    static WITHHELD: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The scope of one parse's withheld literals (`WITHHELD`), restoring the enclosing parse's.
struct Withheld(Vec<bool>);

impl Withheld {
    fn open(withheld: Option<Vec<bool>>) -> Withheld {
        Withheld(WITHHELD.with(|w| w.replace(withheld.unwrap_or_default())))
    }
}

impl Drop for Withheld {
    fn drop(&mut self) {
        let prev = std::mem::take(&mut self.0);
        WITHHELD.with(|w| *w.borrow_mut() = prev);
    }
}

/// Does the parse read the literal at `idx` as written, though it is on the recognition list
/// (`withheld_literals`)?
fn withheld(idx: usize) -> bool {
    WITHHELD.with(|w| w.borrow().get(idx).copied().unwrap_or(false))
}

thread_local! {
    /// Whether the printers write a named fitted constant with its name ([`WriteNames`]).
    static WRITE_NAMES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While the guard lives, the printers write a fitted constant that carries a name
/// (`expr::ConstName`) with its name, as an answer is written; elsewhere every fitted constant
/// prints as `<constant>`, which is what it is to the certificates, the interval layer and the
/// memo keys printed from states (a named constant used once is exactly a `<constant>`).
pub(crate) struct WriteNames(bool);

impl WriteNames {
    pub(crate) fn open() -> WriteNames {
        WriteNames(WRITE_NAMES.with(|w| w.replace(true)))
    }
}

impl Drop for WriteNames {
    fn drop(&mut self) {
        WRITE_NAMES.with(|w| w.set(self.0));
    }
}

/// The token a fitted constant prints as: its name inside [`WriteNames`], else `<constant>`.
fn const_token(n: super::expr::ConstName, view: &TokenView) -> Tok {
    match n.0 {
        Some(t) if WRITE_NAMES.with(|w| w.get()) => t,
        _ => view.intern("<constant>"),
    }
}

/// Is `s` an atom with a value (a number, `np.pi`, `np.e`, an infinity, NaN, the written -0.0)?
fn value_atom(s: &str) -> bool {
    crate::numeric::leaf_value(s).is_some() || crate::utils::is_numeric_string(s)
}

/// The NODES of a token sequence as written: at each node's first token, the index after its last
/// and whether all of its atoms are values (`value_atom`); `(0, false)` at a tagged bag's own
/// section marker and its closer, which are structure. A tagged bag is a node of its children.
/// `None` for an unreadable sequence.
///
/// A bag skips its own section marker, at most once, as the parser reads it (`parse_node`,
/// `parse_members_spelled`): `<sub>` in `<add>`, `<div>` in `<mul>`, none in a lattice bag. Every
/// other token in a bag is a member with its span, a marker of the other kind a leaf (which the
/// parser refuses). `bag_members` steps through a bag by these spans and skips only the bag's own
/// marker: a member left at `(0, false)` would send it back to the sequence's first token and,
/// where that token reads as a bag of the same kind, round again without end (a stack overflow).
fn node_spans(tokens: &[Tok], view: &TokenView) -> Option<Vec<(u32, bool)>> {
    fn walk(
        tokens: &[Tok],
        i: usize,
        view: &TokenView,
        spans: &mut [(u32, bool)],
        depth: usize,
    ) -> Option<usize> {
        if depth > 10_000 {
            return None;
        }
        let t = *tokens.get(i)?;
        let s = view.resolve_owned(t);
        let bag = match s.as_str() {
            "<add>" => Some(("</add>", Some("<sub>"))),
            "<mul>" => Some(("</mul>", Some("<div>"))),
            "<max>" => Some(("</max>", None)),
            "<min>" => Some(("</min>", None)),
            _ => None,
        };
        let (end, ground) = if let Some((c, section)) = bag {
            let (mut at, mut ground, mut sectioned) = (i + 1, true, false);
            loop {
                let nt = *tokens.get(at)?;
                if view.tok_is(nt, c) {
                    break (at + 1, ground);
                }
                if section.is_some_and(|m| view.tok_is(nt, m)) {
                    if sectioned {
                        return None;
                    }
                    sectioned = true;
                    at += 1;
                    continue;
                }
                let next = walk(tokens, at, view, spans, depth + 1)?;
                ground &= spans[at].1;
                at = next;
            }
        } else {
            match view.arity(t).or_else(|| (s == "rootn").then_some(2)) {
                Some(n) => {
                    let (mut at, mut ground) = (i + 1, true);
                    for _ in 0..n {
                        let next = walk(tokens, at, view, spans, depth + 1)?;
                        ground &= spans[at].1;
                        at = next;
                    }
                    (at, ground)
                }
                None => (i + 1, value_atom(&s)),
            }
        };
        spans[i] = (end as u32, ground);
        Some(end)
    }
    let mut spans = vec![(0u32, false); tokens.len()];
    (walk(tokens, 0, view, &mut spans, 0) == Some(tokens.len())).then_some(spans)
}

/// The MAXIMAL FULLY NUMERIC PARTS of a token sequence as written: every composite subtree all
/// of whose atoms are values (`value_atom`), and which no larger such subtree holds. At a part's
/// first token, the index after its last; 0 elsewhere. A tagged bag is a subtree of its
/// children, its section markers structure. An unreadable sequence has no parts.
fn ground_parts(tokens: &[Tok], view: &TokenView) -> Vec<u32> {
    let Some(spans) = node_spans(tokens, view) else {
        return Vec::new();
    };
    // In prefix order a part's first token precedes every token it holds, so the first ground
    // composite met outside a marked part is a maximal one.
    let mut out = vec![0u32; tokens.len()];
    let mut covered = 0usize;
    for (i, &(end, ground)) in spans.iter().enumerate() {
        if i < covered || end == 0 {
            continue;
        }
        if ground && end as usize > i + 1 {
            out[i] = end;
            covered = end as usize;
        }
    }
    out
}

/// The ground evaluator's verdict on the maximal fully numeric part starting at `idx`, where one
/// does (`ground_parts`): the atom the parse takes in its place, with the index after it, or
/// `None` to build the part as written.
fn ground_part_atom(tokens: &[Tok], idx: usize, cx: &Cx) -> Option<(Ex, usize)> {
    let value = cx.ground_first?;
    let end = ground_part_end(idx)?;
    value(&tokens[idx..end], GroundAsk::Atom).map(|atom| (atom, end))
}

/// The index after the maximal fully numeric part starting at `idx`, where one does
/// (`ground_parts`).
fn ground_part_end(idx: usize) -> Option<usize> {
    let end = GROUND_PARTS.with(|g| g.borrow().get(idx).copied())? as usize;
    (end > idx + 1).then_some(end)
}

thread_local! {
    /// The token index of the member a product spelling's parse reads next (`parse_members`):
    /// a fully numeric part there is a member of the product around it, whose members the
    /// product's own walk decides together (`GroundAsk::Built`'s `false`).
    static PRODUCT_MEMBER_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// THE WHOLE PART'S VALUE, after the constructors built the maximal fully numeric part spelled
/// at `tokens[idx..at]` as `built`: the expression the ground evaluator writes in its place
/// (`GroundAsk::Built`), or `None` to keep what was built. `alone`: no product spelling around
/// the part reads its members.
fn ground_part_built(
    tokens: &[Tok],
    idx: usize,
    at: usize,
    built: &Ex,
    alone: bool,
    cx: &Cx,
) -> Option<Ex> {
    let value = cx.ground_first?;
    if ground_part_end(idx)? != at {
        return None;
    }
    value(&tokens[idx..at], GroundAsk::Built(built, alone))
}

/// THE RECOGNITION LIST AT THE INPUT: a decimal literal that float64 reads as exactly the double
/// of a short symbolic number (`ground::recognise`: k*pi/m, k*e/m, k/m, log 2, log 3, log 10,
/// sqrt 2, sqrt 3, sqrt 5) is read as that number, its sign outside it:
/// `3.141592653589793` is pi, `0.3333333333333333` is 1/3, `-1.4142135623730951` is
/// -sqrt(2). Both modes: strict reads the same double, so the step is float64's identity, and
/// permissive moves by less than a unit in the last place (float resolution). A literal that
/// already spells its entry's value (`0.5`) is no recognition; a fraction token (`1/3`) is exact
/// and stays. The walk's parse reads a literal so only where the number it is part of holds no
/// arbitrary number ([`withheld_literals`]).
fn recognised_literal(s: &str, cx: &Cx) -> Option<Ex> {
    if !crate::utils::looks_numeric(s) || s.contains('/') {
        return None;
    }
    let d = crate::numeric::leaf_value(s)?;
    recognised_double(d, cx)
}

/// A NAMED CONSTANT MEANS NOTHING BESIDE AN ARBITRARY NUMBER: the walk's parse reads a literal on
/// the recognition list ([`recognised_literal`]) as its entry only where the number it is part of
/// holds no arbitrary number, a literal that is neither on the list nor an exact number
/// (`expr::exact_constant`: an integer or a small fraction, `2`, `0.5`, `1.7`, `4/3`, or an
/// integer of at most 10^6 times a power of ten, `0.0001`, `2.0e-7`, `3.71649`). An
/// arbitrary number and a named constant make one arbitrary number, and there the literal is read
/// as written: `0.638550856814101*3.141592653589793*x1` is `2.006066680710647*x1` in `permissive`
/// and float64's product `2.0060666807106475*x1` in `strict`, as the input reads, while
/// `2*3.141592653589793*x1` is `2*pi*x1` and `0.638550856814101*x1 + 3.141592653589793` is
/// `0.638550856814101*x1 + pi`.
///
/// The number a literal is part of is the one exact arithmetic makes of the rational members of
/// the product, or the sum, it is a member of ([`rational_nodes`]: literals, and sums, products,
/// quotients and integer powers of them), in every mode: a product's members as its parse reads
/// them ([`parse_members`]: through the products it nests, its divisors and `neg`), a sum's
/// through the sums it nests (`3.141592653589793*x1*0.638550856814101`,
/// `x1 + 0.638550856814101 + 3.141592653589793`, `0.638550856814101*3.141592653589793^2*x1`).
/// A root or a function of a literal is no rational member, and no mode makes one number of it and
/// an arbitrary member, so a literal in it keeps its name:
/// `0.638550856814101*x1/sqrt(3.141592653589793)` is `0.638550856814101*x1/pi^(1/2)`. The
/// decision is the product's or the sum's, whatever its bracketing. A constant written as a name
/// (`pi`) is no literal. At each index of `tokens`, whether the literal there is read as written;
/// empty where the sequence is unreadable.
fn withheld_literals(tokens: &[Tok], cx: &Cx) -> Vec<bool> {
    #[derive(Clone, Copy, PartialEq)]
    enum Literal {
        No,
        Named,
        Exact,
        Arbitrary,
    }
    let view = cx.view;
    let Some(spans) = node_spans(tokens, view) else {
        return Vec::new();
    };
    let class: Vec<Literal> = tokens
        .iter()
        .map(|&t| {
            if view.arity(t).is_some() || !view.with_str(t, crate::utils::looks_numeric) {
                return Literal::No;
            }
            let s = view.resolve_owned(t);
            if recognised_literal(&s, cx).is_some() {
                Literal::Named
            } else if literal_value(&s).is_some_and(|r| super::expr::exact_constant(&r)) {
                Literal::Exact
            } else {
                Literal::Arbitrary
            }
        })
        .collect();
    let mut out = vec![false; tokens.len()];
    // one number, the token spans of its parts: its named literals are read as written where it
    // holds an arbitrary one
    let mut number = |parts: &[(usize, usize)]| {
        let holds = |k: Literal| parts.iter().any(|&(a, b)| class[a..b].contains(&k));
        if holds(Literal::Named) && holds(Literal::Arbitrary) {
            for &(a, b) in parts {
                for (o, c) in out[a..b].iter_mut().zip(&class[a..b]) {
                    *o |= *c == Literal::Named;
                }
            }
        }
    };
    let rational = rational_nodes(tokens, view, &spans);
    let mut inner = vec![false; tokens.len()];
    let mut members = Vec::new();
    for i in 0..tokens.len() {
        if inner[i] || spans[i].0 == 0 {
            continue;
        }
        let Some(bag) = bag_at(tokens, i, view, &spans) else {
            continue;
        };
        members.clear();
        bag_members(tokens, i, bag, view, &spans, &mut inner, &mut members);
        let exact: Vec<(usize, usize)> = members
            .iter()
            .filter(|&&m| rational[m])
            .map(|&m| (m, spans[m].0 as usize))
            .collect();
        number(&exact);
    }
    out
}

/// The RATIONAL nodes of a token sequence ([`node_spans`]): a numeric literal, and a sum, a
/// difference, a product, a quotient, a negation or an inverse of rational nodes, or a rational
/// node raised to an integer literal, which exact arithmetic makes one number of in every mode.
fn rational_nodes(tokens: &[Tok], view: &TokenView, spans: &[(u32, bool)]) -> Vec<bool> {
    let mut out = vec![false; tokens.len()];
    // in reverse prefix order every operand is decided before its node
    for i in (0..tokens.len()).rev() {
        if spans[i].0 == 0 {
            continue;
        }
        let t = tokens[i];
        let s = view.resolve_owned(t);
        let first = i + 1;
        out[i] = match (s.as_str(), view.arity(t)) {
            ("<mul>" | "<add>", None) => {
                let closer = if s == "<mul>" { "</mul>" } else { "</add>" };
                let (mut at, mut all) = (first, true);
                while at < tokens.len() && !view.tok_is(tokens[at], closer) {
                    if view.tok_is(tokens[at], "<div>") || view.tok_is(tokens[at], "<sub>") {
                        at += 1;
                    } else {
                        all &= out[at];
                        at = spans[at].0 as usize;
                    }
                }
                all
            }
            (_, None) => crate::utils::looks_numeric(&s),
            ("*" | "/" | "+" | "-", Some(2)) => out[first] && out[spans[first].0 as usize],
            ("neg" | "inv", Some(1)) => out[first],
            ("pow", Some(2)) => {
                let k = spans[first].0 as usize;
                out[first]
                    && k + 1 == spans[k].0 as usize
                    && literal_value(&view.resolve_owned(tokens[k])).is_some_and(|k| k.is_integer())
            }
            _ => false,
        };
    }
    out
}

/// The two bags whose members [`withheld_literals`] reads together.
#[derive(Clone, Copy, PartialEq)]
enum Bag {
    Product,
    Sum,
}

/// The bag spelled at `i`: a product spelling ([`product_head`]), `inv P` or `pow P k` (`k` a
/// negative integer literal) over one (`product_power`), or a sum (a binary `+` or `-`, a tagged
/// `<add>` bag); else `None`.
fn bag_at(tokens: &[Tok], i: usize, view: &TokenView, spans: &[(u32, bool)]) -> Option<Bag> {
    let t = tokens[i];
    let s = view.resolve_owned(t);
    let arity = view.arity(t);
    if product_head(&s, arity) {
        return Some(Bag::Product);
    }
    if s == "<add>" || (arity == Some(2) && (s == "+" || s == "-")) {
        return Some(Bag::Sum);
    }
    let base = i + 1;
    let powered = match (s.as_str(), arity) {
        ("inv", Some(1)) => true,
        ("pow", Some(2)) => {
            let k = spans[base].0 as usize;
            k + 1 == spans[k].0 as usize
                && literal_value(&view.resolve_owned(tokens[k]))
                    .is_some_and(|k| k.is_integer() && k.is_negative())
        }
        _ => false,
    };
    (powered && product_head(&view.resolve_owned(tokens[base]), view.arity(tokens[base])))
        .then_some(Bag::Product)
}

/// The members of the bag `bag` spelled at `i` (node indices), pushed to `out`: a member that
/// spells a bag of the same kind gives its own members, and is marked in `inner`.
fn bag_members(
    tokens: &[Tok],
    i: usize,
    bag: Bag,
    view: &TokenView,
    spans: &[(u32, bool)],
    inner: &mut [bool],
    out: &mut Vec<usize>,
) {
    inner[i] = true;
    let member = |j: usize, inner: &mut [bool], out: &mut Vec<usize>| {
        if bag_at(tokens, j, view, spans) == Some(bag) {
            bag_members(tokens, j, bag, view, spans, inner, out);
        } else {
            out.push(j);
        }
    };
    let t = tokens[i];
    let s = view.resolve_owned(t);
    let mut at = i + 1;
    match s.as_str() {
        "<mul>" | "<add>" => {
            let (closer, section) = if s == "<mul>" {
                ("</mul>", "<div>")
            } else {
                ("</add>", "<sub>")
            };
            while at < tokens.len() && !view.tok_is(tokens[at], closer) {
                if !view.tok_is(tokens[at], section) {
                    member(at, inner, out);
                    at = spans[at].0 as usize;
                } else {
                    at += 1;
                }
            }
        }
        // `neg a`, and the product of `inv P` and `pow P k`
        "neg" | "inv" | "pow" => member(at, inner, out),
        _ => {
            member(at, inner, out);
            member(spans[at].0 as usize, inner, out);
        }
    }
}

/// The exact number a numeric literal token spells (a decimal or a fraction, parenthesized or
/// not) in the thread's number domain; `None` where it spells none there.
fn literal_value(s: &str) -> Option<Rat> {
    let s = s
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    Rat::parse_decimal(s).or_else(|| fraction_literal(s))
}

/// The list's entry float64 gives exactly the double `d`, checked by evaluation: the entry is
/// built, spelled as the answer writes it ([`to_prefix`], every literal one token), and float64's
/// value of that spelling must be `d` bit for bit (`ground::spelled_double`); else `None`.
pub(crate) fn recognised_double(d: f64, cx: &Cx) -> Option<Ex> {
    let (entry, negative) = crate::ground::recognise(d)?;
    let e = recognised_number(entry, negative, cx)?;
    let bare = Cx::bare(cx.view);
    let toks: Vec<String> = to_prefix(&e, &bare)
        .iter()
        .map(|t| cx.view.resolve_owned(*t))
        .collect();
    let y = crate::ground::spelled_double(&toks)?;
    (y.to_bits() == d.to_bits()).then_some(e)
}

/// The expression of a recognised number, built by the constructors: `k*pi/m` and `k*e/m` a
/// product of the fraction and the constant, `k/m` the number, `log(n)` the call (where the
/// configuration declares `log`), `sqrt(n)` the power `n^(1/2)`. `negative` puts -1 outside it.
pub(crate) fn recognised_number(
    entry: crate::ground::Entry,
    negative: bool,
    cx: &Cx,
) -> Option<Ex> {
    use crate::ground::Entry;
    let q = |k: i64, m: i64| Rat::new(i128::from(k), i128::from(m));
    let e = match entry {
        Entry::Pi(k, m) => mul(vec![Ex::Num(q(k, m)?), Ex::Pi], cx),
        Entry::E(k, m) => mul(vec![Ex::Num(q(k, m)?), Ex::E], cx),
        Entry::Fraction(k, m) => Ex::Num(q(k, m)?),
        Entry::Log(n) => {
            let log = cx.view.intern("log");
            if cx.view.arity(log) != Some(1) {
                return None;
            }
            fun(log, vec![Ex::int(i128::from(n))], cx)
        }
        Entry::Sqrt(n) => pow(Ex::int(i128::from(n)), Ex::Num(q(1, 2)?), cx),
    };
    Some(if negative {
        mul(vec![Ex::Num(Rat::NEG_ONE), e], cx)
    } else {
        e
    })
}

/// One node of the sequence, from `idx`, with the index after it. A part written with a variable
/// that the constructors build fully numeric (`atanh(x1/x1)` is `atanh(1)`: the quotient
/// cancels) is read by the ground evaluator as a written part is (`ground_part_atom`), from its
/// print, so the parse is the state its print reads back to (`atanh(1)` is `inf` in `f64`). A
/// part written fully numeric is read as written, whole: the built part stands where the ground
/// evaluator reads it as the part, else the value it admits for the whole part
/// (`ground_part_built`).
fn parse_one(tokens: &[Tok], idx: usize, cx: &Cx) -> Option<(Ex, usize)> {
    let member = PRODUCT_MEMBER_AT.with(|m| m.replace(usize::MAX)) == idx;
    let (e, at) = parse_node(tokens, idx, cx)?;
    Some((read_as_part(tokens, idx, at, e, member, cx), at))
}

/// The node spelled at `tokens[idx..at]`, built as `e`, as the ground evaluator reads it
/// ([`parse_one`]): a maximal fully numeric part its whole value where the evaluator writes one
/// (`ground_part_built`; `member`: a product spelling around it reads its members), a part written
/// with a variable that the constructors built fully numeric the atom the evaluator reads from its
/// print, else `e`.
fn read_as_part(tokens: &[Tok], idx: usize, at: usize, e: Ex, member: bool, cx: &Cx) -> Ex {
    let Some(value) = cx.ground_first else {
        return e;
    };
    if let Some(whole) = ground_part_built(tokens, idx, at, &e, !member, cx) {
        return whole;
    }
    let view = cx.view;
    let built_ground = matches!(e, Ex::Add(_) | Ex::Mul(_) | Ex::Fun(..) | Ex::Pow(..))
        && !e.has_measure_space(view)
        && !e.contains_wildcard(view);
    let written_ground = || {
        tokens[idx..at].iter().all(|&t| {
            view.arity(t).is_some()
                || view.with_str(t, |s| {
                    crate::forms::TAG_TOKENS.contains(&s) || value_atom(s)
                })
        })
    };
    if built_ground && !written_ground() {
        if let Some(atom) = value(&to_prefix(&e, &Cx::bare(view)), GroundAsk::Atom) {
            return atom;
        }
    }
    e
}

thread_local! {
    /// Does the reader build a sum chain from all its addends at once (`parse_sum`)? Off only for
    /// the differential gate's second reading (feature `sum-rebuild-differential`).
    static SUM_CHAINS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// A SUM CHAIN's shape (`parse_sum`): an addend (its index), or a binary `+` or `-` node of the
/// chain with the span it is written over (a `-` node's subtrahend is one addend, negated).
enum Chain {
    Addend(usize),
    Plus(Box<Chain>, Box<Chain>, usize, usize),
    Minus(Box<Chain>, usize, usize, usize),
}

/// A SUM SPELLED AS A CHAIN of binary `+` and `-`: `+ a + b + c d` is read from its addends
/// `a, b, c, d` at once, as a product spelling is (`parse_members`), where nothing makes the chain's
/// bracketing matter: the addends stay apart (`expr::addends_apart`: no two of their terms can meet
/// in a sum of some of them, so each sum the binary reading builds keeps a variable, is valued by
/// no evaluator and is spread again by the next), and `add` makes its decisions once, on the whole
/// bag, either way. Each addend is read as a node of its own (`parse_one`), a `-` node's subtrahend
/// negated as the binary reading negates it, and a maximal fully numeric part is one addend, read
/// as written. Elsewhere the chain is built binary from the addends it read, every inner node
/// read as a part (`read_as_part`), as the node-by-node reading builds it. The binary reading of a
/// long chain re-collected the whole sum at every node: quadratic in its addends.
fn parse_sum(tokens: &[Tok], idx: usize, cx: &Cx) -> Option<(Ex, usize)> {
    let mut addends: Vec<Ex> = Vec::new();
    let (shape, at) = sum_chain(tokens, idx, true, cx, &mut addends)?;
    if SUM_CHAINS.with(std::cell::Cell::get)
        && !crate::speedup_off!("sumchain")
        && super::expr::addends_apart(&addends, cx)
    {
        crate::count!("sum_chains_at_once", 1);
        return Some((add(addends, cx), at));
    }
    crate::count!("sum_chains_binary", 1);
    let mut addends: Vec<Option<Ex>> = addends.into_iter().map(Some).collect();
    Some((chain_built(shape, true, tokens, cx, &mut addends), at))
}

/// The chain node at `idx` (`parse_sum`): its addends pushed to `out`, its shape, and the index
/// after it. A binary `+` or `-` is a node of the chain where it is the chain's `root` or no
/// maximal fully numeric part starts there.
fn sum_chain(
    tokens: &[Tok],
    idx: usize,
    root: bool,
    cx: &Cx,
    out: &mut Vec<Ex>,
) -> Option<(Chain, usize)> {
    let view = cx.view;
    let t = *tokens.get(idx)?;
    let node = view.arity(t) == Some(2)
        && (view.tok_is(t, "+") || view.tok_is(t, "-"))
        && (root || ground_part_end(idx).is_none());
    if !node {
        let (e, at) = parse_one(tokens, idx, cx)?;
        out.push(e);
        return Some((Chain::Addend(out.len() - 1), at));
    }
    let (left, at) = sum_chain(tokens, idx + 1, false, cx, out)?;
    if view.tok_is(t, "+") {
        let (right, at) = sum_chain(tokens, at, false, cx, out)?;
        Some((Chain::Plus(Box::new(left), Box::new(right), idx, at), at))
    } else {
        let (b, at) = parse_one(tokens, at, cx)?;
        out.push(negated(b, cx));
        Some((Chain::Minus(Box::new(left), out.len() - 1, idx, at), at))
    }
}

/// A chain built binary from its addends, node by node, as `desugar` builds `+` and `-`; an inner
/// node read as a part ([`read_as_part`]), as [`parse_one`] reads it.
fn chain_built(c: Chain, root: bool, tokens: &[Tok], cx: &Cx, addends: &mut [Option<Ex>]) -> Ex {
    let (pair, idx, at) = match c {
        Chain::Addend(k) => return addends[k].take().expect("an addend read once"),
        Chain::Plus(l, r, idx, at) => {
            let a = chain_built(*l, false, tokens, cx, addends);
            let b = chain_built(*r, false, tokens, cx, addends);
            (vec![a, b], idx, at)
        }
        Chain::Minus(l, k, idx, at) => {
            let a = chain_built(*l, false, tokens, cx, addends);
            let b = addends[k].take().expect("an addend read once");
            (vec![a, b], idx, at)
        }
    };
    let e = add(pair, cx);
    if root {
        e
    } else {
        read_as_part(tokens, idx, at, e, false, cx)
    }
}

fn parse_node(tokens: &[Tok], idx: usize, cx: &Cx) -> Option<(Ex, usize)> {
    if let Some(found) = ground_part_atom(tokens, idx, cx) {
        return Some(found);
    }
    let view = cx.view;
    let t = *tokens.get(idx)?;
    let s = view.resolve_owned(t);
    // A PRODUCT is built once, from all of its members (`parse_members`): the smaller products
    // a spelling nests (`* a * b c`, `neg`, a `/` numerator, a `<mul>` bag inside another)
    // are not built on their own, so what `mul()` collects and decides cannot depend on the
    // bracketing.
    if product_head(&s, view.arity(t)) {
        let mut members = Vec::new();
        let at = parse_members_spelled(tokens, idx, cx, &mut members)?;
        // A written product of numbers that is zero takes float64's sign in `f64` (`-1*0`).
        if let Some(zero) = signed_zero_product(&members, cx) {
            return Some((zero, at));
        }
        return Some((mul(members, cx), at));
    }
    if let Some((members, at)) = product_power(tokens, idx, cx) {
        return Some((mul(members, cx), at));
    }
    // The TAGGED bags of the strict prefix form: `<add> ... </add>` / `<mul> ... </mul>`.
    // Children are read until the matching closer; a bag needs >= 2 children and a closer
    // (anything else is malformed and fails the parse). The two languages share one parser:
    // tag tokens are not operators of any config, so there is no ambiguity.
    if s == "<add>" {
        let mut parts = Vec::new();
        let mut inverted = false; // past the <sub> INVERSE SECTION marker?
        let mut at = idx + 1;
        loop {
            let nt = *tokens.get(at)?;
            let ns = view.resolve_owned(nt);
            if ns == "</add>" {
                at += 1;
                break;
            }
            if ns == "<sub>" {
                if inverted {
                    return None; // at most one inverse section per bag
                }
                inverted = true;
                at += 1;
                continue;
            }
            let (p, next) = parse_one(tokens, at, cx)?;
            // The inverse section applies the bag's group inverse to each of its members.
            let p = if inverted { negated(p, cx) } else { p };
            parts.push(p);
            at = next;
        }
        // An empty positive part is allowed (`<add> <sub> x y </add>` = -x - y); the result
        // still needs at least 2 raw members.
        if parts.len() < 2 {
            return None;
        }
        return Some((add(parts, cx), at));
    }
    // The LATTICE bags `<max> ... </max>` / `<min> ... </min>` (`expr::lattice`), read where the
    // config declares the head as a binary operator: two members or more and the closer, no
    // section.
    if let Some(head) = lattice_opener(&s) {
        let op = view.intern(head);
        if view.arity(op) != Some(2) {
            return None;
        }
        let closer = if head == "max" { "</max>" } else { "</min>" };
        let mut members = Vec::new();
        let mut at = idx + 1;
        loop {
            let nt = *tokens.get(at)?;
            if view.tok_is(nt, closer) {
                at += 1;
                break;
            }
            let (m, next) = parse_one(tokens, at, cx)?;
            members.push(m);
            at = next;
        }
        if members.len() < 2 {
            return None;
        }
        return Some((fun(op, members, cx), at));
    }
    if matches!(
        s.as_str(),
        "</add>" | "</mul>" | "<sub>" | "<div>" | "</max>" | "</min>"
    ) {
        return None; // a closer or section marker with no enclosing bag
    }
    // The general signed root `rootn x n` (IEEE 754's rootn): binary, config-independent
    // (like the tags, it belongs to the AC language, not the operator config).
    if s == "rootn" {
        let (base, at) = parse_one(tokens, idx + 1, cx)?;
        let (index, at) = parse_one(tokens, at, cx)?;
        return Some((fun(t, vec![base, index], cx), at));
    }
    // `atan2` READS THE SIGN OF A ZERO in its first argument (`atan2(-0, -1) = -pi`) and is odd
    // in it bit for bit in float64: a negative coefficient of that argument leaves the call
    // (`atan2(-S, x) = -atan2(S, x)`) before a product decides its members, so a sum that
    // vanishes on a region keeps the orientation it was written in, as under an inverse
    // (`inverts_a_signed_zero`). Not in `permissive`, whose one zero gives `atan2(0, -1) = pi`.
    if s == "atan2" && view.arity(t) == Some(2) && cx.ieee_zeros() {
        let mut ym = Vec::new();
        let at = parse_members(tokens, idx + 1, cx, &mut ym)?;
        let mut xm = Vec::new();
        let at = parse_members(tokens, at, cx, &mut xm)?;
        return Some((atan2_of(t, ym, xm, cx), at));
    }
    // A SUM CHAIN of binary `+` and `-` is read from all its addends (`parse_sum`).
    if view.arity(t) == Some(2) && (s == "+" || s == "-") {
        return parse_sum(tokens, idx, cx);
    }
    let arity = view.arity(t);
    match arity {
        // In `f64` a spelling of zero that float64 reads as -0 (`-0.0`, not the integer `-0`) is
        // the written negative zero, a leaf (`NEG_ZERO`): a number has one zero, and float64
        // reads the sign wherever a zero is inverted. (A nonzero literal that underflows to -0
        // stays the leaf it is written as.)
        None if cx.f64_semantics()
            && crate::utils::looks_numeric(&s)
            && crate::numeric::leaf_value(&s).is_some_and(|v| v == 0.0 && v.is_sign_negative())
            && Rat::parse_decimal(&s).is_some_and(|r| r.is_zero()) =>
        {
            let leaf = if s == NEG_ZERO {
                t
            } else {
                view.intern(NEG_ZERO)
            };
            Some((Ex::Leaf(leaf), idx + 1))
        }
        // the simplify walk's parse reads a literal on the recognition list as its entry
        // (`Cx::recognise_literals`) where no arbitrary number is beside it in its product
        // (`withheld_literals`); a conversion and `complexity`'s reading keep every literal as
        // written
        None => Some((
            (cx.recognise_literals && !withheld(idx))
                .then(|| recognised_literal(&s, cx))
                .flatten()
                .unwrap_or_else(|| parse_leaf_token(t, &s, view)),
            idx + 1,
        )),
        Some(n) => {
            let mut args = Vec::with_capacity(n as usize);
            let mut at = idx + 1;
            for _ in 0..n {
                let (a, next) = parse_one(tokens, at, cx)?;
                args.push(a);
                at = next;
            }
            Some((desugar(&s, t, args, cx), at))
        }
    }
}

/// The lattice head a tagged lattice bag opens (`<max>` opens `max`), if `s` opens one.
fn lattice_opener(s: &str) -> Option<&'static str> {
    match s {
        "<max>" => Some("max"),
        "<min>" => Some("min"),
        _ => None,
    }
}

/// Does this token head a product spelling: a `<mul>` bag, or the binary `*`, the binary `/` or
/// the unary `neg` of the explicit notation?
fn product_head(s: &str, arity: Option<u8>) -> bool {
    s == "<mul>"
        || matches!(
            (s, arity),
            ("*", Some(2)) | ("/", Some(2)) | ("neg", Some(1))
        )
}

/// Push the members of the product spelled at `idx` to `out` and return the index after it. A
/// member that is itself a product spelling contributes its own members: `* a * b c` and
/// `* * a b c` both give `a, b, c`, `neg a` gives `-1` and the members of `a`, `/ a b` the
/// members of `a` and `b^-1`, and a `<mul>` bag the members of its children and the inverse of
/// each divisor; a literal over a literal, in either notation, is one number. A divisor that is
/// itself a product (and `inv` or a negative integer power of one) gives its members' inverses
/// where `pow` would distribute the inverse (`powered_members`), else it is one member, built on
/// its own. Every other spelling is one member. A `<mul>` bag needs its closer and two children,
/// or one in its inverse section (`<mul> <div> x </mul>` is `1/x`).
///
/// A maximal fully numeric part spelled here is a member, or the members, of the product around
/// it: what it contributes stands where the ground evaluator reads it as the part, else the
/// value the evaluator admits for the part, as one member (`ground_part_built`).
fn parse_members(tokens: &[Tok], idx: usize, cx: &Cx, out: &mut Vec<Ex>) -> Option<usize> {
    if let Some((atom, at)) = ground_part_atom(tokens, idx, cx) {
        out.push(atom);
        return Some(at);
    }
    let view = cx.view;
    let t = *tokens.get(idx)?;
    let s = view.resolve_owned(t);
    if !product_head(&s, view.arity(t)) {
        let before = out.len();
        if let Some((members, at)) = product_power(tokens, idx, cx) {
            out.extend(members);
            contributed_part(tokens, idx, at, before, cx, out);
            return Some(at);
        }
        PRODUCT_MEMBER_AT.with(|m| m.set(idx));
        let (e, at) = parse_one(tokens, idx, cx)?;
        out.push(e);
        return Some(at);
    }
    let before = out.len();
    let at = parse_members_spelled(tokens, idx, cx, out)?;
    contributed_part(tokens, idx, at, before, cx, out);
    Some(at)
}

/// The members `out[before..]` a maximal fully numeric part spelled at `tokens[idx..at]`
/// contributed to the product around it, replaced by the one value the ground evaluator admits
/// for the part where they do not stand for it (`ground_part_built`).
fn contributed_part(
    tokens: &[Tok],
    idx: usize,
    at: usize,
    before: usize,
    cx: &Cx,
    out: &mut Vec<Ex>,
) {
    if cx.ground_first.is_none() || out.len() <= before || ground_part_end(idx) != Some(at) {
        return;
    }
    let built = match &out[before..] {
        [one] => one.clone(),
        many => Ex::Mul(many.to_vec()),
    };
    if let Some(whole) = ground_part_built(tokens, idx, at, &built, false, cx) {
        out.truncate(before);
        out.push(whole);
    }
}

/// [`parse_members`] for a product spelling (`*`, `/`, `neg`, a `<mul>` bag) at `idx`.
fn parse_members_spelled(tokens: &[Tok], idx: usize, cx: &Cx, out: &mut Vec<Ex>) -> Option<usize> {
    let view = cx.view;
    let t = *tokens.get(idx)?;
    let s = view.resolve_owned(t);
    match s.as_str() {
        "*" => {
            let at = parse_members(tokens, idx + 1, cx, out)?;
            parse_members(tokens, at, cx, out)
        }
        "neg" => {
            out.push(Ex::Num(Rat::NEG_ONE));
            parse_members(tokens, idx + 1, cx, out)
        }
        "/" => {
            let mut num = Vec::new();
            let at = parse_members(tokens, idx + 1, cx, &mut num)?;
            let (mut den, at) = divisor_members(tokens, at, cx)?;
            // A literal over a literal is the spelling of one number (`/ p q`), and stays one
            // member of the coefficient's partition -- but for a zero over a literal in the
            // float64 modes, which is the signed zero of the divisor's sign (`0/(-2)` is -0), so
            // its members stay apart for an inverse to read (`zero_over_literal`).
            match (num.as_slice(), den.as_slice()) {
                ([Ex::Num(n)], [Ex::Num(_)]) if !zero_over_literal(n, cx) => {
                    let (p, q) = (num.remove(0), den.remove(0));
                    out.push(
                        literal_quotient(&p, &q).unwrap_or_else(|| desugar("/", t, vec![p, q], cx)),
                    )
                }
                _ => {
                    out.extend(num);
                    out.extend(powered_members(den, &Rat::NEG_ONE, cx));
                }
            }
            Some(at)
        }
        _ => {
            let mut at = idx + 1;
            let mut children = 0usize;
            let mut numerator = 0usize; // the children before the <div> marker
            let mut inverted = false; // past the <div> INVERSE SECTION marker?
            let (mut num, mut den) = (Vec::new(), Vec::new());
            loop {
                let nt = *tokens.get(at)?;
                let ns = view.resolve_owned(nt);
                if ns == "</mul>" {
                    at += 1;
                    break;
                }
                if ns == "<div>" {
                    if inverted {
                        return None; // at most one inverse section per bag
                    }
                    inverted = true;
                    at += 1;
                    continue;
                }
                children += 1;
                at = if inverted {
                    let (d, next) = divisor_members(tokens, at, cx)?;
                    den.push(d);
                    next
                } else {
                    numerator += 1;
                    parse_members(tokens, at, cx, &mut num)?
                };
            }
            // A literal over a literal is the tagged spelling of one number, as `/ p q` is the
            // explicit one, and stays one member of the coefficient's partition (but a zero
            // over a literal in the float64 modes, `zero_over_literal`).
            match (num.as_slice(), den.as_slice()) {
                ([Ex::Num(n)], [d])
                    if matches!(d.as_slice(), [Ex::Num(_)]) && !zero_over_literal(n, cx) =>
                {
                    let (p, q) = (num.remove(0), den.remove(0).remove(0));
                    out.push(
                        literal_quotient(&p, &q)
                            .unwrap_or_else(|| mul(vec![p, pow(q, Ex::Num(Rat::NEG_ONE), cx)], cx)),
                    );
                }
                _ => {
                    if let ([], [d]) = (num.as_slice(), den.as_slice()) {
                        if let [c] = d.as_slice() {
                            literal_reciprocal(c);
                        }
                    }
                    out.extend(num);
                    for d in den {
                        out.extend(powered_members(d, &Rat::NEG_ONE, cx));
                    }
                }
            }
            // An empty numerator is allowed (`<mul> <div> x y </mul>` = 1/(x*y)); the bag needs
            // two children, or one in its inverse section: `<mul> <div> x </mul>` is 1/x, the
            // reciprocal's one spelling without a literal (`<mul> x </mul>` is no spelling).
            (children >= 2 || (children == 1 && numerator == 0)).then_some(at)
        }
    }
}

/// A LITERAL OVER A LITERAL, the spelling of one number: its exact value (`p/q`), the same number
/// however it is spelled -- one fraction token, `/ p q`, or a tagged `<mul> p <div> q </mul>`.
/// `None` where the divisor is zero or the quotient leaves the number domain.
fn literal_quotient(p: &Ex, q: &Ex) -> Option<Ex> {
    let (Ex::Num(p), Ex::Num(q)) = (p, q) else {
        return None;
    };
    let r = p.checked_mul(&q.checked_inv()?)?;
    // pure where both are (`expr::record_pure`)
    super::expr::record_pure(&[p.clone(), q.clone()], &r);
    // float64 reads the spelling at its quotient of the two literals' doubles
    super::expr::record_written_reading(&r, p.to_f64_nearest() / q.to_f64_nearest());
    Some(Ex::Num(r))
}

/// THE RECIPROCAL OF A LITERAL (`inv c`, `pow c -1`, the tagged `<mul> <div> c </mul>`), a
/// quotient of two literals as `/ 1 c` is ([`literal_quotient`]): float64 reads the spelling at its
/// quotient `1/c`.
fn literal_reciprocal(c: &Ex) {
    if let Ex::Num(c) = c {
        if let Some(r) = c.checked_inv() {
            super::expr::record_written_reading(&r, 1.0 / c.to_f64_nearest());
        }
    }
}

/// Is the numerator `n` of a literal fraction a zero the float64 modes read as a signed zero
/// (`Cx::ieee_zeros`)? `0/q` is then +0 or -0 by the sign of `q`, which no exact number holds, so
/// the fraction stays its members, the zero and the divisor's inverse: an inverse that reaches
/// them keeps the sign (`1/(0/(-2))` is -inf), and their product is the zero as before.
fn zero_over_literal(n: &Rat, cx: &Cx) -> bool {
    n.is_zero() && cx.ieee_zeros()
}

/// The members of a divisor spelled at `idx`, as `parse_members` reads every spelling: a
/// product's members, those of a negative integer power of a product (`product_power`), else the
/// one member. A divisor that is a power of a product so gives its raised members, as inside a
/// product spelled around it, and an inverse meets them apart: an exact zero among them keeps
/// the sign they give it.
fn divisor_members(tokens: &[Tok], idx: usize, cx: &Cx) -> Option<(Vec<Ex>, usize)> {
    let mut members = Vec::new();
    let at = parse_members(tokens, idx, cx, &mut members)?;
    Some((members, at))
}

/// `inv P` or `pow P k` (`k` a negative integer literal) over a product spelling `P`: its
/// members, raised as `powered_members` raises them, and the index after it; `pow P e` with any
/// other exponent raises the product `P` as one member. `None` for any other spelling.
fn product_power(tokens: &[Tok], idx: usize, cx: &Cx) -> Option<(Vec<Ex>, usize)> {
    let view = cx.view;
    let t = *tokens.get(idx)?;
    let s = view.resolve_owned(t);
    let inv = s == "inv" && view.arity(t) == Some(1);
    if !(inv || (s == "pow" && view.arity(t) == Some(2))) {
        return None;
    }
    let bt = *tokens.get(idx + 1)?;
    if !product_head(&view.resolve_owned(bt), view.arity(bt)) {
        return None;
    }
    let mut members = Vec::new();
    let at = parse_members(tokens, idx + 1, cx, &mut members)?;
    if inv {
        return Some((powered_members(members, &Rat::NEG_ONE, cx), at));
    }
    let (e, at) = parse_one(tokens, at, cx)?;
    match &e {
        Ex::Num(k) if k.is_integer() && k.is_negative() => {
            let k = k.clone();
            Some((powered_members(members, &k, cx), at))
        }
        _ => Some((vec![pow_spelled(mul(members, cx), e, cx)], at)),
    }
}

/// A product's members raised to a negative integer `k` (a divisor is `k = -1`): where the power
/// distributes over the product (`raised_members`: each member raised, or the bag `pow` folds a
/// negative coefficient into), so the enclosing product decides them with its other members, as
/// it decides the same members spelled one by one, and each keeps its pole; else the product,
/// built without deciding its classes (`mul_undecided`), under the power as one member, whose
/// members the certified `canon` gives the enclosing product where the certificate licenses it
/// (and builds as one product where it does not). A unit negation of one member is that member's
/// negation, built as `neg S` always is.
fn powered_members(members: Vec<Ex>, k: &Rat, cx: &Cx) -> Vec<Ex> {
    // A unit negation of one member (`neg S`) is that member's negation, one member: the
    // printer spells a sum of negative terms so. Not where the member keeps the sign of a zero
    // the power inverts (`inverts_a_signed_zero`): there each member is raised.
    if let [Ex::Num(r), f] | [f, Ex::Num(r)] = members.as_slice() {
        if *r == Rat::NEG_ONE
            && !matches!(f, Ex::Num(_))
            && !(k.is_odd_integer() && inverts_a_signed_zero(&members, cx))
        {
            return vec![pow_member(mul(members, cx), Ex::Num(k.clone()), cx)];
        }
    }
    if members.len() < 2 {
        return members
            .into_iter()
            .map(|f| pow_member(f, Ex::Num(k.clone()), cx))
            .collect();
    }
    match raised_members(members, k, cx) {
        Ok(raised) => raised,
        Err(Ex::Mul(v)) if k.cmp_int(-1) == std::cmp::Ordering::Less => {
            // Held as `(prod f^|k|)^-1`, the form `pow` keeps a refused power in, its product
            // still undecided.
            let m = Ex::Num(k.checked_neg().expect("a negative integer negates"));
            let parts = v
                .into_iter()
                .map(|f| pow_member(f, m.clone(), cx))
                .collect();
            vec![pow_member(mul_undecided(parts, cx), Ex::int(-1), cx)]
        }
        Err(held) => vec![pow_member(held, Ex::Num(k.clone()), cx)],
    }
}

/// Classify a leaf token: exact-decimal numerics, the named literals, `<constant>` and a named
/// constant the call's expression uses once (a free name, `TokenView::is_free_name`: the fitted
/// constant carrying its name), else an opaque leaf (a variable, a named constant used more than
/// once, or a wildcard). Public within the crate: the engine's numeric-fold glue parses
/// evaluator result tokens back through the same classification.
///
/// The laws applied here (`ac::laws::Law`): `parse.signed_literal`, `num.literal_arith`.
pub(crate) fn parse_leaf_token(t: Tok, s: &str, view: &TokenView) -> Ex {
    match s {
        "np.pi" => return Ex::Pi,
        "np.e" => return Ex::E,
        "float(\"inf\")" => return Ex::PosInf,
        "float(\"-inf\")" => return Ex::NegInf,
        "float(\"nan\")" => return Ex::NaN,
        "<constant>" => return Ex::ANON,
        _ => {}
    }
    if view.is_free_name(t) {
        return Ex::Const(super::expr::ConstName(Some(t)));
    }
    if let Some(r) = Rat::parse_decimal(s) {
        super::expr::record_written(&r);
        return Ex::Num(r);
    }
    // The tagged form's exact-fraction leaves: "1/3", "-7/4" (the numeral grammar's
    // fraction arm, `utils::split_fraction`; `1/-3` used to parse here as -1/3), at any size
    // within the number domain (the printers write a big fraction as one token).
    if let Some(r) = fraction_literal(s) {
        super::expr::record_written_reading(&r, r.to_f64_nearest());
        return Ex::Num(r);
    }
    // Parenthesized literal forms: "(-1)", "(-0.5)", "(-1/3)" -- the wrapping composes
    // with BOTH numeric grammars (this branch once knew only
    // decimals, so "(-1/3)" silently became an OPAQUE leaf -- it even sorted as a
    // SYMBOL while "(-1)" and bare "1/3" were numbers).
    if let Some(inner) = s.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
        if let Some(r) = Rat::parse_decimal(inner) {
            super::expr::record_written(&r);
            return Ex::Num(r);
        }
        if let Some(r) = fraction_literal(inner) {
            super::expr::record_written_reading(&r, r.to_f64_nearest());
            return Ex::Num(r);
        }
    }
    // A SIGNED numeric spelling never becomes a leaf -- the sign
    // is STRUCTURE. Beyond-i128 spellings ("-1e309") fall through every exact parse
    // above and used to keep the sign inside the opaque leaf token, while the same
    // value built structurally kept a POSITIVE leaf under a subtracted section: two
    // canonical states, one function, conflated exactly at the infix boundary (the
    // infix renderer fuses a section sign into the literal and parse read it back as
    // a signed leaf -- an extreme-lane fuzz case). The sign splits into an ordinary
    // -1 coefficient (the enclosing constructors normalize it), and the unsigned
    // remainder stays the opaque leaf. Scope: the bare '-' prefix on a
    // grammar-numeric spelling -- reserved spellings ("-inf") are not numeric and
    // stay refused; paren-wrapped signed beyond-i128 user spellings remain verbatim
    // leaves (unmintable by any engine path; they round-trip as themselves).
    if crate::utils::is_numeric_string(s) {
        if let Some(unsigned) = s.strip_prefix('-') {
            return Ex::Mul(vec![Ex::Num(Rat::NEG_ONE), Ex::Leaf(view.intern(unsigned))]);
        }
    }
    Ex::Leaf(t)
}

/// A one-token exact fraction `p/q` as a number: the 128-bit fast path, then the exact reader
/// for bigger components, admitted by the current number domain (`None` beyond it: the token
/// stays a leaf as written).
fn fraction_literal(s: &str) -> Option<Rat> {
    let (p, q) = crate::utils::split_fraction(s)?;
    if let (Ok(p), Ok(q)) = (p.parse::<i128>(), q.parse::<i128>()) {
        return Rat::new(p, q);
    }
    let (p, q) = crate::ac::rat::token_rational(s)?;
    Rat::from_big(p, q)
}

/// The subtrahend `b` of a written difference, negated: float64 subtracts by adding the
/// negation (`a - b` is `a + (-b)` bit for bit), so in `f64` a written zero subtrahend is the zero
/// of the other sign (`signed_zero_product`): `-0.0 - 0` is `-0.0`, and `1/(0*(-2) - 0)` is
/// `-inf`.
fn negated(b: Ex, cx: &Cx) -> Ex {
    let members = vec![Ex::int(-1), b];
    match signed_zero_product(&members, cx) {
        Some(zero) => zero,
        None => mul(members, cx),
    }
}

/// Desugar one LEGACY operator application into the core (input-side compatibility only --
/// the vocabulary itself is deleted): `mult{k} x = k * x`, `div{k} x = (1/k) * x`,
/// `pow{k} x = x^k`, `pow1_2/pow1_4 x = x^(1/2 | 1/4)` (even roots agree with rational
/// powers: NaN on negatives either way), and `pow1_3`/`pow1_5 x = rootn x (3|5)` (the real
/// odd root is a DIFFERENT function from the rational power on `x < 0`, so it desugars to
/// the `rootn` built-in, never to `pow`).
///
/// The laws applied here (`ac::laws::Law`): `parse.sub`, `parse.div`, `parse.neg_inv`.
fn desugar(name: &str, op: Tok, mut args: Vec<Ex>, cx: &Cx) -> Ex {
    match (name, args.len()) {
        ("+", 2) => add(args, cx),
        ("*", 2) => mul(args, cx),
        ("-", 2) => {
            let b = args.pop().unwrap();
            let a = args.pop().unwrap();
            add(vec![a, negated(b, cx)], cx)
        }
        ("/", 2) => {
            let b = args.pop().unwrap();
            let a = args.pop().unwrap();
            let inv_b = pow(b, Ex::int(-1), cx);
            mul(vec![a, inv_b], cx)
        }
        ("neg", 1) => mul(vec![Ex::int(-1), args.pop().unwrap()], cx),
        ("inv", 1) => {
            let b = args.pop().unwrap();
            literal_reciprocal(&b);
            pow(b, Ex::int(-1), cx)
        }
        ("pow", 2) => {
            let e = args.pop().unwrap();
            let b = args.pop().unwrap();
            if matches!(&e, Ex::Num(k) if *k == Rat::NEG_ONE) {
                literal_reciprocal(&b);
            }
            pow_spelled(b, e, cx)
        }
        ("pow1_3", 1) | ("pow1_5", 1) => {
            let k = if name == "pow1_3" { 3 } else { 5 };
            let rootn_tok = cx.view.intern("rootn");
            fun(rootn_tok, vec![args.pop().unwrap(), Ex::int(k)], cx)
        }
        _ => {
            // The legacy hyper-operator family is EXACTLY k in 2..=5: an unbounded
            // prefix match would give `mult7`/`pow9` parser meanings no evaluator has,
            // silently overriding a config's declared realization. A name outside the
            // historical family falls through to the config's own semantics.
            let legacy_k = |rest: &str| -> Option<i128> {
                rest.parse::<i128>().ok().filter(|k| (2..=5).contains(k))
            };
            if let Some(k) = name.strip_prefix("mult").and_then(&legacy_k) {
                if args.len() == 1 {
                    return mul(vec![Ex::int(k), args.pop().unwrap()], cx);
                }
            }
            if let Some(k) = name.strip_prefix("div").and_then(&legacy_k) {
                if args.len() == 1 {
                    if let Some(r) = Rat::new(1, k) {
                        return mul(vec![Ex::Num(r), args.pop().unwrap()], cx);
                    }
                }
            }
            if let Some(k) = name.strip_prefix("pow1_").and_then(&legacy_k) {
                if args.len() == 1 {
                    let rootn_tok = cx.view.intern("rootn");
                    return fun(rootn_tok, vec![args.pop().unwrap(), Ex::int(k)], cx);
                }
            }
            if let Some(k) = name.strip_prefix("pow").and_then(&legacy_k) {
                if args.len() == 1 {
                    return pow(args.pop().unwrap(), Ex::int(k), cx);
                }
            }
            fun(op, args, cx)
        }
    }
}

/// Serialize a canonical AC expression back to prefix tokens -- the EXPLICIT form (literal
/// coefficients, no hyper-operators), every number ONE token denoting its exact value
/// ([`literal_token`]): the spelling every evaluator reads each literal from at its nearest
/// float, rounded once. The ground fold evaluates this spelling, so a literal argument folds as
/// the float nearest to it (`sin(2e29/426738538271436458205631863649)`).
pub fn to_prefix(e: &Ex, cx: &Cx) -> Vec<Tok> {
    let mut out = Vec::new();
    emit(e, cx, &mut out);
    out
}

/// Split an Add bag's terms into (positive-form terms, negated-form absolute terms): a term
/// whose rational coefficient is negative contributes its |coefficient| form to the second
/// list. The serializer renders `pos - n1 - n2 ...` (or `neg (...)` when no positive part).
fn add_sign_split(v: &[Ex], cx: &Cx) -> (Vec<Ex>, Vec<Ex>) {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for t in v {
        match t {
            Ex::Num(r) if r.is_negative() => neg.push(Ex::Num(r.checked_neg().unwrap())),
            Ex::Mul(f) => match f.first() {
                Some(Ex::Num(r)) if r.is_negative() => {
                    let mut rest: Vec<Ex> = f[1..].to_vec();
                    let a = r.checked_neg().unwrap();
                    if !a.is_one() {
                        rest.insert(0, Ex::Num(a));
                    }
                    neg.push(if rest.len() == 1 {
                        rest.pop().unwrap()
                    } else {
                        Ex::Mul(rest)
                    });
                }
                _ => pos.push(t.clone()),
            },
            Ex::NegInf => neg.push(Ex::PosInf),
            _ => pos.push(t.clone()),
        }
    }
    let _ = cx;
    (pos, neg)
}

/// THE RECIPROCAL CODEWORD'S PRINT: a coefficient whose price is the reciprocal codeword
/// (`expr::reciprocal_spelling_wins`: the reciprocal `c` of the value is a terminating decimal,
/// the value's denominator passes the recognition list's bound, and `1/c` is the cheapest
/// codeword) is written as the divisor `c` (`x1/0.225147640565301`). Every other coefficient is
/// written by its own argmin codeword (`literal_coefficient`), so what is printed is what was
/// priced.
///
/// The divisor is an integer or an exact decimal, never a fraction token: joined unparenthesized,
/// one slash per member, a fraction divisor would change the value (`x0/400/3` re-reads as
/// x0/1200). A negative coefficient never moves into the divisor: a signed literal inside a
/// den/`<div>` group re-parses the sign into the divisor bag, where the Const sign-fold clause may
/// absorb it into a Const-bearing sum; the sign stays on the numerator side, where re-parse
/// restores the outer coefficient exactly.
fn divisor_side(r: &Rat) -> Option<Rat> {
    if r.is_integer() || r.is_negative() || !crate::ac::expr::reciprocal_spelling_wins(r) {
        return None;
    }
    let inv = r.checked_inv()?;
    (!num_token(&inv).contains('/')).then_some(inv)
}

/// The INTEGER-OVER-DECIMAL spelling of a fraction, for the INFIX text only
/// (see [`to_infix_pretty`]): `Some((n, d))` with `r == n / d`, `n` an integer and `d` a
/// non-integer whose argmin spelling is ONE exact decimal token, when the pair spells strictly
/// shorter than `p` and `q`. The token printers keep `p/q`:
/// the engine and its callers read tokens back, so a spelling chosen for a reader stays out of
/// them.
///
/// Every literal is its exact rational value, so `500000000000000/3141592653589793` has no
/// finite decimal. A decimal is just as exact as an integer, though: taking the factors 2 and
/// 5 out of the numerator moves them into the denominator, which then always terminates --
/// `1 / 6.283185307179586`. Same state, same value: the choice never enters the
/// measure or any mint/skip decision. Ties and short fractions keep `p/q` (`1/2`, `2/3`,
/// `5/8`; `1/3` has no 2 or 5 to move), and `d` must spell as a decimal so the den join
/// stays one atom (a fraction there re-associates in the infix chain).
fn ratio_spelling(r: &Rat) -> Option<(Rat, Rat)> {
    if r.is_integer() || crate::ac::expr::decimal_spelling_wins(r) {
        return None;
    }
    let (p, q) = r.big_parts();
    let (two, five) = (BigInt::from(2), BigInt::from(5));
    let mut n = p.clone();
    while (&n % &two).is_zero() {
        n /= &two;
    }
    while (&n % &five).is_zero() {
        n /= &five;
    }
    if n == p {
        return None; // no 2 or 5 to move: the denominator would stay an integer
    }
    // p = n * g with g = 2^a 5^b > 1, coprime to q (p/q is reduced): d = q/g terminates and
    // is never an integer.
    let g = &p / &n;
    let d = Rat::from_big(q.clone(), g)?;
    if !crate::ac::expr::decimal_spelling_wins(&d) {
        return None;
    }
    let ds = d.exact_decimal()?;
    let n = Rat::from_big(n, BigInt::one())?;
    let shorter = n.numer_token().len() + ds.len() < r.numer_token().len() + r.denom_token().len();
    if !shorter {
        return None;
    }
    Some((n, d))
}

/// THE ONE LITERAL OF A PRODUCT'S COEFFICIENT `r` (not a unit), in both token forms: the
/// divisor it is written as, `Some(q)`, where its codeword is a reciprocal -- the fraction `1/q`
/// of an integer `q` (`x1/6`) or the reciprocal codeword `1/c` of a terminating decimal `c`
/// (`x1/1.01`, [`divisor_side`]) -- its sign outside the product (`neg`); else `None`: the
/// coefficient is one factor, its codeword one token with the sign inside it (`* 4/9 x1`,
/// `* -3/4 x1`, `* 0.3 x1`). A unit fraction beyond 128 bits stays one factor, as the infix text
/// writes it (`infix_number_parts`).
fn literal_coefficient(r: &Rat) -> Option<Rat> {
    let mag = r.abs();
    if mag.is_integer() {
        return None;
    }
    if let Some(c) = divisor_side(&mag) {
        return Some(c);
    }
    let unit_fraction = mag.numer().is_one()
        && mag.small_parts().is_some()
        && !crate::ac::expr::decimal_spelling_wins(&mag)
        && !crate::ac::expr::reciprocal_spelling_wins(&mag);
    unit_fraction.then(|| mag.denom())
}

/// A PLAIN numerator factor: a factor that is neither the rational coefficient nor a
/// negative-rational-exponent power (those move behind the divide themselves). The infix text
/// asks it of a coefficient's place (`NumberPlace::Coefficient`).
fn has_plain_mul_factor(v: &[Ex]) -> bool {
    v.iter().any(|f| match f {
        Ex::Num(_) => false,
        Ex::Pow(b, ex) => !matches!(&**ex, Ex::Num(r) if r.is_negative()
                && !matches!(&**b, Ex::Num(z) if z.is_zero())),
        _ => true,
    })
}

/// Does this bag carry an i128-overflow PARTITION -- its exact rational content
/// split across two or more `Num` members because folding them would overflow? The
/// atoms of a partition are load-bearing: any gathering (p/q splits into shared
/// num/den chains, divisor-side respells, section pooling) destroys the boundaries
/// the arithmetic was forced to keep, and the re-parse pools the pieces and re-CUTS
/// them -- one value, a different partition per dialect (the extreme lane's dominant
/// hard class; `* a/3 a/3` with a = 2^127-1 rendered `/ (a*a) (3*3)` and re-parsed to
/// `{a, a, 1/9}`). Partition members therefore render as SELF-CONTAINED spellings
/// (one atom token, or a locally re-foldable division), never pooled -- the sorted
/// accumulation is cut-stable on preserved atoms, so the round-trip is the identity.
/// Bags with at most one rational member are unaffected: a single fraction re-forms
/// uniquely from any of its spellings.
fn is_partition_bag(v: &[Ex]) -> bool {
    v.iter().filter(|f| matches!(f, Ex::Num(_))).count() >= 2
}

/// Split a Mul bag's factors into (numerator factors, denominator factors): a factor
/// `Pow(b, e)` with a negative rational exponent contributes `Pow(b, -e)` (or `b` when the
/// negated exponent is 1) to the denominator. The rational coefficient is ONE literal
/// ([`literal_coefficient`]): a factor, or the divisor it is written as, its sign the pure
/// sign `-1` of the numerator (`neg`).
fn mul_div_split(v: &[Ex], cx: &Cx) -> (Vec<Ex>, Vec<Ex>) {
    let mut num = Vec::new();
    // (member, original factor): the split into a GROUPED denominator is decided after
    // collection -- see below.
    let mut cand: Vec<(Ex, &Ex)> = Vec::new();
    let mut den = Vec::new();
    let partition = is_partition_bag(v);
    for f in v {
        match f {
            // Partition atoms stay whole members -- `emit_num` prints each as one token,
            // which re-folds to exactly this atom before the bag pools.
            Ex::Num(r) if partition => num.push(Ex::Num(r.clone())),
            // The coefficient's one literal: a factor, or the divisor it is written as. The
            // SIGN never enters the den group (a signed den literal re-parses the sign into the
            // divisor bag, where the sign-fold clause may absorb it into a Const-bearing sum --
            // a different parking than the chain state's outer coefficient): a divided
            // coefficient's sign is the pure sign `-1` of the numerator, spelled `neg`.
            Ex::Num(r) => match literal_coefficient(r) {
                Some(q) => {
                    if r.is_negative() {
                        num.push(Ex::Num(Rat::NEG_ONE));
                    }
                    den.push(Ex::Num(q));
                }
                None => num.push(Ex::Num(r.clone())),
            },
            Ex::Pow(b, e) => match &**e {
                Ex::Num(r) if r.is_negative() && !matches!(&**b, Ex::Num(z) if z.is_zero()) => {
                    let flipped = r.checked_neg().unwrap();
                    let member = if flipped.is_one() {
                        (**b).clone()
                    } else {
                        Ex::Pow(b.clone(), Box::new(Ex::Num(flipped)))
                    };
                    cand.push((member, f));
                }
                // A LITERAL-ZERO base never joins a denominator chain: `1/(0 * x)` re-parses
                // with the zero collapsing the product, so that spelling is unstable; the
                // `inv 0` pole stays a numerator factor instead.
                _ => num.push(f.clone()),
            },
            _ => num.push(f.clone()),
        }
    }
    // A MULTI-member grouped denominator re-parses as `pow(product, -1)`, which only
    // re-distributes into the separate inverse factors under the zero-set licence
    // (`ac::expr::pow`) -- grouping an unlicensed member would re-parse into the JOINED
    // form, a structurally different (and at fat zeros semantically different) tree.
    // Unlicensed members therefore stay numerator factors and emit as explicit `inv`,
    // which re-parses per-factor. A SINGLE-member denominator has no bag to mis-split
    // and is always faithful, licence-free.
    if cand.len() + den.len() == 1 {
        den.extend(cand.into_iter().map(|(m, _)| m));
    } else {
        for (m, f) in cand {
            // A bare `Const` member groups only ALONE (handled above): in a multi-member
            // group the re-parsed PRODUCT runs the constructor's Const-coefficient
            // absorption (`3 * C -> C`) before the inversion, collapsing members the
            // internal form keeps distinct. No other member class interacts under
            // `mul` (a canonical flat Mul cannot yield two like-based members).
            if cx.nz_ae_licensed(&m) && !matches!(m, Ex::Const(_)) {
                den.push(m);
            } else {
                num.push(f.clone());
            }
        }
    }
    (num, den)
}

/// Emit a right-leaning binary chain `op a (op b (op c d))` over `parts` (len >= 1).
fn emit_chain(op: Tok, parts: &[Ex], cx: &Cx, out: &mut Vec<Tok>) {
    for p in &parts[..parts.len() - 1] {
        out.push(op);
        emit(p, cx, out);
    }
    emit(&parts[parts.len() - 1], cx, out);
}

fn emit(e: &Ex, cx: &Cx, out: &mut Vec<Tok>) {
    let view = cx.view;
    match e {
        Ex::Num(r) => emit_num(r, cx, out),
        Ex::Pi => out.push(view.intern("np.pi")),
        Ex::E => out.push(view.intern("np.e")),
        Ex::PosInf => out.push(view.intern("float(\"inf\")")),
        Ex::NegInf => out.push(view.intern("float(\"-inf\")")),
        Ex::NaN => out.push(view.intern("float(\"nan\")")),
        Ex::Const(n) => out.push(const_token(*n, view)),
        Ex::Leaf(t) => out.push(*t),
        // A lattice bag is the binary chain of its members in the canonical order, nested to
        // the right (`max a max b c`), as a sum's positive part is.
        Ex::Fun(f, args) if args.len() > 2 && lattice_head(*f, view) => {
            emit_chain(*f, args, cx, out);
        }
        Ex::Fun(f, args) => {
            // `rootn` emits NATIVELY (the pow1_k spellings are
            // deleted from the vocabulary). The interval certificates and every evaluator
            // treat `rootn` as an engine built-in, so the serialization stays readable
            // under any pairing without legacy resugar.
            out.push(*f);
            // `atan2` reads its arguments' zero signs (`atan2_of`): a negated sum is written as
            // the negation it is, never as the flipped sum, whose zero has the other sign.
            let reads_signs = args.len() == 2 && cx.ieee_zeros() && view.tok_is(*f, "atan2");
            for a in args {
                if reads_signs {
                    emit_bin_structural(a, cx, out);
                } else {
                    emit(a, cx, out);
                }
            }
        }
        Ex::Pow(b, ex) => match &**ex {
            // pow(b, -1) -> inv b; pow(b, -n) -> inv pow b n (the shorter spellings).
            // Bases and expression exponents use the STRUCTURAL emission: a
            // licence-refused `Pow(Mul[-1, A], n)` survives canon (see `ac::expr::pow`),
            // and the flip display of its base does not round-trip.
            Ex::Num(r) if r.is_negative() => {
                out.push(view.intern("inv"));
                let flipped = r.checked_neg().unwrap();
                if flipped.is_one() {
                    emit_bin_structural(b, cx, out);
                } else {
                    out.push(view.intern("pow"));
                    emit_bin_structural(b, cx, out);
                    emit_num(&flipped, cx, out);
                }
            }
            Ex::Num(r) => {
                out.push(view.intern("pow"));
                emit_bin_structural(b, cx, out);
                emit_num(r, cx, out);
            }
            _ => {
                out.push(view.intern("pow"));
                emit_bin_structural(b, cx, out);
                emit_bin_structural(ex, cx, out);
            }
        },
        Ex::Add(v) => {
            let (pos, neg) = add_sign_split(v, cx);
            if neg.is_empty() {
                emit_chain(view.intern("+"), &pos, cx, out);
            } else if pos.is_empty() && super::expr::sum_holds_its_sign(e, cx) {
                // `-a - b`, written as the sum it is where it holds its sign: its first term
                // negated, the rest subtracted. Float64's `-a - b` is `+0` wherever the sum
                // cancels, and `-(a + b)`, which `neg + a b` reads as, is `-0` there.
                emit_sub_chain(&v[..1], &neg[1..], cx, out);
            } else if pos.is_empty() {
                // -(a + b + ...): neg then the positive chain.
                out.push(view.intern("neg"));
                emit_chain(view.intern("+"), &neg, cx, out);
            } else {
                // (pos-chain) - n1 - n2 ...: left-nested `-`, so each subtraction wraps the
                // previous: `- - P n1 n2` reads ((P - n1) - n2).
                emit_sub_chain(&pos, &neg, cx, out);
            }
        }
        Ex::Mul(v) => {
            // DISPLAY sign redistribution: the canonical `Mul[-1, Add]` (a primitive sum's
            // extracted sign) renders as the sign-flipped sum -- `-(x0 - x1)` prints as
            // `- x1 x0`, not `neg - x0 x1`. Parse + canon re-extract, so this is a pure
            // projection choice; the internal form stays unique. Not where the sum may vanish on
            // a region (`sum_holds_its_sign`): there the two differ in a zero's sign.
            if v.len() == 2 {
                if let (Ex::Num(r), Ex::Add(terms)) = (&v[0], &v[1]) {
                    if *r == Rat::NEG_ONE && !super::expr::sum_holds_its_sign(&v[1], cx) {
                        if let Some(flipped) = flip_terms(terms, cx) {
                            emit(&Ex::Add(flipped), cx, out);
                            return;
                        }
                    }
                }
            }
            let (num, den) = mul_div_split(v, cx);
            if den.is_empty() {
                emit_mul_chain(&num, cx, out);
            } else if num.is_empty() {
                out.push(view.intern("inv"));
                emit_mul_chain(&den, cx, out);
            } else if matches!(num.as_slice(), [Ex::Num(r)] if *r == Rat::NEG_ONE) {
                // the pure sign over a reciprocal: `neg inv x1`, `neg inv * 6 x1`
                out.push(view.intern("neg"));
                out.push(view.intern("inv"));
                emit_mul_chain(&den, cx, out);
            } else {
                out.push(view.intern("/"));
                emit_mul_chain(&num, cx, out);
                emit_mul_chain(&den, cx, out);
            }
        }
    }
}

/// `((pos) - n1) - n2 - ...` in prefix: `- (- (pos) n1) n2` -- built outermost-first, which in
/// prefix means the LAST subtrahend's `-` comes first.
fn emit_sub_chain(pos: &[Ex], neg: &[Ex], cx: &Cx, out: &mut Vec<Tok>) {
    let minus = cx.view.intern("-");
    // Emit `-` for the outermost subtraction (the last subtrahend), recurse on the rest.
    out.push(minus);
    if neg.len() == 1 {
        emit_chain(cx.view.intern("+"), pos, cx, out);
    } else {
        emit_sub_chain(pos, &neg[..neg.len() - 1], cx, out);
    }
    emit(&neg[neg.len() - 1], cx, out);
}

/// A `*`-chain over factors. Sign doctrine (shared with the tagged form): a sign lives in
/// the numeric coefficient literal whenever one is a factor (`-5 * x` -> `* -5 x`,
/// `-0.3 * x` -> `* -0.3 x`, `-3/4 * x` -> `* -3/4 x`); `neg` wraps only the PURE sign, where
/// no factor literal exists to carry it (`-1 * x` -> `neg x`, `-np.pi * x` -> `neg * np.pi x`,
/// `-x/6` -> `/ neg x 6`).
/// Elements route through the STRUCTURAL emission: a denominator member can be a
/// licence-refused `Mul[-1, Add]` base (see `mul_div_split`), whose flip display does
/// not round-trip.
fn emit_mul_chain(parts: &[Ex], cx: &Cx, out: &mut Vec<Tok>) {
    let view = cx.view;
    match parts {
        [] => out.push(view.intern("1")),
        [one] => emit_bin_structural(one, cx, out),
        _ => {
            // The pure sign has no literal to live in: `neg` wraps the remaining chain.
            // Any other negative coefficient flows into the plain chain below, where
            // `emit_num` prints it as one signed token.
            if matches!(&parts[0], Ex::Num(r) if *r == Rat::NEG_ONE) {
                out.push(view.intern("neg"));
                emit_mul_chain(&parts[1..], cx, out);
                return;
            }
            for p in &parts[..parts.len() - 1] {
                out.push(view.intern("*"));
                emit_bin_structural(p, cx, out);
            }
            emit_bin_structural(&parts[parts.len() - 1], cx, out);
        }
    }
}

/// Structure-faithful emission for Pow bases/exponents and denominator members (the
/// binary twin of the tagged `emit_structural`): the `Mul[-1, Add]` flip display is
/// value-exact but not INJECTIVE once masked-constant sign absorption re-normalizes the
/// re-parsed terms -- a licence-refused `Pow(Mul[-1, A], n)` round-tripped into a
/// structurally different tree. The explicit `neg` + faithful sum re-parses identically.
fn emit_bin_structural(e: &Ex, cx: &Cx, out: &mut Vec<Tok>) {
    if let Ex::Mul(v) = e {
        if v.len() == 2
            && matches!(&v[0], Ex::Num(r) if *r == Rat::NEG_ONE)
            && matches!(&v[1], Ex::Add(_))
        {
            out.push(cx.view.intern("neg"));
            emit(&v[1], cx, out);
            return;
        }
    }
    emit(e, cx, out);
}

/// Emit a rational literal as ONE token: the codeword the measure prices it at
/// ([`literal_token`]).
fn emit_num(r: &Rat, cx: &Cx, out: &mut Vec<Tok>) {
    out.push(cx.view.intern(&literal_token(r)));
}

/// The STRICT TAGGED prefix form -- the AC engine's native serialization. n-ary bags are
/// delimited (`<add> ... </add>`, `<mul> ... </mul>`) and carry their group inverse as a
/// SECTION: terms after `<sub>` are subtracted, factors after `<div>` divide --
/// `(2*x1)/(x2*x3)` is `<mul> 2 x1 <div> x2 x3 </mul>`. `pow` and the unary functions stay
/// plain prefix (fixed arity needs no delimiters). `neg` is the PURE sign, outside a bag
/// (`tan neg x0`, `neg <mul> x0 x1 </mul>`, `neg <mul> x0 <div> 6 </mul>`); inside a sum the
/// sign is the `<sub>` section. A lone reciprocal or negative power is a quotient like any other,
/// a bag whose one member is its inverse section (`<mul> <div> x0 </mul>`, `<mul> <div> pow x0 3
/// </mul>`, as `to_tagged` writes `inv x0` and `inv pow x0 3`); inside bags the sections own all
/// inverses, so bags contain no inverse operators. Every number is ONE token, as in the explicit
/// form ([`literal_token`]: `7`, `0.2`, `4/9`, `1/1.01`), and a product's coefficient is one
/// literal (`literal_coefficient`): a member with its sign (`<mul> -4/9 x0 </mul>`), or the
/// divisor leading the `<div>` section (`<mul> x0 <div> 6 </mul>`).
///
/// Faithful: `from_prefix` parses this form back to the same canonical expression (both
/// languages share the parser, which is LIBERAL -- it also accepts `neg`/`inv`/negative
/// literals inside bags and maps every spelling to the same canonical state). The emission is
/// a pure function of the canonical expression and is an OUTPUT PROJECTION of it: the
/// internal canonical form is UNIQUE (stripped bag orders + primitive sums, see `ac::expr`),
/// and every serialization -- this one included -- is a bijective-on-classes projection of it,
/// verified per chain state by a debug assertion in the simplify loop.
pub fn to_prefix_tagged(e: &Ex, cx: &Cx) -> Vec<Tok> {
    let mut out = Vec::new();
    emit_tagged(e, cx, &mut out);
    // A spelling without a bag reads back as explicit notation, so a tagged answer either
    // carries a bag or is the spelling the explicit printer gives the same state (`exp 1.5`).
    let bags = [
        cx.view.intern("<add>"),
        cx.view.intern("<mul>"),
        cx.view.intern("<max>"),
        cx.view.intern("<min>"),
    ];
    if !out.iter().any(|t| bags.contains(t)) {
        return to_prefix(e, cx);
    }
    out
}

/// The `<div>` member of a quotient factor: `Pow(b, q)` with a negative rational `q` divides by
/// `b` (`q = -1`) or by `Pow(b, -q)`. A literal-zero base never joins a divisor section: the zero
/// would collapse the product it re-parses into, so its power keeps its exponent.
fn divisor_member(b: &Ex, ex: &Ex) -> Option<Ex> {
    match ex {
        Ex::Num(q) if q.is_negative() && !matches!(b, Ex::Num(z) if z.is_zero()) => {
            let flipped = q.checked_neg()?;
            Some(if flipped.is_one() {
                b.clone()
            } else {
                Ex::Pow(Box::new(b.clone()), Box::new(Ex::Num(flipped)))
            })
        }
        _ => None,
    }
}

fn emit_tagged(e: &Ex, cx: &Cx, out: &mut Vec<Tok>) {
    let view = cx.view;
    match e {
        Ex::Num(r) => emit_num(r, cx, out),
        Ex::Pi => out.push(view.intern("np.pi")),
        Ex::E => out.push(view.intern("np.e")),
        Ex::PosInf => out.push(view.intern("float(\"inf\")")),
        Ex::NegInf => out.push(view.intern("float(\"-inf\")")),
        Ex::NaN => out.push(view.intern("float(\"nan\")")),
        Ex::Const(n) => out.push(const_token(*n, view)),
        Ex::Leaf(t) => out.push(*t),
        // A lattice bag is delimited, as a sum and a product are: `<max> a b c </max>`.
        Ex::Fun(f, args) if lattice_head(*f, view) => {
            let max = view.tok_is(*f, "max");
            out.push(view.intern(if max { "<max>" } else { "<min>" }));
            for a in args {
                emit_tagged(a, cx, out);
            }
            out.push(view.intern(if max { "</max>" } else { "</min>" }));
        }
        Ex::Fun(f, args) => {
            out.push(*f);
            let reads_signs = args.len() == 2 && cx.ieee_zeros() && view.tok_is(*f, "atan2");
            for a in args {
                if reads_signs {
                    emit_structural(a, cx, out);
                } else {
                    emit_tagged(a, cx, out);
                }
            }
        }
        Ex::Pow(b, ex) => {
            // A negative power is a quotient, and the tagged form spells every quotient as a
            // bag: one whose only member is its `<div>` section, `<mul> <div> x </mul>` and
            // `<mul> <div> pow x 3 </mul>`, as `to_tagged` writes the explicit `inv x` and
            // `inv pow x 3`. Base, exponent and member use the STRUCTURAL emission: a
            // licence-refused `Pow(Mul[-1, A], n)` survives canon (see `ac::expr::pow`), and the
            // flip display of its base does not round-trip (see `emit_structural`).
            if let Some(member) = divisor_member(b, ex) {
                out.push(view.intern("<mul>"));
                out.push(view.intern("<div>"));
                emit_structural(&member, cx, out);
                out.push(view.intern("</mul>"));
                return;
            }
            if matches!(&**ex, Ex::Num(r) if *r == Rat::NEG_ONE) {
                // The `inv 0` pole (see `divisor_member`).
                out.push(view.intern("inv"));
                emit_structural(b, cx, out);
                return;
            }
            out.push(view.intern("pow"));
            emit_structural(b, cx, out);
            emit_structural(ex, cx, out);
        }
        Ex::Add(v) => {
            // Sign section: positive-coefficient terms, then `<sub>` + the magnitudes of the
            // negative-coefficient terms. Bags therefore never contain negative literals.
            let mut pos: Vec<Ex> = Vec::new();
            let mut neg: Vec<Ex> = Vec::new();
            for t in v {
                let (is_neg, mag) = split_sign(t);
                if is_neg {
                    neg.push(mag);
                } else {
                    pos.push(mag);
                }
            }
            out.push(view.intern("<add>"));
            for p in &pos {
                emit_tagged(p, cx, out);
            }
            if !neg.is_empty() {
                out.push(view.intern("<sub>"));
                for n in &neg {
                    emit_tagged(n, cx, out);
                }
            }
            out.push(view.intern("</add>"));
        }
        Ex::Mul(v) => {
            // DISPLAY sign redistribution for the primitive form: `Mul[-1, Add]` renders as
            // the sign-flipped sum (its terms land in the `<sub>` section).
            if v.len() == 2 {
                if let (Ex::Num(r), Ex::Add(terms)) = (&v[0], &v[1]) {
                    // Not where the sum may vanish on a region: its zero's sign there is the
                    // negation's (`sum_holds_its_sign`).
                    if *r == Rat::NEG_ONE && !super::expr::sum_holds_its_sign(&v[1], cx) {
                        if let Some(flipped) = flip_terms(terms, cx) {
                            emit_tagged(&Ex::Add(flipped), cx, out);
                            return;
                        }
                    }
                }
            }
            let partition = is_partition_bag(v);
            // THE PURE SIGN is `neg` outside the rest of the product: `neg x0`, `tan neg x0`,
            // `neg <mul> x0 x1 </mul>`, `neg <mul> <div> x0 </mul>`.
            if let (Some(Ex::Num(r)), false) = (v.first(), partition) {
                if *r == Rat::NEG_ONE {
                    out.push(view.intern("neg"));
                    match &v[1..] {
                        [one] => emit_tagged(one, cx, out),
                        rest => emit_tagged(&Ex::Mul(rest.to_vec()), cx, out),
                    }
                    return;
                }
            }
            // Inverse section: factors with a negative RATIONAL exponent move behind `<div>`
            // with the exponent flipped (`x^-1` -> bare `x`, `x^-2` -> `pow x 2`). The
            // coefficient is one literal (`literal_coefficient`): a numerator member with its
            // sign (`<mul> 4/9 x0 </mul>`, `<mul> -0.3 x0 </mul>`), or the divisor leading the
            // `<div>` members (`<mul> x0 <div> 6 </mul>`, `<mul> <div> 1.01 x0 </mul>`), its sign
            // the pure sign outside the bag (`neg <mul> x0 <div> 6 </mul>`): the sign never
            // enters `<div>`. Partition atoms render verbatim, one token each, and re-fold
            // locally to the atom before the bag pools; pooled into the shared `<div>` section,
            // member-kind flips across the round-trip reordered the section.
            let mut den: Vec<Ex> = Vec::new();
            let mut num: Vec<&Ex> = Vec::new();
            let mut negative = false;
            for f in v {
                match f {
                    Ex::Num(_) if partition => num.push(f),
                    Ex::Num(r) => match literal_coefficient(r) {
                        Some(q) => {
                            negative = r.is_negative();
                            den.push(Ex::Num(q));
                        }
                        None => num.push(f),
                    },
                    Ex::Pow(b, ex) => match divisor_member(b, ex) {
                        Some(member) => den.push(member),
                        None => num.push(f),
                    },
                    _ => num.push(f),
                }
            }
            if negative {
                out.push(view.intern("neg"));
            }
            out.push(view.intern("<mul>"));
            for f in num {
                emit_tagged(f, cx, out);
            }
            if !den.is_empty() {
                out.push(view.intern("<div>"));
                for f in &den {
                    // Den members are POW BASES (the exponent was flipped away), so they
                    // re-parse straight into a Pow -- structural emission for the same
                    // reason as the Pow arm.
                    emit_structural(f, cx, out);
                }
            }
            out.push(view.intern("</mul>"));
        }
    }
}

/// Structure-faithful emission for RE-PARSED positions (Pow bases/exponents and `<div>`
/// members): the `Mul[-1, Add]` flip display (see the Mul arm) is value-exact but not
/// INJECTIVE once masked-constant sign absorption re-normalizes the re-parsed terms --
/// a licence-refused `Pow(Mul[-1, A], n)` (the odd-negative distribution refusal in
/// `ac::expr::pow`) round-tripped into a structurally DIFFERENT tree, breaking
/// serialization stability (observed: idempotence loss on a Const-bearing refused
/// denominator, 64k corpus). The explicit `neg <add ..>` spelling re-parses to the
/// identical `Mul[-1, Add]`; every other shape already round-trips through
/// `emit_tagged`.
fn emit_structural(e: &Ex, cx: &Cx, out: &mut Vec<Tok>) {
    if let Ex::Mul(v) = e {
        if v.len() == 2
            && matches!(&v[0], Ex::Num(r) if *r == Rat::NEG_ONE)
            && matches!(&v[1], Ex::Add(_))
        {
            out.push(cx.view.intern("neg"));
            emit_tagged(&v[1], cx, out);
            return;
        }
    }
    emit_tagged(e, cx, out);
}

/// One-token spelling of an exact rational by its fraction and decimal codewords: integer,
/// exact decimal, or `p/q` fraction. The infix text's numerals ([`infix_number_parts`]); the
/// token forms write [`literal_token`].
///
/// The choice is the ARGMIN of `mu_rat_exact`'s fraction and decimal codes, so the print follows
/// the cost rather than a separate heuristic: `1/2`, `1/4`, `5/8` keep the fraction (a
/// power-of-two denominator always spells shorter as a fraction), while `1/5 -> 0.2`,
/// `6/5 -> 1.2` and every power of ten take the decimal. An integer or a decimal is spelled by
/// [`Rat::exact_decimal`] (`1e300`, `1e-300`); a fraction's components keep their digits.
fn num_token(r: &Rat) -> String {
    if r.is_integer() {
        return r.numer_token();
    }
    if crate::ac::expr::decimal_spelling_wins(r) {
        if let Some(s) = r.exact_decimal() {
            return s;
        }
    }
    format!("{}/{}", r.numer_string(), r.denom_string())
}

/// THE ONE TOKEN OF A NUMBER in both token forms: the codeword the measure prices it at
/// (`mu_rat_exact`, the argmin of its three codewords) -- an integer, a decimal (`0.2`, `1e-300`),
/// the fraction `p/q` (`4/9`, `-3/4`), or the reciprocal codeword `1/c` of a terminating decimal
/// `c` (`1/1.01`, `-1/6.283185307179586`). The numeral grammar reads each as the one exact
/// number it denotes (`utils::is_numeric_string`), and every evaluator reads it at its nearest
/// double, rounded once from the exact value.
fn literal_token(r: &Rat) -> String {
    if crate::ac::expr::reciprocal_spelling_wins(r) {
        if let Some(c) = r.abs().checked_inv().and_then(|c| c.exact_decimal()) {
            let sign = if r.is_negative() { "-" } else { "" };
            return format!("{sign}1/{c}");
        }
    }
    num_token(r)
}

/// The PRETTY INFIX form -- a human-readable rendering of the canonical expression:
/// `x8 + 1.2*x3`, `-x0/3`, `(x0 + 1)^2`, `sin(x0)`, `1/x0`, `pi`, `inf`. Negative-
/// coefficient addends render with `-`; negative-exponent factors move into a
/// denominator; the fitted constant keeps its `<constant>` spelling. ROUND-TRIPS through
/// the infix parser (`convert::infix_to_prefix` + `convert_expression`): the core symbols
/// carry built-in precedences under any config, and the bare constant names `pi`/`e`/
/// `inf`/`nan` are reserved spellings the parser reads back as the constants.
///
/// THE READER'S SPELLING LIVES HERE AND ONLY HERE. The
/// infix text is written for a person, so it alone writes a value with no finite decimal as
/// an integer over a decimal (`ratio_spelling`), and a fraction as the division it reads as
/// (`4*x1/9`). The explicit prefix form ([`to_prefix`]) is the engine's own dialect: the interval certificates, the folds, the served rules and the
/// mining judge print a state in it and read the tokens back, and callers mask and compare
/// token answers, so it keeps one fixed spelling, and so do the token answers built on it.
/// Nothing in the engine reads this text.
pub fn to_infix_pretty(e: &Ex, cx: &Cx) -> String {
    render(e, cx, 0)
}

/// A rational in the infix text. The text is re-read operator by operator, so a fraction is
/// safe here as a division of two numbers: the integer-over-decimal spelling (`ratio_spelling`)
/// as `n/d`, any other as `p/q` with each integer spelled like every decimal (`1e200/3`). The
/// one-TOKEN `literal_token` keeps the digits of `p/q`.
fn infix_num(r: &Rat) -> String {
    let sign = if r.is_negative() { "-" } else { "" };
    match infix_number_parts(&r.abs(), NumberPlace::Alone) {
        (Some(n), None) => format!("{sign}{n}"),
        (n, Some(d)) => format!("{sign}{}/{d}", n.as_deref().unwrap_or("1")),
        (None, None) => unreachable!("a number writes a numeral"),
    }
}

/// Where the infix text writes a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NumberPlace {
    /// On its own: a term of a sum, an argument, a base.
    Alone,
    /// The coefficient of a product. `plain`: the product has a plain factor (one that is no
    /// number and no reciprocal).
    Coefficient { plain: bool },
    /// An exponent: one numeral, as [`num_token`] writes it, or the reciprocal codeword `1/c`.
    Exponent,
}

/// How the infix text writes a POSITIVE exact number: the numerals of its numerator and of its
/// denominator, the numerator `None` for a 1 the text leaves out (a product writes no `1*`, and
/// on its own the number is `1/q`). It is the one spelling rule of the text, so `prettify`
/// writes an exact number as `simplify` does:
///
/// * an integer, or the decimal where its codeword is the cheaper (`decimal_spelling_wins`:
///   `0.3`, `0.05`, `1.2`; `1/2` and `22/7` stay fractions);
/// * else the divisor `c` where the reciprocal codeword `1/c` is the price
///   (`reciprocal_spelling_wins`: `x1/0.225147640565301`, alone and in an exponent `1/c`); a
///   fraction beyond 128 bits stays one numeral of a product;
/// * else, outside an exponent, an integer over a decimal where that is shorter
///   (`ratio_spelling`: `7/6283.185306`);
/// * else `p/q` (`5*x1/21`, `x1/12`).
pub(crate) fn infix_number_parts(r: &Rat, place: NumberPlace) -> (Option<String>, Option<String>) {
    if r.is_integer() || crate::ac::expr::decimal_spelling_wins(r) {
        return (Some(num_token(r)), None);
    }
    let priced_reciprocal = crate::ac::expr::reciprocal_spelling_wins(r);
    if let NumberPlace::Coefficient { .. } = place {
        if let Some(inv) = divisor_side(r) {
            return (None, Some(num_token(&inv)));
        }
        if r.small_parts().is_none() {
            // beyond 128 bits: one numeral, never split across the product (see `mul_div_split`)
            return (Some(num_token(r)), None);
        }
    }
    if matches!(place, NumberPlace::Alone | NumberPlace::Exponent) && priced_reciprocal {
        if let Some(c) = r.checked_inv().and_then(|c| c.exact_decimal()) {
            return (None, Some(c));
        }
    }
    if place != NumberPlace::Exponent {
        if let Some((n, ds)) = ratio_spelling(r).and_then(|(n, d)| Some((n, d.exact_decimal()?))) {
            return ((!n.is_one()).then(|| n.numer_token()), Some(ds));
        }
    }
    (
        (!r.numer().is_one()).then(|| r.numer_token()),
        Some(r.denom_token()),
    )
}

/// Precedence levels: 1 = additive, 2 = multiplicative, 3 = power, 4 = atom.
/// `ctx_prec` is the surrounding level; a lower-precedence rendering gets parenthesized.
fn render(e: &Ex, cx: &Cx, ctx_prec: u8) -> String {
    let (s, prec) = render_prec(e, cx);
    if prec < ctx_prec {
        format!("({s})")
    } else {
        s
    }
}

fn render_prec(e: &Ex, cx: &Cx) -> (String, u8) {
    let view = cx.view;
    match e {
        Ex::Num(r) => {
            let s = infix_num(r);
            // A fraction or negative literal is not an atom (1/3, -2): parenthesize in
            // tighter contexts via precedence 2 / 1.
            //
            // Precedence follows the SPELLING, not the availability of a decimal. The old
            // `exact_decimal().is_some() -> 4` arm assumed such a value always PRINTS as a
            // decimal atom; `num_token` now picks mu's argmin, so `1/2` prints as `1/2`,
            // and calling that an atom dropped the parentheses under `pow`: `1/2^(x)`
            // re-reads as `1/(2^x)`, a different function (caught by the degenerate-config
            // infix closure gate).
            let prec = if r.is_negative() {
                1
            } else if s.contains('/') {
                2
            } else {
                4
            };
            (s, prec)
        }
        Ex::Pi => ("pi".to_string(), 4),
        Ex::E => ("e".to_string(), 4),
        Ex::PosInf => ("inf".to_string(), 4),
        Ex::NegInf => ("-inf".to_string(), 1),
        Ex::NaN => ("nan".to_string(), 4),
        Ex::Const(n) => (view.resolve_owned(const_token(*n, view)), 4),
        // A leaf spelled with a sign (`f64`'s written negative zero, `-0.0`) is a negative
        // literal, no atom, as `-2` is: `(-0.0)^(x2)`, since `-0.0^(x2)` re-reads as
        // `-(0.0^x2)`.
        Ex::Leaf(t) => {
            let s = view.resolve_owned(*t);
            let prec = if s.starts_with('-') { 1 } else { 4 };
            (s, prec)
        }
        Ex::Fun(f, args) => {
            let inner: Vec<String> = args.iter().map(|a| render(a, cx, 0)).collect();
            (
                format!("{}({})", view.resolve_owned(*f), inner.join(", ")),
                4,
            )
        }
        Ex::Pow(b, ex) => {
            if let Ex::Num(r) = &**ex {
                if r.is_negative() {
                    // Standalone negative power: 1/b^|e|.
                    let flipped = r.checked_neg().unwrap();
                    let denom = if flipped.is_one() {
                        render(b, cx, 3)
                    } else {
                        format!("{}^{}", render(b, cx, 4), render_exponent(&flipped))
                    };
                    return (format!("1/{denom}"), 2);
                }
            }
            let base = render(b, cx, 4);
            let expo = match &**ex {
                Ex::Num(r) => render_exponent(r),
                other => format!("({})", render(other, cx, 0)),
            };
            (format!("{base}^{expo}"), 3)
        }
        Ex::Add(v) => {
            // Display rules, DISPLAY-ONLY -- the bag order is
            // the canonical one and stays untouched (tagged/explicit emit it verbatim),
            // and the infix parse is permutation-invariant, so round-trip is unaffected:
            //  1. POSITIVE terms print first, then negative ones, relative order
            //     preserved within each group -- `2 - x0` must never print as `-x0 + 2`;
            //  2. an ODD function's literal-argument sign hoists to the joiner -- a sum
            //     never prints `+ sin(-2)` or `- sin(-2)`, always `+ sin(2)` / `- sin(2)`
            //     (a standalone `sin(-2)` outside a sum keeps its canonical spelling).
            let mut parts: Vec<(bool, Ex)> = v
                .iter()
                .map(|t| {
                    let (neg, mag) = split_sign(t);
                    odd_literal_hoist(neg, mag, cx)
                })
                .collect();
            parts.sort_by_key(|(neg, _)| *neg); // stable: positives first, order kept
            let mut s = String::new();
            for (i, (neg, mag)) in parts.iter().enumerate() {
                if i == 0 {
                    if *neg {
                        s.push('-');
                    }
                } else {
                    s.push_str(if *neg { " - " } else { " + " });
                }
                s.push_str(&render(mag, cx, 2));
            }
            (s, 1)
        }
        Ex::Mul(v) => {
            // Display sign redistribution (see the prefix emitters): -(a - b) prints b - a, but
            // where the sum may vanish on a region (`sum_holds_its_sign`).
            if v.len() == 2 {
                if let (Ex::Num(r), Ex::Add(terms)) = (&v[0], &v[1]) {
                    if *r == Rat::NEG_ONE && !super::expr::sum_holds_its_sign(&v[1], cx) {
                        if let Some(flipped) = flip_terms(terms, cx) {
                            return render_prec(&Ex::Add(flipped), cx);
                        }
                    }
                }
            }
            // Coefficient sign out front; negative-exponent factors into the denominator.
            let mut neg = false;
            let mut num_parts: Vec<String> = Vec::new();
            let mut den_parts: Vec<String> = Vec::new();
            let partition = is_partition_bag(v);
            for f in v {
                match f {
                    // Partition atoms render as self-contained factors, PARENTHESIZED
                    // when fractional -- `(a/3)*(a/3)` re-parses each atom locally, while
                    // the bare chain `a/3*a/3` re-associates textually into a flat pool
                    // that re-cuts. The display sign still hoists to the front: sign
                    // hosting is value-determined, so the re-parse re-hosts it
                    // identically.
                    Ex::Num(r) if partition => {
                        let mut r = r.clone();
                        if r.is_negative() {
                            neg = !neg;
                            r = r.checked_neg().unwrap();
                        }
                        let s = infix_num(&r);
                        num_parts.push(if s.contains('/') { format!("({s})") } else { s });
                    }
                    Ex::Num(r) => {
                        let mut r = r.clone();
                        if r.is_negative() {
                            neg = !neg;
                            r = r.checked_neg().unwrap();
                        }
                        // Every non-integer whose fraction is the cheaper codeword takes the
                        // same route, matching the explicit dialect: a divisor-side reciprocal
                        // (an integer or exact decimal) or the decimal of an integer over a
                        // decimal is one atom, safe unparenthesized in the denominator join.
                        let place = NumberPlace::Coefficient {
                            plain: has_plain_mul_factor(v),
                        };
                        let (n, d) = infix_number_parts(&r, place);
                        if let Some(n) = n.filter(|_| !r.is_one()) {
                            num_parts.insert(0, n);
                        }
                        if let Some(d) = d {
                            den_parts.insert(0, d);
                        }
                    }
                    Ex::Pow(b, ex) => match &**ex {
                        Ex::Num(r)
                            if r.is_negative() && !matches!(&**b, Ex::Num(z) if z.is_zero()) =>
                        {
                            let flipped = r.checked_neg().unwrap();
                            if flipped.is_one() {
                                den_parts.push(render(b, cx, 3));
                            } else {
                                den_parts.push(format!(
                                    "{}^{}",
                                    render(b, cx, 4),
                                    render_exponent(&flipped)
                                ));
                            }
                        }
                        _ => num_parts.push(render(f, cx, 2)),
                    },
                    _ => num_parts.push(render(f, cx, 2)),
                }
            }
            let num_s = if num_parts.is_empty() {
                "1".to_string()
            } else {
                num_parts.join("*")
            };
            let s = if den_parts.is_empty() {
                num_s
            } else {
                // ONE SLASH PER DIVISOR MEMBER:
                // `a/(b*c)` re-parses as a NESTED product in divisor position, which
                // only the licence-gated odd-negative-power distribution could
                // re-flatten -- when a factor's zero-set licence refuses (`cos` has
                // zeros), the round-trip lands on a DIFFERENT sound fixpoint and the
                // renderer breaks its own round-trip contract. `a/b/c` re-parses
                // member-by-member into the same flat section, no licence involved.
                // (Members that are themselves products/sums arrive parenthesized
                // from their prec-3 rendering, so a nested-bag member stays one
                // member.)
                let mut s = num_s;
                for d in &den_parts {
                    s.push('/');
                    s.push_str(d);
                }
                s
            };
            let s = if neg { format!("-{s}") } else { s };
            (s, if neg { 1 } else { 2 })
        }
    }
}

/// Exponent rendering: atoms bare (`x^2`), fractions/negatives parenthesized (`x^(1/2)`), and
/// the reciprocal codeword as its divisor (`x^(1/0.225147640565301)`).
fn render_exponent(r: &Rat) -> String {
    if crate::ac::expr::reciprocal_spelling_wins(r) {
        if let Some(c) = r.abs().checked_inv().and_then(|c| c.exact_decimal()) {
            let sign = if r.is_negative() { "-" } else { "" };
            return format!("({sign}1/{c})");
        }
    }
    let s = num_token(r);
    if r.is_integer() && !r.is_negative() {
        s
    } else {
        format!("({s})")
    }
}

/// Negate every term of a sum for DISPLAY sign redistribution (`None` on the i128 edge, in
/// which case the caller falls back to the literal `-1` rendering).
fn flip_terms(terms: &[Ex], cx: &Cx) -> Option<Vec<Ex>> {
    terms
        .iter()
        .map(|t| super::expr::negate_term(t, cx))
        .collect()
}

/// Display-only odd-literal sign hoist: inside a printed sum,
/// a term whose magnitude is an odd function of a NEGATIVE literal moves that sign out to
/// the joiner (`- sin(-2)` becomes `+ sin(2)`), so no printed sum ever carries a double
/// negation. Literal arguments only: the canonical form keeps a constant's sign on its literal
/// (`x1 + sin(-2)`, the sign key) and places every other argument's sign itself.
fn odd_literal_hoist(neg: bool, mag: Ex, cx: &Cx) -> (bool, Ex) {
    if let Ex::Fun(f, args) = &mag {
        if args.len() == 1 && cx.is_odd_fun(*f) {
            if let Ex::Num(r) = &args[0] {
                if r.is_negative() {
                    if let Some(p) = r.checked_neg() {
                        return (!neg, Ex::Fun(*f, vec![Ex::Num(p)]));
                    }
                }
            }
        }
    }
    (neg, mag)
}

/// Split an addend into (is-negative, magnitude form) for the `a - b` joiner.
fn split_sign(t: &Ex) -> (bool, Ex) {
    match t {
        Ex::Num(r) if r.is_negative() => (true, Ex::Num(r.checked_neg().unwrap())),
        Ex::NegInf => (true, Ex::PosInf),
        Ex::Mul(f) => match f.first() {
            Some(Ex::Num(r)) if r.is_negative() => {
                let mut rest: Vec<Ex> = f[1..].to_vec();
                let a = r.checked_neg().unwrap();
                if !a.is_one() {
                    rest.insert(0, Ex::Num(a));
                }
                let mag = if rest.len() == 1 {
                    rest.pop().unwrap()
                } else {
                    Ex::Mul(rest)
                };
                (true, mag)
            }
            _ => (false, t.clone()),
        },
        _ => (false, t.clone()),
    }
}

/// Convenience: parse, canonicalize, serialize -- the identity on already-canonical
/// serializations, and the canonicalization map on everything else.
#[cfg_attr(not(test), allow(dead_code))] // exercised by the round-trip tests
pub fn canonical_tokens(tokens: &[Tok], cx: &Cx) -> Option<Vec<Tok>> {
    let e = from_prefix(tokens, cx)?;
    let e = canon(e, cx);
    Some(to_prefix(&e, cx))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Integer over decimal (`ratio_spelling`): the 2s and 5s of the numerator move into the
    /// denominator, which then terminates; only a strictly shorter spelling fires.
    #[test]
    fn ratio_spelling_moves_the_numerators_twos_and_fives_into_a_decimal_denominator() {
        let pi = Rat::parse_decimal("3.141592653589793").unwrap();
        let spelled = |r: Rat| {
            ratio_spelling(&r).map(|(n, d)| (n.small_int().unwrap(), d.exact_decimal().unwrap()))
        };
        // 1/(2 pi) = 500000000000000/3141592653589793 -> 1 / 6.283185307179586
        let two_pi = pi.checked_mul(&Rat::int(2)).unwrap();
        assert_eq!(
            spelled(two_pi.checked_inv().unwrap()),
            Some((1, "6.283185307179586".to_string()))
        );
        // 3/(20 pi): an odd numerator stays, the factors 2 and 5 leave it -> 3 / 62.83185307179586
        let twenty_pi = pi.checked_mul(&Rat::int(20)).unwrap();
        let three_over = Rat::int(3)
            .checked_mul(&twenty_pi.checked_inv().unwrap())
            .unwrap();
        assert_eq!(
            spelled(three_over),
            Some((3, "62.83185307179586".to_string()))
        );
        // the sign rides the integer, the decimal stays positive
        assert_eq!(
            spelled(two_pi.checked_inv().unwrap().checked_neg().unwrap()),
            Some((-1, "6.283185307179586".to_string()))
        );
        // 1/3.142 = 500/1571 -> 1 / 3.142 (6 characters against 7)
        let r = Rat::int(1)
            .checked_mul(&Rat::parse_decimal("3.142").unwrap().checked_inv().unwrap())
            .unwrap();
        assert_eq!(spelled(r), Some((1, "3.142".to_string())));
        // never for a short fraction, a value with no 2 or 5 in its numerator, or a decimal
        for (p, q) in [
            (1, 2),
            (2, 3),
            (5, 8),
            (1, 3),
            (22, 7),
            (1, 5),
            (6, 5),
            (1024, 3),
        ] {
            assert_eq!(spelled(Rat::new(p, q).unwrap()), None, "{p}/{q}");
        }
        // and the pair always denotes the value exactly
        for (p, q) in [
            (500000000000000i128, 3141592653589793i128),
            (150000000000000, 3141592653589793),
            (500, 1571),
        ] {
            let r = Rat::new(p, q).unwrap();
            let (n, d) = ratio_spelling(&r).unwrap();
            assert_eq!(n.checked_mul(&d.checked_inv().unwrap()).unwrap(), r);
        }
    }
    use crate::operators::Operators;
    use crate::tokens::{TokenOverlay, TokenTable, TokenView};
    use std::cell::RefCell;

    /// Build the legacy-vocabulary operator universe from the IN-REPO fixture so desugaring
    /// sees the true arities (mult4, pow1_3, ...). The fixture ships with the repo (no test
    /// depends on the dev_7-3 HF asset), so this never skips.
    fn full_ops() -> Option<(Vec<String>, Operators)> {
        let cfg = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/legacy_vocab_config.yaml"
        ))
        .expect("legacy fixture present in-repo");
        let parsed: serde_yaml_ng::Value = serde_yaml_ng::from_str(&cfg).unwrap();
        let mapping = parsed
            .get("operators")
            .and_then(|v| v.as_mapping())
            .unwrap();
        let mut order = Vec::new();
        let mut specs: rustc_hash::FxHashMap<String, crate::operators::OperatorSpec> =
            Default::default();
        for (k, v) in mapping {
            let name = k.as_str().unwrap().to_string();
            let spec: crate::operators::OperatorSpec =
                serde_yaml_ng::from_value(v.clone()).unwrap();
            order.push(name.clone());
            specs.insert(name, spec);
        }
        let ops = Operators::from_specs(order.clone(), specs);
        Some((order, ops))
    }

    /// Runs `f` against the legacy-vocabulary token view (in-repo fixture; None only kept
    /// for signature stability -- the fixture is always present).
    fn with_view<R>(f: impl FnOnce(&TokenView) -> R) -> Option<R> {
        let (order, ops) = full_ops()?;
        let table = TokenTable::build(&order, &ops);
        let overlay = RefCell::new(TokenOverlay::new(table.len()));
        let view = TokenView::new(&table, &overlay);
        Some(f(&view))
    }

    fn toks(view: &TokenView, s: &[&str]) -> Vec<Tok> {
        s.iter().map(|t| view.intern(t)).collect()
    }

    fn strs(view: &TokenView, t: &[Tok]) -> Vec<String> {
        t.iter().map(|&x| view.resolve_owned(x)).collect()
    }

    /// A NAMED CONSTANT MEANS NOTHING BESIDE AN ARBITRARY NUMBER (`withheld_literals`): a literal
    /// on the recognition list is read as written where the number it is part of holds an
    /// arbitrary number, and only there.
    #[test]
    fn a_listed_literal_beside_an_arbitrary_number_is_read_as_written() {
        with_view(|view| {
            let mut cx = Cx::bare(view);
            cx.recognise_literals = true;
            let (c, pi) = ("0.638550856814101", "3.141592653589793");
            let withheld = |s: &[&str]| -> Vec<usize> {
                let marks = withheld_literals(&toks(view, s), &cx);
                (0..marks.len()).filter(|&i| marks[i]).collect()
            };
            // beside an arbitrary number, in any order, over it, raised, or in a sum's number
            assert_eq!(withheld(&["*", "*", c, pi, "x1"]), [3]);
            assert_eq!(withheld(&["*", "*", pi, "x1", c]), [2]);
            assert_eq!(withheld(&["/", "*", c, "x1", pi]), [4]);
            assert_eq!(withheld(&["*", "*", c, "pow", pi, "2", "x1"]), [4]);
            assert_eq!(withheld(&["+", "+", "x1", c, pi]), [4]);
            assert_eq!(withheld(&["+", "+", "x1", c, "*", "2", pi]), [6]);
            assert_eq!(withheld(&["*", "*", "x1", c, "pow", pi, "-2"]), [5]);
            // an exact number beside it, a number it is not part of, a power of a variable, a
            // root of it or a function of the arbitrary number beside it
            assert!(withheld(&["*", "*", "2", pi, "x1"]).is_empty());
            assert!(withheld(&["*", "*", "0.5", pi, "x1"]).is_empty());
            assert!(withheld(&["+", "*", c, "x1", pi]).is_empty());
            assert!(withheld(&["*", c, "sin", "*", pi, "x1"]).is_empty());
            assert!(withheld(&["*", c, "pow", pi, "x1"]).is_empty());
            assert!(withheld(&["/", "*", c, "x1", "rootn", pi, "2"]).is_empty());
            assert!(withheld(&["*", "*", "sin", c, pi, "x1"]).is_empty());
            // whatever the bracketing
            assert_eq!(withheld(&["*", c, "*", "x1", "pow", pi, "2"]), [5]);
            // the line: an integer of at most 10^6 times a power of ten is an exact number, a
            // longer one is not
            for exact in ["1000000", "0.001", "0.0001", "2.0e-7", "3.71649", "6e23"] {
                assert!(withheld(&["*", "*", exact, pi, "x1"]).is_empty(), "{exact}");
            }
            for arbitrary in [
                "1000001",
                "149896229",
                "6.62607015e-34",
                "5.31251268768e-11",
            ] {
                assert_eq!(
                    withheld(&["*", "*", arbitrary, pi, "x1"]),
                    [3],
                    "{arbitrary}"
                );
            }
        });
    }

    /// end-to-end: parse -> canon -> serialize, returning strings.
    fn roundtrip(view: &TokenView, input: &[&str]) -> Vec<String> {
        let cx = Cx::bare(view);
        let out = canonical_tokens(&toks(view, input), &cx).expect("parse");
        strs(view, &out)
    }

    #[test]
    fn desugars_hyperops_to_explicit_constants() {
        with_view(|view| {
            // mult4 x -> * 4 x
            assert_eq!(roundtrip(view, &["mult4", "x0"]), ["*", "4", "x0"]);
            // div5 x -> * 0.2 x: in the EXPLICIT dialect the coefficient takes its argmin
            // spelling, and for a 5-carrying denominator the decimal code wins (2585
            // milli-bits against the fraction's 3585).
            // A 2^a denominator goes the other way (`x0/2` stays `/ x0 2`).
            assert_eq!(roundtrip(view, &["div5", "x0"]), ["*", "0.2", "x0"]);
            // pow3 x -> pow x 3
            assert_eq!(roundtrip(view, &["pow3", "x0"]), ["pow", "x0", "3"]);
            // pow1_2 x -> rootn x 2: the even root KEEPS the root spelling (mu prefers it).
            assert_eq!(roundtrip(view, &["pow1_2", "x0"]), ["rootn", "x0", "2"]);
            // pow1_3 desugars to the rootn built-in and emits natively (the pow1_k
            // spellings are deleted from the vocabulary; input-side compat only)
            assert_eq!(roundtrip(view, &["pow1_3", "x0"]), ["rootn", "x0", "3"]);
            // neg x -> neg x (canonical Mul[-1, x] sugars back)
            assert_eq!(roundtrip(view, &["neg", "x0"]), ["neg", "x0"]);
            // inv x -> inv x
            assert_eq!(roundtrip(view, &["inv", "x0"]), ["inv", "x0"]);
        });
    }

    #[test]
    fn coefficient_arithmetic_is_computation() {
        with_view(|view| {
            // mult2(mult3(x)) -> * 6 x: the old coefficient-rule family as arithmetic.
            assert_eq!(roundtrip(view, &["mult2", "mult3", "x0"]), ["*", "6", "x0"]);
            // div2(x) * div2(y) -> x*y/4
            assert_eq!(
                roundtrip(view, &["*", "div2", "x0", "div2", "x1"]),
                ["/", "*", "x0", "x1", "4"]
            );
            // mult4(div2(x)) -> 2x
            assert_eq!(roundtrip(view, &["mult4", "div2", "x0"]), ["*", "2", "x0"]);
            // 7x via the old workaround `6x + x`:
            assert_eq!(
                roundtrip(view, &["+", "mult2", "mult3", "x0", "x0"]),
                ["*", "7", "x0"]
            );
        });
    }

    #[test]
    fn order_and_adjacency_invariance() {
        with_view(|view| {
            // ORDER: both operand spellings canonicalize identically.
            let a = roundtrip(view, &["*", "x1", "x0"]);
            let b = roundtrip(view, &["*", "x0", "x1"]);
            assert_eq!(a, b);
            // ADJACENCY: + x3 (+ x8 (div5 x3)) -- the proof case. The two x3 spellings
            // meet in one bag and collect: x3 + x3/5 = (6/5) x3.
            // Stripped term order: the 1.2*x3 term (key x3) sorts before x8.
            // The 6/5 coefficient spells as the decimal in the EXPLICIT dialect (the cheaper
            // spelling). The COLLECTION is what this case proves, and it is unchanged.
            let out = roundtrip(view, &["+", "x3", "+", "x8", "div5", "x3"]);
            assert_eq!(out, ["+", "*", "1.2", "x3", "x8"]);
        });
    }

    #[test]
    fn sugar_round_trips() {
        with_view(|view| {
            let cases: &[&[&str]] = &[
                &["-", "x0", "x1"],
                &["/", "x0", "x1"],
                &["neg", "x0"],
                &["inv", "x0"],
                &["+", "x0", "*", "x1", "x2"],
                &["*", "7", "x0"],
                &["pow", "x0", "3"],
                &["-", "-", "x0", "x1", "x2"],
                &["/", "1", "+", "x0", "1"],
                &["sin", "+", "x0", "np.pi"],
                &["+", "<constant>", "x0"],
                &["*", "<constant>", "x0"],
                &["float(\"nan\")"],
            ];
            for c in cases {
                let once = roundtrip(view, c);
                let owned: Vec<&str> = once.iter().map(String::as_str).collect();
                let twice = roundtrip(view, &owned);
                assert_eq!(once, twice, "serialize/parse not a fixpoint for {c:?}");
            }
        });
    }

    #[test]
    fn rational_literals_spell_exactly() {
        with_view(|view| {
            // Every unit-fraction coefficient renders the SAME way -- as the division.
            // (`1/2` used to print `* 0.5 x0` because it had an exact decimal; that test
            // is gone, so the shape no longer depends on the denominator's factors.)
            assert_eq!(roundtrip(view, &["div3", "x0"]), ["/", "x0", "3"]);
            assert_eq!(roundtrip(view, &["div2", "x0"]), ["/", "x0", "2"]);
        });
    }

    #[test]
    fn signs_live_in_coefficient_literals() {
        // The sign doctrine, shared with the tagged form (which already absorbs: a bag
        // spells `<mul> -2 x0 </mul>`): a sign lives in the numeric coefficient literal
        // whenever one is emitted; `neg` wraps only the PURE sign, where no literal
        // exists to carry it. The parser is liberal (both spellings map to one state),
        // so this is purely an emission contract.
        with_view(|view| {
            // Negative coefficients: the sign rides the literal, no `neg`.
            assert_eq!(roundtrip(view, &["*", "(-2)", "x0"]), ["*", "-2", "x0"]);
            assert_eq!(
                roundtrip(view, &["*", "(-0.5)", "x0"]),
                ["/", "neg", "x0", "2"]
            );
            // A negative non-unit fraction is one token, its sign inside it.
            assert_eq!(
                roundtrip(view, &["*", "(-2)", "div3", "x0"]),
                ["*", "-2/3", "x0"]
            );
            // The pure sign has no literal to live in: `neg` stays.
            assert_eq!(roundtrip(view, &["neg", "x0"]), ["neg", "x0"]);
            assert_eq!(
                roundtrip(view, &["*", "(-1)", "*", "np.pi", "x0"]),
                ["neg", "*", "np.pi", "x0"]
            );
            // -1/3: a sign never rides a DEN literal (divisor-side spelling). A signed literal inside a
            // divisor group re-parses the sign into the divisor BAG, where the sign-fold
            // clause may absorb it into a Const-bearing sum -- a different (family-equal)
            // state than the outer-coefficient parking the chain holds. The reciprocal
            // spelling therefore yields to the pure-sign `neg` on the numerator side.
            assert_eq!(
                roundtrip(view, &["*", "(-1)", "div3", "x0"]),
                ["/", "neg", "x0", "3"]
            );
            // Absorbed spellings are fixpoints: parse(emit(s)) == s.
            for c in [
                vec!["*", "-2", "x0"],
                vec!["/", "neg", "x0", "2"],
                vec!["*", "-2/3", "x0"],
                vec!["/", "neg", "x0", "3"],
            ] {
                assert_eq!(roundtrip(view, &c), c, "not a fixpoint: {c:?}");
            }
        });
    }

    #[test]
    fn old_engine_can_parse_every_output() {
        with_view(|view| {
            // Everything we emit must be valid old-grammar prefix: check arity balance.
            let (_, ops) = full_ops().expect("closure only runs when the asset loaded");
            let cases: &[&[&str]] = &[
                &["+", "x3", "+", "x8", "div5", "x3"],
                &["*", "div2", "x0", "div2", "x1"],
                &["-", "x0", "+", "x1", "mult3", "x0"],
                &["pow", "x0", "pow", "x1", "x2"],
                &["neg", "div4", "x0"],
            ];
            for c in cases {
                let out = roundtrip(view, c);
                // Arity-balance check (the is_valid scan, inlined).
                let mut depth: i64 = 0;
                for t in out.iter().rev() {
                    if let Some(a) = ops.arity_of(t) {
                        depth -= a as i64;
                        assert!(depth >= 0, "arity underflow in {out:?}");
                    }
                    depth += 1;
                }
                assert_eq!(depth, 1, "unbalanced output {out:?}");
            }
        });
    }

    /// A PARTITION's atoms survive every dialect's round-trip.
    /// The gathering emitters pooled the atoms into shared num/den chains, and the
    /// re-parse re-CUT them (`* a/3 a/3` -> `/ (a*a) (3*3)` -> `{a, a, 1/9}` -- one
    /// value, a different partition per dialect; 884 of the extreme lane's 900
    /// hard rows). Partition members now render self-contained.
    ///
    /// Partitions come not from i128 overflow but from a product the f64
    /// domain refuses (`10^400/9` is beyond DBL_MAX), so the probe pair is `10^200/3`.
    #[test]
    fn partition_atoms_survive_every_dialect() {
        with_view(|view| {
            let cx = Cx::bare(view);
            let a = format!("1{}", "0".repeat(200));
            let atom = |sign: i32| {
                let p: num_bigint::BigInt = a.parse().unwrap();
                Ex::Num(Rat::from_big(if sign < 0 { -p } else { p }, 3.into()).unwrap())
            };
            // the canonical partition state, built directly
            let state = crate::ac::expr::mul(vec![atom(1), atom(1)], &cx);
            assert!(
                matches!(&state, Ex::Mul(v) if is_partition_bag(v)),
                "the probe pair must stay partitioned: {state:?}"
            );

            // TAGGED and EXPLICIT: parse(emit(state)) == state, member-exact.
            let tagged = to_prefix_tagged(&state, &cx);
            assert_eq!(
                from_prefix(&tagged, &cx).expect("tagged parses"),
                state,
                "tagged round-trip re-cut the partition"
            );
            let mut explicit = Vec::new();
            emit(&state, &cx, &mut explicit);
            assert_eq!(
                from_prefix(&explicit, &cx).expect("explicit parses"),
                state,
                "explicit round-trip re-cut the partition"
            );
            // The explicit spelling carries each atom as its own one-token fraction, never a
            // pooled chain.
            let spelled: Vec<String> = strs(view, &explicit);
            let token = format!("{a}/3");
            assert_eq!(
                spelled,
                vec!["*", token.as_str(), token.as_str()],
                "explicit gathering resurfaced"
            );
            let spelled: Vec<String> = strs(view, &tagged);
            assert_eq!(
                spelled,
                vec!["<mul>", token.as_str(), token.as_str(), "</mul>"],
                "tagged gathering resurfaced"
            );

            // INFIX: atoms render parenthesized so the textual chain cannot re-associate.
            let infix = to_infix_pretty(&state, &cx);
            assert_eq!(infix, "(1e200/3)*(1e200/3)");

            // The SIGNED partition keeps the sign in an atom (tagged/explicit) or
            // hoisted (infix) -- and still round-trips member-exact.
            let signed = crate::ac::expr::mul(vec![atom(-1), atom(1)], &cx);
            let tagged = to_prefix_tagged(&signed, &cx);
            assert_eq!(from_prefix(&tagged, &cx).expect("tagged parses"), signed);
        });
    }

    /// The tagged reader accepts a product bag whose one member is its inverse section
    /// (`<mul> <div> x0 </mul>` is 1/x0), the reciprocal's spelling without a literal, and no
    /// other one-member bag: a sum's lone subtracted member is spelled `neg`.
    #[test]
    fn a_product_bag_may_hold_its_inverse_section_alone() {
        with_view(|view| {
            let cx = Cx::bare(view);
            let read = |s: &[&str]| from_prefix(&toks(view, s), &cx);
            let lone = read(&["<mul>", "<div>", "x0", "</mul>"]).expect("reads");
            assert_eq!(Some(lone.clone()), read(&["inv", "x0"]));
            assert_eq!(
                strs(view, &to_prefix_tagged(&lone, &cx)),
                ["<mul>", "<div>", "x0", "</mul>"]
            );
            assert_eq!(strs(view, &to_prefix(&lone, &cx)), ["inv", "x0"]);
            for bad in [
                &["<mul>", "x0", "</mul>"][..],
                &["<add>", "<sub>", "x0", "</add>"],
                &["<add>", "x0", "</add>"],
                &["<mul>", "<div>", "</mul>"],
            ] {
                assert_eq!(read(bad), None, "{bad:?}");
            }
        });
    }

    /// Every number is one token in both token forms, its value's codeword: a lone number, an
    /// exponent, and a product's coefficient (one factor with its sign inside, or the divisor of
    /// a reciprocal codeword with the sign as `neg`; a unit writes no literal).
    #[test]
    fn every_number_is_one_token() {
        with_view(|view| {
            let cx = Cx::bare(view);
            let both = |s: &[&str]| {
                let e = from_prefix(&toks(view, s), &cx).expect("reads");
                let explicit = strs(view, &to_prefix(&e, &cx)).join(" ");
                let tagged = strs(view, &to_prefix_tagged(&e, &cx)).join(" ");
                (explicit, tagged)
            };
            let cases: &[(&[&str], &str, &str)] = &[
                (&["*", "4/9", "x1"], "* 4/9 x1", "<mul> 4/9 x1 </mul>"),
                (
                    &["/", "*", "4", "x1", "9"],
                    "* 4/9 x1",
                    "<mul> 4/9 x1 </mul>",
                ),
                (
                    &["+", "x1", "/", "1", "3"],
                    "+ x1 1/3",
                    "<add> x1 1/3 </add>",
                ),
                (
                    &["+", "x1", "/", "1", "5"],
                    "+ x1 0.2",
                    "<add> x1 0.2 </add>",
                ),
                (
                    &["+", "x1", "/", "100", "101"],
                    "+ x1 1/1.01",
                    "<add> x1 1/1.01 </add>",
                ),
                (&["pow", "x1", "/", "3", "2"], "pow x1 3/2", "pow x1 3/2"),
                (&["/", "x1", "6"], "/ x1 6", "<mul> x1 <div> 6 </mul>"),
                (
                    &["/", "neg", "x1", "6"],
                    "/ neg x1 6",
                    "neg <mul> x1 <div> 6 </mul>",
                ),
                (
                    &["/", "-1", "*", "6", "x1"],
                    "neg inv * 6 x1",
                    "neg <mul> <div> 6 x1 </mul>",
                ),
                (
                    &["*", "-1", "*", "x1", "x2"],
                    "neg * x1 x2",
                    "neg <mul> x1 x2 </mul>",
                ),
                (
                    &["/", "-1", "x1"],
                    "neg inv x1",
                    "neg <mul> <div> x1 </mul>",
                ),
                (
                    &["/", "*", "100", "x1", "101"],
                    "/ x1 1.01",
                    "<mul> x1 <div> 1.01 </mul>",
                ),
                (&["*", "-0.75", "x1"], "* -3/4 x1", "<mul> -3/4 x1 </mul>"),
            ];
            for (input, explicit, tagged) in cases {
                let (e, t) = both(input);
                assert_eq!((e.as_str(), t.as_str()), (*explicit, *tagged), "{input:?}");
                // each spelling reads back to itself
                for spelled in [explicit, tagged] {
                    let words: Vec<&str> = spelled.split(' ').collect();
                    assert_eq!(both(&words), (e.clone(), t.clone()), "{spelled}");
                }
            }
        });
    }
}
