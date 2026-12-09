//! WHERE NUMBERS LAND: a literal's one rounding ([`land`]), the zero products, strict's numbers,
//! the literal partitions, the float64 value of a ground factor, and permissive's literal
//! arithmetic.

use super::*;

/// THE PERMISSIVE LITERAL FOLD. An exact rational the constructors produced -- the quotient of two
/// 16-digit decimals, a coefficient cleared into `p/q`, a 30-digit integer -- prices under
/// mu' as the rational codeword alone once its expansion stops terminating, and the
/// emitter must spell it as that fraction, because a spelling denotes the state's EXACT
/// value (`decimal_spelling_wins` chooses among exact codewords only). On the permissive
/// tier the value is allowed to move -- that tier's licence -- so the literal folds to the
/// f64 nearest to it (as that float's shortest decimal) WHEN the exact codewords
/// ([`mu_rat_exact`]) price that spelling strictly cheaper, and every number is priced as it is
/// printed: `2e29/426738538271436458205631863649` (196.8 bits) becomes `0.46867105279529636`
/// (57.1 bits); `1/2`, `15/37` and `4366/8875` stay, their fractions being cheaper than
/// any 17-digit float; a literal that already IS a shortest f64 spelling is its own fold
/// and never moves, so the drawn constants of a training stream are untouched, and the fold
/// is idempotent. It is applied where a literal lands ([`land`]).
///
/// THE FLOAT IT LANDS ON: the value lies between two floats, and permissive promises float
/// precision, not the nearest float, so the literal lands on whichever of the two prints
/// shorter (the cheaper shortest spelling; the nearest on a tie). A literal combined from
/// literals that already landed can sit an ulp from the single rounding of its exact sources,
/// on the float whose shortest spelling carries a digit more (`0.016213652755841255` where the
/// sources give `0.01621365275584125`); the shorter neighbour is that rounding wherever it is
/// one of the two, and no worse a float anywhere. Values whose shortest
/// spelling is no number of the f64 domain refuse (fail-closed);
/// non-finite values
/// never fold.
///
/// EVERY NUMBER THE INPUT WRITES KEEPS ITS SPELLING; EVERY PURE NUMBER LANDS ONCE ON ONE OF THE TWO
/// DOUBLES AROUND ITS EXACT VALUE; A LANDED NUMBER NEVER LANDS AGAIN ([`CallNumbers`]).
///
/// - Written: a decimal literal of the input (the exact numbers count as written: integers and
///   small fractions, which rules and the constructors write themselves, and an integer of at most
///   10^6 times a power of ten, [`exact_constant`]). Since #64 literals read exactly as written;
///   one that is no shortest float spelling lands as base always landed it.
/// - Pure: the exact result of arithmetic on written or pure numbers alone (a sum's constant, a
///   product's or a term's coefficient, a quotient). Its exact value is the true value of the
///   input's fully numeric part.
/// - INTERMEDIATES LAND BY BASE'S RULE, unchanged but for one thing: a number that is no float
///   spelling lands on the cheaper of the two doubles around its exact value, a float spelling
///   keeps its exact value, a fully numeric part folds to its nearest double; and a landed
///   number (a landing's result, a float the ground fold writes) never lands again.
/// - A number derived from a landed one by further arithmetic (`3*c`, `c + 1`, `1/c`) is neither
///   written nor pure, and lands by base's rule where any literal lands, around its own exact
///   value, which the landings before it already moved off the input's: base's own cascade, by
///   which a literal can drift past the two doubles around the input's true value. (Keeping
///   `1/c` exact instead would write it as a division by `c`, which a second call reads as a
///   quotient by a written literal and lands: no fixpoint.)
/// - THE ANSWER'S CHOICE ([`land_answer_numbers`]): this round's landing choice is made once, at
///   the answer, from the exact pure source: a float the ground fold wrote for a pure part takes
///   the cheaper of the two doubles around the part's value, so it is one of the two around the
///   input's true value by construction (`x1 - 5.103636245534446*cos(1)` is
///   `x1 - 2.757506431774477`, not the nearest `2.7575064317744764`). Two choices are reopened, as
///   no fixpoint (a fix is coming soon): the reciprocal placement (`x/d` for a coefficient landed
///   from a pure quotient; a second call reads the divisor as written and lands the coefficient
///   as base does), and the shorter double for a pure number that already spells its nearest
///   one (`x1 + 1.000602477555869 + 6.23278492333406` keeps the exact `7.233387400889929`; landed
///   on `7.23338740088993`, it no longer differs from another literal of the answer by the exact
///   number it did, and a second call can take another path).
pub fn lossy_literal(r: &Rat) -> Option<Rat> {
    match standing(r) {
        Standing::Landed => None,
        Standing::Written | Standing::Pure | Standing::Other => lossy_literal_of(r, false),
    }
}

/// THE ANSWER'S CHOICE ([`lossy_literal`]): every number of the answer that is no operand of a
/// fully numeric node (which the ground evaluator values whole) and that the ground fold wrote for
/// a pure part takes the cheaper of the two doubles around the part's value, where that is cheaper
/// than what it holds. The state is built again. The walk's answer in `permissive`; elsewhere `e`
/// unchanged.
pub fn land_answer_numbers(e: Ex, cx: &Cx) -> Ex {
    if !cx.permits(Permissive::LiteralToFloat) {
        return e;
    }
    let mut changed = false;
    let out = land_answer_in(e, cx, false, &mut changed);
    if changed {
        canon(out, cx)
    } else {
        out
    }
}

fn land_answer_in(e: Ex, cx: &Cx, in_ground: bool, changed: &mut bool) -> Ex {
    let ground = |n: &Ex| !n.has_measure_space(cx.view) && !n.contains_wildcard(cx.view);
    match e {
        Ex::Num(r) if !in_ground => match answer_choice(&r) {
            Some(s) => {
                if crate::ac::rules::folds_logged() {
                    crate::ac::rules::log_fold(
                        "literal",
                        vec![Ex::Num(r.clone())],
                        Ex::Num(s.clone()),
                    );
                }
                record_landed(&s);
                *changed = true;
                Ex::Num(s)
            }
            None => Ex::Num(r),
        },
        Ex::Add(v) => {
            let g = ground(&Ex::Add(v.clone()));
            Ex::Add(
                v.into_iter()
                    .map(|m| land_answer_in(m, cx, g, changed))
                    .collect(),
            )
        }
        Ex::Mul(v) => {
            let g = ground(&Ex::Mul(v.clone()));
            Ex::Mul(
                v.into_iter()
                    .map(|m| land_answer_in(m, cx, g, changed))
                    .collect(),
            )
        }
        Ex::Fun(f, v) => {
            let g = v.iter().all(ground);
            Ex::Fun(
                f,
                v.into_iter()
                    .map(|m| land_answer_in(m, cx, g, changed))
                    .collect(),
            )
        }
        Ex::Pow(b, k) => {
            let g = ground(&b) && ground(&k);
            Ex::Pow(
                Box::new(land_answer_in(*b, cx, g, changed)),
                Box::new(land_answer_in(*k, cx, g, changed)),
            )
        }
        other => other,
    }
}

/// The answer's landing of `r` from its exact pure source ([`land_answer_numbers`]), or `None`.
fn answer_choice(r: &Rat) -> Option<Rat> {
    let a = r.abs();
    let cheaper = |s: Rat| (s != a && mu_rat_exact(&s) < mu_rat_exact(&a)).then_some(s);
    let chosen = match source(&a) {
        (Standing::Landed, Some(Source::Real(v, dps))) => real_choice(&v, dps).and_then(cheaper),
        _ => None,
    }?;
    if r.is_negative() {
        chosen.checked_neg()
    } else {
        Some(chosen)
    }
}

/// The cheaper of the two doubles around a table value, spelled exactly; `None` where the
/// value has no normal double.
fn real_choice(v: &crate::table::Val, dps: i32) -> Option<Rat> {
    let (y, other) = crate::ground::float_bracket(v, dps)?;
    let spell = |d: f64| {
        d.is_normal()
            .then(|| Rat::parse_decimal(&format!("{:?}", d.abs())))
            .flatten()
    };
    let nearest = spell(y)?;
    match other.and_then(spell) {
        Some(o) if mu_rat_exact(&o) < mu_rat_exact(&nearest) => Some(o),
        _ => Some(nearest),
    }
}

/// [`lossy_literal`] for a pure value, wherever it is read.
#[cfg(test)]
pub fn lossy_computed(r: &Rat) -> Option<Rat> {
    lossy_literal_of(r, true)
}

/// Where a number stands in the open call ([`lossy_literal`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Standing {
    Written,
    Pure,
    Landed,
    Other,
}

/// The exact pure source a landed number came from ([`land_answer_numbers`]).
#[derive(Clone)]
pub(crate) enum Source {
    /// a written or pure number, landed by a constructor
    Exact(Rat),
    /// a pure fully numeric part's table value, folded by the ground evaluator
    Real(crate::table::Val, i32),
}

/// The magnitudes of the numbers of the open call; a landed number with its exact pure source,
/// where it has one (one source: a number landed from two is held without).
#[derive(Default)]
struct Numbers {
    written: rustc_hash::FxHashSet<Rat>,
    pure: rustc_hash::FxHashSet<Rat>,
    landed: rustc_hash::FxHashMap<Rat, Option<Source>>,
    /// the numbers the input spells as a fraction (one token `6400000000000/54365636569181`, or a
    /// literal over a literal `/ 6400000000000 54365636569181`) with the double float64 reads that
    /// spelling at ([`strict_spelled_reading`]), by magnitude; no standing of their own
    readings: rustc_hash::FxHashMap<Rat, f64>,
}

thread_local! {
    /// The numbers of the open call ([`CallNumbers`]); `None` outside a call, where every number
    /// stands as [`Standing::Other`].
    static NUMBERS: std::cell::RefCell<Option<Numbers>> = const { std::cell::RefCell::new(None) };
}

/// THE NUMBERS OF A CALL: the parse records each decimal literal the input writes
/// ([`record_written`]), the constructors each exact result of arithmetic on written or pure
/// numbers ([`record_pure`]), every landing and the walk's ground fold each float they write
/// ([`record_landed`]). The engine opens one scope per call (simplify, and the complexity
/// readings, which read the walk's start); a nested scope restores the outer one.
pub struct CallNumbers {
    outer: Option<Numbers>,
}

impl CallNumbers {
    pub fn open() -> Self {
        let outer = NUMBERS.with(|n| n.borrow_mut().replace(Numbers::default()));
        CallNumbers { outer }
    }
}

impl Drop for CallNumbers {
    fn drop(&mut self) {
        let outer = self.outer.take();
        NUMBERS.with(|n| *n.borrow_mut() = outer);
    }
}

/// A decimal literal the input writes (the parse, `convert`).
pub(crate) fn record_written(r: &Rat) {
    NUMBERS.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut() {
            n.written.insert(r.abs());
        }
    });
}

/// A number the input spells as a fraction (the parse, `convert`), read by float64 at `y`: a
/// one-token fraction at its nearest double, a literal over a literal at float64's quotient of
/// the two, whatever spelling the serializer would print the number in. The first spelling of a
/// number is the one kept. Strict reads a number at this double among other members (a product's
/// coefficient); alone, such a quotient of literals is its one token, the exact number it denotes,
/// read at its nearest double ([`strict_landed`]).
pub(crate) fn record_written_reading(r: &Rat, y: f64) {
    NUMBERS.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut() {
            n.readings.entry(r.abs()).or_insert(y.abs());
        }
    });
}

/// The double float64 reads the input's fraction spelling of `r` at ([`record_written_reading`]).
fn written_reading(r: &Rat) -> Option<f64> {
    NUMBERS.with(|n| {
        let y = n.borrow().as_ref()?.readings.get(&r.abs()).copied()?;
        Some(if r.is_negative() { -y } else { y })
    })
}

/// A float a landing or the walk's ground fold wrote, with no source of its own.
pub(crate) fn record_landed(r: &Rat) {
    NUMBERS.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut() {
            n.landed.entry(r.abs()).or_insert(None);
        }
    });
}

/// A float landed from an exact pure source (the first source it has; a second clears it).
pub(crate) fn record_landed_from(r: &Rat, from: Source) {
    NUMBERS.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut() {
            match n.landed.entry(r.abs()) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(Some(from));
                }
                std::collections::hash_map::Entry::Occupied(mut slot) => {
                    let same = matches!((slot.get(), &from),
                        (Some(Source::Exact(a)), Source::Exact(b)) if a == b);
                    if !same {
                        slot.insert(None);
                    }
                }
            }
        }
    });
}

/// A ground part's table value folded to the float `r` ([`Source::Real`]), where every number in
/// the part is written or pure; elsewhere `r` is landed with no source.
pub(crate) fn record_landed_real(r: &Rat, v: &crate::table::Val, dps: i32, part: &Ex) {
    if numbers_pure(part) {
        record_landed_from(r, Source::Real(v.clone(), dps));
    } else {
        record_landed(r);
    }
}

/// Is every number of `e` written or pure?
pub(crate) fn numbers_pure(e: &Ex) -> bool {
    match e {
        Ex::Num(r) => matches!(standing(r), Standing::Written | Standing::Pure),
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().all(numbers_pure),
        Ex::Pow(b, k) => numbers_pure(b) && numbers_pure(k),
        _ => true,
    }
}

/// Where `r` stands, with its source where it is a landed number that has one.
fn source(r: &Rat) -> (Standing, Option<Source>) {
    NUMBERS.with(|n| match n.borrow().as_ref() {
        Some(n) => {
            let st = standing_in(n, r);
            let src = (st == Standing::Landed)
                .then(|| n.landed.get(&r.abs()).cloned().flatten())
                .flatten();
            (st, src)
        }
        None => (Standing::Other, None),
    })
}

/// The exact result of arithmetic on `operands` (a sum, a product, a quotient of numbers): pure
/// where every operand is written or pure ([`Standing`]).
pub(crate) fn record_pure(operands: &[Rat], result: &Rat) {
    if operands.len() < 2 {
        return;
    }
    NUMBERS.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut() {
            if operands
                .iter()
                .all(|r| matches!(standing_in(n, r), Standing::Written | Standing::Pure))
            {
                n.pure.insert(result.abs());
            }
        }
    });
}

/// Where `r` stands in the open call.
pub(crate) fn standing(r: &Rat) -> Standing {
    NUMBERS.with(|n| match n.borrow().as_ref() {
        Some(n) => standing_in(n, r),
        None => Standing::Other,
    })
}

fn standing_in(n: &Numbers, r: &Rat) -> Standing {
    let a = r.abs();
    let landed = n.landed.contains_key(&a);
    if landed {
        Standing::Landed
    } else if n.written.contains(&a) || exact_constant(&a) {
        Standing::Written
    } else if n.pure.contains(&a) || n.landed.is_empty() {
        // before the call's first landing every number is written or exact arithmetic on written
        // numbers (an exact constant, a rule's number, an exact fold): pure
        Standing::Pure
    } else {
        Standing::Other
    }
}

/// AN EXACT NUMBER, read as written: an integer or a small fraction, the numbers rules and the
/// constructors write themselves (`2`, `1/2`, `-1/3`, `4/3`: a numerator of at most 10^6 in
/// magnitude over a denominator of at most 1000), or an integer of at most 10^6 in magnitude
/// times a power of ten (`0.0001`, `2.0e-7`, `3.71649`, `6e23`): a power of ten makes no number
/// arbitrary. Every other number is an arbitrary one (`0.638550856814101`, `1000001`,
/// `6.62607015e-34`), beside which a literal on the recognition list is read as written
/// (`convert::withheld_literals`).
pub(crate) fn exact_constant(a: &Rat) -> bool {
    use num_traits::{Signed, Zero};
    let bound = BigInt::from(1_000_000);
    let (p, q) = a.big_parts();
    let p = p.abs();
    if q <= BigInt::from(1000) && p <= bound {
        return true;
    }
    if q == BigInt::from(1) {
        // an integer: its digits without the zeros that only place them
        let (ten, mut m) = (BigInt::from(10), p);
        while (&m % &ten).is_zero() {
            m /= &ten;
        }
        return m <= bound;
    }
    // m / 10^n: a denominator of 2s and 5s alone, and the numerator over the least such power of
    // ten (p times the 2s or the 5s the denominator lacks), which ends in no zero and is at least p
    if p > bound {
        return false;
    }
    let twos = q.trailing_zeros().unwrap_or(0);
    let five = BigInt::from(5);
    let (mut rest, mut fives) = (&q >> twos, 0u64);
    while (&rest % &five).is_zero() {
        rest /= &five;
        fives += 1;
    }
    if rest != BigInt::from(1) {
        return false;
    }
    let (factor, gap) = if twos >= fives {
        (5u32, twos - fives)
    } else {
        (2u32, fives - twos)
    };
    // 2^20 and 5^9 are each past 10^6 alone
    gap <= 20 && p * BigInt::from(factor).pow(gap as u32) <= bound
}

fn lossy_literal_of(r: &Rat, computed: bool) -> Option<Rat> {
    let (y, other) = r.float_bracket()?;
    // Rust's `{:?}` for f64 is the shortest string that round-trips, which is precisely the
    // spelling whose f64 reading is this value again.
    let snapped = Rat::parse_decimal(&format!("{y:?}"))?;
    if snapped == *r && !computed {
        return None;
    }
    let snapped = match other.and_then(|o| Rat::parse_decimal(&format!("{o:?}"))) {
        Some(s) if mu_rat_exact(&s) < mu_rat_exact(&snapped) => s,
        _ => snapped,
    };
    (mu_rat_exact(&snapped) < mu_rat_exact(r)).then_some(snapped)
}

/// [`lossy_literal`] for A COEFFICIENT (a product's, or a term's in a sum): a quotient by a decimal
/// (a value whose reciprocal terminates and is no integer, and which does not terminate itself)
/// may also land as the reciprocal of one of the two floats around its reciprocal, where that is
/// cheaper, as strict writes a coefficient that is a quotient by a rounded divisor:
/// the value moves by less than a unit in the last place of that float, inside the same licence,
/// and `x1/(4*3.1415926535897*8.854e-12)` is `x1/1.112626454195328e-10` in both modes (it was
/// `8987742437.988483*x1` in permissive, dearer by a tenth of a bit). A decimal lands on a float,
/// and the reciprocal of an integer keeps the integer's exact spelling (`x/89875517873681764`).
#[cfg(test)]
pub fn lossy_coefficient(r: &Rat) -> Option<Rat> {
    match standing(r) {
        Standing::Landed => None,
        Standing::Written | Standing::Pure | Standing::Other => lossy_coefficient_of(r, false),
    }
}

/// [`lossy_coefficient`] for a pure coefficient ([`lossy_literal`]).
#[cfg(test)]
pub fn lossy_coefficient_computed(r: &Rat) -> Option<Rat> {
    lossy_coefficient_of(r, true)
}

#[cfg(test)]
fn lossy_coefficient_of(r: &Rat, computed: bool) -> Option<Rat> {
    let (y, other) = r.float_bracket()?;
    let snapped = Rat::parse_decimal(&format!("{y:?}"))?;
    if snapped == *r && !computed {
        return None;
    }
    let mut best = snapped;
    let mut consider = |s: Rat| {
        if mu_rat_exact(&s) < mu_rat_exact(&best) {
            best = s;
        }
    };
    if let Some(s) = other.and_then(|o| Rat::parse_decimal(&format!("{o:?}"))) {
        consider(s);
    }
    // a quotient by a decimal: its reciprocal terminates (the numerator has no prime factor but 2
    // and 5) and it does not (the denominator has another)
    use num_traits::{One, Signed, Zero};
    let only_two_five = |n: &BigInt| {
        let mut m = n.abs();
        for f in [2u32, 5] {
            while !m.is_zero() && (&m % f).is_zero() {
                m /= f;
            }
        }
        m.is_one()
    };
    let (p, q) = r.big_parts();
    let quotient = !p.is_zero() && !p.abs().is_one() && only_two_five(&p) && !only_two_five(&q);
    if let Some((iy, io)) = r
        .checked_inv()
        .filter(|_| quotient)
        .and_then(|inv| inv.float_bracket())
    {
        for d in std::iter::once(iy).chain(io) {
            if let Some(s) = Rat::parse_decimal(&format!("{d:?}")).and_then(|d| d.checked_inv()) {
                consider(s);
            }
        }
    }
    (mu_rat_exact(&best) < mu_rat_exact(r)).then_some(best)
}

/// ρ, A LITERAL'S ONE ROUNDING: a literal is rounded once, when it becomes part of the
/// expression, not at every operation. Arithmetic BETWEEN
/// literals stays exact -- an all-literal node folds exactly, as in every mode -- and a literal
/// is moved by [`lossy_literal`] at the one place it LANDS as an operand of a composite node:
/// a sum's constant term or a term's coefficient (`add`, `term_join`), a product's coefficient
/// (`finish_product`), a power's literal base or exponent beside a non-literal one (`pow`), a
/// function's argument (`fun`), and the root of a state (the walk, [`land_root`]). So
/// `3*(1/3 + 1e-20)` folds exactly to `1 + 3e-20` and rounds once, to `1`; rounding inside
/// each operation would give `0.9999999999999999`.
///
/// In `strict` a literal lands on float64's own reading of it where that is cheaper
/// ([`strict_literal`]): float64 reads a literal as its nearest double, so writing that double's
/// shortest decimal keeps float64's value bit for bit (`x0*0.1234567890123456789` is
/// `0.12345678901234568*x0`); an integer and a literal no dearer than that decimal stay.
///
/// ρ is idempotent (a moved literal is a shortest float spelling, which neither mode moves
/// again), and never raises a price: it moves a literal only to a strictly cheaper spelling
/// ([`mu_rat`]), so the reduction ordering, termination and every descent argument are
/// unchanged, and every state the walk holds prints the codeword it is priced at. In permissive
/// it moves a value to one of the two floats around it, less than an ulp, inside permissive's
/// licence; it never creates an infinity or a zero (non-finite values refuse, and both floats
/// around a nonzero value are nonzero).
///
/// NO LITERAL LANDS INSIDE A GROUND NODE in permissive ([`in_ground`]): a ground subtree is
/// valued whole by the table and written as one float, rounded once (the engine's ground
/// fold), so `14.81 - cos(c)` with `c` a product of ten literals reads the cosine of the exact
/// product.
///
/// The laws applied here (`ac::laws::Law`): `num.literal_to_float`.
#[inline]
pub fn land(r: Rat, cx: &Cx) -> Rat {
    land_with(r, cx, lossy_literal)
}

/// [`land`] for a coefficient (a product's, `finish_product`, or a term's, `term_join`): at
/// intermediates by base's rule ([`lossy_literal`]); the reciprocal choice is the answer's
/// ([`land_answer_numbers`]). In `strict` a coefficient is no number alone: a reciprocal `1/c` is
/// written as the product's divisor `c` ([`strict_landed`]).
#[inline]
pub(super) fn land_coefficient(r: Rat, cx: &Cx) -> Rat {
    if !cx.permits(Permissive::LiteralToFloat) {
        return strict_landed(r, cx, false);
    }
    land_with(r, cx, lossy_literal)
}

#[inline]
fn land_with(r: Rat, cx: &Cx, lossy: fn(&Rat) -> Option<Rat>) -> Rat {
    if !cx.permits(Permissive::LiteralToFloat) {
        return strict_literal(r, cx);
    }
    match lossy(&r) {
        Some(s) => {
            if crate::ac::rules::folds_logged() {
                crate::ac::rules::log_fold("literal", vec![Ex::Num(r.clone())], Ex::Num(s.clone()));
            }
            // a landed number never lands again ([`lossy_literal`]); a written or pure one keeps
            // its exact value as the source of the answer's choice ([`land_answer_numbers`])
            match standing(&r) {
                Standing::Written | Standing::Pure => {
                    record_landed_from(&s, Source::Exact(r.abs()))
                }
                _ => record_landed(&s),
            }
            s
        }
        None => r,
    }
}

/// Does a literal land among `others` inside a GROUND node: are they all ground (no variable,
/// wildcard or `<constant>`)? Then it does not land ([`land`]): the fully numeric part is valued
/// whole, by the ground evaluator.
pub(super) fn in_ground<'a>(others: impl IntoIterator<Item = &'a Ex>, cx: &Cx) -> bool {
    others
        .into_iter()
        .all(|e| !e.has_measure_space(cx.view) && !e.contains_wildcard(cx.view))
}

/// [`land`] on a literal operand; any other operand is returned as it is.
#[inline]
pub(super) fn land_operand(e: Ex, cx: &Cx) -> Ex {
    match e {
        Ex::Num(r) => Ex::Num(land(r, cx)),
        e => e,
    }
}

/// [`land`] at the root of a state: a state that is one literal is that literal landed. And
/// nothing reads the answer's zero: `log(exp(t))` and `acosh(cosh(t))` collapse wherever nothing
/// reads their flat point (`release_flat`; `log(exp(x0))` is `x0` as an answer, while
/// `1/log(exp(x0))` stays), a zero product drops the factors that only gave it its sign
/// (`unsigned_zero`; `0*x0` is 0 as an answer, while `1/(0*x0)` is `inf/x0`), and a sum's sign
/// moves wherever nothing reads its zero (`release_unread`; `-ceil(x0) - floor(x1)` is
/// `-(ceil(x0) + floor(x1))` as an answer, while `1/(-ceil(x0) - floor(x1))` stays). First, in
/// `f64`, every node reads what its members confine (`release_confined`; `x0^(5/2) +
/// x0^(3/2)*x0^(3/2)` is `x0^(5/2) + x0^3`, the sum being NaN for x0 < 0 by its first term).
pub fn land_root(e: Ex, cx: &Cx) -> Ex {
    let e = release_confined(e, cx);
    let e = release_flat(e, cx);
    let e = release_unread(e, cx);
    if let Some(u) = unsigned_zero(&e, cx) {
        return u;
    }
    // ... and a sum of zero products is a zero whose sign nothing reads either.
    if let Ex::Add(v) = &e {
        if v.iter().all(|t| zero_product(t, cx)) {
            let terms: Vec<Ex> = v
                .iter()
                .map(|t| unsigned_zero(t, cx).unwrap_or_else(|| t.clone()))
                .collect();
            let settled = add(terms, cx);
            if settled != e {
                return land_root(settled, cx);
            }
        }
    }
    land_operand(e, cx)
}

/// Is `f` a zero member of a product: the literal zero, or the written negative zero?
fn zero_member(f: &Ex, view: &TokenView) -> bool {
    matches!(f, Ex::Num(r) if r.is_zero()) || is_neg_zero(f, view)
}

/// In `f64`, is `t` a ZERO PRODUCT: a product holding a zero, whose value is `+0`, `-0` or NaN at
/// every point, the zero's sign the sign of its other members (`mul.zero`)?
pub(crate) fn zero_product(t: &Ex, cx: &Cx) -> bool {
    f64_zero_signs(cx) && matches!(t, Ex::Mul(v) if v.iter().any(|f| zero_member(f, cx.view)))
}

/// Is `t` a zero product that may be `-0`: its zero the written negative zero, or a member whose
/// sign is not certainly positive?
pub(super) fn zero_of_either_sign(t: &Ex, cx: &Cx) -> bool {
    zero_product(t, cx)
        && matches!(t, Ex::Mul(v) if v.iter().any(|f| is_neg_zero(f, cx.view)
            || (!zero_member(f, cx.view) && !cx.certainly_nonneg(f))))
}

/// A zero product whose sign nothing reads, without the factors that only gave it its sign: its
/// members finite almost everywhere go and the zero is the literal zero, built as `mul` builds it
/// (the zero itself where nothing is left; the NaN of `0*log(x0)` stays). `None` where `t` is no
/// zero product, or nothing goes.
pub(crate) fn unsigned_zero(t: &Ex, cx: &Cx) -> Option<Ex> {
    if !zero_product(t, cx) {
        return None;
    }
    let Ex::Mul(v) = t else { return None };
    let carriers: Vec<Ex> = v
        .iter()
        .filter(|f| !zero_member(f, cx.view) && !cx.fin_certified(f))
        .cloned()
        .collect();
    let mut items = vec![Ex::Num(Rat::ZERO)];
    items.extend(carriers);
    let u = mul(items, cx);
    (u != *t).then_some(u)
}

/// A term of a sum that nothing reads the zeros of (`add`'s settled sum), pushed to `out` as the
/// sum takes it: a zero product without the factors that only gave it its sign (`unsigned_zero`),
/// and a zero product over a sum spread over that sum's terms, each taken the same way
/// (`x1 + 0*(2*x0 + sqrt(x0))` is `x1 + 0*sqrt(x0)`). Spread or whole, the zero products are NaN
/// at the same points (`0*inf` and `0*NaN` are NaN, `0*inf + 0*(-inf)` too) and a zero of some
/// sign elsewhere, which the sum does not read. A literal zero is no term.
pub(super) fn settle_zero_term(t: Ex, out: &mut Vec<Ex>, cx: &Cx) {
    let u = unsigned_zero(&t, cx).unwrap_or(t);
    if let Ex::Mul(v) = &u {
        if let Some((r, inner)) = factored_sum(v) {
            if r.is_zero() {
                let scaled: Option<Vec<Ex>> = inner.iter().map(|s| scale_term(s, &r, cx)).collect();
                if let Some(scaled) = scaled {
                    for s in scaled {
                        settle_zero_term(s, out, cx);
                    }
                    return;
                }
            }
        }
    }
    match u {
        Ex::Num(z) if z.is_zero() => {}
        u => out.push(u),
    }
}

/// A FACTORED SUM: a product of literals and one sum, `r * (a + b)`, as its coefficient (a refused
/// partition's members are one) and the sum's terms.
pub(super) fn factored_sum(v: &[Ex]) -> Option<(Coef, &[Ex])> {
    match v.split_last() {
        Some((Ex::Add(inner), lits))
            if !lits.is_empty() && lits.iter().all(|f| matches!(f, Ex::Num(_))) =>
        {
            let r = Coef::from_members(lits.iter().map(|f| match f {
                Ex::Num(r) => r,
                _ => unreachable!("literal members"),
            }));
            Some((r, inner.as_slice()))
        }
        _ => None,
    }
}

/// `add.unfactor`'s premise: does a factored sum `r * (a + b)` entering a sum unfactor into
/// `r*a + r*b`? The two agree at every point (a finite rational distributes over extended-real
/// sums) but where the sum's zero is read. In `f64`, float64's `a + b` is `+0` wherever it cancels,
/// and `-0` only where both terms are:
///
/// * a positive `r` keeps every zero's sign: always;
/// * a negative `r` makes `r*(a + b)` `-0` where the sum cancels, while `r*a + r*b` cancels to
///   `+0`: only where the sum holds no sign (`Law::AddUnfactor`; `-2*(ceil(x0) + floor(x1))`
///   stays whole, `-2*(x0 + x1)` unfactors), unless another addend settles the sum (`add`);
/// * a zero gives `0*(a + b)` the sign of `a + b`, which the terms' zeros do not spell
///   (`0*(x0 - x1)` is `-0` wherever `x0 < x1`, `0*x0 + 0*x1` only where both are negative): it
///   stays whole here, and spreads where the sum settles, which reads none of its zeros
///   (`settle_zero_term`).
///
/// `permissive` reads one zero: always.
pub(super) fn unfactors(r: &Coef, inner: &[Ex], cx: &Cx) -> bool {
    if !f64_zero_signs(cx) || !(r.is_zero() || r.is_negative()) {
        return true;
    }
    !r.is_zero() && Law::AddUnfactor.holds(&Ex::Add(inner.to_vec()), cx)
}

/// STRICT'S NUMBERS, written as the cheapest value strict admits for them. Strict's arithmetic
/// between numbers has one reading: a fully numeric part as written is float64's double of the
/// part or its exact value, the cheaper, decided by the parse's whole-part reading
/// (`Engine::ground_part_whole`). A number the constructors build from numbers that are no part as
/// written (`x0*a*b*c`, a spread, like terms) is a rule step with a variable (true in the reals,
/// float64 only rounding it), written by [`strict_built`]: the correctly rounded value of its
/// operation on its operands' doubles or its exact value, whichever is cheaper. Either is written
/// as its shortest decimal (float64 reads it as that double), the exact value (the real one) at an
/// equal price.
/// `x0*0.30000000000000004*0.30000000000000004` is
/// `0.09000000000000002*x0` (the exact product has 34 digits), `0.1 + 0.2` is `0.3` (the exact
/// sum is cheaper than float64's `0.30000000000000004`). Float64's value is taken only where it
/// is a normal double, or an exact zero the exact value also is: an overflow or an underflow
/// keeps the exact value. An integer stays exact (`3^40` is `12157665459056928801`): its parity
/// and its exactness are the point of it. The decimal must be a number of the f64 number domain,
/// as a written literal is (`rat::number_domain`): `3.3333333333333334e-301`, whose denominator
/// passes 2^1022, is no number there, and the exact value stays.
pub(crate) fn strict_number(exact: Rat, float: f64) -> Rat {
    if exact.is_integer() || !(float.is_normal() || (float == 0.0 && exact.is_zero())) {
        return exact;
    }
    match float_decimal(float) {
        Some(d) if mu_rat_exact(&d) < mu_rat_exact(&exact) => d,
        _ => exact,
    }
}

/// A double's shortest decimal, as a number of the f64 number domain (`None` where it is none).
fn float_decimal(float: f64) -> Option<Rat> {
    // The double's shortest decimal is a function of its bits: each thread remembers it, emptying
    // the table at 65,536 entries.
    thread_local! {
        static DECIMALS: std::cell::RefCell<rustc_hash::FxHashMap<u64, Option<Rat>>> =
            std::cell::RefCell::new(rustc_hash::FxHashMap::default());
    }
    let decimal = DECIMALS.with(|m| m.borrow().get(&float.to_bits()).cloned());
    let decimal = match decimal {
        Some(d) => d,
        None => {
            let d = {
                let _f64 = crate::ac::rat::number_domain(true);
                Rat::parse_decimal(&format!("{float:?}"))
            };
            DECIMALS.with(|m| {
                let mut m = m.borrow_mut();
                if m.len() >= 1 << 16 {
                    m.clear();
                }
                m.insert(float.to_bits(), d.clone());
            });
            d
        }
    };
    decimal
}

/// The literal partition of a sum (`Rat::partition_sum`), exact in every mode; in `strict`, where
/// the literals combine into one number, that number is a sum strict builds ([`built_sum`]).
/// Rounding only the combined number keeps every exact cancellation a later fold of the partition
/// reaches. Inside a fully numeric sum (`ground`) the partition stays exact: the part is valued
/// whole.
pub(super) fn literal_partition_sum(lits: Vec<Rat>, ground: bool, cx: &Cx) -> Vec<Rat> {
    let members: Vec<Rat> = lits.iter().filter(|m| !m.is_zero()).cloned().collect();
    let combined = members.len() >= 2 && !ground;
    let mut out = Rat::partition_sum(lits);
    if let (true, [one]) = (combined, out.as_mut_slice()) {
        *one = built_sum(&members, one.clone(), cx);
    }
    out
}

/// Record a literal partition that combined its operands into one number (a [`crate::ac::rules::Fold`]
/// of `op`), where a fire log is open.
fn log_partition(op: &'static str, operands: Option<Vec<Rat>>, out: &[Rat]) {
    if let (Some(operands), [one]) = (operands, out) {
        crate::ac::rules::log_fold(
            op,
            operands.into_iter().map(Ex::Num).collect(),
            Ex::Num(one.clone()),
        );
    }
}

/// The coefficient partition of a product (`Rat::partition_product`), exact in every mode; in
/// `strict`, where the literals combine into one number, that number is a product strict builds
/// ([`built_product`]): `0.30000000000000004*0.30000000000000004` is `0.09000000000000002`,
/// `1/3*1e300*1e-300` is `1/3`, `0.6161904304948905/2.010813809437` is float64's quotient
/// `0.30643833238215895`, and the reciprocals of `89875517873681764`, `8.854e-12` and
/// `1.380649e-23` divide by the three doubles at once, `91019782591670700` (their nearest doubles
/// multiplied would give `91019782591670690`). Inside a fully numeric product (`ground`) the
/// partition stays exact: the part is valued whole.
pub(super) fn literal_partition_product(nums: Vec<Rat>, ground: bool, cx: &Cx) -> Vec<Rat> {
    let members: Vec<Rat> = nums.iter().filter(|m| !m.is_one()).cloned().collect();
    let combined = members.len() >= 2 && !ground;
    let mut out = Rat::partition_product(nums);
    if let (true, [one]) = (combined, out.as_mut_slice()) {
        *one = built_product(&members, one.clone(), cx);
    }
    out
}

/// Does the walk write strict's numbers here: `strict`'s simplify walk (`Cx::fold_f64`), where a
/// conversion, a pattern and the measure's canon keep every number as written?
fn strict_walk(cx: &Cx) -> bool {
    cx.f64_semantics() && cx.fold_f64
}

/// THE DOUBLE FLOAT64 READS A NUMBER AT, as strict writes it: its exact spelling's reading
/// ([`spelled_f64`]: a decimal its nearest double, the reciprocal codeword `1/c` float64's quotient
/// `1/c`, a fraction of integers float64's quotient of the two), and a number of no such spelling
/// at its nearest double, the decimal strict writes
/// it as where that is cheaper; `None` where strict keeps such a number exact. Either spelling strict may write reads as this double
/// ([`strict_number`] chooses between the exact value and this double's decimal). A number the
/// input spells as a fraction reads as float64 reads that spelling ([`record_written_reading`]).
/// This is the reading of a number among other members (a product's coefficient, an operand
/// strict builds a number from); a quotient of literals the input writes alone is its one token,
/// read at its nearest double ([`strict_landed`]).
pub(crate) fn strict_spelled_reading(r: &Rat) -> Option<f64> {
    if let Some(y) = written_reading(r) {
        // a number the input spells as a fraction reads as float64 reads that spelling
        return Some(y);
    }
    spelled_f64(r).or_else(|| {
        let y = r.to_f64_nearest();
        (strict_number(r.clone(), y) != *r).then_some(y)
    })
}

/// [`strict_spelled_reading`], a number strict keeps exact at its nearest double.
pub(crate) fn strict_reading(r: &Rat) -> f64 {
    strict_spelled_reading(r).unwrap_or_else(|| r.to_f64_nearest())
}

/// A number as a factor float64 multiplies by, where strict writes it: the double of its
/// numerator and the double of its divisor. The reciprocal of a decimal `1/c` divides by `c`'s
/// double (strict prints such a factor as a divisor, `x/c`), a fraction of integers `p/q` is the
/// quotient of the two, any other number its reading ([`strict_reading`]) over one.
fn factor_doubles(r: &Rat) -> (f64, f64) {
    if r.exact_decimal().is_some() {
        return (r.to_f64_nearest(), 1.0);
    }
    if let Some(c) = r
        .abs()
        .checked_inv()
        .filter(|c| c.exact_decimal().is_some() && !c.is_integer())
    {
        return (if r.is_negative() { -1.0 } else { 1.0 }, c.to_f64_nearest());
    }
    match r.small_parts() {
        Some((p, q)) => (p as f64, q as f64),
        None => (strict_reading(r), 1.0),
    }
}

/// FLOAT64'S VALUE OF A SUM OF NUMBERS as strict writes them: each at its double
/// ([`strict_reading`]), for two float64's own sum, for more the sum of the doubles computed
/// exactly and rounded once (`rat::rounded_once`; a double that is not finite sums one at a time).
fn float_sum(members: &[Rat]) -> f64 {
    let ds: Vec<f64> = members.iter().map(strict_reading).collect();
    crate::ac::rat::rounded_once('+', &ds).unwrap_or_else(|| ds.iter().fold(0.0, |acc, d| acc + d))
}

/// FLOAT64'S VALUE OF A PRODUCT OF NUMBERS as strict writes them: their numerators' doubles over
/// their divisors' ([`factor_doubles`]), for two float64's own product or quotient
/// (`x*0.6161904304948905/2.010813809437` divides), for more the product computed exactly and
/// rounded once (`rat::rounded_quotient`; a double that is not finite multiplies one at a time).
fn float_product(members: &[Rat]) -> f64 {
    let (nums, dens): (Vec<f64>, Vec<f64>) = members.iter().map(factor_doubles).unzip();
    let dens: Vec<f64> = dens.into_iter().filter(|d| *d != 1.0).collect();
    crate::ac::rat::rounded_quotient(&nums, &dens).unwrap_or_else(|| {
        nums.iter().fold(1.0, |acc, d| acc * d) / dens.iter().fold(1.0, |acc, d| acc * d)
    })
}

/// A NUMBER STRICT BUILDS, written where it is built: float64's value
/// of the operation that builds it on its operands' doubles, as the deployed evaluator computes
/// it, or the operation's exact value where that is no dearer ([`strict_number`]), and only where
/// the exact value reads back as itself: landed as a written literal is, it stays
/// (`strict_literal`). So a number strict builds is never the exact value's nearest double unless
/// float64's value is that double, and lands unchanged wherever it lands. `float` is `None` where
/// float64 has no value of its own here; the exact value then stands.
pub(crate) fn strict_built(exact: Rat, float: Option<f64>) -> Rat {
    let Some(y) = float else {
        return exact;
    };
    let written = strict_number(exact.clone(), y);
    if written != exact
        || exact.is_integer()
        || !y.is_normal()
        || strict_number(exact.clone(), strict_reading(&exact)) == exact
    {
        return written;
    }
    float_decimal(y).unwrap_or(exact)
}

/// A SUM STRICT BUILDS from the numbers `members`, whose exact sum is `exact` ([`strict_built`],
/// [`float_sum`]), in the strict walk; the exact sum elsewhere. A fire log records it as a `+`
/// fold.
pub(crate) fn built_sum(members: &[Rat], exact: Rat, cx: &Cx) -> Rat {
    let written = if strict_walk(cx) {
        strict_built(exact.clone(), Some(float_sum(members)))
    } else {
        exact.clone()
    };
    if logs_built(&written, &exact, cx) {
        log_partition("+", Some(members.to_vec()), std::slice::from_ref(&written));
    }
    written
}

/// Does a fire log record the fold of a number built as `written`, exactly `exact`? Where a log is
/// open; in the strict walk, not for exact integer arithmetic (an integer written as the
/// operation's exact value rounds nothing: `1 + 1 + 1`, `3*(1/3)`), and, where a fold of the call
/// already wrote the number, only if the operation rounds (its exact value is not the number
/// written): a sum that adds a constant below the number's last place writes it again
/// (`11615104667943704 - 0.5229420101197773` is `11615104667943704`), and its addend is
/// part of the answer's exact value, which the monitor reads, each fold's operands by the folds
/// before it, so a reciprocal inverted twice (`pow(89.04865622109415, -1)` after
/// `pow(4.465558571422166, -3)`) reads back as the first power. Permissive logs every fold.
/// Nothing the call computes changes.
fn logs_built(written: &Rat, exact: &Rat, cx: &Cx) -> bool {
    if !crate::ac::rules::folds_logged() {
        return false;
    }
    if !strict_walk(cx) {
        return true;
    }
    !(written.is_integer() && written == exact)
        && (written != exact || !crate::ac::rules::fold_wrote(written))
}

/// A PRODUCT STRICT BUILDS from the numbers `members`, whose exact product is `exact`
/// ([`strict_built`], [`float_product`]), in the strict walk; the exact product elsewhere. A fire
/// log records it as a `*` fold.
pub(crate) fn built_product(members: &[Rat], exact: Rat, cx: &Cx) -> Rat {
    let written = if strict_walk(cx) {
        strict_built(exact.clone(), Some(float_product(members)))
    } else {
        exact.clone()
    };
    if logs_built(&written, &exact, cx) {
        log_partition("*", Some(members.to_vec()), std::slice::from_ref(&written));
    }
    written
}

/// AN EXPONENT STRICT BUILDS as the product of the numbers `members` (a power of a power,
/// `(b^r)^s` is `b^(r*s)`), exactly `exact`: [`built_product`], where float64's value keeps the
/// exact exponent's kind. An exponent whose exact value is no integer is never written as one
/// (float64's `pow(pow(x, r), s)` is NaN below zero where `x^3` is not), nor the other way.
pub(crate) fn built_exponent(members: &[Rat], exact: Rat, cx: &Cx) -> Rat {
    if members.iter().all(Rat::is_integer) || members.iter().any(|m| m.abs().is_one()) {
        return exact;
    }
    let written = built_product(members, exact.clone(), cx);
    if written.is_integer() == exact.is_integer() {
        written
    } else {
        exact
    }
}

/// [`built_exponent`] for the sum of the exponents `members` of like bases (`x^a*x^b` is
/// `x^(a + b)`), built by [`built_sum`].
pub(crate) fn built_exponent_sum(members: &[Rat], exact: Rat, cx: &Cx) -> Rat {
    if members.iter().all(Rat::is_integer) {
        return exact;
    }
    let written = built_sum(members, exact.clone(), cx);
    if written.is_integer() == exact.is_integer() {
        written
    } else {
        exact
    }
}

/// A POWER STRICT BUILDS, `base^k` for an integer `k`, whose exact value is `exact`
/// ([`strict_built`]; float64's value is the deployed evaluator's `pow` on the base's double), in
/// the strict walk; the exact power elsewhere. A fire log records it as a `ground` fold of the
/// call `pow(|base|, k)` written as the magnitude, the one operation it is (the node `base^k`
/// prints a negative power as the reciprocal of a positive one, two operations).
pub(crate) fn built_power(base: &Rat, k: &Rat, exact: Rat, cx: &Cx) -> Rat {
    if !strict_walk(cx) {
        return exact;
    }
    let float = crate::numeric::apply_op("pow", &[strict_reading(base), k.to_f64_nearest()]);
    let written = strict_built(exact.clone(), float);
    if logs_built(&written, &exact, cx) {
        // the magnitudes: float64's pow of a negative base and an integer power is the power of
        // its magnitude with the power's sign, and the reals read `pow` on a positive base
        crate::ac::rules::log_fold(
            "ground",
            vec![Ex::Fun(
                cx.view.intern("pow"),
                vec![Ex::Num(base.abs()), Ex::Num(k.clone())],
            )],
            Ex::Num(written.abs()),
        );
    }
    written
}

/// A WRITTEN LITERAL in `strict`: float64 reads it as its nearest double, so a decimal of more
/// digits than that double needs is written as the double's shortest decimal
/// (`0.1234567890123456789` is `0.12345678901234568`); an integer keeps its exact spelling
/// (its parity and its exact arithmetic are the point of it), and so does a literal whose own
/// spelling is no dearer. In the simplify walk only (`Cx::fold_f64`): a conversion, a pattern
/// and the measure's canon keep every number as written.
pub(crate) fn strict_literal(r: Rat, cx: &Cx) -> Rat {
    strict_landed(r, cx, true)
}

/// [`strict_literal`], `alone` where the number is written as one token of its own (a sum's
/// constant term, a power's or a function's operand, a state that is one number), not as a
/// product's coefficient. A product's coefficient reads as the product writes it
/// ([`strict_reading`]): `* x0 inv 32.21378754356854` is `/ x0 32.21378754356854`, which float64
/// divides by. Alone, a number is one token, which float64 reads at its nearest double:
///
/// - a quotient of two literals the input writes ([`record_written_reading`]: `/ p q`, `inv c`,
///   `pow c -1`, a one-token fraction) is the one exact number its token denotes, read there. So
///   `/ 1 3.7` is `1/3.7` and `/ 1.5 3.7` is `15/37`, read at 0.2702702702702703 and
///   0.40540540540540543, where float64's quotients of the two literals' doubles are the doubles
///   beside them (0.27027027027027023, 0.4054054054054054), as `/ 0.1 0.3` is `1/3`; and
///   `+ x0 inv 32.21378754356854` is `+ x0 0.03104260865467989`, the shortest decimal of the one
///   token `1/32.21378754356854`'s double, cheaper than the token;
/// - a number a fold builds, a fully numeric part valued whole, is float64's double of the part
///   or its exact value, the cheaper ([`strict_reading`], [`strict_number`]): `/ 4 * a b` is
///   float64's `4/(a*b)`, its exact value dearer. The exact value is one token, read at its
///   nearest double, so where it is the cheaper it is written as that double's cheapest spelling,
///   as the quotient of literals is, and a second call keeps it: `inv * 2 26.67079852507132` is
///   `0.01874709523713681`, the double of the one token `1/53.34159705014264`, whose decimal is
///   cheaper than the token.
fn strict_landed(r: Rat, cx: &Cx, alone: bool) -> Rat {
    if !cx.f64_semantics() || !cx.fold_f64 || r.is_integer() {
        return r;
    }
    let nearest = r.to_f64_nearest();
    let written = if !alone {
        strict_number(r.clone(), strict_reading(&r))
    } else {
        let y = if written_reading(&r).is_some() {
            nearest
        } else {
            strict_reading(&r)
        };
        match strict_number(r.clone(), y) {
            w if w == r => strict_number(r.clone(), nearest),
            w => w,
        }
    };
    if written != r && crate::ac::rules::folds_logged() {
        crate::ac::rules::log_fold("literal", vec![Ex::Num(r)], Ex::Num(written.clone()));
    }
    written
}

/// The double an exact number strict keeps stands for, as the serializer writes it
/// (`convert::literal_token`, `convert::literal_coefficient`): an integer or a decimal its nearest
/// double; the reciprocal codeword `1/c` float64's quotient `1/c`, the double a product that
/// writes it as its divisor (`x/c`) divides by -- alone, where the input writes it as a quotient of
/// literals, it is the one token `1/c`, which strict reads, as every evaluator does, at its
/// nearest double ([`strict_landed`]); a fraction `p/q`
/// float64's quotient of the two integers' doubles, its
/// nearest double. A fraction whose parts pass 2^53 is no number strict builds (its decimal is
/// cheaper), so it is a written one-token literal, which float64 reads at its nearest double.
/// `None` for a fraction past i128.
pub(crate) fn spelled_f64(exact: &Rat) -> Option<f64> {
    if exact.is_integer() || (decimal_spelling_wins(exact) && exact.exact_decimal().is_some()) {
        return Some(exact.to_f64_nearest());
    }
    if reciprocal_spelling_wins(exact) {
        if let Some(c) = exact
            .abs()
            .checked_inv()
            .filter(|c| c.exact_decimal().is_some())
        {
            let y = 1.0 / c.to_f64_nearest();
            return Some(if exact.is_negative() { -y } else { y });
        }
    }
    let (p, q) = exact.small_parts()?;
    const EXACT: u128 = 1 << 53;
    Some(if p.unsigned_abs() <= EXACT && q.unsigned_abs() <= EXACT {
        p as f64 / q as f64
    } else {
        exact.to_f64_nearest()
    })
}

/// The float64 value of a GROUND factor (no variable, `<constant>` or wildcard) as the deployed
/// evaluator computes it, the sign of a zero included: its spelling, the one the ground fold
/// evaluates (`convert::to_prefix`, every literal one token), through the evaluator's kernels
/// (`numeric::apply_op`). `None` for anything else, or a head no kernel evaluates.
pub(super) fn ground_value(e: &Ex, cx: &Cx) -> Option<f64> {
    if e.has_measure_space(cx.view) || e.contains_wildcard(cx.view) {
        return None;
    }
    let view = cx.view;
    let tokens = crate::ac::convert::to_prefix(e, &Cx::bare(view));
    fn node(tokens: &[Tok], at: &mut usize, view: &TokenView) -> Option<f64> {
        let t = *tokens.get(*at)?;
        *at += 1;
        let s = view.resolve_owned(t);
        match crate::operators::core_arity(&s).or_else(|| view.arity(t)) {
            Some(n) if n <= 2 => {
                let mut args = [0.0f64; 2];
                for a in args.iter_mut().take(usize::from(n)) {
                    *a = node(tokens, at, view)?;
                }
                crate::numeric::apply_op(&s, &args[..usize::from(n)])
            }
            Some(_) => None,
            None => crate::numeric::leaf_value(&s),
        }
    }
    let mut at = 0;
    let v = node(&tokens, &mut at, view)?;
    (at == tokens.len()).then_some(v)
}

/// The float64 value of a written product that is zero, in `f64`: the product of the signs of its
/// factors (`-1*0`, `0*(-2)` and `-(0)` are -0, `-1*-0.0` is +0), which the exact coefficient,
/// one zero, cannot hold, so `-0.0` (`NEG_ZERO`) where an odd number of the factors are negative
/// or the written negative zero, else `0`. A factor that is no number but ground gives the sign
/// of its float64 value (`ground_value`): `0*sin(-1)` is -0 and `sinh(-0.0)*0` is -0, as float64
/// computes them, where the zero would drop the factor and keep +0; this is the ground fold's
/// reading (`Cx::fold_f64`), so a rule file read in the canon it was certified in (`RuleCanon`),
/// which does not fold, keeps its rows. `None` outside `f64` and for
/// any other product (a factor that is neither a number nor ground and finite, or no zero
/// literal). The parse builds a written product through it; a zero the search derives keeps the
/// one zero (the region rule).
///
/// The laws applied here (`ac::laws::Law`): `num.signed_zero`.
pub(crate) fn signed_zero_product(items: &[Ex], cx: &Cx) -> Option<Ex> {
    if !cx.f64_semantics() {
        return None;
    }
    let mut zero = false;
    let mut negative = false;
    let mut ground: Vec<&Ex> = Vec::new();
    for f in items {
        match f {
            Ex::Num(r) => {
                zero |= r.is_zero();
                negative ^= r.is_negative();
            }
            f if is_neg_zero(f, cx.view) => {
                zero = true;
                negative = !negative;
            }
            f if cx.fold_f64 && !f.has_measure_space(cx.view) && !f.contains_wildcard(cx.view) => {
                ground.push(f)
            }
            _ => return None,
        }
    }
    if !zero {
        return None;
    }
    for f in ground {
        let v = ground_value(f, cx)?;
        if !v.is_finite() {
            return None;
        }
        negative ^= v.is_sign_negative();
    }
    zero.then(|| {
        if negative {
            Ex::Leaf(cx.view.intern(NEG_ZERO))
        } else {
            Ex::Num(Rat::ZERO)
        }
    })
}

/// `floor` (or `ceil`) of a rational, exactly; `None` when the result leaves `Rat`.
pub(super) fn rat_floor(r: &Rat, ceil: bool) -> Option<Rat> {
    use num_integer::Integer;
    if r.is_integer() {
        return Some(r.clone());
    }
    let (p, q) = r.big_parts();
    let f = p.div_floor(&q);
    Rat::from_big(if ceil { f + 1 } else { f }, BigInt::from(1))
}

/// PERMISSIVE'S LITERAL ARITHMETIC IS THE TABLE'S: the value of the operation `op` at literal
/// arguments (rationals, the infinities, NaN) as THE TABLE reads it in the reals' values
/// (`table::apply`), where it is exact -- a rational, an infinity, or NaN where the limit rule
/// gives no value:
/// `pow(0, -1)`, `pow(0, -2)`, `rootn(0, -2)` and `mod(1, 0)` (a division by zero),
/// `pow(1, inf)`, `pow(inf, 0)`, `pow(nan, 0)` and `mod(0, inf)` are NaN, `pow(-inf, 0)` 1,
/// `exp(-inf)` 0, `tanh(inf)` 1, `acosh(1)` 0. `None` for an approximation (a transcendental
/// value stays symbolic) or an operator the table does not know.
///
/// The table computes in the exact number domain, and its rational is the fold's only where it is
/// a number of the caller's domain (`Rat::in_number_domain`): the walk runs in the f64 domain in
/// every mode, so `pow(2, 1023)` and `pow(2, -1074)`, past 2^1022, are no fold there and stay
/// powers, as `strict`'s exact fold keeps them.
///
/// The laws applied here (`ac::laws::Law`): `num.table_fold`.
pub(super) fn table_literal_fold(op: &str, args: &[Ex]) -> Option<Ex> {
    use crate::table::{Exact, Val};
    let vals: Option<Vec<Val>> = args
        .iter()
        .map(|a| match a {
            Ex::Num(r) => Some(Val::Exact(Exact::Rat(r.clone()))),
            Ex::PosInf => Some(Val::Exact(Exact::PosInf)),
            Ex::NegInf => Some(Val::Exact(Exact::NegInf)),
            Ex::NaN => Some(Val::Exact(Exact::Undef)),
            _ => None,
        })
        .collect();
    let mut ctx = crate::table::Ctx::new(50)?;
    match crate::table::apply(op, &vals?, &mut ctx)? {
        Val::Exact(Exact::Rat(r)) if r.in_number_domain() => Some(Ex::Num(r)),
        Val::Exact(Exact::PosInf) => Some(Ex::PosInf),
        Val::Exact(Exact::NegInf) => Some(Ex::NegInf),
        Val::Exact(Exact::Undef) => Some(Ex::NaN),
        _ => None,
    }
}

/// Is `e` a literal the table reads exactly: a rational, an infinity or NaN?
pub(super) fn table_literal(e: &Ex) -> bool {
    matches!(e, Ex::Num(_) | Ex::PosInf | Ex::NegInf | Ex::NaN)
}
