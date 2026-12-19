//! `prettify`: the DISPLAY of a canonical state.
//!
//! The state stays exact; this module only decides how a reader sees it. It is a pure function
//! of the canonical expression and a digit budget `D`, and nothing inside the engine calls it or
//! reads what it writes (a source guard in the test suite holds that line). The display keeps
//! the state's structure -- its bags, divisors and function applications -- and decides only
//! how each NUMBER is written, never the structure: a number whose spelling would let reading
//! the display build another structure is written with its rest (rule 3). The one value it
//! computes is a function of numbers all shown as floats (rule 6).
//!
//! 1. **Digit budget.** A spelling's digits are the significant digits it writes: never an
//!    exponent's, never the zeros before or after them, a numerator of 1 included (`1/12`
//!    counts 3, `3/123` counts 4, `0.05` counts 1, `2500` counts 2, `2.5e307` counts 2). A
//!    number counts the same however it is written (`1000` and `1e3` count 1, `x1/200` 2).
//!    Each number is written in the first form that fits: exactly (rule 2), as a short exact
//!    sum (rule 3), or as its float (rule 3).
//! 2. **A number that fits is written exactly, as `simplify` writes it.** The budget decides
//!    only whether a number is written exactly; how an exact number is written is the core's
//!    own rule, the one `simplify`'s text follows (`convert::infix_number_parts`): an integer,
//!    the decimal where its codeword is the cheaper (`0.3*x1`, `x2 + 1/2`), the divisor where
//!    the reciprocal codeword is the price (`x1/0.333`), else `p/q` (`22*x1/7`, `5*x1/21`),
//!    each decimal numeral in rule 8's notation (`1e10`). If that spelling fits `D` it is
//!    written.
//! 3. **Else a short exact sum, otherwise one float.** A number float64 does not write
//!    exactly in its 15 digits is written `s + r` (or `s - r`) where that fits `D` in total:
//!    `s` its first significant digits and `r` the rest to its value, each written exactly as
//!    one number (`2.5e307 + 1e170`, `1 + 3e-21`, `1e20 + 1/3`), at full precision: it keeps
//!    the value. Otherwise the float64 nearest to the value, in its shortest form, as a multiplier. The
//!    display writes the value that float reads back as, by these rules (an exponent a hair
//!    from 1/2 is a square root). A number shown as a float is read as a float.
//!    With a precision `k`, the float shows `k` significant digits instead (round half to
//!    even) and no rest is written for its own sake, since the reader asked for `k` digits;
//!    that number is written by these rules as every number is (`0.175` is 7/40, written
//!    `7/40`), so the display reads back as itself.
//!    Where a spelling changes the value so that reading the display would build another
//!    structure, the number is written as the spelling and the rest, `s + r` or `s - r`
//!    ([`Choice`]; `engine::prettify` decides, by the [`shape`] the display reads back to).
//! 4. **pi**: the literal `3.141592653589793` is recognised by exact arithmetic: when `c / pi`
//!    or `c * pi` is written exactly within `D` (pi's digits not counted), the value is written
//!    with pi factored out as the symbol, `pi` (the engine's own token in the token forms):
//!    `1/(2*pi)`. In `f64` the symbol is that float, so the display reads back to the same
//!    float64 values, and the structure counts pi as a number ([`shape`]). It holds at every
//!    precision: pi is never shortened, and a precision applies to the other numbers only.
//!    The literal is written instead where the symbol would read back as another structure
//!    (`sin(x1 + 3.141592653589793)`: the canonical constructors build `sin(x1 + pi)` as
//!    `-sin(x1)`), decided as every spelling that can change the structure is (rule 3), and
//!    where the expression holds the symbol pi itself (`3.141592653589793*pi*x1`): written
//!    alike, the two would read back as one.
//! 5. **Divisors.** A float coefficient whose reciprocal is a decimal float64 holds as written
//!    joins the denominator (`x1/(243*x2)`); only a bare `x/float` becomes a multiplier
//!    (`x1/243` is `0.00411522633744856*x1`). The divisor is written in full, so with a
//!    precision only where it has no more digits than the precision.
//! 6. **Functions of floats.** A function of numbers that would all be shown as floats is one
//!    float: its float64 as the deployed evaluator computes it (`numeric::apply_op`), written as
//!    every float is, at the display's precision (`x1*exp(-381/2)` is
//!    `1.8488479557720672e-83*x1`, `1.85e-83*x1` at precision 3). It is judged bottom up, on its
//!    parts as the display writes them: `asinh(atan(c) + 0.4)` is a function of one float once
//!    `atan(c)` folds and combines with `0.4`. A function of a number written
//!    exactly stays (`sin(2)`), and so does one whose float is 0, infinite or subnormal, and
//!    one whose float would let the canonical constructors build its sum otherwise -- a number
//!    times a sum distributed over the sum it stands in (`x2 + atan(c)*(x1 + x3)`), a term
//!    collected with a like term (`x1 + x1/log(c)`); a fold that only turns a sum around
//!    (`cos(c) - x1` is `-(x1 + 0.997)`) is made. An integer power of a float the state keeps
//!    for its size is that float's power, exactly. Exponents, root indices and Bessel orders
//!    are not numbers inside it.
//! 7. **Exponents** are numbers like any other; `x^(1/n)` is `rootn(x, n)` and `x^(-1/n)` is
//!    `1/rootn(x, n)` for even `n`.
//! 8. **Layout**: one coefficient in front and ONE SLASH: every divisor of a product joins a
//!    single denominator product (`x1/(x2*exp(x3))`, `x1/(sin(x3)*(x2 + 1))`). The text
//!    `n/(d1*d2)` reads back as one joined reciprocal, so the display writes the product the
//!    canonical constructors build from the state's factors with every reciprocal joined into
//!    one -- the product reading the display back builds -- whether the state held a reciprocal
//!    per factor or a joined one (`(x2*(x3 + 1))^-1`). The joined reciprocal's number divides
//!    the coefficient and its sign stays in the denominator (`x1/(-(x2 + x3))`); beside a factor
//!    that absorbs a coefficient (a fitted constant, an infinity) its number stays there too.
//!    The denominator's members are in canonical factor order. The tagged section inverts each
//!    member on its own, so there a joined reciprocal stays one bag unless its members are
//!    numbers, variables and their powers and roots. Scientific notation from 10^6 and below
//!    10^-3 with a lowercase `e`.
//! 9. **Range**: no numbers combine to inf, 0 or a subnormal. Numbers the state keeps apart
//!    for their size (a product of two literals beyond the domain's cap) are one number, the
//!    product or sum of the values they are written at in full precision, as reading the
//!    display combines them. A literal the state keeps apart for its size is written as every
//!    number is where that is one numeral (`1.37085999584293e-299` is `1e-299` at precision 1,
//!    a 314-digit power of ten `1e313`), and as written where it would take several: reading
//!    the display back finds the one literal that stood there. Its short spelling is decided as
//!    every number's is (rule 3): where it would let reading the display build another
//!    structure, the literal is written exactly (beyond the exact domain's cap, as written).
//! 10. **Grouping** (`keep_grouping`, off by default): every sum and product is written with
//!     the grouping of SimpliPy's explicit token form, the order in which it evaluates the
//!     state. A sum's positive terms are a right-nested chain, then each subtracted term follows
//!     in turn (`p1 + (p2 + p3) - n1 - n2`); a sum of subtracted terms alone is `-n1 - (n2 + n3)`,
//!     and a number written with its rest is one term, `(s + r)`. A product's numerator and
//!     denominator are right-nested chains (`c*(x1*x2)/(x3*(x4*x5))`), which the explicit
//!     tokens write by default. At full precision every number is then written exactly, as the
//!     tokens write it (a quotient the tokens divide by stays one: `3.1415926535897e37*(x1*x2)/3313`,
//!     not its float `9.482621954692726e33`). Reading the display back, infix text or explicit
//!     tokens, then evaluates every sum and product, and every number, as the state does. By default a sum is one flat
//!     chain and an infix product one run of factors, which reading groups from the left. The
//!     tagged form writes bags, which have no order of operations, and is the same either way.

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;

use num_bigint::BigUint;

use super::convert::{infix_number_parts, NumberPlace};
use super::expr::{add, fun, mul, mul_factor_cmp, negate_term, pow, Cx, Ex};
use super::rat::{big_gcd, number_domain, Rat, CAP_BITS};
use crate::tokens::Tok;

/// The literal pi is recognised as (the float64 nearest to pi, in its shortest form).
pub const PI_LITERAL: &str = "3.141592653589793";

/// The symbol pi, as each form writes it: `pi` in infix, the engine's own token in the token
/// forms.
fn pi_symbol() -> Node {
    Node::Name("pi".to_string(), "np.pi".to_string())
}

/// How the pi factored out of a number is written (rule 4), the one place that spells it: the
/// symbol, or the literal.
fn factored_pi(symbol: bool) -> Node {
    if symbol {
        pi_symbol()
    } else {
        Node::Num(PI_LITERAL.to_string())
    }
}

/// Does `e` hold the symbol pi?
fn holds_pi(e: &Ex) -> bool {
    match e {
        Ex::Pi => true,
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().any(holds_pi),
        Ex::Pow(b, x) => holds_pi(b) || holds_pi(x),
        _ => false,
    }
}

fn pi_value() -> &'static Rat {
    static PI: OnceLock<Rat> = OnceLock::new();
    PI.get_or_init(|| {
        let _exact = number_domain(false);
        Rat::parse_decimal(PI_LITERAL).expect("the pi literal is a decimal")
    })
}

/// A display tree. Numerals are unsigned; signs live in `Neg`, in a product's `neg` flag and in
/// a sum's term flags, so each output form places them by its own doctrine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    /// A nonnegative numeral: `22`, `4.2`, `9.765625e-4`, `3.141592653589793`.
    Num(String),
    /// A name, spelled per form: `(infix, token)` -- `("pi", "np.pi")`, `("x1", "x1")`.
    Name(String, String),
    /// `-a`.
    Neg(Box<Node>),
    /// A sum: terms with a flag `true` when the term is subtracted.
    Sum(Vec<(bool, Node)>),
    /// A product `±(num...)/(±den...)`; an empty numerator is `1`, an empty denominator none.
    /// `den_neg` is a sign the denominator holds (`x1/(-(x2 + x3))`).
    Prod {
        neg: bool,
        num: Vec<Node>,
        den: Vec<Node>,
        den_neg: bool,
    },
    Pow(Box<Node>, Box<Node>),
    Call(String, Vec<Node>),
}

/// How a positive value is written.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Spelling {
    /// One exact numeral: an integer or decimal written as the core writes it, or a float that
    /// writes as a plain integer.
    Exact(String),
    /// A float (rule 3).
    Float(String),
    /// `num/den`, `num` omitted when it is 1.
    Frac { num: Option<String>, den: String },
    /// `num*pi/den`, pi written as the symbol or as the literal.
    PiNum {
        num: Option<String>,
        den: Option<String>,
        symbol: bool,
    },
    /// `num/(den*pi)`.
    PiDen {
        num: Option<String>,
        den: Option<String>,
        symbol: bool,
    },
    /// `s + r` or `s - r`: the short spelling of a number and the rest to its value, where the
    /// short spelling alone would show a short exact number it is not, or would change the
    /// expression's structure.
    Split {
        s: Box<Spelling>,
        r: Box<Spelling>,
        minus: bool,
    },
}

impl Spelling {
    /// The exact values of the numerator and of the denominator it writes, given the `value`
    /// the whole spelling reads back as.
    fn values(&self, value: &Rat) -> Option<(Rat, Rat)> {
        let _exact = number_domain(false);
        let part = |s: &Option<String>| match s {
            Some(t) => Rat::parse_decimal(t),
            None => Some(Rat::ONE),
        };
        Some(match self {
            Spelling::Exact(_) | Spelling::Float(_) | Spelling::Split { .. } => {
                (value.clone(), Rat::ONE)
            }
            Spelling::Frac { num, den } => (part(num)?, Rat::parse_decimal(den)?),
            Spelling::PiNum { num, den, .. } => (part(num)?.checked_mul(pi_value())?, part(den)?),
            Spelling::PiDen { num, den, .. } => (part(num)?, part(den)?.checked_mul(pi_value())?),
        })
    }

    /// The numerals of the numerator and of the denominator.
    fn parts(&self) -> (Vec<Node>, Vec<Node>) {
        let n = |s: &Option<String>| s.iter().map(|t| Node::Num(t.clone())).collect::<Vec<_>>();
        match self {
            Spelling::Exact(s) | Spelling::Float(s) => (vec![Node::Num(s.clone())], vec![]),
            Spelling::Frac { num, den } => (n(num), vec![Node::Num(den.clone())]),
            Spelling::PiNum { num, den, symbol } => {
                let mut top = n(num);
                top.push(factored_pi(*symbol));
                (top, n(den))
            }
            Spelling::PiDen { num, den, symbol } => {
                let mut bottom = n(den);
                bottom.push(factored_pi(*symbol));
                (n(num), bottom)
            }
            Spelling::Split { s, r, minus } => {
                let node = |sp: &Spelling| {
                    let (num, den) = sp.parts();
                    one_number(num, den)
                };
                // A rest that is a short sum itself joins the one sum: `1e20 + 1e10 + 1`.
                let mut terms = vec![(false, node(s))];
                let (mut rest, mut sign) = (&**r, *minus);
                while let Spelling::Split { s, r, minus } = rest {
                    terms.push((sign, node(s)));
                    (rest, sign) = (&**r, sign != *minus);
                }
                terms.push((sign, node(rest)));
                (vec![Node::Sum(terms)], vec![])
            }
        }
    }

    /// Does the spelling write pi as the symbol?
    fn writes_pi_symbol(&self) -> bool {
        matches!(
            self,
            Spelling::PiNum { symbol: true, .. } | Spelling::PiDen { symbol: true, .. }
        )
    }

    /// The spelling with pi written as the literal.
    fn with_pi_literal(self) -> Spelling {
        match self {
            Spelling::PiNum { num, den, .. } => Spelling::PiNum {
                num,
                den,
                symbol: false,
            },
            Spelling::PiDen { num, den, .. } => Spelling::PiDen {
                num,
                den,
                symbol: false,
            },
            other => other,
        }
    }
}

/// The form a number is written in on its own (rules 2-4), as [`Display::number_form`] answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumberForm {
    /// Exactly, as one number, as `simplify` writes it, within the budget (rule 2).
    Exact,
    /// Exactly, with pi factored out, the rest within the budget (rule 4).
    Pi,
    /// At its value, as a short exact sum within the budget (rule 3).
    Sum,
    /// As a float (rule 3): its float64 in its shortest form or at the precision, or, where no
    /// float can stand for it, its value in full (rule 9).
    Float,
}

impl NumberForm {
    /// The form's name: `"exact"`, `"pi"`, `"sum"` or `"float"`.
    pub fn name(self) -> &'static str {
        match self {
            NumberForm::Exact => "exact",
            NumberForm::Pi => "pi",
            NumberForm::Sum => "sum",
            NumberForm::Float => "float",
        }
    }
}

/// The node of a number written as numerator and denominator parts.
fn one_number(mut num: Vec<Node>, den: Vec<Node>) -> Node {
    if den.is_empty() && num.len() == 1 {
        return num.pop().unwrap();
    }
    Node::Prod {
        neg: false,
        num,
        den,
        den_neg: false,
    }
}

/// How a number whose short spelling changes its value is written (keyed by its magnitude):
/// its short spelling, exactly, or split into the short spelling and the rest to its value --
/// the rest written by the same rules, at full precision, or exactly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Choice {
    #[default]
    Short,
    Exact,
    Split,
    SplitFull,
    SplitExact,
}

/// How the rest of a split is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rest {
    /// By the display's rules, at its precision.
    Short,
    /// By the display's rules at full precision: its float's shortest decimal.
    Full,
    /// Exactly.
    Exact,
}

/// The magnitude of a number whose short spelling changes its value: a value of the exact domain,
/// or the value `p/q` (lowest terms, both positive) of a literal beyond its cap, which only a
/// literal the state keeps apart for its size holds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Magnitude {
    Rat(Rat),
    Big(num_bigint::BigInt, num_bigint::BigInt),
}

/// The choice for each number, and the choice of every number not named. A literal beyond the
/// exact domain's cap is written short or as written: every choice but `Short` writes it as
/// written.
#[derive(Clone, Debug, Default)]
pub struct Choices {
    named: rustc_hash::FxHashMap<Rat, Choice>,
    big: rustc_hash::FxHashMap<(num_bigint::BigInt, num_bigint::BigInt), Choice>,
    rest: Choice,
}

impl Choices {
    /// `choice` for every number.
    pub fn all(choice: Choice) -> Self {
        Choices {
            named: Default::default(),
            big: Default::default(),
            rest: choice,
        }
    }

    pub fn set(&mut self, magnitude: Magnitude, choice: Choice) {
        match magnitude {
            Magnitude::Rat(r) => self.named.insert(r, choice),
            Magnitude::Big(p, q) => self.big.insert((p, q), choice),
        };
    }

    fn get(&self, magnitude: &Rat) -> Choice {
        self.named.get(magnitude).copied().unwrap_or(self.rest)
    }

    fn get_big(&self, magnitude: &(num_bigint::BigInt, num_bigint::BigInt)) -> Choice {
        self.big.get(magnitude).copied().unwrap_or(self.rest)
    }
}

/// The exact spelling of a positive value: the numerals of its numerator and denominator as the
/// core writes them (the numerator `None` for a 1 the text leaves out), and the digits they
/// write, a numerator of 1 counted where the text leaves it out (`x1/12` counts 3).
#[derive(Clone, Debug)]
struct ExactParts {
    num: Option<String>,
    den: Option<String>,
    digits: usize,
}

impl ExactParts {
    fn spelling(self) -> Spelling {
        match (self.num, self.den) {
            (Some(n), None) => Spelling::Exact(n),
            (num, Some(den)) => Spelling::Frac { num, den },
            (None, None) => unreachable!("an exact spelling writes a numeral"),
        }
    }
}

/// The magnitude of the value a numeral the display writes reads as: of the exact domain, or past
/// its cap as `p/q` in lowest terms.
fn written_magnitude(text: &str) -> Option<Magnitude> {
    let (p, q) = super::rat::token_rational(text)?;
    let (p, q) = (
        num_bigint::BigInt::from(p.magnitude().clone()),
        num_bigint::BigInt::from(q.magnitude().clone()),
    );
    let _exact = number_domain(false);
    if let Some(r) = Rat::from_big(p.clone(), q.clone()) {
        return Some(Magnitude::Rat(r));
    }
    let g = big_gcd(&p, &q);
    Some(Magnitude::Big(p / &g, q / &g))
}

/// The form of a number beyond the exact domain's cap, `p/q` (`q != 0`), which the canonical
/// state never holds and the display writes by its digits alone: `Exact` where its decimal, or else its
/// fraction `p/q` in lowest terms, fits the digit budget by rule 1's count (`1e400` counts 1),
/// `Float` otherwise. No short sum and no pi are recognised there.
pub(crate) fn digits_form(
    p: &num_bigint::BigInt,
    q: &num_bigint::BigInt,
    digits: usize,
) -> NumberForm {
    use num_traits::{One, Zero};
    if p.is_zero() {
        return NumberForm::Exact;
    }
    let g = big_gcd(p, q);
    let (p, q) = ((p / &g).magnitude().clone(), (q / &g).magnitude().clone());
    // a terminating decimal: q = 2^a 5^b, the value m / 10^max(a, b)
    let (mut rest, mut a, mut b) = (q.clone(), 0usize, 0usize);
    let (two, five) = (
        num_bigint::BigUint::from(2u8),
        num_bigint::BigUint::from(5u8),
    );
    while (&rest % &two).is_zero() {
        rest /= &two;
        a += 1;
    }
    while (&rest % &five).is_zero() {
        rest /= &five;
        b += 1;
    }
    let count = if rest.is_one() {
        let t = a.max(b);
        let m = p * num_traits::pow(two, t - a) * num_traits::pow(five, t - b);
        significant_of(&m.to_string())
    } else {
        significant_of(&p.to_string()) + significant_of(&q.to_string())
    };
    if count <= digits {
        NumberForm::Exact
    } else {
        NumberForm::Float
    }
}

/// The text of a positive number beyond the exact domain's cap (a numerator or denominator past
/// 2^1100), by its digits alone, and whether it writes the number's value: a decimal whose
/// significant digits fit the budget, exactly; else, at a precision `k`, its first `k` significant
/// digits (half to even), another value. In rule 8's notation (`1e400`, `3.3e-401`). `None` where
/// neither applies.
fn big_literal_text(
    p: &num_bigint::BigInt,
    q: &num_bigint::BigInt,
    digits: usize,
    precision: Option<usize>,
) -> Option<(String, bool)> {
    use num_bigint::BigInt;
    use num_integer::Integer;
    use num_traits::{One, Zero};
    let (p, q) = (
        BigInt::from(p.magnitude().clone()),
        BigInt::from(q.magnitude().clone()),
    );
    if p.is_zero() || q.is_zero() {
        return None;
    }
    let ten = |n: i64| num_traits::pow(BigInt::from(10u8), n as usize);
    // the leading exponent `e`, 10^e <= p/q < 10^(e+1)
    let at_least = |e: i64| {
        if e >= 0 {
            p >= &q * ten(e)
        } else {
            &p * ten(-e) >= q
        }
    };
    let mut e = ((p.bits() as f64 - q.bits() as f64) * std::f64::consts::LOG10_2).floor() as i64;
    while !at_least(e) {
        e -= 1;
    }
    while at_least(e + 1) {
        e += 1;
    }
    // the value as `n * 10^t` with `k` significant digits in `n`, and whether that is exact
    let scaled = |k: usize| -> (BigInt, i64, bool) {
        let t = e - k as i64 + 1;
        let (num, den) = if t >= 0 {
            (p.clone(), &q * ten(t))
        } else {
            (&p * ten(-t), q.clone())
        };
        let (n, r) = num.div_rem(&den);
        (n, t, r.is_zero())
    };
    // the exact decimal's significant digits, where it is a decimal (q = 2^a 5^b; p/q is in
    // lowest terms): those of the integer m = p/q 10^max(a, b), counted on its digits once (a
    // search over the count, one division each, would take time cubic in the literal's size)
    let (mut rest, mut twos, mut fives) = (q.clone(), 0usize, 0usize);
    for (f, count) in [(2u8, &mut twos), (5u8, &mut fives)] {
        while (&rest % f).is_zero() {
            rest /= f;
            *count += 1;
        }
    }
    let exact_digits = rest.is_one().then(|| {
        let t = twos.max(fives);
        let m = &p
            * num_traits::pow(BigInt::from(2u8), t - twos)
            * num_traits::pow(BigInt::from(5u8), t - fives);
        significant_of(&m.to_string())
    });
    let (n, t, exact) = match (precision, exact_digits) {
        (_, Some(d)) if d <= digits => {
            let (n, t, _) = scaled(d);
            (n, t, true)
        }
        (Some(k), d) if d.is_none_or(|d| d > k) => {
            let (mut n, t, _) = scaled(k);
            let (num, den) = if t >= 0 {
                (p.clone(), &q * ten(t))
            } else {
                (&p * ten(-t), q.clone())
            };
            let twice = (num - &n * &den) * 2u8;
            if twice > den || (twice == den && n.is_odd()) {
                n += 1u8;
            }
            (n, t, false)
        }
        _ => return None,
    };
    // `n * 10^t` in the notation: its digits without trailing zeros, the point after the first
    let raw = n.to_string();
    let body = raw.trim_end_matches('0');
    let lead = t + raw.len() as i64 - 1;
    if (-3..6).contains(&lead) {
        let _exact = number_domain(false);
        let value = if t >= 0 {
            Rat::from_big(n * ten(t), BigInt::one())
        } else {
            Rat::from_big(n, ten(-t))
        };
        return value.map(|v| (float_text(&v), exact));
    }
    let (head, tail) = body.split_at(1);
    let point = if tail.is_empty() { "" } else { "." };
    Some((format!("{head}{point}{tail}e{lead}"), exact))
}

/// The significant digits a numeral writes (rule 1): the digits of its mantissa from the first
/// nonzero one to the last, never an exponent's (`2.5e307` counts 2, `0.05` counts 1, `2500`
/// counts 2 and `40` counts 1, as `2.5e3` and `4e1` do).
fn significant_of(s: &str) -> usize {
    let mantissa = s.split(['e', 'E']).next().unwrap_or(s);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    digits.trim_matches('0').len().max(1)
}

/// A numeral of an exact spelling in the display's notation (rule 8): a decimal is written as a
/// float of its value would be (`10000000000` is `1e10`, `0.0001` is `1e-4`), the same value.
fn notated(s: String) -> String {
    let _exact = number_domain(false);
    match Rat::parse_decimal(&s) {
        Some(r) if !r.is_zero() && r.decimal_parts().is_some() => float_text(&r),
        _ => s,
    }
}

/// float64's decimal precision (`DBL_DIG`): every decimal of at most 15 significant digits is
/// the shortest spelling of its nearest float64.
const DBL_DIG: usize = f64::DIGITS as usize;

/// Is `a` a decimal of at most [`DBL_DIG`] significant digits? Its float then writes it exactly
/// and short (`1905`, `1.0001`), and rule 3's short sum is not for it (`2000 - 95`); a longer
/// number (`2.500000000000001e30`, `0.30000000000000004`) or one with no decimal (`1e20 + 1/3`)
/// is a short number and a rest where that fits.
fn short_decimal(a: &Rat) -> bool {
    let _exact = number_domain(false);
    a.decimal_parts()
        .is_some_and(|p| p.mantissa.digits().len() <= DBL_DIG)
}

/// `a > 0` rounded to its first `k >= 1` significant digits, half to even, exactly.
fn round_significant(a: &Rat, k: usize) -> Option<Rat> {
    use num_bigint::BigInt;
    use num_integer::Integer;
    let _exact = number_domain(false);
    let (p, q) = a.big_parts();
    let ten = |n: i64| num_traits::pow(BigInt::from(10u8), n as usize);
    // `a >= 10^e`, the leading exponent found from the bit lengths and corrected
    let at_least = |e: i64| {
        if e >= 0 {
            p >= &q * ten(e)
        } else {
            &p * ten(-e) >= q
        }
    };
    let mut e = ((p.bits() as f64 - q.bits() as f64) * std::f64::consts::LOG10_2).floor() as i64;
    while !at_least(e) {
        e -= 1;
    }
    while at_least(e + 1) {
        e += 1;
    }
    let t = e - k as i64 + 1;
    let (num, den) = if t >= 0 {
        (p, q * ten(t))
    } else {
        (p * ten(-t), q)
    };
    let (mut n, r) = num.div_rem(&den);
    let twice = r * 2u8;
    if twice > den || (twice == den && n.is_odd()) {
        n += 1u8;
    }
    if t >= 0 {
        Rat::from_big(n * ten(t), BigInt::from(1u8))
    } else {
        Rat::from_big(n, ten(-t))
    }
}

fn power_of(base: u32, k: usize) -> BigUint {
    num_traits::pow(BigUint::from(base), k)
}

/// The exact spelling of a positive value `a` at `place` when it fits `d` significant digits
/// (rules 1 and 2): the core's own spelling (`convert::infix_number_parts`), its decimal
/// numerals in the display's notation ([`notated`]), counted by [`significant_of`].
fn exact_fit(a: &Rat, d: usize, place: NumberPlace) -> Option<ExactParts> {
    let (num, den) = infix_number_parts(a, place);
    let (num, den) = (num.map(notated), den.map(notated));
    let digits = match (&num, &den) {
        (Some(n), den) => significant_of(n) + den.as_deref().map_or(0, significant_of),
        (None, Some(den)) => 1 + significant_of(den),
        (None, None) => return None,
    };
    (digits <= d).then_some(ExactParts { num, den, digits })
}

/// The float form of an exact decimal `s` (rule 8): positional between 10^-3 (inclusive) and
/// 10^6 (exclusive), else `d.ddde<exp>`.
fn float_text(s: &Rat) -> String {
    let parts = s
        .decimal_parts()
        .expect("a shortest float spelling is a finite decimal");
    let digits = parts.mantissa.digits();
    let len = digits.len() as i64;
    let lead = parts.exp + len - 1;
    let sign = if parts.negative { "-" } else { "" };
    if !(-3..6).contains(&lead) {
        let (head, tail) = digits.split_at(1);
        let point = if tail.is_empty() { "" } else { "." };
        return format!("{sign}{head}{point}{tail}e{lead}");
    }
    if parts.exp >= 0 {
        return format!("{sign}{digits}{}", "0".repeat(parts.exp as usize));
    }
    let k = (-parts.exp) as usize;
    if digits.len() > k {
        let (i, f) = digits.split_at(digits.len() - k);
        format!("{sign}{i}.{f}")
    } else {
        format!("{sign}0.{digits:0>k$}")
    }
}

/// The spelling of a float `s` (an exact decimal): an integer where it writes as one.
fn float_spelling(s: Rat) -> (Spelling, Rat) {
    let text = float_text(&s);
    if s.is_integer() && !text.contains('e') {
        return (Spelling::Exact(text), s);
    }
    (Spelling::Float(text), s)
}

/// The exact decimal `s` rounded to `k >= 1` significant digits, half to even.
fn significant(s: &Rat, k: usize) -> Option<Rat> {
    let _exact = number_domain(false);
    let parts = s.decimal_parts()?;
    let digits = parts.mantissa.digits();
    if digits.len() <= k {
        return Some(s.clone());
    }
    let drop = digits.len() - k;
    let m: BigUint = digits.parse().ok()?;
    let unit = power_of(10, drop);
    let (mut q, r) = (&m / &unit, &m % &unit);
    let half = &unit / BigUint::from(2u32);
    if r > half || (r == half && q.bit(0)) {
        q += 1u32;
    }
    let sign = if parts.negative { "-" } else { "" };
    Rat::parse_decimal(&format!("{sign}{q}e{}", parts.exp + drop as i64))
}

/// Is `y` a float the display may write: finite, nonzero and normal (rule 9)?
fn writable(y: f64) -> bool {
    y.is_finite() && y.abs() >= f64::MIN_POSITIVE
}

/// How a coefficient is written: as rule 5's divisor (its node and the reciprocal it writes),
/// or by a spelling and the value it reads back as.
enum Written {
    Divisor(Node, Rat),
    Spelled(Spelling, Rat),
}

/// How a product's divisors are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One denominator product for every divisor (infix text and explicit tokens).
    OneDenominator,
    /// A tagged section, which inverts each member on its own.
    Sections,
}

/// The short sums of [`Display::short_sum`], by value and budget, with the digits each writes.
type ShortSums = rustc_hash::FxHashMap<(Rat, usize), Option<(Spelling, usize)>>;

/// The short spellings of [`Display::spell_short_form`], by value and place. A spelling is a
/// function of the display's budget, precision and number domain alone, not of its choices, so
/// the displays of one state that differ in their choices share them
/// ([`Display::with_spellings`]): deciding the numbers whose short spelling changes their value
/// takes a display per trial, and spelling every number anew in each took most of its time.
#[derive(Clone, Default)]
pub struct Spellings(std::rc::Rc<RefCell<SpellingMap>>);

/// A short spelling by value and place: the spelling, the value it writes and its form.
type SpellingMap = rustc_hash::FxHashMap<(Rat, NumberPlace), (Spelling, Rat, NumberForm)>;

/// The values a display writes its numbers at ([`Display::with_census`]).
#[derive(Default)]
struct Census {
    /// Each value written, and the first number written at it.
    at: rustc_hash::FxHashMap<Magnitude, Partner>,
    /// The values at which two numbers are written.
    shared: rustc_hash::FxHashSet<Magnitude>,
    /// The literals the f64 domain keeps apart, the magnitude whose short spelling the display
    /// notes for each (none where its spelling is at its value), and the values they are
    /// written at.
    apart: Vec<(Tok, Option<Magnitude>, Magnitude)>,
}

/// A number as the census tells numbers apart: a number of the domain by its magnitude, as
/// reading tells them apart (two of one value are one number), and a literal the f64 domain
/// keeps apart by its token, as the state does (`7e307` and `7.0e307` are two literals of one
/// value, `x1^7e307 + x1^7.0e307` two terms).
#[derive(Clone, PartialEq, Eq, Hash)]
enum Partner {
    Number(Magnitude),
    Literal(Tok),
}

/// The literals a display writes as written, by their tokens ([`Display::with_as_given`]).
pub type AsGiven = rustc_hash::FxHashSet<Tok>;

/// The DISPLAY of one canonical state under a digit budget.
pub struct Display<'a, 'v> {
    cx: &'a Cx<'v>,
    digits: usize,
    /// The significant digits a float shows (`None`: the shortest decimal of its float64).
    precision: Option<usize>,
    layout: Layout,
    /// Set while rebuilding when a sum keeps terms apart that its rebuild would collect.
    kept_apart: Cell<bool>,
    /// How each number whose short spelling changes its value is written.
    choices: Choices,
    /// The values a split writes where its rest is shortened: written split as well, so a
    /// rebuilt coefficient keeps the split.
    derived: RefCell<rustc_hash::FxHashMap<Rat, Choice>>,
    /// The magnitudes whose short spelling changes their value, in the order first written.
    changed: RefCell<Vec<Magnitude>>,
    /// The magnitudes in `changed`.
    noted: RefCell<rustc_hash::FxHashSet<Magnitude>>,
    /// Where on ([`Display::with_census`]), the values the numbers are written at.
    census: Option<RefCell<Census>>,
    /// The literals written as written, by their tokens ([`Display::with_as_given`]).
    as_given: AsGiven,
    /// The literal whose number is being written: the census counts its numbers as that
    /// literal, not as a number of the domain alike with it.
    literal: Cell<Option<Tok>>,
    /// Set while a number is spelled only to learn the value it reads as, not written.
    unwritten: Cell<bool>,
    /// The expression displayed holds the symbol pi (rule 4).
    holds_pi: Cell<bool>,
    /// A number is written with pi factored out as the symbol.
    wrote_pi_symbol: Cell<bool>,
    /// A function of floats folded (rule 6), or numbers combined at the values they are
    /// written at (rule 9): the display writes a number where the state holds another
    /// expression.
    folds: Cell<bool>,
    /// A numeric literal leaf is written with other text than its token (rule 8): reading the
    /// display back gives the leaf that text, or a number of the domain where the text is one.
    respells: Cell<bool>,
    /// Sums and products are written with the grouping of the explicit token form (rule 10).
    keep_grouping: bool,
    /// The number domain the display reads back in (f64: `f64` and `permissive`).
    f64_domain: bool,
    /// The short sums found, by value and budget (rule 3).
    sums: RefCell<ShortSums>,
    /// The short spellings found, by value and place.
    spellings: Spellings,
}

impl<'a, 'v> Display<'a, 'v> {
    pub fn new(cx: &'a Cx<'v>, digits: usize, precision: Option<usize>, layout: Layout) -> Self {
        Display {
            cx,
            digits,
            precision,
            layout,
            kept_apart: Cell::new(false),
            choices: Choices::default(),
            derived: RefCell::new(Default::default()),
            changed: RefCell::new(Vec::new()),
            noted: RefCell::new(Default::default()),
            census: None,
            as_given: AsGiven::default(),
            literal: Cell::new(None),
            unwritten: Cell::new(false),
            holds_pi: Cell::new(false),
            wrote_pi_symbol: Cell::new(false),
            folds: Cell::new(false),
            respells: Cell::new(false),
            keep_grouping: false,
            f64_domain: super::rat::f64_numbers(),
            sums: RefCell::new(Default::default()),
            spellings: Spellings::default(),
        }
    }

    /// The display at full precision, with the same budget, layout and number domain.
    fn at_full_precision(&self) -> Display<'a, 'v> {
        let mut full = Display::new(self.cx, self.digits, None, self.layout);
        full.f64_domain = self.f64_domain;
        full
    }

    /// The display with every sum and product written with the grouping of the explicit token
    /// form (rule 10) where `on`. A tagged section writes bags, which have no grouping.
    pub fn with_grouping(mut self, on: bool) -> Self {
        self.keep_grouping = on && self.layout == Layout::OneDenominator;
        self
    }

    /// The display with `choices` for the numbers whose short spelling changes their value.
    pub fn with_choices(mut self, choices: Choices) -> Self {
        self.choices = choices;
        self
    }

    /// The display sharing `spellings` with the displays of the same budget, precision, layout
    /// and number domain ([`Spellings`]).
    pub fn with_spellings(mut self, spellings: Spellings) -> Self {
        self.spellings = spellings;
        self
    }

    /// The display noting the value each number is written at, which reading gives it
    /// ([`Display::written_alike`]).
    pub fn with_census(mut self) -> Self {
        self.census = Some(RefCell::new(Census::default()));
        self
    }

    /// The display writing the literals of `given` as written, whatever their choices.
    pub fn with_as_given(mut self, given: AsGiven) -> Self {
        self.as_given = given;
        self
    }

    /// The literals the f64 domain keeps apart (rule 8) that the display writes at a value
    /// another number is also written at, another literal of the same value included: reading
    /// the display back takes the two for one number. Their tokens, and the magnitudes whose
    /// short spelling the display noted for them. Empty without a census.
    pub fn written_alike(&self) -> (AsGiven, rustc_hash::FxHashSet<Magnitude>) {
        let Some(census) = &self.census else {
            return Default::default();
        };
        let census = census.borrow();
        let alike = || (census.apart.iter()).filter(|(_, _, at)| census.shared.contains(at));
        (
            alike().map(|(t, _, _)| *t).collect(),
            alike().filter_map(|(_, m, _)| m.clone()).collect(),
        )
    }

    /// The literals the f64 domain keeps apart (rule 8) whose written text is a number of the
    /// domain where reading the display, or displaying what it reads, would combine that number
    /// where the display does not: as the coefficient of a term that another term of its sum is
    /// alike to once both coefficients are numbers, which reading collects
    /// (`1.0010000000000000000000003e-299*x1^2 + 1.0040000000000000000000003e-299*x1^2` written
    /// `1.001e-299*x1^2 + 1.004e-299*x1^2` reads back as one term), or inside a function of
    /// numbers, which the display of the reading folds (rule 6), where the literal was a leaf
    /// (`sin(1.37085999584293e-299)*x1` written `x1*sin(1.371e-299)` displays again as
    /// `1.371e-299*x1`). Their tokens, and the magnitudes whose short spelling the display noted
    /// for them. Each is written as written, without a trial: the trials would break the
    /// structure at each one in turn. (Beside another number in a product or a sum such a
    /// literal is combined by the display itself, at the values written (rule 9), and that
    /// display reads back as it is.) Empty without a census.
    pub fn combining(&self, e: &Ex) -> (AsGiven, rustc_hash::FxHashSet<Magnitude>) {
        let Some(census) = &self.census else {
            return Default::default();
        };
        let census = census.borrow();
        let numbers: AsGiven = (census.apart.iter())
            .filter(|(_, _, at)| reads_as_number(at))
            .map(|(t, _, _)| *t)
            .collect();
        if numbers.is_empty() {
            return Default::default();
        }
        let mut out = AsGiven::default();
        combined_in(e, &numbers, &mut out);
        let noted = (census.apart.iter())
            .filter(|(t, _, _)| out.contains(t))
            .filter_map(|(_, m, _)| m.clone())
            .collect();
        (out, noted)
    }

    /// Note, where the census is on, that the number of magnitude `number` is written at the
    /// value `at`.
    fn count(&self, number: &Magnitude, at: Magnitude) {
        let partner = match self.literal.get() {
            Some(t) => Partner::Literal(t),
            None => Partner::Number(number.clone()),
        };
        self.count_written(partner, at);
    }

    /// Note, where the census is on, that the literal `token`, which the f64 domain keeps apart,
    /// is written at the value `at`; `noted`: the magnitude whose short spelling the display
    /// notes for it, if any.
    fn count_literal(&self, token: Tok, noted: Option<Magnitude>, at: Magnitude) {
        if self.census.is_none() || self.unwritten.get() {
            return;
        }
        self.count_written(Partner::Literal(token), at.clone());
        if let Some(census) = &self.census {
            census.borrow_mut().apart.push((token, noted, at));
        }
    }

    fn count_written(&self, number: Partner, at: Magnitude) {
        let Some(census) = &self.census else { return };
        if self.unwritten.get() {
            return;
        }
        let mut census = census.borrow_mut();
        match census.at.get(&at) {
            Some(first) if *first != number => {
                census.shared.insert(at);
            }
            Some(_) => {}
            None => {
                census.at.insert(at, number);
            }
        }
    }

    /// Does the display write a number with pi factored out as the symbol? The symbol reads
    /// back as a factor, which takes its own place in the canonical order of a sum's terms.
    pub fn pi_symbol_written(&self) -> bool {
        self.wrote_pi_symbol.get()
    }

    /// Does the display write a number where the state holds another expression: a function of
    /// floats folded (rule 6), or numbers combined at the values they are written at (rule 9)?
    /// That number reads back with its own place in the canonical order and orientation.
    pub fn folds(&self) -> bool {
        self.folds.get()
    }

    /// Does the display write a numeric literal leaf with other text than its token? The text
    /// reads back as a leaf of its own, whose place in the canonical order is its text's
    /// (`1.0000000000000000000000001e400*7e307*x1` is written `1e400*7e307*x1`, which reads back
    /// as `7e307*1e400*x1`), or as a number of the domain, which reading combines with the
    /// numbers beside it (`x1^(1.0000000000000000000003e-299 + 22/7)` is written
    /// `x1^(1e-299 + 22/7)`, which reads back as `x1^3.142857142857143`).
    pub fn respells(&self) -> bool {
        self.respells.get()
    }

    /// The magnitudes whose short spelling changes their value, in the order first written.
    pub fn changed(&self) -> Vec<Magnitude> {
        self.changed.borrow().clone()
    }

    /// The structure the display keeps: the shape of `e` after the display's folds of functions
    /// of floats (rule 6) and, with one denominator, its layout (rule 8: the product reading the
    /// one-slash display back builds, its numbers as the choices write them).
    pub fn kept_shape(&self, e: &Ex) -> String {
        let folded = self.folded(e);
        match self.layout {
            Layout::OneDenominator => shape(&self.rebuild(&folded), self.cx),
            Layout::Sections => shape(&folded, self.cx),
        }
    }

    /// The spelling of a positive value at `place` and the value that spelling reads back as:
    /// its short spelling (rules 2-4), or, where that changes its value, as the choices say.
    fn spell(&self, a: &Rat, place: NumberPlace) -> (Spelling, Rat) {
        let short = self.spell_short(a, place);
        self.choose(a, short)
    }

    /// `f`, spelling numbers only to learn the values they read as: the census does not count
    /// them, as the display does not write them there.
    fn unwritten<T>(&self, f: impl FnOnce() -> T) -> T {
        let was = self.unwritten.replace(true);
        let out = f();
        self.unwritten.set(was);
        out
    }

    /// Note `a` as a number whose short spelling changes its value.
    fn note(&self, a: &Rat) {
        let m = Magnitude::Rat(a.clone());
        if self.noted.borrow_mut().insert(m.clone()) {
            self.changed.borrow_mut().push(m);
        }
    }

    /// Note a literal beyond the exact domain's cap, of magnitude `p/q` (lowest terms), as a number
    /// whose short spelling changes its value, and answer whether the choices write it short.
    fn note_big(&self, p: num_bigint::BigInt, q: num_bigint::BigInt) -> bool {
        let key = (p, q);
        let short = self.choices.get_big(&key) == Choice::Short;
        let m = Magnitude::Big(key.0, key.1);
        if self.noted.borrow_mut().insert(m.clone()) {
            self.changed.borrow_mut().push(m);
        }
        short
    }

    /// The choice for the number `a`.
    fn choice(&self, a: &Rat) -> Choice {
        let derived = self.derived.borrow().get(a).copied();
        derived.unwrap_or_else(|| self.choices.get(a))
    }

    /// The spelling of `a > 0` given its short spelling: that spelling where it keeps `a`'s
    /// value, else as the choices say.
    fn choose(&self, a: &Rat, short: (Spelling, Rat)) -> (Spelling, Rat) {
        self.count(&Magnitude::Rat(a.clone()), Magnitude::Rat(short.1.clone()));
        let short = self.pi_written(a, short);
        if short.1 == *a {
            return short;
        }
        self.note(a);
        match self.choice(a) {
            Choice::Short => short,
            Choice::Exact => (self.exact_spelling(a), a.clone()),
            Choice::Split => self
                .split(a, short, Rest::Short)
                .unwrap_or_else(|| (self.exact_spelling(a), a.clone())),
            Choice::SplitFull => self
                .split(a, short, Rest::Full)
                .unwrap_or_else(|| (self.exact_spelling(a), a.clone())),
            Choice::SplitExact => self
                .split(a, short, Rest::Exact)
                .unwrap_or_else(|| (self.exact_spelling(a), a.clone())),
        }
    }

    /// A short spelling with pi factored out, as it is written (rule 4). The symbol reads back as
    /// a multiple of pi, which the canonical constructors can build otherwise than the number
    /// (`sin(x1 + pi)` is `-sin(x1)`), so a number written with it is decided as one whose
    /// short spelling changes its value: the symbol as its short spelling, the literal
    /// otherwise. Where the expression holds the symbol itself, the literal.
    fn pi_written(&self, a: &Rat, (sp, value): (Spelling, Rat)) -> (Spelling, Rat) {
        if !sp.writes_pi_symbol() {
            return (sp, value);
        }
        if self.holds_pi.get() {
            return (sp.with_pi_literal(), value);
        }
        self.note(a);
        match self.choice(a) {
            Choice::Short => {
                self.wrote_pi_symbol.set(true);
                (sp, value)
            }
            _ => (sp.with_pi_literal(), value),
        }
    }

    /// Rule 3's short sum: `a > 0` written at its value as `s + r` (or `s - r`) within `d`
    /// significant digits in total, `s` the value rounded to its first `k` significant digits
    /// (the fewest that work) and `r = a - s` the rest, each written exactly as one number:
    /// `2.5e307 + 1e170`, `1 + 3e-21`, `1e20 + 1/3`. Each part is a number of the display's
    /// domain, so the sum reads back as `a`. With the digits it writes.
    fn short_sum(&self, a: &Rat, d: usize) -> Option<(Spelling, usize)> {
        if d < 2 {
            return None;
        }
        let key = (a.clone(), d);
        if let Some(found) = self.sums.borrow().get(&key) {
            return found.clone();
        }
        let found = (|| {
            let _exact = number_domain(false);
            for k in 1..d {
                let Some(s) = round_significant(a, k) else {
                    continue;
                };
                let Some(r) = a.checked_add(&s.checked_neg()?) else {
                    continue;
                };
                if r.is_zero() || !self.admissible(&s) || !self.admissible(&r) {
                    continue;
                }
                let Some(sf) = exact_fit(&s, d - 1, NumberPlace::Alone) else {
                    continue;
                };
                let left = d - sf.digits;
                let magnitude = r.abs();
                if let Some(rf) = exact_fit(&magnitude, left, NumberPlace::Alone) {
                    let digits = sf.digits + rf.digits;
                    let spelling = Spelling::Split {
                        s: Box::new(sf.spelling()),
                        r: Box::new(rf.spelling()),
                        minus: r.is_negative(),
                    };
                    return Some((spelling, digits));
                }
            }
            None
        })();
        self.sums.borrow_mut().insert(key, found.clone());
        found
    }

    /// Is `r` a number of the display's domain, which reading the display builds as one?
    fn admissible(&self, r: &Rat) -> bool {
        let _domain = number_domain(self.f64_domain);
        let (p, q) = r.big_parts();
        Rat::from_big(p, q).is_some()
    }

    /// `a` written as its short spelling `s` and the rest `r = a - s`, the rest written as
    /// `rest` says. A rest that is shortened leaves the split's value apart from `a`; that value
    /// is written split as well.
    fn split(&self, a: &Rat, short: (Spelling, Rat), rest: Rest) -> Option<(Spelling, Rat)> {
        let _exact = number_domain(false);
        let (s, s_value) = short;
        let r = a.checked_add(&s_value.checked_neg()?)?;
        if r.is_zero() || s_value.is_zero() {
            return None;
        }
        let magnitude = r.abs();
        let (r_spelling, r_value) = match rest {
            Rest::Exact => (self.exact_spelling(&magnitude), magnitude),
            Rest::Short => self.spell_short(&magnitude, NumberPlace::Alone),
            Rest::Full => self
                .at_full_precision()
                .spell_short(&magnitude, NumberPlace::Alone),
        };
        let minus = r.is_negative();
        let value = if minus {
            s_value.checked_add(&r_value.checked_neg()?)?
        } else {
            s_value.checked_add(&r_value)?
        };
        if value.is_negative() || value.is_zero() {
            return None;
        }
        if value != *a {
            let choice = match rest {
                Rest::Short => Choice::Split,
                Rest::Full => Choice::SplitFull,
                Rest::Exact => Choice::SplitExact,
            };
            self.derived.borrow_mut().insert(value.clone(), choice);
        }
        let spelling = Spelling::Split {
            s: Box::new(s),
            r: Box::new(r_spelling),
            minus,
        };
        Some((spelling, value))
    }

    /// The short spelling of a positive value at `place` and the value it reads back as (rules
    /// 2-4): exactly, with pi factored out, as a short exact sum, or as its float, the first
    /// that fits the budget.
    fn spell_short(&self, a: &Rat, place: NumberPlace) -> (Spelling, Rat) {
        let (spelling, value, _) = self.spell_short_form(a, place);
        (spelling, value)
    }

    /// The form the display writes a value `a` in at `place` (rules 2-4), the number on its
    /// own: [`Display::spell_short`]'s own decision, the first form that fits the budget. It is
    /// the form of the number wherever its short spelling keeps the expression's structure;
    /// where it would not, the expression writes the number with its rest (rule 3), and a float
    /// coefficient of a product with a divisor can be written as that divisor (rule 5). 0 is
    /// written exactly.
    pub(crate) fn number_form(&self, a: &Rat, place: NumberPlace) -> NumberForm {
        if a.is_zero() {
            return NumberForm::Exact;
        }
        self.spell_short_form(&a.abs(), place).2
    }

    /// [`Display::spell_short`] with the form it takes: the one place the display decides a
    /// number's form, so [`Display::number_form`] answers the decision the display makes.
    fn spell_short_form(&self, a: &Rat, place: NumberPlace) -> (Spelling, Rat, NumberForm) {
        let key = (a.clone(), place);
        if let Some(found) = self.spellings.0.borrow().get(&key) {
            return found.clone();
        }
        let found = self.spell_short_form_anew(a, place);
        self.spellings.0.borrow_mut().insert(key, found.clone());
        found
    }

    /// [`Display::spell_short_form`], computed.
    fn spell_short_form_anew(&self, a: &Rat, place: NumberPlace) -> (Spelling, Rat, NumberForm) {
        let _exact = number_domain(false);
        if let Some(f) = exact_fit(a, self.digits, place) {
            return (f.spelling(), a.clone(), NumberForm::Exact);
        }
        // pi is recognised by exact arithmetic and written in full at every precision, so the
        // display reads back to the same multiple of it.
        if let Some(sp) = self.pi_fit(a, place) {
            return (sp, a.clone(), NumberForm::Pi);
        }
        // A short exact sum, for a number float64 does not write exactly in its 15 decimal
        // digits, at full precision: a precision asks for a float of `k` digits instead.
        if self.precision.is_none() && !short_decimal(a) {
            if let Some((sp, _)) = self.short_sum(a, self.digits) {
                return (sp, a.clone(), NumberForm::Sum);
            }
        }
        let y = a.to_f64_nearest();
        let Some(s) = Rat::shortest_reading_as(y).filter(|_| writable(y)) else {
            // Rule 9: no float can stand for it (only exact-domain values get here).
            return (self.exact_spelling(a), a.clone(), NumberForm::Float);
        };
        // The value the display writes: the float's shortest decimal, or its `k` significant
        // digits. It is written as that number is, by these same rules, so the display reads
        // back as itself (`0.175` is 7/40, written `7/40`). Either way `a` is shown as a float.
        let shown = self.shortened(&s).unwrap_or(s);
        if shown != *a {
            let (spelling, value, _) = self.spell_short_form(&shown, place);
            return (spelling, value, NumberForm::Float);
        }
        let (spelling, value) = float_spelling(shown);
        (spelling, value, NumberForm::Float)
    }

    /// A float `s` (an exact decimal) at the display's precision: `k` significant digits.
    /// `None` without a precision, or where the shortened value would leave the range a float
    /// may be written in (rule 9).
    fn shortened(&self, s: &Rat) -> Option<Rat> {
        let k = self.precision?;
        let r = significant(s, k)?;
        writable(r.to_f64_nearest()).then_some(r)
    }

    /// Rule 4: `a` with the literal pi factored out, when the rest is written exactly within
    /// the budget: `a / pi` in front of the literal, or `a * pi` over it, whichever writes fewer
    /// digits. The rest is the coefficient of a product with the literal in it: beside the
    /// literal in front of it, and beside the factors of `place` over it.
    fn pi_fit(&self, a: &Rat, place: NumberPlace) -> Option<Spelling> {
        let pi = pi_value();
        let fit = |r: Option<Rat>, place| r.and_then(|r| exact_fit(&r, self.digits, place));
        let over = fit(
            pi.checked_inv().and_then(|inv| a.checked_mul(&inv)),
            NumberPlace::Coefficient { plain: true },
        );
        let beside = match place {
            NumberPlace::Coefficient { plain } => plain,
            NumberPlace::Alone | NumberPlace::Exponent => false,
        };
        let times = fit(
            a.checked_mul(pi),
            NumberPlace::Coefficient { plain: beside },
        );
        let unit = |f: ExactParts| (f.num.filter(|n| n != "1"), f.den);
        match (over, times) {
            (Some(o), t) if t.as_ref().is_none_or(|t| o.digits < t.digits) => {
                let (num, den) = unit(o);
                Some(Spelling::PiNum {
                    num,
                    den,
                    symbol: true,
                })
            }
            (_, Some(t)) => {
                let (num, den) = unit(t);
                Some(Spelling::PiDen {
                    num,
                    den,
                    symbol: true,
                })
            }
            _ => None,
        }
    }

    /// A value no float can stand for, written exactly (the exact domain only).
    fn exact_spelling(&self, a: &Rat) -> Spelling {
        if a.decimal_parts().is_some() {
            return Spelling::Float(float_text(a));
        }
        // each numeral in rule 8's notation, as rule 2 writes an exact number
        Spelling::Frac {
            num: Some(notated(a.numer_string())),
            den: notated(a.denom_string()),
        }
    }

    /// The node of a signed value on its own, and the value it reads back as.
    fn number(&self, r: &Rat) -> (Node, Rat) {
        self.number_at(r, NumberPlace::Alone)
    }

    /// The node of a signed value at `place`, and the value it reads back as.
    fn number_at(&self, r: &Rat, place: NumberPlace) -> (Node, Rat) {
        if r.is_zero() {
            return (Node::Num("0".to_string()), Rat::ZERO);
        }
        let (sp, value) = self.spell(&r.abs(), place);
        let (num, den) = sp.parts();
        let node = if den.is_empty() && num.len() == 1 {
            num.into_iter().next().unwrap()
        } else {
            Node::Prod {
                neg: false,
                num,
                den,
                den_neg: false,
            }
        };
        if r.is_negative() {
            (negate(node), value.checked_neg().unwrap_or(value))
        } else {
            (node, value)
        }
    }

    /// The display of a canonical expression: its functions of floats folded (rule 6), then,
    /// with one denominator, the display of the expression reading that display back builds
    /// ([`Display::rebuild`]).
    pub fn node(&self, e: &Ex) -> Node {
        self.holds_pi.set(holds_pi(e));
        let e = self.folded(e);
        match self.layout {
            Layout::OneDenominator => self.write(&self.rebuild(&e)),
            Layout::Sections => self.write(&e),
        }
    }

    /// `e` with its functions of floats folded (rule 6), bottom up: a subexpression is judged
    /// with its parts as the display writes them, so a function of a sum whose own function
    /// folded and combined with a float (`asinh(atan(c) + 0.4)`) is a function of one float.
    /// A changed expression is built again by the canonical constructors, as reading the
    /// display back builds it; a sum's numbers combine only under rule 9, and a fold that would
    /// let the sum's constructor change its shape is not made ([`Display::folded_sum`]).
    fn folded(&self, e: &Ex) -> Ex {
        let cx = self.cx;
        let all = |v: &[Ex]| -> Vec<Ex> { v.iter().map(|x| self.folded(x)).collect() };
        let inner = match e {
            Ex::Fun(f, args) => {
                let w = all(args);
                if w == *args {
                    e.clone()
                } else {
                    fun(*f, w, cx)
                }
            }
            Ex::Pow(b, x) => {
                let (b2, x2) = (self.folded(b), self.folded(x));
                if b2 == **b && x2 == **x {
                    e.clone()
                } else {
                    pow(b2, x2, cx)
                }
            }
            Ex::Mul(v) => {
                let w = all(v);
                if w == *v {
                    e.clone()
                } else {
                    mul(w, cx)
                }
            }
            Ex::Add(v) => {
                let w = all(v);
                if w == *v {
                    e.clone()
                } else {
                    self.folded_sum(v, w)
                }
            }
            other => other.clone(),
        };
        match self.fold(&inner) {
            Some(v) => {
                self.folds.set(true);
                Ex::Num(v)
            }
            None => inner,
        }
    }

    /// A sum of folded terms `w` (of the terms `v`): its numbers combined into one under rule 9,
    /// then built by the canonical constructor. A fold that would let the constructor change
    /// the sum's shape -- distribute a number over a sum (`x2 + atan(c)*(x1 + x3)`), collect like
    /// terms (`x1 + x1/log(c)`) -- would change its structure, so the last term that folded is
    /// written as it stands: first its own factors that fold to numbers, then the whole term,
    /// until the constructor keeps the shape.
    fn folded_sum(&self, v: &[Ex], mut w: Vec<Ex>) -> Ex {
        loop {
            if let Some(built) = self.sum_kept(w.clone()) {
                return built;
            }
            let Some(i) = (0..w.len()).rev().find(|&i| w[i] != v[i]) else {
                return Ex::Add(w);
            };
            let top = self.unfolded_factors(&v[i]);
            w[i] = if top != w[i] { top } else { v[i].clone() };
        }
    }

    /// The sum of the terms `w`, its numbers combined into one under rule 9 and built by the
    /// canonical constructor; `None` where the constructor changes its shape.
    fn sum_kept(&self, w: Vec<Ex>) -> Option<Ex> {
        let (numbers, mut terms): (Vec<Ex>, Vec<Ex>) =
            w.into_iter().partition(|t| matches!(t, Ex::Num(_)));
        let values: Vec<Rat> = numbers
            .iter()
            .filter_map(|t| match t {
                Ex::Num(r) => Some(r.clone()),
                _ => None,
            })
            .collect();
        match self.combined(&values, Rat::checked_add) {
            Some(c) if values.len() > 1 => terms.push(Ex::Num(c)),
            _ => terms.extend(numbers),
        }
        if terms.len() < 2 {
            return Some(add(terms, self.cx));
        }
        // The constructor keeps the sum where it builds the same shape: it may turn the sum
        // around (`-x1 - 0.5` is `-(x1 + 0.5)`, a sign is no structure), but not distribute a
        // number over a sum or collect terms.
        let built = add(terms.clone(), self.cx);
        (shape(&built, self.cx) == shape(&Ex::Add(terms), self.cx)).then_some(built)
    }

    /// The term `t` with its folds, except that a factor of it that would fold to a number stays
    /// as it stands.
    fn unfolded_factors(&self, t: &Ex) -> Ex {
        let Ex::Mul(factors) = t else {
            return t.clone();
        };
        let w: Vec<Ex> = factors
            .iter()
            .map(|f| match self.folded(f) {
                Ex::Num(_) if !matches!(f, Ex::Num(_)) => f.clone(),
                g => g,
            })
            .collect();
        mul(w, self.cx)
    }

    /// Rule 6: the number a ground expression stands for when it holds a function and every
    /// number inside it would be shown as a float; `None` where it does not fold, and where its
    /// float is 0, infinite or subnormal (rule 9).
    fn fold(&self, e: &Ex) -> Option<Rat> {
        if let Ex::Pow(b, x) = e {
            if let (Ex::Num(base), Ex::Num(k)) = (&**b, &**x) {
                if k.is_integer() {
                    // A power the state keeps for its size: once its base is shown as a float,
                    // the power of that float is a number like any other, combined exactly.
                    if base.is_zero() || !self.shown_as_float(base) {
                        return None;
                    }
                    let _exact = number_domain(false);
                    let full = self.at_full_precision();
                    let (_, shown) = full.spell_short(&base.abs(), NumberPlace::Alone);
                    let shown = if base.is_negative() {
                        shown.checked_neg()?
                    } else {
                        shown
                    };
                    let v = shown.checked_pow_integer(k)?;
                    return writable(v.to_f64_nearest()).then_some(v);
                }
            }
        }
        if matches!(e, Ex::Num(_)) || !ground(e) || !holds_function(e) {
            return None;
        }
        let mut numbers = Vec::new();
        numbers_inside(e, self.cx, &mut numbers);
        if numbers.is_empty()
            || numbers
                .iter()
                .any(|r| r.is_zero() || !self.shown_as_float(r))
        {
            return None;
        }
        let y = evaluate(e, self.cx)?;
        if !writable(y) {
            return None;
        }
        Rat::shortest_reading_as(y)
    }

    /// Would the number `r` be shown as a float (rule 3), at any precision?
    fn shown_as_float(&self, r: &Rat) -> bool {
        let full = self.at_full_precision();
        matches!(
            full.spell_short(&r.abs(), NumberPlace::Alone).0,
            Spelling::Float(_)
        )
    }

    /// The expression reading its one-denominator display back builds: bottom up, every product
    /// with one denominator ([`Display::one_denominator`]), every function, power and sum built
    /// again by the canonical constructors. A sum whose terms that rebuild would collect keeps
    /// its terms apart, as the expression holds them: the display collects nothing.
    fn rebuild(&self, e: &Ex) -> Ex {
        let cx = self.cx;
        match e {
            Ex::Fun(f, args) => fun(*f, args.iter().map(|a| self.rebuild(a)).collect(), cx),
            Ex::Pow(b, x) if positive(e, cx).is_some() => {
                let r = Ex::Pow(Box::new(self.rebuild(b)), x.clone());
                self.one_denominator(std::slice::from_ref(&r)).unwrap_or(r)
            }
            Ex::Pow(b, x) => pow(self.rebuild(b), self.rebuild(x), cx),
            Ex::Mul(v) => {
                let outer = self.kept_apart.replace(false);
                let mut factors: Vec<Ex> = Vec::new();
                for f in v {
                    // A reciprocal factor is laid out with the product it divides.
                    let rebuilt = match f {
                        Ex::Pow(b, x) if positive(f, cx).is_some() => {
                            Ex::Pow(Box::new(self.rebuild(b)), x.clone())
                        }
                        _ => self.rebuild(f),
                    };
                    match rebuilt {
                        Ex::Mul(inner) => factors.extend(inner),
                        other => factors.push(other),
                    }
                }
                // Reading a sum kept apart would collect it: such a product stays as it is.
                let apart = self.kept_apart.get();
                self.kept_apart.set(outer || apart);
                let laid = if apart {
                    None
                } else {
                    self.one_denominator(&factors)
                };
                laid.unwrap_or_else(|| mul(factors, cx))
            }
            Ex::Add(v) => {
                let terms: Vec<Ex> = v.iter().map(|t| self.rebuild(t)).collect();
                let built = add(terms.clone(), cx);
                let kept = match &built {
                    Ex::Add(t) => t.len(),
                    Ex::Num(z) if z.is_zero() => 0,
                    _ => 1,
                };
                if kept == terms.len() {
                    built
                } else {
                    self.kept_apart.set(true);
                    Ex::Add(terms)
                }
            }
            other => other.clone(),
        }
    }

    /// The display of an expression as it stands.
    fn write(&self, e: &Ex) -> Node {
        let view = self.cx.view;
        let name = |i: &str, t: &str| Node::Name(i.to_string(), t.to_string());
        match e {
            Ex::Num(r) => self.number(r).0,
            Ex::Pi => pi_symbol(),
            Ex::E => name("e", "np.e"),
            Ex::PosInf => name("inf", "float(\"inf\")"),
            Ex::NegInf => Node::Neg(Box::new(name("inf", "float(\"inf\")"))),
            Ex::NaN => name("nan", "float(\"nan\")"),
            Ex::Const(_) => name("<constant>", "<constant>"),
            Ex::Leaf(t) => self.leaf_number_node(e).unwrap_or_else(|| {
                let s = view.resolve_owned(*t);
                Node::Name(s.clone(), s)
            }),
            Ex::Fun(f, args) => Node::Call(
                view.resolve_owned(*f),
                args.iter().map(|a| self.write(a)).collect(),
            ),
            // A power is a product of one member, laid out as every product is.
            Ex::Pow(..) => self.product(std::slice::from_ref(e)),
            Ex::Add(v) => self.sum(v),
            Ex::Mul(v) => self.product(v),
        }
    }

    /// A NUMBER KEPT APART FOR ITS SIZE, a numeric literal the f64 number domain holds as the leaf
    /// it is written as (a numerator or denominator beyond 2^1022), written as every number is
    /// (rules 1 to 4 and 8), its value read in the exact domain, wherever that writes it as one
    /// numeral: `1.37085999584293e-299` is `1e-299` at precision 1, a 314-digit power of ten is
    /// `1e313`. Where the number's spelling takes several numerals (`5e-324` is `1/2e323` on
    /// its own), the literal is written as written, so that reading the display back finds the
    /// one literal that stood there. A float with no normal double, which rule 9 writes exactly,
    /// is at a precision its first `k` significant digits, a decimal no double has to stand for
    /// (`1.2345678e-310` is `1e-310` at precision 1). Beyond the exact domain's cap (2^1100), by
    /// its digits alone ([`big_literal_text`]). A spelling at another value is the number's short
    /// spelling, noted as every such one is and written only where the choices say so: the number
    /// is otherwise written exactly, or as written, so that the display keeps the structure.
    /// `None` for any other expression.
    fn leaf_number_node(&self, e: &Ex) -> Option<Node> {
        let node = self.leaf_number_written(e)?;
        let Ex::Leaf(t) = e else { return Some(node) };
        let text = match &node {
            Node::Num(s) => Some(s.clone()),
            Node::Neg(inner) => match &**inner {
                Node::Num(s) => Some(format!("-{s}")),
                _ => None,
            },
            _ => None,
        };
        if !self.cx.view.with_str(*t, |s| text.as_deref() == Some(s)) {
            self.respells.set(true);
        }
        Some(node)
    }

    /// [`Display::leaf_number_node`]'s numeral.
    fn leaf_number_written(&self, e: &Ex) -> Option<Node> {
        let (p, q) = leaf_number(e, self.cx)?;
        let token = match e {
            Ex::Leaf(t) => Some(*t),
            _ => None,
        };
        // Written alike with another number, the literal is written as written.
        if token.is_some_and(|t| self.as_given.contains(&t)) {
            return None;
        }
        let _exact = number_domain(false);
        // Each literal is counted at the value its text reads as, whichever way it is written:
        // another literal can be written at that value, as written, exactly or short.
        let census = token.filter(|_| self.census.is_some());
        let Some(r) = Rat::from_big(p.clone(), q.clone()) else {
            let spelled = big_literal_text(&p, &q, self.digits, self.precision);
            let own = || {
                let magnitude =
                    |n: &num_bigint::BigInt| num_bigint::BigInt::from(n.magnitude().clone());
                let (p, q) = (magnitude(&p), magnitude(&q));
                let g = big_gcd(&p, &q);
                (p / &g, q / &g)
            };
            if let Some(t) = census {
                let (noted, at) = match &spelled {
                    Some((text, true)) => (None, written_magnitude(text)),
                    Some((text, false)) => {
                        let (p, q) = own();
                        (Some(Magnitude::Big(p, q)), written_magnitude(text))
                    }
                    None => {
                        let (p, q) = own();
                        (None, Some(Magnitude::Big(p, q)))
                    }
                };
                if let Some(at) = at {
                    self.count_literal(t, noted, at);
                }
            }
            let (text, exact) = spelled?;
            if !exact {
                let (p, q) = own();
                if !self.note_big(p, q) {
                    return None;
                }
            }
            return Some(Node::Num(text));
        };
        let subnormal_float = !writable(r.to_f64_nearest())
            && self.number_form(&r, NumberPlace::Alone) == NumberForm::Float;
        let rounded = self
            .precision
            .filter(|_| subnormal_float)
            .and_then(|k| round_significant(&r.abs(), k))
            .filter(|s| *s != r.abs());
        // the value its short spelling reads as
        let at = match (census, &rounded) {
            (None, _) => None,
            (Some(_), Some(s)) => Some(s.clone()),
            (Some(_), None) => Some(self.spell_short(&r.abs(), NumberPlace::Alone).1),
        };
        let count = |at: Rat| {
            if let Some(t) = census {
                let noted = (at != r.abs()).then(|| Magnitude::Rat(r.abs()));
                self.count_literal(t, noted, Magnitude::Rat(at));
            }
        };
        if let Some(s) = rounded {
            self.note(&r.abs());
            if self.choice(&r.abs()) == Choice::Short {
                count(s.clone());
                let node = Node::Num(float_text(&s));
                return Some(if r.is_negative() { negate(node) } else { node });
            }
        }
        let was = self.literal.replace(token);
        let (node, _) = self.number(&r);
        self.literal.set(was);
        let one_numeral = match &node {
            Node::Num(_) => true,
            Node::Neg(inner) => matches!(&**inner, Node::Num(_)),
            _ => false,
        };
        // A spelling of several numerals leaves the literal written as written.
        if let Some(at) = at {
            count(if one_numeral { at } else { r.abs() });
        }
        one_numeral.then_some(node)
    }

    /// A product member: `(true, b^k)` for a divisor `b^-k`, else `(false, node)`.
    fn factor(&self, f: &Ex) -> (bool, Node) {
        if let Ex::Pow(b, x) = f {
            if let Ex::Num(r) = &**x {
                if !matches!(&**b, Ex::Num(z) if z.is_zero()) {
                    let (_, k) = self.unwritten(|| self.number_at(r, NumberPlace::Exponent));
                    return if k.is_negative() {
                        (true, self.power(b, &k.abs()))
                    } else {
                        (false, self.power(b, &k))
                    };
                }
            }
            return (
                false,
                Node::Pow(Box::new(self.write(b)), Box::new(self.write(x))),
            );
        }
        (false, self.write(f))
    }

    /// `b^k` for a positive exponent as displayed: `b` alone for 1, an even root for `1/n`.
    fn power(&self, b: &Ex, k: &Rat) -> Node {
        if k.is_one() {
            return self.write(b);
        }
        if k.numer().is_one() && k.denom().is_even_integer() {
            return Node::Call(
                "rootn".to_string(),
                vec![self.write(b), Node::Num(k.denom().numer_string())],
            );
        }
        Node::Pow(
            Box::new(self.write(b)),
            Box::new(self.number_at(k, NumberPlace::Exponent).0),
        )
    }

    /// The display of the product `v` as it stands.
    fn product(&self, v: &[Ex]) -> Node {
        // `-(a - b)` reads as `b - a`, as in every canonical printer, but where the sum may
        // vanish on a region, whose zero's sign is the negation's (`sum_holds_its_sign`).
        if let [Ex::Num(r), Ex::Add(terms)] = v {
            if *r == Rat::NEG_ONE && !crate::ac::expr::sum_holds_its_sign(&v[1], self.cx) {
                if let Some(flipped) = terms
                    .iter()
                    .map(|t| negate_term(t, self.cx))
                    .collect::<Option<Vec<_>>>()
                {
                    return self.sum(&flipped);
                }
            }
        }
        // A fitted constant or an infinity absorbs a coefficient beside it, so a joined
        // reciprocal's number cannot move out to the coefficient there.
        let absorbs = v.iter().any(absorbs_a_coefficient);
        let mut numbers: Vec<Rat> = Vec::new();
        // The numbers of the joined reciprocals taken apart: they divide the coefficient.
        let mut divisors: Vec<Rat> = Vec::new();
        let mut num: Vec<Node> = Vec::new();
        let mut den: Vec<(Ex, Node)> = Vec::new();
        let mut den_neg = false;
        for f in v {
            if let Ex::Num(r) = f {
                numbers.push(r.clone());
            } else if let Some(members) = joined_reciprocal(f).filter(|m| self.takes_apart(m)) {
                for m in members {
                    match m {
                        Ex::Num(r) if absorbs && self.layout == Layout::OneDenominator => {
                            den_neg ^= r.is_negative();
                            den.push((m.clone(), self.number(&r.abs()).0));
                        }
                        Ex::Num(r) => divisors.push(r.clone()),
                        _ => {
                            // A divisor of the joined product multiplies: `1/(a/b)` is `b/a`.
                            let (is_den, node) = self.factor(m);
                            if is_den {
                                num.push(node);
                            } else {
                                den.push((m.clone(), node));
                            }
                        }
                    }
                }
            } else {
                let (is_den, node) = self.factor(f);
                match positive(f, self.cx).filter(|_| is_den) {
                    Some(key) => den.push((key, node)),
                    None => num.push(node),
                }
            }
        }
        let view = self.cx.view;
        den.sort_by(|(a, _), (b, _)| mul_factor_cmp(a, b, view));
        let den: Vec<Node> = den.into_iter().map(|(_, node)| node).collect();
        // In one denominator a joined reciprocal's sign stays where the state holds it.
        if self.layout == Layout::OneDenominator {
            den_neg ^= divisors.iter().filter(|r| r.is_negative()).count() % 2 == 1;
            divisors = divisors.iter().map(Rat::abs).collect();
        }
        let mut neg = false;
        let mut lead: Vec<Node> = Vec::new();
        let mut lead_den: Vec<Node> = Vec::new();
        match self.coefficient_of(&numbers, &divisors) {
            Some(c) => {
                neg = c.is_negative();
                // Counted where it is written: a coefficient that reads as 1 is not.
                let a = Magnitude::Rat(c.abs());
                match self
                    .unwritten(|| self.coefficient(&c.abs(), !num.is_empty(), !den.is_empty()))
                {
                    Written::Divisor(d, inv) => {
                        if let Some(w) = inv.checked_inv() {
                            self.count(&a, Magnitude::Rat(w));
                        }
                        lead_den.push(d);
                    }
                    Written::Spelled(sp, value) => {
                        if !value.is_one() {
                            self.count(&a, Magnitude::Rat(value));
                            let (n, d) = sp.parts();
                            lead = n;
                            lead_den = d;
                        }
                    }
                }
            }
            None => {
                // Numbers whose product leaves the range (rule 9): each its own.
                for r in &numbers {
                    let (s, node) = split_neg(self.number(r).0);
                    neg ^= s;
                    lead.push(node);
                }
                for r in &divisors {
                    let (s, node) = split_neg(self.number(r).0);
                    neg ^= s;
                    lead_den.push(node);
                }
            }
        }
        lead.extend(num);
        lead_den.extend(den);
        if lead_den.is_empty() && lead.len() == 1 && !den_neg {
            let only = lead.pop().unwrap();
            return if neg { negate(only) } else { only };
        }
        Node::Prod {
            neg,
            num: lead,
            den: lead_den,
            den_neg,
        }
    }

    /// The product `v` with one denominator: the product the canonical constructors build from
    /// the display of `v` -- its factors, the coefficient as written, and every reciprocal (its
    /// own `b^-k` and the members of a joined one, `(m1*m2)^-1`) in one joined reciprocal --
    /// which is the product reading the display back builds. `None` when `v` has no reciprocal.
    fn one_denominator(&self, v: &[Ex]) -> Option<Ex> {
        let cx = self.cx;
        let absorbs = v.iter().any(absorbs_a_coefficient);
        let mut numbers: Vec<Rat> = Vec::new();
        let mut divisors: Vec<Rat> = Vec::new();
        let mut items: Vec<Ex> = Vec::new();
        let mut den: Vec<Ex> = Vec::new();
        for f in v {
            if let Ex::Num(r) = f {
                numbers.push(r.clone());
                continue;
            }
            match positive(f, cx) {
                Some(Ex::Mul(members)) => {
                    for m in members {
                        match (&m, positive(&m, cx)) {
                            (Ex::Num(r), _) if !absorbs => divisors.push(r.clone()),
                            // A divisor of the joined product multiplies: `1/(a/b)` is `b/a`.
                            (_, Some(p)) => items.push(p),
                            _ => den.push(m),
                        }
                    }
                }
                Some(p) => den.push(p),
                None => items.push(f.clone()),
            }
        }
        if den.is_empty() && divisors.is_empty() {
            return None;
        }
        let den_neg = divisors.iter().filter(|r| r.is_negative()).count() % 2 == 1;
        let magnitudes: Vec<Rat> = divisors.iter().map(Rat::abs).collect();
        match self.coefficient_of(&numbers, &magnitudes) {
            Some(c) => {
                // The coefficient as the display writes it: its numerator beside the factors,
                // its denominator in the joined reciprocal, which keeps the sign it holds.
                let (top, bottom) =
                    self.unwritten(|| self.written(&c.abs(), !items.is_empty(), !den.is_empty()))?;
                items.push(Ex::Num(if c.is_negative() {
                    top.checked_neg()?
                } else {
                    top
                }));
                den.push(Ex::Num(if den_neg {
                    bottom.checked_neg()?
                } else {
                    bottom
                }));
            }
            None => {
                items.extend(numbers.into_iter().map(Ex::Num));
                den.extend(divisors.into_iter().map(Ex::Num));
            }
        }
        items.push(pow(mul(den, cx), Ex::Num(Rat::NEG_ONE), cx));
        Some(mul(items, cx))
    }

    /// The exact numerator and denominator a coefficient `a > 0` is written with: its spelling's
    /// parts, or rule 5's divisor. `plain`: the product has a factor beside it.
    fn written(&self, a: &Rat, plain: bool, has_den: bool) -> Option<(Rat, Rat)> {
        match self.coefficient(a, plain, has_den) {
            Written::Divisor(_, inv) => Some((Rat::ONE, inv)),
            Written::Spelled(_, value) if value.is_one() => Some((Rat::ONE, Rat::ONE)),
            Written::Spelled(sp, value) => sp.values(&value),
        }
    }

    /// How a coefficient `a > 0` is written: rule 5's divisor, or a spelling. `plain`: the
    /// product has a factor beside it; `has_den`: it has a divisor. A divisor that writes `a`
    /// at its value is no change of it; one that writes a shortened value is the short choice.
    fn coefficient(&self, a: &Rat, plain: bool, has_den: bool) -> Written {
        let short = self.spell_short(a, NumberPlace::Coefficient { plain });
        if !short.1.is_one() {
            if let Some((node, inv)) = self.divisor(&short.0, a, has_den) {
                let kept = inv.checked_inv().is_some_and(|w| w == *a);
                if !kept {
                    self.note(a);
                }
                if kept || self.choice(a) == Choice::Short {
                    return Written::Divisor(node, inv);
                }
            }
        }
        let (sp, value) = self.choose(a, short);
        Written::Spelled(sp, value)
    }

    /// Is a joined reciprocal with these members taken apart into the denominator? Always with
    /// one denominator; in a tagged section, which inverts each member on its own, only when its
    /// members are numbers, variables and their powers and roots.
    fn takes_apart(&self, members: &[Ex]) -> bool {
        self.layout == Layout::OneDenominator || self.group_members(members)
    }

    /// Are the members of a joined reciprocal all numbers, and positive powers and roots of
    /// variables and symbols?
    fn group_members(&self, members: &[Ex]) -> bool {
        members.iter().all(|m| match m {
            Ex::Num(_) => true,
            Ex::Pow(b, x) => matches!(&**x, Ex::Num(k) if !k.is_negative()) && self.groupable(b),
            other => self.groupable(other),
        })
    }

    /// Is `b` a variable or a symbol, or an even root of one?
    fn groupable(&self, b: &Ex) -> bool {
        let base = match b {
            Ex::Fun(r, args) if self.cx.view.tok_is(*r, "rootn") => &args[0],
            other => other,
        };
        match base {
            Ex::Pi | Ex::E => true,
            Ex::Leaf(t) => {
                self.cx.view.sigil(*t) == 0
                    && !self.cx.view.with_str(*t, crate::utils::looks_numeric)
            }
            _ => false,
        }
    }

    /// Rule 5: a float coefficient whose reciprocal float64 holds as written joins the
    /// denominator as that decimal, when the product has one. The divisor is written in full,
    /// so it reads back as the coefficient; with a precision only where it has no more digits.
    fn divisor(&self, sp: &Spelling, mag: &Rat, has_den: bool) -> Option<(Node, Rat)> {
        let Spelling::Float(_) = sp else { return None };
        if !has_den || mag.is_integer() {
            return None;
        }
        let _exact = number_domain(false);
        let inv = mag.checked_inv()?;
        inv.decimal_parts()?;
        let y = inv.to_f64_nearest();
        if !(writable(y) && Rat::shortest_reading_as(y).as_ref() == Some(&inv)) {
            return None;
        }
        if self.shortened(&inv).is_some_and(|r| r != inv) {
            return None;
        }
        Some((Node::Num(float_text(&inv)), inv))
    }

    /// Numbers combined into one as reading the display back combines them (rule 9): exactly,
    /// or, where their exact result is no number of the domain (it holds more digits than the
    /// domain's cap), at the values they are written at in full precision, which reading the
    /// display combines (`c1*c2*x1` with `c1` of 300 digits is one float times `x1`).
    fn combined(&self, numbers: &[Rat], op: fn(&Rat, &Rat) -> Option<Rat>) -> Option<Rat> {
        combine(numbers, op).or_else(|| {
            if numbers.len() < 2 {
                return None;
            }
            let c = combine(&self.shown_values(numbers)?, op)?;
            self.folds.set(true);
            Some(c)
        })
    }

    /// The coefficient of a product as reading the display back builds it: its numbers over
    /// the numbers of its joined reciprocals, exactly, else at the values they are written at
    /// in full precision ([`Display::combined`]).
    fn coefficient_of(&self, numbers: &[Rat], divisors: &[Rat]) -> Option<Rat> {
        coefficient(numbers, divisors).or_else(|| {
            if numbers.len() + divisors.len() < 2 {
                return None;
            }
            let c = coefficient(&self.shown_values(numbers)?, &self.shown_values(divisors)?)?;
            self.folds.set(true);
            Some(c)
        })
    }

    /// The signed values the numbers are written at in full precision, each on its own.
    fn shown_values(&self, numbers: &[Rat]) -> Option<Vec<Rat>> {
        let full = self.at_full_precision();
        numbers
            .iter()
            .map(|r| {
                if r.is_zero() {
                    return Some(Rat::ZERO);
                }
                let (_, v) = full.spell_short(&r.abs(), NumberPlace::Alone);
                if r.is_negative() {
                    v.checked_neg()
                } else {
                    Some(v)
                }
            })
            .collect()
    }

    fn sum(&self, v: &[Ex]) -> Node {
        let mut numbers: Vec<Rat> = Vec::new();
        let mut terms: Vec<(bool, Node)> = Vec::new();
        for t in v {
            if let Ex::Num(r) = t {
                numbers.push(r.clone());
            } else {
                terms.push(odd_literal_hoist(split_neg(self.write(t)), self.cx));
            }
        }
        let constants: Vec<Rat> = match self.combined(&numbers, Rat::checked_add) {
            Some(c) if c.is_zero() => vec![],
            Some(c) => vec![c],
            None => numbers,
        };
        for c in &constants {
            // A number written as `s + r` is two terms of the sum, as it reads back; with the
            // grouping kept it is one term, `(s + r)`, as the state's number is.
            match split_neg(self.number(c).0) {
                (neg, Node::Sum(parts)) if !self.keep_grouping => {
                    terms.extend(parts.into_iter().map(|(minus, t)| (minus ^ neg, t)))
                }
                term => terms.push(term),
            }
        }
        if terms.is_empty() {
            return Node::Num("0".to_string());
        }
        if terms.len() == 1 {
            let (neg, t) = terms.pop().unwrap();
            return if neg { negate(t) } else { t };
        }
        // A sum whose terms are all subtracted is the negated chain, `-(n1 + n2)`, but where it
        // may vanish on a region (`sum_holds_its_sign`): float64's `-n1 - n2` is `+0` wherever
        // it cancels, the negation `-0`, so the first term is written negated and the rest
        // subtracted.
        if terms.iter().all(|(neg, _)| *neg)
            && crate::ac::expr::sum_holds_its_sign(&Ex::Add(v.to_vec()), self.cx)
        {
            let (_, first) = terms.remove(0);
            terms.insert(0, (false, Node::Neg(Box::new(first))));
        }
        // Positive terms first, each group in canonical order.
        terms.sort_by_key(|(neg, _)| *neg);
        if self.keep_grouping {
            return nested_sum(terms);
        }
        Node::Sum(terms)
    }
}

/// Rule 10: the terms of a sum, positive terms first, with the grouping of the explicit token
/// form: the positive terms a right-nested chain, `p1 + (p2 + (p3 + p4))`, then each subtracted
/// term in turn. A sum of subtracted terms alone is the negated chain `-(n1 + (n2 + n3))`,
/// written `-n1 - (n2 + n3)`, which evaluates to the same float64.
fn nested_sum(terms: Vec<(bool, Node)>) -> Node {
    let (pos, neg): (Vec<_>, Vec<_>) = terms.into_iter().partition(|(minus, _)| !minus);
    let strip = |v: Vec<(bool, Node)>| v.into_iter().map(|(_, t)| t).collect::<Vec<_>>();
    if pos.is_empty() {
        let chain = right_chain(strip(neg));
        return Node::Sum(chain.into_iter().map(|t| (true, t)).collect());
    }
    let mut out: Vec<(bool, Node)> = right_chain(strip(pos))
        .into_iter()
        .map(|t| (false, t))
        .collect();
    out.extend(neg);
    Node::Sum(out)
}

/// The members of the right-nested chain `t1 + (t2 + (t3 + ...))`: the first term and the sum
/// of the rest (the terms themselves for two or fewer).
fn right_chain(mut terms: Vec<Node>) -> Vec<Node> {
    if terms.len() <= 2 {
        return terms;
    }
    let rest = terms.split_off(1);
    terms.push(Node::Sum(
        right_chain(rest).into_iter().map(|t| (false, t)).collect(),
    ));
    terms
}

/// The exact combination of several numbers (`None` when it leaves the representable range or
/// float64's normal range: rule 9). An empty list combines to nothing.
fn combine(numbers: &[Rat], op: fn(&Rat, &Rat) -> Option<Rat>) -> Option<Rat> {
    let (first, rest) = numbers.split_first()?;
    let mut acc = first.clone();
    for r in rest {
        acc = op(&acc, r)?;
    }
    if numbers.len() > 1 && !writable(acc.to_f64_nearest()) {
        return None;
    }
    Some(acc)
}

/// Is `e` ground: numbers, operators and functions only, no variable, symbol, fitted constant,
/// infinity or nan?
fn ground(e: &Ex) -> bool {
    match e {
        Ex::Num(_) => true,
        Ex::Pi | Ex::E | Ex::PosInf | Ex::NegInf | Ex::NaN | Ex::Const(_) | Ex::Leaf(_) => false,
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().all(ground),
        Ex::Pow(b, x) => ground(b) && ground(x),
    }
}

/// Does `e` hold a function: a function application, or a power with an exponent that is not
/// an integer?
fn holds_function(e: &Ex) -> bool {
    match e {
        Ex::Fun(..) => true,
        Ex::Pow(b, x) => !matches!(&**x, Ex::Num(r) if r.is_integer()) || holds_function(b),
        Ex::Add(v) | Ex::Mul(v) => v.iter().any(holds_function),
        _ => false,
    }
}

/// The numbers inside a ground expression that rule 6 reads: every number but the exponents
/// of powers, the indices of roots and the orders of Bessel functions (structural, as an index
/// is).
fn numbers_inside(e: &Ex, cx: &Cx, out: &mut Vec<Rat>) {
    match e {
        Ex::Num(r) => out.push(r.clone()),
        Ex::Add(v) | Ex::Mul(v) => v.iter().for_each(|x| numbers_inside(x, cx, out)),
        Ex::Fun(f, v) if cx.view.tok_is(*f, "rootn") => {
            if let Some(x) = v.first() {
                numbers_inside(x, cx, out);
            }
        }
        Ex::Fun(f, v)
            if v.len() == 2
                && ["besselj", "bessely", "besseli", "besselk"]
                    .iter()
                    .any(|b| cx.view.tok_is(*f, b)) =>
        {
            numbers_inside(&v[1], cx, out);
        }
        Ex::Fun(_, v) => v.iter().for_each(|x| numbers_inside(x, cx, out)),
        Ex::Pow(b, x) => {
            numbers_inside(b, cx, out);
            if !matches!(&**x, Ex::Num(_)) {
                numbers_inside(x, cx, out);
            }
        }
        _ => {}
    }
}

/// The float64 value of a ground expression as the deployed evaluator computes it: each number
/// is the float64 nearest to it, and every operation runs in float64 (`numeric::apply_op`).
fn evaluate(e: &Ex, cx: &Cx) -> Option<f64> {
    match e {
        Ex::Num(r) => Some(r.to_f64_nearest()),
        Ex::Add(v) => v
            .iter()
            .try_fold(0.0, |acc, x| Some(acc + evaluate(x, cx)?)),
        Ex::Mul(v) => v
            .iter()
            .try_fold(1.0, |acc, x| Some(acc * evaluate(x, cx)?)),
        Ex::Pow(b, x) => {
            let (b, x) = (evaluate(b, cx)?, evaluate(x, cx)?);
            crate::numeric::apply_op("pow", &[b, x])
        }
        Ex::Fun(f, args) => {
            let name = cx.view.resolve_owned(*f);
            let vals: Option<Vec<f64>> = args.iter().map(|a| evaluate(a, cx)).collect();
            let vals = vals?;
            // A lattice bag is the right-nested chain of its members, as it is written.
            if vals.len() > 2 && lattice_name(&name) {
                let (last, rest) = vals.split_last()?;
                return rest
                    .iter()
                    .rev()
                    .try_fold(*last, |acc, v| crate::numeric::apply_op(&name, &[*v, acc]));
            }
            crate::numeric::apply_op(&name, &vals)
        }
        _ => None,
    }
}

/// The coefficient of a product: its numbers over the numbers of its joined reciprocals, exact
/// (`None` when that leaves the range, as in [`combine`]). No numbers is no coefficient.
fn coefficient(numbers: &[Rat], divisors: &[Rat]) -> Option<Rat> {
    let top = combine(numbers, Rat::checked_mul);
    if divisors.is_empty() {
        return top;
    }
    if top.is_none() && !numbers.is_empty() {
        return None;
    }
    let bottom = combine(divisors, Rat::checked_mul)?;
    let c = top
        .unwrap_or(Rat::ONE)
        .checked_mul(&bottom.checked_inv()?)?;
    (c.is_zero() || writable(c.to_f64_nearest())).then_some(c)
}

/// The members of a joined reciprocal `(m1*m2*...)^-1`: the reciprocal of a product the state
/// holds whole.
fn joined_reciprocal(f: &Ex) -> Option<&[Ex]> {
    match f {
        Ex::Pow(b, x) => match (&**b, &**x) {
            (Ex::Mul(members), Ex::Num(k)) if *k == Rat::NEG_ONE => Some(members),
            _ => None,
        },
        _ => None,
    }
}

/// Does `f` absorb a coefficient beside it (a fitted constant, an infinity, nan)?
fn absorbs_a_coefficient(f: &Ex) -> bool {
    matches!(f, Ex::Const(_) | Ex::PosInf | Ex::NegInf | Ex::NaN)
}

/// `b^k` for a reciprocal `b^-k` (a negative numeric exponent), built canonically.
fn positive(f: &Ex, cx: &Cx) -> Option<Ex> {
    let Ex::Pow(b, x) = f else { return None };
    let Ex::Num(k) = &**x else { return None };
    if !k.is_negative() || matches!(&**b, Ex::Num(z) if z.is_zero()) {
        return None;
    }
    let k = k.checked_neg()?;
    Some(if k.is_one() {
        (**b).clone()
    } else {
        pow((**b).clone(), Ex::Num(k), cx)
    })
}

/// The canonical infix's sign hoist for a sum term: an odd function
/// of a negative literal gives its sign to the joiner (`x1 - sin(2)`, not `x1 + sin(-2)`).
fn odd_literal_hoist((neg, node): (bool, Node), cx: &Cx) -> (bool, Node) {
    if let Node::Call(f, args) = &node {
        if let [Node::Neg(inner)] = args.as_slice() {
            if matches!(**inner, Node::Num(_)) && cx.is_odd_fun(cx.view.intern(f)) {
                return (!neg, Node::Call(f.clone(), vec![(**inner).clone()]));
            }
        }
    }
    (neg, node)
}

/// `-node`, with the sign placed where each node keeps it.
fn negate(node: Node) -> Node {
    match node {
        Node::Neg(inner) => *inner,
        Node::Prod {
            neg,
            num,
            den,
            den_neg,
        } => Node::Prod {
            neg: !neg,
            num,
            den,
            den_neg,
        },
        other => Node::Neg(Box::new(other)),
    }
}

/// `(is negative, magnitude)` of a term.
fn split_neg(node: Node) -> (bool, Node) {
    match node {
        Node::Neg(inner) => (true, *inner),
        Node::Prod {
            neg: true,
            num,
            den,
            den_neg,
        } => (
            true,
            Node::Prod {
                neg: false,
                num,
                den,
                den_neg,
            },
        ),
        other => (false, other),
    }
}

/// The SHAPE of a canonical expression: what reading it builds with its numbers abstracted and
/// the display's own notation undone, so that two expressions have one shape exactly where they
/// differ in their numbers only. The members of a sum and of a product are a set: whether a
/// product has a coefficient or a sum a constant term, not how many numbers spell it. A product
/// is taken with its reciprocals apart and an integer power of a product as the power of each
/// member (the one-slash layout writes a joined reciprocal), an even root as the power it is
/// (`rootn(x, 2)` is written for `x^(1/2)`), and a power of a number as a number. An exponent
/// says whether it is an integer, since `x^3` and `x^(3 + 1e-20)` are different powers although
/// their trees look alike: the first distributes over a product and takes negative bases. pi
/// counts as a number, the literal it is written for: a sum, product or power of numbers and pi
/// is a number, and an exponent that is one is taken at its value.
pub fn shape(e: &Ex, cx: &Cx) -> String {
    if is_number(e, cx) {
        return "#".to_string();
    }
    match e {
        Ex::Mul(_) | Ex::Pow(..) => {
            let mut members = Vec::new();
            product_members(e, &Value::Rat(Rat::ONE), cx, &mut members);
            members.sort();
            members.dedup_by(|a, b| *a == "#" && *b == "#");
            if members.len() == 1 {
                members.pop().unwrap()
            } else {
                format!("*[{}]", members.join(","))
            }
        }
        Ex::Add(v) => {
            // The display writes no zero term (`ceil(x1) + 0`, kept in `strict` for float64's
            // signed zeros, is written `ceil(x1)`), so a sum's zero is no member.
            let mut terms: Vec<String> = (v.iter())
                .filter(|t| !matches!(t, Ex::Num(r) if r.is_zero()))
                .map(|t| shape(t, cx))
                .collect();
            if terms.len() == 1 {
                return terms.pop().unwrap();
            }
            terms.sort();
            terms.dedup_by(|a, b| *a == "#" && *b == "#");
            format!("+[{}]", terms.join(","))
        }
        Ex::Fun(f, args) => match args.as_slice() {
            [base, Ex::Num(n)] if cx.view.tok_is(*f, "rootn") && n.is_even_integer() => {
                format!("^({},#f)", shape(base, cx))
            }
            _ if super::expr::lattice_head(*f, cx.view) => {
                let mut inner: Vec<String> = args.iter().map(|a| shape(a, cx)).collect();
                inner.sort();
                format!("{}({})", cx.view.resolve_owned(*f), inner.join(","))
            }
            _ => {
                let inner: Vec<String> = args.iter().map(|a| shape(a, cx)).collect();
                format!("{}({})", cx.view.resolve_owned(*f), inner.join(","))
            }
        },
        Ex::Num(_) | Ex::Pi => "#".to_string(),
        Ex::E => "e".to_string(),
        Ex::PosInf => "inf".to_string(),
        Ex::NegInf => "-inf".to_string(),
        Ex::NaN => "nan".to_string(),
        Ex::Const(_) => "<constant>".to_string(),
        Ex::Leaf(t) => cx.view.resolve_owned(*t),
    }
}

/// The exact value of a NUMERIC LITERAL LEAF, a literal the f64 number domain keeps apart for
/// its size (a numerator or denominator beyond 2^1022: `7e307`, `1.37085999584293e-299`), as
/// `(numerator, denominator)`. `None` for any other expression, a zero and the written negative
/// zero `-0.0` included (the display writes it as written).
fn leaf_number(e: &Ex, cx: &Cx) -> Option<(num_bigint::BigInt, num_bigint::BigInt)> {
    let Ex::Leaf(t) = e else { return None };
    cx.view
        .with_str(*t, |s| {
            (s != super::expr::NEG_ZERO && super::expr::numeric_leaf(s))
                .then(|| super::rat::token_rational(s))
                .flatten()
        })
        .filter(|(p, _)| !num_traits::Zero::is_zero(p))
}

/// Does a literal written at `at` read back as a number of the f64 domain, which reading
/// combines with the numbers beside it, where the literal itself is a leaf of its own?
fn reads_as_number(at: &Magnitude) -> bool {
    let Magnitude::Rat(r) = at else { return false };
    let (p, q) = r.big_parts();
    let _f64 = number_domain(true);
    Rat::from_big(p, q).is_some()
}

/// [`Display::combining`] over `e`: into `out`, the literals of `numbers` (those whose written
/// text reads as a number of the domain) that reading the display or displaying what it reads
/// would combine with another number.
fn combined_in(e: &Ex, numbers: &AsGiven, out: &mut AsGiven) {
    let number = |x: &Ex| match x {
        Ex::Num(_) => true,
        Ex::Leaf(t) => numbers.contains(t),
        _ => false,
    };
    let literal = |x: &Ex| match x {
        Ex::Leaf(t) if numbers.contains(t) => Some(*t),
        _ => None,
    };
    match e {
        // a function of numbers alone: the display folds it (rule 6). A power of numbers is
        // combined only where its value is a number of the domain (`1.001e-299^2` stays the
        // power it is), which the trials see.
        Ex::Fun(..) if of_numbers(e, numbers) => {
            literals_in(e, numbers, out);
            return;
        }
        // Terms whose factors other than numbers are alike are collected into one. (The numbers
        // of one product or of one sum the display combines itself, at the values they are
        // written at (rule 9): that display reads back as it is.)
        Ex::Add(v) => {
            let rest = |t: &'_ Ex| -> Vec<Ex> {
                match t {
                    Ex::Mul(f) => f.iter().filter(|x| !number(x)).cloned().collect(),
                    t if number(t) => Vec::new(),
                    t => vec![t.clone()],
                }
            };
            let coefficient = |t: &Ex| -> Vec<Tok> {
                match t {
                    Ex::Mul(f) => f.iter().filter_map(literal).collect(),
                    _ => Vec::new(),
                }
            };
            let mut alike: rustc_hash::FxHashMap<Vec<Ex>, (usize, bool)> = Default::default();
            let rests: Vec<Vec<Ex>> = v.iter().map(rest).collect();
            for (t, r) in v.iter().zip(&rests) {
                // a fitted constant's terms are never collected
                if r.is_empty() || r.iter().any(|x| matches!(x, Ex::Const(_))) {
                    continue;
                }
                let entry = alike.entry(r.clone()).or_default();
                entry.0 += 1;
                entry.1 |= !coefficient(t).is_empty();
            }
            for (t, r) in v.iter().zip(&rests) {
                if alike.get(r).is_some_and(|&(n, any)| n > 1 && any) {
                    out.extend(coefficient(t));
                }
            }
        }
        _ => {}
    }
    match e {
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => {
            v.iter().for_each(|x| combined_in(x, numbers, out))
        }
        Ex::Pow(b, x) => {
            combined_in(b, numbers, out);
            combined_in(x, numbers, out);
        }
        _ => {}
    }
}

/// Is `e` an expression of numbers alone (numbers, pi, e and the literals of `numbers`) that
/// holds one of those literals?
fn of_numbers(e: &Ex, numbers: &AsGiven) -> bool {
    fn ground(e: &Ex, numbers: &AsGiven, held: &mut bool) -> bool {
        match e {
            Ex::Num(_) | Ex::Pi | Ex::E => true,
            Ex::Leaf(t) if numbers.contains(t) => {
                *held = true;
                true
            }
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().all(|x| ground(x, numbers, held)),
            Ex::Pow(b, x) => ground(b, numbers, held) && ground(x, numbers, held),
            _ => false,
        }
    }
    let mut held = false;
    ground(e, numbers, &mut held) && held
}

/// The literals of `numbers` inside `e`, into `out`.
fn literals_in(e: &Ex, numbers: &AsGiven, out: &mut AsGiven) {
    match e {
        Ex::Leaf(t) if numbers.contains(t) => {
            out.insert(*t);
        }
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => {
            v.iter().for_each(|x| literals_in(x, numbers, out))
        }
        Ex::Pow(b, x) => {
            literals_in(b, numbers, out);
            literals_in(x, numbers, out);
        }
        _ => {}
    }
}

/// The members of the product `e^k`: each factor with its exponent times `k`, a product raised
/// to an integer taken member by member, an even root as the power it is, a number as a number,
/// and the sign `-1` as no member (a sign is no structure: reading a display can trade it across
/// an odd function or a joined reciprocal).
fn product_members(e: &Ex, k: &Value, cx: &Cx, out: &mut Vec<String>) {
    match e {
        Ex::Mul(v) => v.iter().for_each(|f| product_members(f, k, cx, out)),
        Ex::Num(r) if *r == Rat::NEG_ONE => {}
        Ex::Num(_) => out.push("#".to_string()),
        Ex::Pow(b, x) => match number_value(x, cx) {
            Some(j) => {
                let _exact = number_domain(false);
                raised(b, &j.mul(k), cx, out)
            }
            None => {
                let power = format!("^({},{})", shape(b, cx), shape(x, cx));
                out.push(if k.is_one() {
                    power
                } else {
                    format!("^({power},{})", exponent_class(k))
                });
            }
        },
        other => raised(other, k, cx, out),
    }
}

/// The members of `b^k` in a product.
fn raised(b: &Ex, k: &Value, cx: &Cx, out: &mut Vec<String>) {
    let _exact = number_domain(false);
    match b {
        b if is_number(b, cx) => out.push("#".to_string()),
        Ex::Mul(_) if k.is_integer() => product_members(b, k, cx, out),
        // An integer power of a power whose exponent is a number of pi: the power of their
        // product, as the canonical constructors build it for a number.
        Ex::Pow(inner, x) if k.is_integer() && !matches!(&**x, Ex::Num(_)) => {
            match number_value(x, cx) {
                Some(j) => raised(inner, &j.mul(k), cx, out),
                None => out.push(power_shape(b, k, cx)),
            }
        }
        Ex::Fun(f, args) => match args.as_slice() {
            [base, Ex::Num(n)] if cx.view.tok_is(*f, "rootn") && n.is_even_integer() => {
                match n.checked_inv() {
                    Some(inv) => raised(base, &Value::Rat(inv).mul(k), cx, out),
                    None => out.push(power_shape(b, k, cx)),
                }
            }
            _ => out.push(power_shape(b, k, cx)),
        },
        _ => out.push(power_shape(b, k, cx)),
    }
}

/// Is `e` a number to the shape: numbers, numeric literal leaves and pi under sums, products and
/// powers?
fn is_number(e: &Ex, cx: &Cx) -> bool {
    match e {
        Ex::Num(_) | Ex::Pi => true,
        Ex::Leaf(_) => leaf_number(e, cx).is_some(),
        Ex::Add(v) | Ex::Mul(v) => v.iter().all(|m| is_number(m, cx)),
        Ex::Pow(b, x) => is_number(b, cx) && is_number(x, cx),
        _ => false,
    }
}

/// An exact value the shape reads ([`number_value`]): a number of the exact domain, or beyond the
/// domain's cap the fraction `p/q` (`q > 0`) of a literal, and the sums, products and quotients
/// of such values, exact at any size: the size of the literals they are made of. So a shape does
/// not change where a value crosses the cap, as a literal beyond it can where the display writes
/// it short (`2^1100 + 1`, an integer beyond the cap, is `1e331` at precision 1, an integer
/// within it).
///
/// Beyond the cap the fraction is NOT REDUCED: a shape asks of a value only whether it is an
/// integer (`q` divides `p`), whether it is 1 (`p == q`), and, for an integer power, whether it
/// is a number of the exact domain (reduced there, [`Value::reduced`]). A gcd at every sum and
/// product would cost time cubic in the size of the literals (a binary gcd takes a pass over the
/// number for each bit it removes): `x1^(N1*...*N64)` of 400-digit integers took 84 s.
#[derive(Clone, Debug)]
enum Value {
    Rat(Rat),
    Big(num_bigint::BigInt, num_bigint::BigInt),
}

impl Value {
    /// `p/q` (`q != 0`): the number of the exact domain where both parts are within its cap and
    /// it is one, else the fraction as it stands, its sign on `p`.
    fn of(p: num_bigint::BigInt, q: num_bigint::BigInt) -> Value {
        use num_traits::Signed;
        let (p, q) = if q.is_negative() { (-p, -q) } else { (p, q) };
        let _exact = number_domain(false);
        if p.bits() <= CAP_BITS && q.bits() <= CAP_BITS {
            if let Some(r) = Rat::from_big(p.clone(), q.clone()) {
                return Value::Rat(r);
            }
        }
        Value::Big(p, q)
    }

    /// The value in lowest terms: the number of the exact domain where it is one.
    fn reduced(&self) -> Value {
        match self {
            Value::Rat(_) => self.clone(),
            Value::Big(p, q) => {
                let g = big_gcd(p, q);
                let (p, q) = (p / &g, q / &g);
                let _exact = number_domain(false);
                match Rat::from_big(p.clone(), q.clone()) {
                    Some(r) => Value::Rat(r),
                    None => Value::Big(p, q),
                }
            }
        }
    }

    fn parts(&self) -> (num_bigint::BigInt, num_bigint::BigInt) {
        match self {
            Value::Rat(r) => r.big_parts(),
            Value::Big(p, q) => (p.clone(), q.clone()),
        }
    }

    fn mul(&self, o: &Value) -> Value {
        if let (Value::Rat(a), Value::Rat(b)) = (self, o) {
            let _exact = number_domain(false);
            if let Some(r) = a.checked_mul(b) {
                return Value::Rat(r);
            }
        }
        let ((a, b), (c, d)) = (self.parts(), o.parts());
        Value::of(a * c, b * d)
    }

    fn add(&self, o: &Value) -> Value {
        if let (Value::Rat(a), Value::Rat(b)) = (self, o) {
            let _exact = number_domain(false);
            if let Some(r) = a.checked_add(b) {
                return Value::Rat(r);
            }
        }
        let ((a, b), (c, d)) = (self.parts(), o.parts());
        Value::of(a * &d + c * &b, b * d)
    }

    /// The reciprocal; `None` for 0.
    fn inv(&self) -> Option<Value> {
        let (p, q) = self.parts();
        (!num_traits::Zero::is_zero(&p)).then(|| Value::of(q, p))
    }

    fn is_integer(&self) -> bool {
        match self {
            Value::Rat(r) => r.is_integer(),
            Value::Big(p, q) => num_traits::One::is_one(q) || num_traits::Zero::is_zero(&(p % q)),
        }
    }

    fn is_one(&self) -> bool {
        match self {
            Value::Rat(r) => r.is_one(),
            Value::Big(p, q) => p == q,
        }
    }
}

/// The exact value of numbers, numeric literal leaves and pi (the literal it is written for)
/// under sums, products, reciprocals and integer powers: a power of a number within the exact
/// domain's cap only, since its size is not the size of the literals it is made of. `None` for
/// anything else.
fn number_value(e: &Ex, cx: &Cx) -> Option<Value> {
    let _exact = number_domain(false);
    match e {
        Ex::Num(r) => Some(Value::Rat(r.clone())),
        Ex::Pi => Some(Value::Rat(pi_value().clone())),
        Ex::Leaf(_) => leaf_number(e, cx).map(|(p, q)| Value::of(p, q)),
        Ex::Add(v) => v.iter().try_fold(Value::Rat(Rat::ZERO), |acc, t| {
            Some(acc.add(&number_value(t, cx)?))
        }),
        Ex::Mul(v) => v.iter().try_fold(Value::Rat(Rat::ONE), |acc, t| {
            Some(acc.mul(&number_value(t, cx)?))
        }),
        Ex::Pow(b, x) => match &**x {
            Ex::Num(k) if *k == Rat::NEG_ONE => number_value(b, cx)?.inv(),
            Ex::Num(k) if k.is_integer() => match number_value(b, cx)?.reduced() {
                Value::Rat(r) => r.checked_pow_integer(k).map(Value::Rat),
                Value::Big(..) => None,
            },
            _ => None,
        },
        _ => None,
    }
}

fn power_shape(b: &Ex, k: &Value, cx: &Cx) -> String {
    if k.is_one() {
        return shape(b, cx);
    }
    format!("^({},{})", shape(b, cx), exponent_class(k))
}

fn exponent_class(k: &Value) -> &'static str {
    if k.is_integer() {
        "#i"
    } else {
        "#f"
    }
}

// ------------------------------------------------------------------------------------------
// The three output forms.

/// Precedence: 1 additive (and a leading sign), 2 multiplicative, 3 power, 4 atom. `grouped`:
/// a product's factors as the right-nested chain of the explicit tokens (rule 10).
fn infix_prec(node: &Node, grouped: bool, out: &mut String) -> u8 {
    match node {
        Node::Num(s) => {
            out.push_str(s);
            4
        }
        // A name spelled with a sign (the written negative zero, `-0.0`) is a negative literal,
        // no atom: `(-0.0)^x2`, never `-0.0^x2`, which re-reads as `-(0.0^x2)`.
        Node::Name(s, _) => {
            out.push_str(s);
            if s.starts_with('-') {
                1
            } else {
                4
            }
        }
        Node::Neg(inner) => {
            out.push('-');
            infix_at(inner, 2, grouped, out);
            1
        }
        Node::Sum(terms) => {
            for (i, (neg, t)) in terms.iter().enumerate() {
                match (i, neg) {
                    (0, true) => out.push('-'),
                    (0, false) => {}
                    (_, true) => out.push_str(" - "),
                    (_, false) => out.push_str(" + "),
                }
                infix_at(t, 2, grouped, out);
            }
            1
        }
        Node::Prod {
            neg,
            num,
            den,
            den_neg,
        } => {
            if *neg {
                out.push('-');
            }
            if num.is_empty() {
                out.push('1');
            }
            infix_factors(num, grouped, out);
            match (den.as_slice(), den_neg) {
                ([], _) => {}
                ([one], false) => {
                    out.push('/');
                    infix_at(one, 3, grouped, out);
                }
                (all, _) => {
                    out.push_str(if *den_neg { "/(-" } else { "/(" });
                    infix_factors(all, grouped, out);
                    out.push(')');
                }
            }
            if *neg {
                1
            } else {
                2
            }
        }
        Node::Pow(b, x) => {
            infix_at(b, 4, grouped, out);
            out.push('^');
            infix_at(x, 4, grouped, out);
            3
        }
        Node::Call(f, args) => {
            out.push_str(f);
            out.push('(');
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                infix_at(a, 0, grouped, out);
            }
            out.push(')');
            4
        }
    }
}

/// The factors of a product's numerator or denominator joined by `*`; `grouped`, as the
/// right-nested chain of the explicit tokens, `f1*(f2*f3)`.
fn infix_factors(factors: &[Node], grouped: bool, out: &mut String) {
    for (i, f) in factors.iter().enumerate() {
        if i > 0 {
            out.push('*');
            if grouped && factors.len() - i > 1 {
                out.push('(');
                infix_factors(&factors[i..], grouped, out);
                out.push(')');
                return;
            }
        }
        infix_at(f, 2, grouped, out);
    }
}

fn infix_at(node: &Node, ctx: u8, grouped: bool, out: &mut String) {
    let mut s = String::new();
    let prec = infix_prec(node, grouped, &mut s);
    if prec < ctx {
        out.push('(');
        out.push_str(&s);
        out.push(')');
    } else {
        out.push_str(&s);
    }
}

/// The infix text; `grouped`, each product's factors as the right-nested chain of the explicit
/// tokens (rule 10).
pub fn to_infix(node: &Node, grouped: bool) -> String {
    let mut out = String::new();
    infix_at(node, 0, grouped, &mut out);
    out
}

/// The explicit binary prefix tokens: right-nested `*` chains, a left-nested chain of `+` and
/// `-`, one `/ numerator denominator`, the sign in a leading numeral where there is one
/// (`* -22 x1`) and `neg` otherwise.
pub fn to_prefix(node: &Node) -> Vec<String> {
    let mut out = Vec::new();
    emit_prefix(node, &mut out);
    out
}

fn emit_prefix(node: &Node, out: &mut Vec<String>) {
    match node {
        Node::Num(s) => out.push(s.clone()),
        Node::Name(_, t) => out.push(t.clone()),
        Node::Neg(inner) => match &**inner {
            Node::Num(s) => out.push(format!("-{s}")),
            other => {
                out.push("neg".to_string());
                emit_prefix(other, out);
            }
        },
        Node::Sum(terms) if terms.iter().all(|(neg, _)| *neg) => {
            out.push("neg".to_string());
            let flipped: Vec<(bool, Node)> =
                terms.iter().map(|(_, t)| (false, t.clone())).collect();
            emit_prefix(&Node::Sum(flipped), out);
        }
        Node::Sum(terms) => {
            for (neg, _) in terms[1..].iter().rev() {
                out.push(if *neg { "-" } else { "+" }.to_string());
            }
            let (neg0, t0) = &terms[0];
            if *neg0 {
                emit_prefix(&Node::Neg(Box::new(t0.clone())), out);
            } else {
                emit_prefix(t0, out);
            }
            for (_, t) in &terms[1..] {
                emit_prefix(t, out);
            }
        }
        Node::Prod {
            neg,
            num,
            den,
            den_neg,
        } => {
            if !den.is_empty() {
                out.push("/".to_string());
            }
            emit_chain(num, *neg, out);
            if !den.is_empty() {
                emit_chain(den, *den_neg, out);
            }
        }
        Node::Pow(b, x) => {
            out.push("pow".to_string());
            emit_prefix(b, out);
            emit_prefix(x, out);
        }
        // A lattice bag of more than two members is the right-nested chain of its members.
        Node::Call(f, args) if args.len() > 2 && lattice_name(f) => {
            for a in &args[..args.len() - 1] {
                out.push(f.clone());
                emit_prefix(a, out);
            }
            emit_prefix(&args[args.len() - 1], out);
        }
        Node::Call(f, args) => {
            out.push(f.clone());
            args.iter().for_each(|a| emit_prefix(a, out));
        }
    }
}

/// Is `f` the name of a lattice head (`expr::lattice`)? A call of one is a bag of members.
fn lattice_name(f: &str) -> bool {
    f == "max" || f == "min"
}

/// A right-nested `*` chain; `neg` signs its leading numeral, or wraps it in `neg`.
fn emit_chain(parts: &[Node], neg: bool, out: &mut Vec<String>) {
    let Some((first, rest)) = parts.split_first() else {
        out.push(if neg { "-1" } else { "1" }.to_string());
        return;
    };
    let signed = match (neg, first) {
        (true, Node::Num(s)) => Some(format!("-{s}")),
        (true, _) => {
            out.push("neg".to_string());
            None
        }
        (false, _) => None,
    };
    if !rest.is_empty() {
        out.push("*".to_string());
    }
    match signed {
        Some(s) => out.push(s),
        None => emit_prefix(first, out),
    }
    if !rest.is_empty() {
        emit_chain(rest, false, out);
    }
}

/// The tagged tokens: `<add> ... <sub> ... </add>` and `<mul> ... <div> ... </mul>` bags and the
/// lattice bags `<max> ... </max>`, `<min> ... </min>`, the sign of a product in a leading
/// numeral (or a `-1` member), plain prefix for `pow` and the other functions.
pub fn to_tagged(node: &Node) -> Vec<String> {
    let mut out = Vec::new();
    emit_tagged(node, &mut out);
    out
}

fn emit_tagged(node: &Node, out: &mut Vec<String>) {
    match node {
        Node::Num(s) => out.push(s.clone()),
        Node::Name(_, t) => out.push(t.clone()),
        Node::Neg(inner) => match &**inner {
            Node::Num(s) => out.push(format!("-{s}")),
            other => {
                out.push("neg".to_string());
                emit_tagged(other, out);
            }
        },
        Node::Sum(terms) => {
            if terms.iter().all(|(neg, _)| *neg) {
                out.push("neg".to_string());
                let flipped: Vec<(bool, Node)> =
                    terms.iter().map(|(_, t)| (false, t.clone())).collect();
                emit_tagged(&Node::Sum(flipped), out);
                return;
            }
            out.push("<add>".to_string());
            for (_, t) in terms.iter().filter(|(neg, _)| !neg) {
                emit_tagged(t, out);
            }
            if terms.iter().any(|(neg, _)| *neg) {
                out.push("<sub>".to_string());
                for (_, t) in terms.iter().filter(|(neg, _)| *neg) {
                    emit_tagged(t, out);
                }
            }
            out.push("</add>".to_string());
        }
        Node::Prod {
            neg,
            num,
            den,
            den_neg,
        } => {
            out.push("<mul>".to_string());
            match (neg, num.first()) {
                (true, Some(Node::Num(s))) => {
                    out.push(format!("-{s}"));
                    num[1..].iter().for_each(|f| emit_tagged(f, out));
                }
                (true, _) => {
                    out.push("-1".to_string());
                    num.iter().for_each(|f| emit_tagged(f, out));
                }
                (false, _) => {
                    if num.is_empty() {
                        out.push("1".to_string());
                    }
                    num.iter().for_each(|f| emit_tagged(f, out));
                }
            }
            if !den.is_empty() {
                out.push("<div>".to_string());
                if *den_neg {
                    out.push("-1".to_string());
                }
                den.iter().for_each(|f| emit_tagged(f, out));
            }
            out.push("</mul>".to_string());
        }
        Node::Pow(b, x) => {
            out.push("pow".to_string());
            emit_tagged(b, out);
            emit_tagged(x, out);
        }
        // A lattice bag is delimited, as a sum and a product are: `<max> a b c </max>`.
        Node::Call(f, args) if lattice_name(f) => {
            out.push(format!("<{f}>"));
            args.iter().for_each(|a| emit_tagged(a, out));
            out.push(format!("</{f}>"));
        }
        Node::Call(f, args) => {
            out.push(f.clone());
            args.iter().for_each(|a| emit_tagged(a, out));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rat(p: i128, q: i128) -> Rat {
        Rat::new(p, q).unwrap()
    }

    fn fit(a: &Rat, d: usize, place: NumberPlace) -> Option<String> {
        exact_fit(a, d, place).map(|f| match (f.num, f.den) {
            (Some(n), None) => n,
            (n, Some(d)) => format!("{}/{d}", n.unwrap_or_else(|| "1".to_string())),
            (None, None) => unreachable!(),
        })
    }

    /// Rules 1 and 2: an exact number is written as the core writes it, a decimal in the
    /// display's notation, and its significant digits count, a numerator of 1 included, never
    /// an exponent's digits.
    #[test]
    fn exact_numbers_are_written_as_the_core_writes_them() {
        let beside = NumberPlace::Coefficient { plain: true };
        let alone = NumberPlace::Alone;
        // the decimal where its codeword is the cheaper
        assert_eq!(fit(&rat(3, 10), 3, beside).as_deref(), Some("0.3"));
        assert_eq!(fit(&rat(1, 5), 3, beside).as_deref(), Some("0.2"));
        assert_eq!(fit(&rat(1, 20), 3, beside).as_deref(), Some("0.05"));
        assert_eq!(fit(&rat(3, 200), 2, beside).as_deref(), Some("0.015"));
        // past the recognition bound the reciprocal codeword can be the cheaper: 1/200 is `/200`,
        // 2 digits (the numerator 1 and the 2 of 200)
        assert_eq!(fit(&rat(1, 200), 2, beside).as_deref(), Some("1/200"));
        assert_eq!(fit(&rat(1, 200), 1, beside), None);
        // significant digits: neither the zeros around them nor an exponent count
        assert_eq!(fit(&rat(2500, 1), 2, alone).as_deref(), Some("2500"));
        assert_eq!(fit(&rat(2500, 1), 1, alone), None);
        assert_eq!(fit(&rat(1000, 1), 1, alone).as_deref(), Some("1000"));
        assert_eq!(
            fit(&rat(10_000_000_000, 1), 1, alone).as_deref(),
            Some("1e10")
        );
        assert_eq!(fit(&rat(1, 10_000), 1, alone).as_deref(), Some("1e-4"));
        assert_eq!(
            fit(&rat(35, 10_000_000), 2, alone).as_deref(),
            Some("3.5e-6")
        );
        assert_eq!(fit(&rat(1_234_567, 1), 6, alone), None);
        // a fraction where it is the cheaper, and beside a factor the reciprocal that spells
        // shorter
        assert_eq!(fit(&rat(1, 2), 3, alone).as_deref(), Some("1/2"));
        assert_eq!(fit(&rat(5, 21), 3, beside).as_deref(), Some("5/21"));
        assert_eq!(fit(&rat(5, 21), 3, alone).as_deref(), Some("5/21"));
        assert_eq!(fit(&rat(10, 37), 3, beside).as_deref(), Some("1/3.7"));
        // past the recognition bound, alone too: the reciprocal codeword `1/3.7`
        assert_eq!(fit(&rat(10, 37), 3, alone).as_deref(), Some("1/3.7"));
        assert_eq!(fit(&rat(22, 7), 3, beside).as_deref(), Some("22/7"));
        assert_eq!(fit(&rat(1, 12), 3, beside).as_deref(), Some("1/12"));
        assert_eq!(fit(&rat(1, 12), 2, beside), None);
        assert_eq!(fit(&rat(355, 113), 3, beside), None);
        assert_eq!(fit(&rat(355, 113), 6, beside).as_deref(), Some("355/113"));
        assert_eq!(fit(&rat(3, 124), 4, alone).as_deref(), Some("3/124"));
        assert_eq!(fit(&rat(999, 1), 3, alone).as_deref(), Some("999"));
        assert_eq!(fit(&rat(1024, 1), 3, alone), None);
        // an exponent is one numeral, as the core writes it
        assert_eq!(
            fit(&rat(3, 10), 3, NumberPlace::Exponent).as_deref(),
            Some("0.3")
        );
        assert_eq!(
            fit(&rat(5, 21), 3, NumberPlace::Exponent).as_deref(),
            Some("5/21")
        );
    }

    /// A precision rounds a float to its significant digits, half to even.
    #[test]
    fn significant_digits_round_half_to_even() {
        let d = |s: &str| {
            let _exact = number_domain(false);
            Rat::parse_decimal(s).unwrap()
        };
        let sig = |s: &str, k| float_text(&significant(&d(s), k).unwrap());
        assert_eq!(sig("2.1458314277221002", 3), "2.15");
        assert_eq!(sig("2.1458314277221002", 1), "2");
        assert_eq!(sig("9.9999", 2), "10");
        assert_eq!(sig("0.0009765625", 2), "9.8e-4");
        assert_eq!(sig("2.25", 2), "2.2");
        assert_eq!(sig("2.35", 2), "2.4");
        assert_eq!(sig("-0.125", 2), "-0.12");
        assert_eq!(sig("123456789", 3), "1.23e8");
        assert_eq!(sig("1.5", 3), "1.5");
    }

    /// Rule 8: positional from 10^-3 (inclusive) to 10^6 (exclusive), else scientific.
    #[test]
    fn float_text_switches_to_scientific_outside_the_band() {
        let d = |s: &str| {
            let _exact = number_domain(false);
            Rat::parse_decimal(s).unwrap()
        };
        assert_eq!(float_text(&d("0.001")), "0.001");
        assert_eq!(float_text(&d("0.0009765625")), "9.765625e-4");
        assert_eq!(float_text(&d("999999")), "999999");
        assert_eq!(float_text(&d("1000000")), "1e6");
        assert_eq!(
            float_text(&d("26944002417373990000000000")),
            "2.694400241737399e25"
        );
        assert_eq!(float_text(&d("4.441529999999994")), "4.441529999999994");
        assert_eq!(float_text(&d("-0.5")), "-0.5");
    }

    /// The three forms of one display tree: `-22*x1/(7*x2*(x1 + 1))`, one slash.
    #[test]
    fn one_tree_three_forms() {
        let x = |s: &str| Node::Name(s.to_string(), s.to_string());
        let n = |s: &str| Node::Num(s.to_string());
        let sum = Node::Sum(vec![(false, x("x1")), (false, n("1"))]);
        let tree = |den_neg| Node::Prod {
            neg: true,
            num: vec![n("22"), x("x1")],
            den: vec![n("7"), x("x2"), sum.clone()],
            den_neg,
        };
        assert_eq!(to_infix(&tree(false), false), "-22*x1/(7*x2*(x1 + 1))");
        assert_eq!(
            to_prefix(&tree(false)).join(" "),
            "/ * -22 x1 * 7 * x2 + x1 1"
        );
        assert_eq!(
            to_tagged(&tree(false)).join(" "),
            "<mul> -22 x1 <div> 7 x2 <add> x1 1 </add> </mul>"
        );
        // a sign the denominator holds
        assert_eq!(to_infix(&tree(true), false), "-22*x1/(-7*x2*(x1 + 1))");
        assert_eq!(
            to_prefix(&tree(true)).join(" "),
            "/ * -22 x1 * -7 * x2 + x1 1"
        );
        // grouped: the right-nested chains the explicit tokens write
        assert_eq!(to_infix(&tree(false), true), "-22*x1/(7*(x2*(x1 + 1)))");
    }

    /// Rule 10: a sum with the grouping of the explicit token form, in infix and in explicit
    /// tokens, which write it alike.
    #[test]
    fn a_nested_sum_is_the_explicit_tokens_grouping() {
        let x = |s: &str| Node::Name(s.to_string(), s.to_string());
        let terms = |signs: &[bool]| -> Vec<(bool, Node)> {
            signs
                .iter()
                .enumerate()
                .map(|(i, &minus)| (minus, x(&format!("x{}", i + 1))))
                .collect()
        };
        let both = |signs: &[bool]| {
            let node = nested_sum(terms(signs));
            (to_infix(&node, true), to_prefix(&node).join(" "))
        };
        assert_eq!(
            both(&[false, false, false, false]),
            (
                "x1 + (x2 + (x3 + x4))".to_string(),
                "+ x1 + x2 + x3 x4".to_string()
            )
        );
        assert_eq!(
            both(&[false, false, false, true, true]),
            (
                "x1 + (x2 + x3) - x4 - x5".to_string(),
                "- - + x1 + x2 x3 x4 x5".to_string()
            )
        );
        assert_eq!(
            both(&[true, true, true]),
            (
                "-x1 - (x2 + x3)".to_string(),
                "neg + x1 + x2 x3".to_string()
            )
        );
        assert_eq!(
            both(&[false, true]),
            ("x1 - x2".to_string(), "- x1 x2".to_string())
        );
    }

    /// The shape of a prefix expression read by the canonical constructors.
    fn shape_of(tokens: &str) -> String {
        use crate::operators::{OperatorSpec, Operators};
        use crate::tokens::{TokenOverlay, TokenTable, TokenView};
        use std::cell::RefCell;
        let mut order = Vec::new();
        let mut specs: rustc_hash::FxHashMap<String, OperatorSpec> = Default::default();
        for (n, a) in [
            ("+", 2u8),
            ("-", 2),
            ("*", 2),
            ("/", 2),
            ("pow", 2),
            ("neg", 1),
            ("inv", 1),
            ("sin", 1),
            ("tan", 1),
            ("rootn", 2),
        ] {
            order.push(n.to_string());
            specs.insert(
                n.to_string(),
                OperatorSpec {
                    realization: String::new(),
                    alias: vec![],
                    inverse: None,
                    arity: a,
                    precedence: None,
                    commutative: n == "+" || n == "*",
                    family: None,
                    slow: false,
                },
            );
        }
        let ops = Operators::from_specs(order.clone(), specs);
        let table = TokenTable::build(&order, &ops);
        let overlay = RefCell::new(TokenOverlay::new(table.len()));
        let view = TokenView::new(&table, &overlay);
        let cx = Cx::bare(&view);
        let _domain = number_domain(true);
        let toks: Vec<_> = tokens.split(' ').map(|t| view.intern(t)).collect();
        let e = crate::ac::expr::canon(crate::ac::convert::from_prefix(&toks, &cx).unwrap(), &cx);
        shape(&e, &cx)
    }

    /// The shape changes where reading builds another structure: a coefficient or an exponent
    /// of 1 that drops, a sign that becomes a coefficient, an integer exponent for a non-integer
    /// one, parts that collect or cancel. It does not change with the numbers alone, nor with
    /// the display's notation: a joined or a split reciprocal, `rootn(x, 2)` for `x^(1/2)`, a
    /// sign traded across an odd function.
    #[test]
    fn the_shape_changes_with_the_structure_and_not_with_numbers_or_notation() {
        let same = |a: &str, b: &str| assert_eq!(shape_of(a), shape_of(b), "{a} | {b}");
        let apart = |a: &str, b: &str| assert_ne!(shape_of(a), shape_of(b), "{a} | {b}");
        same("* 2 x1", "* 3.5 x1");
        same("pow x1 2.5", "pow x1 0.7");
        same("/ x1 * x2 sin x3", "/ / x1 x2 sin x3");
        same("rootn x1 2", "pow x1 0.5");
        same("inv rootn x1 4", "pow x1 -0.25");
        same("tan neg x1", "neg tan x1");
        same("- sin * 1.1 x1 sin x1", "- sin * 1.2 x1 sin x1");
        apart("* 1.0000001 x1", "x1");
        apart("* -1.0000001 x1", "neg x1");
        apart("pow x1 1.0000001", "x1");
        apart("pow x1 3.0000001", "pow x1 3");
        apart("pow * 2.5 x1 3.0000001", "pow * 2.5 x1 3");
        apart("- sin * 1.1 x1 sin x1", "- sin x1 sin x1");
        apart("+ sin * 1.1 x1 sin x1", "+ sin x1 sin x1");
    }

    /// pi counts as a number, the literal it is written for: a product, sum or power of numbers
    /// and pi is a number, and an exponent of pi is taken at its value, under an integer power
    /// too.
    #[test]
    fn pi_counts_as_a_number_in_the_shape() {
        let same = |a: &str, b: &str| assert_eq!(shape_of(a), shape_of(b), "{a} | {b}");
        let apart = |a: &str, b: &str| assert_ne!(shape_of(a), shape_of(b), "{a} | {b}");
        same("/ 1 * 2 np.pi", "0.15915494309189535");
        same("* x1 * 2 np.pi", "* 6.283185307179586 x1");
        same("+ x1 + * 2 np.pi 1e-20", "+ x1 6.28318530717958600000001");
        same("pow x1 * 2 np.pi", "pow x1 6.283185307179586");
        same("inv pow x1 * 2 np.pi", "pow x1 -6.283185307179586");
        apart("pow x1 np.pi", "pow x1 3");
        apart("* np.pi x1", "x1");
    }
}
