//! The engine side of `prettify`: read an expression's canonical state in a mode's number domain
//! and display it (`ac::prettify`), writing every number so that the display reads back to the
//! state's structure. It applies no rules, and nothing in the engine calls it.
//!
//! **Numbers that would change the structure.** The display writes a number as its short
//! spelling: exactly where that fits the digit budget of significant digits, else as a short exact
//! sum where that fits (`x1 + 1 + 3e-21`, `(2.5e30 + 1e15)*x1`), which keeps its value, else as
//! its float (`k` significant digits at a precision). A short spelling that changes the number's value can change what
//! reading the display back builds: the number becomes 1 and a multiplier or an exponent drops,
//! an integer where a non-integer exponent stood, or equal to another number so that parts
//! collect, cancel or merge. Such a number is written as its short spelling and the rest to its
//! value, `s + r` or `s - r`, the rest written by the same rules (`(1 + 3.1e-21)*x1` for
//! `1.0000000000000000000031*x1`, `sin((1 + 1e-4)*x1) - sin(x1)` at precision 3). A number
//! written with pi factored out as the symbol is decided the same way, since the symbol reads
//! back as a multiple of pi, which the canonical constructors can build otherwise than the
//! number (`sin(x1 + pi)` is `-sin(x1)`): where it would change the structure, the literal
//! `3.141592653589793` is written.
//!
//! The condition is the one general test, not a list of cases: the display reads back through
//! the canonical constructors alone to a state whose SHAPE (`ac::prettify::shape`: the tree with
//! its numbers abstracted, pi counted as a number, and the display's own notation undone) is not
//! the shape of the state after the display's intended folds of functions of floats. Only where
//! a short spelling changes some number's value, or writes the symbol pi, is that read-back
//! made. Where the shapes differ, the numbers are
//! decided one at a time in the order the display writes them, each with every later one still
//! written at its value: its short spelling where the shape holds, else split, else (at a
//! precision) split with the rest in full, else split with the rest written exactly (which
//! writes the number at its value); a number written with the symbol pi has the literal as its
//! one other spelling. Of two numbers that the
//! short spellings make equal, the one written first keeps its short spelling and the other is
//! written as it plus its rest.

use super::memo::SimplifyCtx;
use super::Engine;
use crate::ac::convert::from_prefix;
use crate::ac::convert::NumberPlace;
use crate::ac::expr::{canon, Cx, Ex};
use crate::ac::prettify::{
    shape, to_infix, to_prefix, to_tagged, AsGiven, Choice, Choices, Display, Layout, Magnitude,
    Node, NumberForm, Spellings,
};
use crate::ac::rat::Rat;
use num_bigint::BigInt;
use num_traits::Zero;

/// The output form of `prettify`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrettyForm {
    Infix,
    Explicit,
    Tagged,
}

impl PrettyForm {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "infix" => Some(PrettyForm::Infix),
            "explicit" => Some(PrettyForm::Explicit),
            "tagged" => Some(PrettyForm::Tagged),
            _ => None,
        }
    }

    /// The form's divisor layout: one denominator, or a tagged section.
    fn layout(self) -> Layout {
        match self {
            PrettyForm::Infix | PrettyForm::Explicit => Layout::OneDenominator,
            PrettyForm::Tagged => Layout::Sections,
        }
    }
}

/// How `prettify` writes a display: the digit budget, the significant digits a float shows
/// (`None`: the shortest decimal of its float64), the output form, and whether every sum and
/// product is written with the grouping of the explicit token form (`ac::prettify`, rule 10). The
/// mode is the one whose constructors read the expression: an answer is displayed as its own mode
/// builds it (a permissive answer keeps the groups of its shared numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrettyOptions {
    pub digits: usize,
    pub precision: Option<usize>,
    pub form: PrettyForm,
    pub keep_grouping: bool,
    pub mode: crate::engine::RuleMode,
}

/// A displayed expression: infix text or tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pretty {
    Text(String),
    Tokens(Vec<String>),
}

/// One display with every number written so that the structure stays.
struct Kept {
    shown: Pretty,
    /// Whether it reads back to the kept shape.
    kept: bool,
    /// The shape it keeps.
    reference: Option<String>,
    /// Whether it writes a number with pi factored out as the symbol, or a number where the
    /// state holds another expression (a fold): either reads back with its own place in the
    /// canonical order.
    reorders: bool,
}

fn render(node: &Node, form: PrettyForm, grouped: bool) -> Pretty {
    match form {
        PrettyForm::Infix => Pretty::Text(to_infix(node, grouped)),
        PrettyForm::Explicit => Pretty::Tokens(to_prefix(node)),
        PrettyForm::Tagged => Pretty::Tokens(to_tagged(node)),
    }
}

/// What the canonical state of `c*x1`, `x1 + c` or `x1^c` holds at `place`.
enum Held {
    /// `c` as the canonical constructors read it there, also where it reads as the number that
    /// leaves the variable alone (`1*x1`, `x1 + 0` and `x1^1` are `x1`, `x1^0` is 1).
    Number(Rat),
    /// `x1^(1/n)` held as the root `rootn(x1, n)`: its index `n`, which the display writes as a
    /// number on its own.
    Root(Rat),
}

/// What `state`, the canonical state of `c*x1`, `x1 + c` or `x1^c`, holds at `place`, if it
/// holds `c` there.
fn held_number(state: &Ex, place: NumberPlace, cx: &Cx) -> Option<Held> {
    fn one_number(members: &[Ex]) -> Option<Held> {
        match members {
            [Ex::Num(r), other] | [other, Ex::Num(r)] if !matches!(other, Ex::Num(_)) => {
                Some(Held::Number(r.clone()))
            }
            _ => None,
        }
    }
    match (place, state) {
        (NumberPlace::Coefficient { .. }, Ex::Mul(members)) => one_number(members),
        (NumberPlace::Coefficient { .. }, Ex::Leaf(_)) => Some(Held::Number(Rat::ONE)),
        (NumberPlace::Coefficient { .. }, Ex::Num(r)) if r.is_zero() => {
            Some(Held::Number(Rat::ZERO))
        }
        (NumberPlace::Alone, Ex::Add(members)) => one_number(members),
        (NumberPlace::Alone, Ex::Leaf(_)) => Some(Held::Number(Rat::ZERO)),
        (NumberPlace::Exponent, Ex::Pow(base, k)) if matches!(**base, Ex::Leaf(_)) => match &**k {
            Ex::Num(r) => Some(Held::Number(r.clone())),
            _ => None,
        },
        (NumberPlace::Exponent, Ex::Fun(f, args)) if cx.view.tok_is(*f, "rootn") => {
            match args.as_slice() {
                [Ex::Leaf(_), Ex::Num(n)] => Some(Held::Root(n.clone())),
                _ => None,
            }
        }
        (NumberPlace::Exponent, Ex::Leaf(_)) => Some(Held::Number(Rat::ONE)),
        (NumberPlace::Exponent, Ex::Num(r)) if r.is_one() => Some(Held::Number(Rat::ZERO)),
        _ => None,
    }
}

/// The exact value of `e` where it holds numbers only, as unreduced `(p, q)` with `q != 0`: a
/// number, a numeric literal (also one the f64 number domain keeps apart for its size, a
/// numerator or denominator beyond 2^1022, `7e307`, `5e-324`), and their sums, products and
/// small integer powers. `None` where `e` holds anything else (`x1`, `sin(2)`, `pi`).
fn exact_value(e: &Ex, cx: &Cx) -> Option<(BigInt, BigInt)> {
    match e {
        Ex::Num(r) => Some(r.big_parts()),
        Ex::Leaf(t) => cx.view.with_str(*t, |s| {
            if crate::ac::expr::numeric_leaf(s) {
                crate::ac::rat::token_rational(s)
            } else {
                None
            }
        }),
        Ex::Pow(b, k) => {
            let Ex::Num(k) = &**k else { return None };
            let k = k.small_int().filter(|k| k.unsigned_abs() <= 64)?;
            let (p, q) = exact_value(b, cx)?;
            let (p, q) = if k < 0 { (q, p) } else { (p, q) };
            let n = k.unsigned_abs() as usize;
            (!q.is_zero()).then(|| (num_traits::pow(p, n), num_traits::pow(q, n)))
        }
        Ex::Add(members) => {
            members
                .iter()
                .try_fold((BigInt::from(0u8), BigInt::from(1u8)), |(p, q), m| {
                    let (a, b) = exact_value(m, cx)?;
                    Some((p * &b + a * &q, q * b))
                })
        }
        Ex::Mul(members) => {
            members
                .iter()
                .try_fold((BigInt::from(1u8), BigInt::from(1u8)), |(p, q), m| {
                    let (a, b) = exact_value(m, cx)?;
                    Some((p * a, q * b))
                })
        }
        _ => None,
    }
}

impl Engine {
    /// `number_form`: the form `prettify` writes a number in at `place` under the digit budget
    /// `digits` (`ac::prettify::Display::number_form`). The number is read as `prettify` reads
    /// its input, by the canonical constructors of `mode` in the f64 number domain, where it
    /// stands: in `c*x1`, `x1 + c` or `x1^c`, since a mode's constructors can read a literal by
    /// where it stands (`permissive` reads `0.3000000000000000444*x1` as `0.3*x1`). An exponent
    /// held as a root (`x1^(1/4)` is `rootn(x1, 4)`) is written as its index is, a number on
    /// its own; where the expression holds no number there otherwise, the number on its own. 0 and the written negative zero `-0.0` are written exactly.
    ///
    /// A number the f64 domain keeps apart for its size (a literal with a numerator or
    /// denominator beyond 2^1022: `7e307`, `5e-324`, `1.37085999584293e-299`) is no number of the
    /// canonical state; the display writes it as every number is where that is one numeral, and
    /// as written where it would take several. Its form is the form of its exact
    /// value by the same rules, read in the exact domain (`1.37085999584293e-299` is a float,
    /// `7e307` exact), and beyond that domain's cap by its digits alone
    /// ([`crate::ac::prettify::digits_form`]). `Some(None)` where the tokens read as no number,
    /// `None` for malformed tokens.
    pub(crate) fn ac_number_form(
        &self,
        tokens: &[String],
        digits: usize,
        place: NumberPlace,
        mode: crate::engine::RuleMode,
    ) -> Option<Option<NumberForm>> {
        let x = String::from("x1");
        let carrier: Vec<String> = match place {
            NumberPlace::Coefficient { .. } => [&[String::from("*")], tokens, &[x]].concat(),
            NumberPlace::Alone => [&[String::from("+"), x], tokens].concat(),
            NumberPlace::Exponent => [&[String::from("pow"), x], tokens].concat(),
        };
        let ctx = SimplifyCtx::new(self.tokens.len());
        let lone_toks = self.intern_seq(tokens, &ctx);
        let carrier_toks = self.intern_seq(&carrier, &ctx);
        let view = self.view(&ctx);
        let mut bare = Cx::bare(&view);
        bare.mode = mode;
        let _domain = crate::ac::rat::number_domain(true);
        let lone = canon(from_prefix(&lone_toks, &bare)?, &bare);
        if crate::ac::expr::is_neg_zero(&lone, &view) {
            // the written negative zero, a literal the display writes as written: `-0.0`
            return Some(Some(NumberForm::Exact));
        }
        let display = Display::new(&bare, digits, None, Layout::OneDenominator);
        let Ex::Num(alone) = &lone else {
            // a number kept apart for its size: read where it stands it is still that literal,
            // since no mode's constructors read such a literal otherwise
            let Some((p, q)) = exact_value(&lone, &bare) else {
                return Some(None);
            };
            if q.is_zero() {
                return Some(None);
            }
            let _exact = crate::ac::rat::number_domain(false);
            let form = match Rat::from_big(p.clone(), q.clone()) {
                Some(value) => display.number_form(&value, place),
                None => crate::ac::prettify::digits_form(&p, &q, digits),
            };
            return Some(Some(form));
        };
        let held = canon(from_prefix(&carrier_toks, &bare)?, &bare);
        let form = match held_number(&held, place, &bare) {
            Some(Held::Root(n)) => display.number_form(&n, NumberPlace::Alone),
            Some(Held::Number(r)) => display.number_form(&r, place),
            None => display.number_form(alone, place),
        };
        Some(Some(form))
    }

    /// The shape of the state a display reads back as, read exactly as `prettify` reads its
    /// input: infix text through the strict infix parse, tokens as they stand, then the
    /// canonical constructors in the f64 number domain.
    fn read_shape(&self, shown: &Pretty, mode: crate::engine::RuleMode) -> Option<String> {
        self.tokens_shape(&self.read_display(shown)?, mode)
    }

    /// The shape of the state `tokens` read as, in the f64 number domain.
    fn tokens_shape(&self, tokens: &[String], mode: crate::engine::RuleMode) -> Option<String> {
        let ctx = SimplifyCtx::new(self.tokens.len());
        let toks = self.intern_seq(tokens, &ctx);
        let view = self.view(&ctx);
        let mut bare = Cx::bare(&view);
        bare.mode = mode;
        let _domain = crate::ac::rat::number_domain(true);
        let state = canon(from_prefix(&toks, &bare)?, &bare);
        Some(shape(&state, &bare))
    }

    /// The display of `tokens` with every number as their state holds it: exactly, and every
    /// literal the f64 domain keeps apart as written. Reading it gives that state back.
    fn display_as_given(&self, tokens: &[String], options: PrettyOptions) -> Option<Pretty> {
        let PrettyOptions {
            digits,
            precision,
            form,
            keep_grouping,
            mode,
        } = options;
        let ctx = SimplifyCtx::new(self.tokens.len());
        let toks = self.intern_seq(tokens, &ctx);
        let view = self.view(&ctx);
        let mut bare = Cx::bare(&view);
        bare.mode = mode;
        let _domain = crate::ac::rat::number_domain(true);
        let state = canon(from_prefix(&toks, &bare)?, &bare);
        let mut given = AsGiven::default();
        leaves(&state, &mut given);
        let display = Display::new(&bare, digits, precision, form.layout())
            .with_choices(Choices::all(Choice::Exact))
            .with_as_given(given)
            .with_grouping(keep_grouping);
        Some(render(&display.node(&state), form, keep_grouping))
    }

    /// `prettify`: the display of `tokens` (any dialect) as `options` say (the digit budget, a
    /// float's significant digits, the form, the grouping of sums), its numbers read in the f64
    /// number domain, every number written so that the display keeps the structure (see the
    /// module documentation). `None` on malformed input.
    pub fn ac_prettify(&self, tokens: &[String], options: PrettyOptions) -> Option<Pretty> {
        self.ac_prettify_structure(tokens, options, false)
            .map(|(shown, _)| shown)
    }

    /// [`Engine::ac_prettify`] and whether its display reads back to the shape of the state
    /// after the display's folds. Where no number changes its value that is not checked unless
    /// `verify` asks (and answers `true`).
    ///
    /// At a precision the display is of the state its shortened numbers read back as. Rounding to
    /// `k` digits can change the order in which reading puts the factors of a product or the
    /// orientation it gives a sum (`(1 - 27/(4*x1))*(27*log(x1)/4 - 91/2)` reads back as
    /// `(91/2 - 27*log(x1)/4)*(27/(4*x1) - 1)`), so the display of that state, whose shape is
    /// checked to be the same, is the one that is its own display. The symbol pi does the same
    /// at every precision: it reads back as a factor, with its own place in the canonical order
    /// of a sum's terms (`3.141592653589793*x2 + sin(x1)` reads back from `pi*x2 + sin(x1)` as
    /// `sin(x1) + pi*x2`). So does a number written where the state holds another expression, a
    /// function of floats folded or numbers combined at their floats: `cos(c) - x2` folds to
    /// `-x2 - 0.997`, which reads back as `-(x2 + 0.997)`. So does a numeric literal leaf
    /// written with other text than its token: the leaf it reads back as takes its text's place
    /// in the canonical order, and a text that is a number of the domain is combined with the
    /// numbers beside it (`x1^(1.0000000000000000000003e-299 + 22/7)` is written
    /// `x1^(1e-299 + 22/7)`, which reads back as `x1^3.142857142857143`). At full precision with
    /// none of these, rounding to the nearest float keeps every order, and the display needs no
    /// second look.
    pub fn ac_prettify_structure(
        &self,
        tokens: &[String],
        options: PrettyOptions,
        verify: bool,
    ) -> Option<(Pretty, bool)> {
        let first = self.display_keeping(tokens, options, verify)?;
        if (options.precision.is_none() && !first.reorders) || !first.kept {
            return Some((first.shown, first.kept));
        }
        let Some(read) = self.read_display(&first.shown) else {
            return Some((first.shown, first.kept));
        };
        let own = match self.display_keeping(&read, options, true) {
            Some(again)
                if again.kept && self.read_shape(&again.shown, options.mode) == first.reference =>
            {
                return Some((again.shown, true));
            }
            Some(again) => again.shown == first.shown,
            None => false,
        };
        // Without the second look, the first display where it is its own display and its
        // reading keeps the structure, else every number as the state holds it: never a display
        // whose reading does not keep the structure, nor one that displays as another. (The
        // reading of `x1*sin(1.371e-299)` keeps the structure of `sin(1.37085999584293e-299)*x1`,
        // but displays as `1.371e-299*x1`, the function of a number of the domain folded.)
        if own && self.tokens_shape(&read, options.mode) == first.reference {
            return Some((first.shown, true));
        }
        Some((self.display_as_given(tokens, options)?, true))
    }

    /// The tokens a display is read back from, as `prettify` reads its input: infix text through
    /// the strict infix parse, tokens as they stand.
    fn read_display(&self, shown: &Pretty) -> Option<Vec<String>> {
        match shown {
            Pretty::Text(s) => self.parse(s, true, false, true).ok(),
            Pretty::Tokens(t) => Some(t.clone()),
        }
    }

    /// One display of `tokens` with every number written so that the structure stays, whether
    /// it does, and the shape it keeps.
    fn display_keeping(
        &self,
        tokens: &[String],
        options: PrettyOptions,
        verify: bool,
    ) -> Option<Kept> {
        let PrettyOptions {
            digits,
            precision,
            form,
            keep_grouping,
            mode,
        } = options;
        let ctx = SimplifyCtx::new(self.tokens.len());
        let toks = self.intern_seq(tokens, &ctx);
        let view = self.view(&ctx);
        let mut bare = Cx::bare(&view);
        bare.mode = mode;
        let _domain = crate::ac::rat::number_domain(true);
        let state = canon(from_prefix(&toks, &bare)?, &bare);
        // Every display of the state spells a number alike: one spelling of each, for all.
        let spellings = Spellings::default();
        let display = |choices: &Choices, given: &AsGiven| {
            Display::new(&bare, digits, precision, form.layout())
                .with_choices(choices.clone())
                .with_as_given(given.clone())
                .with_spellings(spellings.clone())
                .with_grouping(keep_grouping)
        };
        let written = |display: &Display| -> (Pretty, Vec<Magnitude>, bool) {
            let node = display.node(&state);
            (
                render(&node, form, keep_grouping),
                display.changed(),
                display.pi_symbol_written() || display.folds() || display.respells(),
            )
        };
        let reference = Some(
            Display::new(&bare, digits, precision, form.layout())
                .with_choices(Choices::all(Choice::Exact))
                .with_spellings(spellings.clone())
                .kept_shape(&state),
        );
        let kept = |p: &Pretty| self.read_shape(p, mode) == reference;
        // With the grouping kept at full precision the display evaluates as the state does: its
        // sums and products in the state's order (rule 10) and every number as the state's
        // tokens write it, exactly. A float one rounding from a quotient the tokens divide by
        // (`sin(3.1415926535897e37*x1*x2/3313)`) would not, and a function that amplifies its
        // argument shows the rounding.
        let first = if keep_grouping && precision.is_none() {
            Choices::all(Choice::Exact)
        } else {
            Choices::default()
        };
        let census = display(&first, &AsGiven::default()).with_census();
        let (shown, changed, reorders) = written(&census);
        // A literal the f64 domain keeps apart is not written alike with another number, another
        // literal of the same value included: where its spelling reads as the value another
        // number's spelling reads as, reading the display back would take the two for one
        // number, so it is written as written, without a trial.
        let (mut given, mut alike) = census.written_alike();
        // So is one whose text is a number of the domain where that number would be combined
        // with another: as a coefficient of a term alike another, beside another number, inside
        // a function or power of numbers ([`Display::combining`]).
        let (combined, noted) = census.combining(&state);
        given.extend(combined);
        alike.extend(noted);
        if given.is_empty() {
            if changed.is_empty() {
                // Every number is written at its value, and no two numbers alike.
                let held = !verify || kept(&shown);
                return Some(Kept {
                    shown,
                    kept: held,
                    reference,
                    reorders,
                });
            }
            if kept(&shown) {
                return Some(Kept {
                    shown,
                    kept: true,
                    reference,
                    reorders,
                });
            }
        }
        let pass = |choices: &Choices| written(&display(choices, &given));
        let changed: Vec<Magnitude> = changed.into_iter().filter(|m| !alike.contains(m)).collect();
        // Each magnitude, in the order first written, takes the first choice that keeps the
        // structure with the earlier ones decided and the later ones exact: short, else split,
        // else (at a precision) split with its rest in full, else split exactly. At full
        // precision a split's rest is already written in full.
        let after_short: &[Choice] = if precision.is_some() {
            &[Choice::Split, Choice::SplitFull, Choice::SplitExact]
        } else {
            &[Choice::Split, Choice::SplitExact]
        };
        let with_short = |base: &Choices, run: &[Magnitude]| {
            let mut c = base.clone();
            run.iter().for_each(|a| c.set(a.clone(), Choice::Short));
            c
        };
        let keeps = |c: &Choices| kept(&pass(c).0);
        // A run of magnitudes that keeps the structure written short is found at once, by a
        // galloping search for the first magnitude whose short spelling breaks it and a
        // bisection of the last step: trials logarithmic in the run's length, where a trial per
        // magnitude, each a display and its reading, takes time quadratic in their number.
        // Wherever writing more numbers short only breaks a structure that fewer keep, this is
        // the choice made magnitude by magnitude; every choice taken has kept the structure.
        let mut choices = Choices::all(Choice::Exact);
        let mut i = 0;
        while i < changed.len() {
            // `changed[i..lo]` short keeps the structure; `changed[i..hi]` short breaks it
            let (mut lo, mut step) = (i, 1);
            let mut hi = None;
            while lo < changed.len() {
                let probe = (lo + step).min(changed.len());
                if keeps(&with_short(&choices, &changed[i..probe])) {
                    lo = probe;
                    step *= 2;
                } else {
                    hi = Some(probe);
                    break;
                }
            }
            if let Some(mut hi) = hi {
                while hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    if keeps(&with_short(&choices, &changed[i..mid])) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            choices = with_short(&choices, &changed[i..lo]);
            let Some(a) = changed.get(lo) else { break };
            if matches!(a, Magnitude::Big(..)) {
                // A literal beyond the exact domain's cap is written as written by every choice
                // but the short one: the display its short spelling was tried against.
                choices.set(a.clone(), Choice::Exact);
                i = lo + 1;
                continue;
            }
            for &choice in after_short {
                choices.set(a.clone(), choice);
                if choice == Choice::SplitExact || keeps(&choices) {
                    break;
                }
            }
            i = lo + 1;
        }
        let (shown, _, reorders) = pass(&choices);
        let held = kept(&shown);
        Some(Kept {
            shown,
            kept: held,
            reference,
            reorders,
        })
    }
}

/// The leaves of `e`, by their tokens.
fn leaves(e: &Ex, out: &mut AsGiven) {
    match e {
        Ex::Leaf(t) => {
            out.insert(*t);
        }
        Ex::Add(v) | Ex::Mul(v) => v.iter().for_each(|x| leaves(x, out)),
        Ex::Pow(b, x) => {
            leaves(b, out);
            leaves(x, out);
        }
        Ex::Fun(_, args) => args.iter().for_each(|x| leaves(x, out)),
        _ => {}
    }
}
