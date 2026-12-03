//! A SUM WITH ONE MEMBER REPLACED, AT THE COST OF THE CHANGE.
//!
//! The search rebuilds every candidate into the whole state it is (`ac::search`): a move inside a
//! member of a sum rebuilds the sum through [`add`] over all its members, once per candidate, so a
//! round over a sum of `n` terms costs about `n^2` of the constructor's work. [`BagSummary::replace`]
//! returns EXACTLY what [`add`] returns for the sum's members with member `i` replaced by a new
//! addend, which may spread into several terms, at the cost of the change. The summary holds what
//! [`add`] reads of each member, computed once per round: each member's terms as the like-term
//! stage leaves them, their keys (exact and sign-blind), the numbers they share and the groups
//! those write ([`group_shared_numbers`]), the sum's order, and the reads of its content and
//! orientation, which add up over its terms. A replacement computes the new member's part, the
//! decisions it touches and nothing else.
//!
//! WHERE IT APPLIES, and why it is [`add`]'s answer: [`add`] acts on each member alone up to its
//! finishing stage (the order, the shared numbers, the content and the orientation) wherever
//! nothing makes two members meet -- no like terms (exact or up to sign), literals whose partition
//! is one number other than zero, no special member (NaN, an infinity, a fitted constant, the
//! written -0, a zero product, a part holding an infinity where the absorption settles), no splice
//! of a collected term into the sum again, no re-settled sign, a sum that is not ground, and the
//! bag-wide read `settled_by_others` unchanged for the members that read it. There a member's terms
//! are a function of the member (computed once), and the finishing stage is decided from the
//! summary: the shared numbers group by magnitude (a group the replacement does not touch keeps its
//! decision, a touched one is decided again from its members), and the content and orientation add
//! up over the finished terms. Permissive's tie of the two orientations is broken by strict's
//! prices of the two spellings, the sums built by this path in strict's bare context from the
//! terms strict's constructors read once per round ([`StrictSide`]). Every other case is handed
//! to [`add`] ([`Fallback`]), as is a decision the summary cannot make alone: a content other than
//! one, a flip of the orientation (its premise reads the whole sum), a tie in the order. The
//! differential gate (feature `sum-rebuild-differential`) runs [`add`] beside every incremental result,
//! `strict_price` beside every strict price, and compares.

use super::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::RefCell;

/// Why a replacement went to the full constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// A member the replacement keeps touches a special path.
    KeptSpecial,
    /// The sum is ground (valued whole), or its terms are.
    Ground,
    /// The written negative zero.
    NegZero,
    /// A part holding an infinity, where the absorption settles.
    InfiniteParts,
    /// `settled_by_others` turns for a member that reads it.
    Settled,
    NaN,
    Infinity,
    Const,
    /// A factored sum that does not scale (`0 * inf`).
    Opaque,
    /// The literals sum to zero.
    ZeroLiteral,
    ZeroProduct,
    /// A collected term re-enters the sum (`push_term`'s splice).
    TermSplice,
    /// A term the sign fold re-settles.
    Resettle,
    InfCarrying,
    /// The literals of the sum stay several (a fold the number domain refuses).
    Literals,
    LikeTerm,
    SignBlind,
    /// Fewer than three finished terms.
    Small,
    /// The one group of shared numbers is the whole sum.
    WholeGroup,
    /// A tie in the sum's order.
    Tie,
    /// A content other than one.
    Content,
    /// The orientation flips (its premise reads the whole sum).
    Flip,
    /// Permissive's tie of the two orientations, broken by strict's price toward the flip.
    StrictFlip,
}

impl Fallback {
    /// The counter of this reason (feature `search-counters`).
    #[cfg(feature = "search-counters")]
    pub(crate) fn counter(self) -> &'static str {
        match self {
            Fallback::KeptSpecial => "sum_rebuild_fb_kept_special",
            Fallback::Ground => "sum_rebuild_fb_ground",
            Fallback::NegZero => "sum_rebuild_fb_neg_zero",
            Fallback::InfiniteParts => "sum_rebuild_fb_infinite_parts",
            Fallback::Settled => "sum_rebuild_fb_settled",
            Fallback::NaN => "sum_rebuild_fb_nan",
            Fallback::Infinity => "sum_rebuild_fb_infinity",
            Fallback::Const => "sum_rebuild_fb_const",
            Fallback::Opaque => "sum_rebuild_fb_opaque",
            Fallback::ZeroLiteral => "sum_rebuild_fb_zero_literal",
            Fallback::ZeroProduct => "sum_rebuild_fb_zero_product",
            Fallback::TermSplice => "sum_rebuild_fb_term_splice",
            Fallback::Resettle => "sum_rebuild_fb_resettle",
            Fallback::InfCarrying => "sum_rebuild_fb_inf_carrying",
            Fallback::Literals => "sum_rebuild_fb_literals",
            Fallback::LikeTerm => "sum_rebuild_fb_like_term",
            Fallback::SignBlind => "sum_rebuild_fb_sign_blind",
            Fallback::Small => "sum_rebuild_fb_small",
            Fallback::WholeGroup => "sum_rebuild_fb_whole_group",
            Fallback::Tie => "sum_rebuild_fb_tie",
            Fallback::Content => "sum_rebuild_fb_content",
            Fallback::Flip => "sum_rebuild_fb_flip",
            Fallback::StrictFlip => "sum_rebuild_fb_strict_flip",
        }
    }
}

/// A finished term: what [`add`]'s finishing stage reads of it.
#[derive(Clone)]
struct Elem {
    ex: Ex,
    /// [`add_term_cmp`]'s split: constant-like, key, coefficient.
    constlike: bool,
    okey: Ex,
    ocoef: Coef,
    /// The number it shares ([`shared_number`]).
    share: Option<Coef>,
    /// Its magnitude for the content ([`content_magnitude`]).
    wmag: Coef,
    /// The orientation's reads (`orientation_decided`): its negation's price over its own, `None`
    /// where it does not negate; its sign key and its negation's.
    d: Option<i128>,
    sk: (u32, u32),
    skn: (u32, u32),
    absorbs: bool,
    /// Its negation (`negate_term`), read by permissive's tie break.
    neg: Option<Ex>,
    /// Not ground (`in_ground`).
    non_ground: bool,
    /// What the trade flip of a sum holding it reads of its negation, built at the first read.
    negd: std::cell::OnceCell<Option<NegData>>,
    /// What the search reads of it ([`Vals`]), built at the first read.
    vals: std::cell::OnceCell<Vals>,
}

/// What a sum's trade flip (`sign_trade_flip_raw`) reads of a term's negation `n`: `add_term_cmp`'s
/// split of `n`, and the reads of the flipped sum's orientation (`orientation_decided` over the
/// negated terms): the price of `n`'s negation over `n`'s (`None` where it does not negate), its
/// sign key, and whether that negation is the term again.
#[derive(Clone)]
struct NegData {
    constlike: bool,
    okey: Ex,
    ocoef: Coef,
    dnn: Option<i128>,
    sknn: (u32, u32),
    back: bool,
}

impl NegData {
    fn cmp(&self, o: &NegData, view: &TokenView) -> Ordering {
        (self.constlike as u8)
            .cmp(&(o.constlike as u8))
            .then_with(|| cmp_ex(&self.okey, &o.okey, view))
            .then_with(|| self.ocoef.order(&o.ocoef))
    }
}

/// The reads of a flipped sum's orientation, summed over its terms (`orientation_decided` over the
/// negated terms, the wrapper of a content-1 sum and the tie kept).
#[derive(Clone, Copy, Default)]
struct TradeSums {
    none: i64,
    delta: i128,
    c: i64,
    s1: i64,
    cn: i64,
    s2: i64,
    not_back: i64,
}

impl TradeSums {
    fn add(&mut self, e: &Elem, n: &NegData, k: i64) {
        match n.dnn {
            Some(d) => self.delta += d * k as i128,
            None => self.none += k,
        }
        // the flipped sum's terms are the negations `n` (sign keys `skn`), their negations `nn`
        let (c, s) = (e.skn.0 as i64, e.skn.1 as i64);
        let (cn, sn) = (n.sknn.0 as i64, n.sknn.1 as i64);
        self.c += k * c;
        self.s1 += k * (s + c);
        self.cn += k * cn;
        self.s2 += k * (sn + 2 * cn);
        self.not_back += k * (!n.back) as i64;
    }
}

impl Elem {
    fn new(ex: Ex, cx: &Cx) -> Elem {
        let view = cx.view;
        let (ocoef, okey) = term_split(ex.clone(), view);
        let neg = negate_term(&ex, cx);
        let (d, skn) = match &neg {
            Some(n) => (
                Some(complexity(n, view) as i128 - complexity(&ex, view) as i128),
                sign_key(n, view),
            ),
            None => (None, (0, 0)),
        };
        Elem {
            constlike: is_constlike(&okey),
            share: shared_number(&ex, view),
            wmag: content_magnitude(&ex, view),
            sk: sign_key(&ex, view),
            absorbs: term_absorbs_negation(&ex),
            non_ground: ex.has_measure_space(view) || ex.contains_wildcard(view),
            okey,
            ocoef,
            d,
            skn,
            neg,
            ex,
            negd: std::cell::OnceCell::new(),
            vals: std::cell::OnceCell::new(),
        }
    }

    /// What a trade flip reads of its negation ([`NegData`]); `None` where it does not negate.
    fn neg_data(&self, cx: &Cx) -> Option<&NegData> {
        self.negd
            .get_or_init(|| {
                let view = cx.view;
                let n = self.neg.as_ref()?;
                let (ocoef, okey) = term_split(n.clone(), view);
                let nn = negate_term(n, cx);
                let (dnn, sknn, back) = match &nn {
                    Some(m) => (
                        Some(complexity(m, view) as i128 - complexity(n, view) as i128),
                        sign_key(m, view),
                        *m == self.ex,
                    ),
                    None => (None, (0, 0), false),
                };
                Some(NegData {
                    constlike: is_constlike(&okey),
                    okey,
                    ocoef,
                    dnn,
                    sknn,
                    back,
                })
            })
            .as_ref()
    }

    /// What the search reads of the term ([`Vals`]).
    fn vals(&self, cx: &Cx) -> Vals {
        *self.vals.get_or_init(|| vals(&self.ex, cx))
    }

    /// [`add_term_cmp`] of the two terms.
    fn cmp(&self, o: &Elem, view: &TokenView) -> Ordering {
        (self.constlike as u8)
            .cmp(&(o.constlike as u8))
            .then_with(|| cmp_ex(&self.okey, &o.okey, view))
            .then_with(|| self.ocoef.order(&o.ocoef))
    }
}

/// The orientation's reads, summed over finished terms.
#[derive(Clone, Copy, Default)]
struct Sums {
    none: i64,
    absorbs: i64,
    delta: i128,
    c: i64,
    s1: i64,
    cn: i64,
    s2: i64,
}

impl Sums {
    fn add(&mut self, e: &Elem, k: i64) {
        match e.d {
            Some(d) => self.delta += d * k as i128,
            None => self.none += k,
        }
        self.absorbs += k * e.absorbs as i64;
        let (c, s) = (e.sk.0 as i64, e.sk.1 as i64);
        let (cn, sn) = (e.skn.0 as i64, e.skn.1 as i64);
        self.c += k * c;
        self.s1 += k * (s + c);
        self.cn += k * cn;
        self.s2 += k * (sn + 2 * cn);
    }
}

/// A finished term of the base: a term the groups leave as it is, or a written group.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Fin {
    Elem(u32),
    Written(u32),
}

/// What one addend gives the like-term stage, as [`add`]'s flatten and collection make it: its
/// terms (bucket key, collected term) and its literals.
struct Contribution {
    terms: Vec<(Ex, Ex)>,
    lits: Vec<Rat>,
    /// It read `settled_by_others` (a negative factored sum that does not unfactor by itself).
    reads_settled: bool,
}

/// [`add`]'s flatten and like-term stage on one addend, as [`add`] takes it among others that do
/// not meet it, `settled` being the sum's `settled_by_others`; a special path is a [`Fallback`].
fn contribution(item: &Ex, settled: bool, cx: &Cx) -> Result<Contribution, Fallback> {
    let mut stack: Vec<Ex> = vec![item.clone()];
    let mut raw: Vec<Ex> = Vec::new();
    let mut lits: Vec<Rat> = Vec::new();
    let mut reads_settled = false;
    while let Some(e) = stack.pop() {
        match e {
            Ex::NaN => return Err(Fallback::NaN),
            Ex::Add(v) => stack.extend(v.into_iter().rev()),
            Ex::Mul(v) => {
                let spread = match factored_sum(&v) {
                    Some((r, inner)) => {
                        let spreads = unfactors(&r, inner, cx)
                            || (r.is_negative() && {
                                reads_settled = true;
                                settled
                            });
                        if spreads {
                            match inner
                                .iter()
                                .map(|t| scale_term(t, &r, cx))
                                .collect::<Option<Vec<Ex>>>()
                            {
                                Some(scaled) => Some(scaled),
                                None => return Err(Fallback::Opaque),
                            }
                        } else {
                            None
                        }
                    }
                    None => None,
                };
                match spread {
                    Some(scaled) => stack.extend(scaled.into_iter().rev()),
                    None => raw.push(Ex::Mul(v)),
                }
            }
            Ex::Num(r) => lits.push(r),
            Ex::PosInf | Ex::NegInf => return Err(Fallback::Infinity),
            Ex::Const(_) => return Err(Fallback::Const),
            other => raw.push(other),
        }
    }
    let mut terms: Vec<(Ex, Ex)> = Vec::with_capacity(raw.len());
    for t in raw {
        if zero_product(&t, cx) {
            return Err(Fallback::ZeroProduct);
        }
        let (c, key) = term_split(t, cx.view);
        if key.contains_const() {
            return Err(Fallback::Const);
        }
        let joined = term_join(c, key.clone(), cx);
        // `add`'s `push_term`: a collected term that re-enters the sum
        let splices = match &joined {
            Ex::Add(_) | Ex::Num(_) => true,
            Ex::Mul(v) => {
                factored_sum(v).is_some_and(|(r, inner)| !r.is_zero() && unfactors(&r, inner, cx))
            }
            _ => false,
        };
        if splices {
            return Err(Fallback::TermSplice);
        }
        // `add`'s re-settle of a term's sign
        if let Ex::Mul(v) = &joined {
            let neg_coeff = v.iter().any(|f| matches!(f, Ex::Num(r) if r.is_negative()));
            let banned_add = v.iter().any(|f| {
                matches!(f, Ex::Add(ts) if ts.iter().any(|m| {
                    m.contains_const()
                        || matches!(m, Ex::PosInf | Ex::NegInf)
                        || term_absorbs_negation(m)
                }))
            });
            if neg_coeff && banned_add {
                return Err(Fallback::Resettle);
            }
        }
        if is_inf_carrying(&joined) {
            return Err(Fallback::InfCarrying);
        }
        terms.push((key, joined));
    }
    Ok(Contribution {
        terms,
        lits,
        reads_settled,
    })
}

/// A part holding an infinity beside a variable (`collect_infinite_parts`), or a product holding
/// one: read wider than the collection does, which only hands more to [`add`].
fn infinite_part(e: &Ex, cx: &Cx) -> bool {
    let infinite_sum = |t: &Ex| {
        matches!(t, Ex::Add(v) if v.iter().any(|m| matches!(m, Ex::PosInf | Ex::NegInf))
            && v.iter().any(|m| m.has_measure_space(cx.view)))
    };
    infinite_sum(e) || matches!(e, Ex::Mul(m) if m.iter().any(infinite_sum))
}

/// The reads [`add`] makes of one member of the sum before its flatten.
struct Member {
    non_ground: bool,
    neg_zero: bool,
    inf_part: bool,
    /// `settled_by_others`' first read (`holds_negative_factored`).
    nf: bool,
    reads_settled: bool,
    /// Its terms (ids into `terms`), or the special path it touches.
    part: Result<Vec<u32>, Fallback>,
}

/// A term of the base, as the like-term stage reads it.
struct TermRec {
    member: u32,
    key: Ex,
    sig: Option<u64>,
    elem: u32,
}

/// THE SUMMARY OF A SUM for the replacements of one round (module docs).
pub(crate) struct BagSummary {
    members: Vec<Member>,
    /// `settles_others` of each member, read lazily and in order, as [`add`] reads it.
    zn: RefCell<Vec<Option<bool>>>,
    non_ground: usize,
    neg_zero: usize,
    inf_parts: usize,
    nf: usize,
    settled: bool,
    /// Members whose part read `settled`.
    reads_settled: usize,
    /// Members whose part touches a special path.
    failed: usize,
    terms: Vec<TermRec>,
    key_index: FxHashMap<u64, Vec<u32>>,
    /// The members of every two terms of an equal key, and of an equal sign-blind signature.
    key_pairs: Vec<(u32, u32)>,
    sig_index: FxHashMap<u64, Vec<u32>>,
    sig_pairs: Vec<(u32, u32)>,
    /// The literals of the members, by member.
    lits: Vec<(u32, Rat)>,
    elems: Vec<Elem>,
    non_ground_elems: usize,
    /// The elements sharing each number, and the decision of each group of two or more: the
    /// written group (an index into `written`) or `None`.
    shares: FxHashMap<Coef, Vec<u32>>,
    decisions: FxHashMap<Coef, Option<u32>>,
    written: Vec<Elem>,
    /// The finished terms in the sum's order, and their position.
    fin: Vec<Fin>,
    fin_index: FxHashMap<Fin, u32>,
    /// A tie in the base order.
    tie: bool,
    sums: Sums,
    wmags: FxHashMap<Coef, i64>,
    /// Permissive's strict side, built at its first use in the round.
    strict: RefCell<Option<std::rc::Rc<StrictSide>>>,
    /// The trade flips' base, built at its first use in the round.
    trade: RefCell<Option<std::rc::Rc<TradeBase>>>,
}

impl BagSummary {
    /// The summary of the sum of `v` under `cx`.
    pub(crate) fn build(v: &[Ex], cx: &Cx) -> BagSummary {
        let view = cx.view;
        let mut s = BagSummary {
            members: Vec::with_capacity(v.len()),
            zn: RefCell::new(vec![None; v.len()]),
            non_ground: 0,
            neg_zero: 0,
            inf_parts: 0,
            nf: 0,
            settled: false,
            reads_settled: 0,
            failed: 0,
            terms: Vec::new(),
            key_index: FxHashMap::default(),
            key_pairs: Vec::new(),
            sig_index: FxHashMap::default(),
            sig_pairs: Vec::new(),
            lits: Vec::new(),
            elems: Vec::new(),
            non_ground_elems: 0,
            shares: FxHashMap::default(),
            decisions: FxHashMap::default(),
            written: Vec::new(),
            fin: Vec::new(),
            fin_index: FxHashMap::default(),
            tie: false,
            sums: Sums::default(),
            wmags: FxHashMap::default(),
            strict: RefCell::new(None),
            trade: RefCell::new(None),
        };
        let flags: Vec<(bool, bool, bool, bool)> = v
            .iter()
            .map(|m| {
                (
                    m.has_measure_space(view) || m.contains_wildcard(view),
                    is_neg_zero(m, view),
                    infinite_part(m, cx),
                    holds_negative_factored(m),
                )
            })
            .collect();
        s.non_ground = flags.iter().filter(|f| f.0).count();
        s.neg_zero = flags.iter().filter(|f| f.1).count();
        s.inf_parts = flags.iter().filter(|f| f.2).count();
        s.nf = flags.iter().filter(|f| f.3).count();
        s.settled = f64_zero_signs(cx) && s.nf > 0 && s.any_zn(v, &[], cx);
        for (j, (m, f)) in v.iter().zip(&flags).enumerate() {
            let mut reads_settled = false;
            let part = match contribution(m, s.settled, cx) {
                Ok(c) => {
                    reads_settled = c.reads_settled;
                    let mut ids = Vec::with_capacity(c.terms.len());
                    for (key, joined) in c.terms {
                        let elem = s.elems.len() as u32;
                        s.elems.push(Elem::new(joined, cx));
                        ids.push(s.terms.len() as u32);
                        s.terms.push(TermRec {
                            member: j as u32,
                            sig: sign_blind_sig(&key),
                            key,
                            elem,
                        });
                    }
                    s.lits.extend(c.lits.into_iter().map(|r| (j as u32, r)));
                    Ok(ids)
                }
                Err(e) => {
                    s.failed += 1;
                    Err(e)
                }
            };
            s.reads_settled += reads_settled as usize;
            s.members.push(Member {
                non_ground: f.0,
                neg_zero: f.1,
                inf_part: f.2,
                nf: f.3,
                reads_settled,
                part,
            });
        }
        s.non_ground_elems = s.elems.iter().filter(|e| e.non_ground).count();
        // like terms, exact and up to sign
        for (id, t) in s.terms.iter().enumerate() {
            let slot = s.key_index.entry(ex_hash(&t.key)).or_default();
            for &o in slot.iter() {
                let o = &s.terms[o as usize];
                if o.key == t.key {
                    s.key_pairs.push((o.member, t.member));
                }
            }
            slot.push(id as u32);
            if let Some(g) = t.sig {
                let slot = s.sig_index.entry(g).or_default();
                for &o in slot.iter() {
                    s.sig_pairs.push((s.terms[o as usize].member, t.member));
                }
                slot.push(id as u32);
            }
        }
        // the shared numbers and their groups
        for (id, e) in s.elems.iter().enumerate() {
            if let Some(m) = &e.share {
                s.shares.entry(m.clone()).or_default().push(id as u32);
            }
        }
        let mut grouped = vec![false; s.elems.len()];
        let mut shares: Vec<(&Coef, &Vec<u32>)> =
            s.shares.iter().filter(|(_, ids)| ids.len() >= 2).collect();
        shares.sort_by(|a, b| a.0.order(b.0));
        let mut decisions = FxHashMap::default();
        let mut written: Vec<Elem> = Vec::new();
        for (m, ids) in shares {
            match decide_group(ids.iter().map(|&k| &s.elems[k as usize]), cx) {
                Some(w) => {
                    for &k in ids {
                        grouped[k as usize] = true;
                    }
                    decisions.insert(m.clone(), Some(written.len() as u32));
                    written.push(w);
                }
                None => {
                    decisions.insert(m.clone(), None);
                }
            }
        }
        s.decisions = decisions;
        s.written = written;
        let mut fin: Vec<Fin> = (0..s.elems.len() as u32)
            .filter(|&k| !grouped[k as usize])
            .map(Fin::Elem)
            .chain((0..s.written.len() as u32).map(Fin::Written))
            .collect();
        fin.sort_by(|a, b| s.fin_elem(*a).cmp(s.fin_elem(*b), view));
        s.tie = fin
            .windows(2)
            .any(|w| s.fin_elem(w[0]).cmp(s.fin_elem(w[1]), view) == Ordering::Equal);
        let mut sums = Sums::default();
        let mut wmags: FxHashMap<Coef, i64> = FxHashMap::default();
        for &f in &fin {
            let e = s.fin_elem(f);
            sums.add(e, 1);
            *wmags.entry(e.wmag.clone()).or_default() += 1;
        }
        s.fin_index = fin
            .iter()
            .enumerate()
            .map(|(k, &f)| (f, k as u32))
            .collect();
        s.fin = fin;
        s.sums = sums;
        s.wmags = wmags;
        s
    }

    fn fin_elem(&self, f: Fin) -> &Elem {
        match f {
            Fin::Elem(k) => &self.elems[k as usize],
            Fin::Written(k) => &self.written[k as usize],
        }
    }

    /// `settled_by_others`' second read over the members but `skip` (ascending), in order, read
    /// lazily as [`add`] reads it (the first that holds ends it).
    fn any_zn(&self, v: &[Ex], skip: &[usize], cx: &Cx) -> bool {
        for (j, m) in v.iter().enumerate() {
            if skip.binary_search(&j).is_ok() {
                continue;
            }
            let known = self.zn.borrow()[j];
            let z = match known {
                Some(z) => z,
                None => {
                    let z = settles_others(m, cx);
                    self.zn.borrow_mut()[j] = Some(z);
                    z
                }
            };
            if z {
                return true;
            }
        }
        false
    }

    /// [`add`] of the members `v` (the ones this summary was built from) with member `i` replaced
    /// by `new`, or the reason it goes to [`add`].
    pub(crate) fn replace(
        &self,
        v: &[Ex],
        i: usize,
        new: &Ex,
        cx: &Cx,
    ) -> Result<Replaced, Fallback> {
        self.replace_many(v, &[i], std::slice::from_ref(new), cx)
    }

    /// [`add`] of the members `v` without the members `gone` (ascending) and with the addends
    /// `new`, or the reason it goes to [`add`]. Where the addends stand among the members does
    /// not matter: [`add`] reads the members as a multiset wherever this path decides.
    fn replace_many(
        &self,
        v: &[Ex],
        gone: &[usize],
        new: &[Ex],
        cx: &Cx,
    ) -> Result<Replaced, Fallback> {
        let view = cx.view;
        let is_gone = |j: usize| gone.binary_search(&j).is_ok();
        let gone_members = gone.iter().map(|&j| &self.members[j]);
        if self.failed > gone_members.clone().filter(|m| m.part.is_err()).count() {
            return Err(Fallback::KeptSpecial);
        }
        // the bag-wide reads before the flatten
        let count = |f: fn(&Member) -> bool| gone_members.clone().filter(|m| f(m)).count();
        let non_ground = new
            .iter()
            .filter(|e| e.has_measure_space(view) || e.contains_wildcard(view))
            .count();
        if self.non_ground - count(|m| m.non_ground) + non_ground == 0 {
            return Err(Fallback::Ground);
        }
        if cx.f64_semantics()
            && self.neg_zero - count(|m| m.neg_zero)
                + new.iter().filter(|e| is_neg_zero(e, view)).count()
                > 0
        {
            return Err(Fallback::NegZero);
        }
        if Law::InfinityAbsorbs.settles(cx)
            && self.inf_parts - count(|m| m.inf_part)
                + new.iter().filter(|e| infinite_part(e, cx)).count()
                > 0
        {
            return Err(Fallback::InfiniteParts);
        }
        let kept_nf = self.nf - count(|m| m.nf);
        let settled = f64_zero_signs(cx)
            && kept_nf + new.iter().filter(|e| holds_negative_factored(e)).count() > 0
            && (self.any_zn(v, gone, cx) || new.iter().any(|e| settles_others(e, cx)));
        if settled != self.settled && self.reads_settled > count(|m| m.reads_settled) {
            return Err(Fallback::Settled);
        }
        let mut terms: Vec<(Ex, Ex)> = Vec::new();
        let mut new_lits: Vec<Rat> = Vec::new();
        for e in new {
            let part = contribution(e, settled, cx)?;
            terms.extend(part.terms);
            new_lits.extend(part.lits);
        }
        let gone_ids: Vec<u32> = gone_members
            .clone()
            .filter_map(|m| m.part.as_ref().ok())
            .flatten()
            .copied()
            .collect();
        // like terms: none between the new terms and the kept ones, or among either
        let kept_member = |j: u32| !is_gone(j as usize);
        if self
            .key_pairs
            .iter()
            .any(|&(a, b)| kept_member(a) && kept_member(b))
        {
            return Err(Fallback::LikeTerm);
        }
        if self
            .sig_pairs
            .iter()
            .any(|&(a, b)| kept_member(a) && kept_member(b))
        {
            return Err(Fallback::SignBlind);
        }
        let mut new_keys: FxHashMap<u64, Vec<&Ex>> = FxHashMap::default();
        let mut new_sigs: FxHashSet<u64> = FxHashSet::default();
        for (key, _) in &terms {
            let h = ex_hash(key);
            let kept_hit = self.key_index.get(&h).is_some_and(|ids| {
                ids.iter().any(|&o| {
                    let o = &self.terms[o as usize];
                    kept_member(o.member) && o.key == *key
                })
            });
            let slot = new_keys.entry(h).or_default();
            if kept_hit || slot.contains(&key) {
                return Err(Fallback::LikeTerm);
            }
            slot.push(key);
            if let Some(g) = sign_blind_sig(key) {
                let kept_hit = self.sig_index.get(&g).is_some_and(|ids| {
                    ids.iter()
                        .any(|&o| kept_member(self.terms[o as usize].member))
                });
                if kept_hit || !new_sigs.insert(g) {
                    return Err(Fallback::SignBlind);
                }
            }
        }
        // the finished terms the replacement removes and adds
        let mut added: Vec<Elem> = terms
            .into_iter()
            .map(|(_, joined)| Elem::new(joined, cx))
            .collect();
        let gone_elems: FxHashSet<u32> = gone_ids
            .iter()
            .map(|&t| self.terms[t as usize].elem)
            .collect();
        // `in_ground` of the terms beside the literal
        let gone_non_ground = gone_elems
            .iter()
            .filter(|&&k| self.elems[k as usize].non_ground)
            .count();
        if self.non_ground_elems == gone_non_ground && added.iter().all(|e| !e.non_ground) {
            return Err(Fallback::Ground);
        }
        // the literals: their partition (`add`'s literal scan), one number, which lands beside the
        // terms (`land`)
        let mut lits: Vec<Rat> = self
            .lits
            .iter()
            .filter(|(j, _)| kept_member(*j))
            .map(|(_, r)| r.clone())
            .chain(new_lits)
            .collect();
        if !lits.is_empty() {
            lits.sort_unstable_by(|a, b| a.cmp_exact(b));
            let summed = (lits.len() >= 2).then(|| lits.clone());
            let mut parts = literal_partition_sum(lits, false, cx);
            let acc = match parts.len() {
                0 => return Err(Fallback::ZeroLiteral),
                1 => parts.pop().expect("one literal"),
                _ => return Err(Fallback::Literals),
            };
            if let Some(summed) = &summed {
                record_pure(summed, &acc);
            }
            added.push(Elem::new(Ex::Num(land(acc, cx)), cx));
        }
        let n_elems = self.elems.len() - gone_elems.len() + added.len();
        if n_elems < 3 {
            return Err(Fallback::Small);
        }
        // the shared numbers: the groups the replacement touches, decided again
        let mut removed: FxHashSet<Fin> = FxHashSet::default();
        let mut inserted: Vec<Elem> = Vec::new();
        let mut touched: Vec<Coef> = Vec::new();
        for &k in &gone_elems {
            match &self.elems[k as usize].share {
                Some(m) => {
                    if !touched.contains(m) {
                        touched.push(m.clone());
                    }
                }
                None => {
                    removed.insert(Fin::Elem(k));
                }
            }
        }
        let mut fresh: Vec<Elem> = Vec::new();
        for e in added {
            match &e.share {
                Some(m) => {
                    if !touched.contains(m) {
                        touched.push(m.clone());
                    }
                    fresh.push(e);
                }
                None => inserted.push(e),
            }
        }
        let mut groups = self.decisions.len() as i64;
        let mut one_group_size: Option<usize> = None;
        for m in &touched {
            let base: &[u32] = self.shares.get(m).map_or(&[], Vec::as_slice);
            let kept: Vec<u32> = base
                .iter()
                .copied()
                .filter(|k| !gone_elems.contains(k))
                .collect();
            let joining: Vec<&Elem> = fresh
                .iter()
                .filter(|e| e.share.as_ref() == Some(m))
                .collect();
            let size = kept.len() + joining.len();
            let base_written = match self.decisions.get(m) {
                Some(d) => {
                    groups -= 1;
                    *d
                }
                None => None,
            };
            let decided = if size >= 2 {
                groups += 1;
                one_group_size = Some(size);
                decide_group(
                    kept.iter()
                        .map(|&k| &self.elems[k as usize])
                        .chain(joining.iter().copied()),
                    cx,
                )
            } else {
                None
            };
            // the base's finished terms of this number that change, and the candidate's
            match (base_written, decided) {
                (Some(w0), Some(w)) => {
                    removed.insert(Fin::Written(w0));
                    inserted.push(w);
                }
                (Some(w0), None) => {
                    removed.insert(Fin::Written(w0));
                    inserted.extend(kept.iter().map(|&k| self.elems[k as usize].clone()));
                    inserted.extend(joining.into_iter().cloned());
                }
                (None, Some(w)) => {
                    removed.extend(base.iter().map(|&k| Fin::Elem(k)));
                    inserted.push(w);
                }
                (None, None) => {
                    removed.extend(
                        base.iter()
                            .filter(|k| gone_elems.contains(k))
                            .map(|&k| Fin::Elem(k)),
                    );
                    inserted.extend(joining.into_iter().cloned());
                }
            }
        }
        if groups == 1 {
            // `group_shared_numbers` writes no group where one group is the whole sum
            let size = match one_group_size {
                Some(size) if self.decisions.keys().all(|m| touched.contains(m)) => size,
                _ => self
                    .decisions
                    .keys()
                    .find(|m| !touched.contains(m))
                    .map_or(0, |m| self.shares[m].len()),
            };
            if size == n_elems {
                return Err(Fallback::WholeGroup);
            }
        }
        // the order: each inserted term's place among the base's, no tie
        if self.tie {
            return Err(Fallback::Tie);
        }
        let mut placed: Vec<(usize, Elem)> = Vec::with_capacity(inserted.len());
        for e in inserted {
            let at = self
                .fin
                .partition_point(|&f| self.fin_elem(f).cmp(&e, view) == Ordering::Less);
            // (the base has no tie, so one base term at most compares equal: one that goes is
            // no tie)
            if at < self.fin.len()
                && !removed.contains(&self.fin[at])
                && self.fin_elem(self.fin[at]).cmp(&e, view) == Ordering::Equal
            {
                return Err(Fallback::Tie);
            }
            placed.push((at, e));
        }
        placed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1, view)));
        if placed
            .windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].1.cmp(&w[1].1, view) == Ordering::Equal)
        {
            return Err(Fallback::Tie);
        }
        // the content and the orientation, from the sums (`whole_primitive_sum`)
        let mut sums = self.sums;
        let mut wmag_delta: FxHashMap<&Coef, i64> = FxHashMap::default();
        for &f in &removed {
            let e = self.fin_elem(f);
            sums.add(e, -1);
            *wmag_delta.entry(&e.wmag).or_default() -= 1;
        }
        for (_, e) in &placed {
            sums.add(e, 1);
            *wmag_delta.entry(&e.wmag).or_default() += 1;
        }
        let n_fin = self.fin.len() - removed.len() + placed.len();
        let probe: &Coef = match placed.first() {
            Some((_, e)) => &e.wmag,
            None => match self.fin.iter().find(|f| !removed.contains(f)) {
                Some(&f) => &self.fin_elem(f).wmag,
                None => return Err(Fallback::Small),
            },
        };
        let same = self.wmags.get(probe).copied().unwrap_or(0)
            + wmag_delta.get(probe).copied().unwrap_or(0);
        if same == n_fin as i64 && !probe.is_one() {
            return Err(Fallback::Content);
        }
        // strict's two sums of the candidate (permissive's tie breaks), built at the first read
        let strict: RefCell<Option<(Ex, Ex)>> = RefCell::new(None);
        if sums.absorbs == 0 && sums.none == 0 {
            let delta = mu_sign() as i128 + sums.delta;
            if delta < 0 {
                return Err(Fallback::Flip);
            }
            if delta == 0 {
                // permissive's tie: the orientation strict prices lower (`strict_price`)
                let tie = if matches!(cx.mode, RuleMode::Permissive) {
                    let (a, b) = self.strict_prices(&removed, &placed, &strict, false, cx);
                    a.cmp(&b)
                } else {
                    Ordering::Equal
                };
                match tie {
                    Ordering::Greater => return Err(Fallback::StrictFlip),
                    Ordering::Less => {}
                    Ordering::Equal => {
                        let current = (sums.c, sums.s1);
                        let flip = (sums.cn + 1, sums.s2 + 1);
                        if flip < current {
                            return Err(Fallback::Flip);
                        }
                    }
                }
            }
        }
        // the sum, in its order
        let mut out: Vec<Ex> = Vec::with_capacity(n_fin);
        let mut next = placed.iter().peekable();
        for (k, &f) in self.fin.iter().enumerate() {
            while let Some((_, e)) = next.next_if(|(at, _)| *at == k) {
                out.push(e.ex.clone());
            }
            if !removed.contains(&f) {
                out.push(self.fin_elem(f).ex.clone());
            }
        }
        out.extend(next.map(|(_, e)| e.ex.clone()));
        Ok(Replaced {
            sum: Ex::Add(out),
            removed,
            placed,
            sums,
            strict,
        })
    }

    /// The candidate's terms in its order: the base's finished terms without `removed` (`false`,
    /// their place in `fin`) and `placed` (`true`, their index).
    fn candidate_order(
        &self,
        removed: &FxHashSet<Fin>,
        placed: &[(usize, Elem)],
    ) -> Vec<(bool, usize)> {
        let mut order: Vec<(bool, usize)> = Vec::with_capacity(self.fin.len() + placed.len());
        let mut next = placed.iter().enumerate().peekable();
        for (k, f) in self.fin.iter().enumerate() {
            while let Some((j, _)) = next.next_if(|(_, (at, _))| *at == k) {
                order.push((true, j));
            }
            if !removed.contains(f) {
                order.push((false, k));
            }
        }
        order.extend(next.map(|(j, _)| (true, j)));
        order
    }

    /// STRICT'S TWO SUMS of the candidate (the base's finished terms without `removed` and with
    /// `placed`): the sum of the terms and the sum of their negations, each term read by strict's
    /// constructors (`canon` in the bare strict context, once per round for the base's) and each
    /// sum built by the incremental path in that context ([`StrictSide`]), by [`add`] where that
    /// hands it back. Kept in `cache` for the candidate.
    fn strict_sums(
        &self,
        removed: &FxHashSet<Fin>,
        placed: &[(usize, Elem)],
        cache: &RefCell<Option<(Ex, Ex)>>,
        cx: &Cx,
    ) -> (Ex, Ex) {
        if let Some(sums) = cache.borrow().as_ref() {
            return sums.clone();
        }
        let bare = Cx::bare(cx.view);
        // one scope for the re-walks, as `canon` holds one for the whole sum
        let _memo = FlipScope::open();
        let side = self.strict_side(&bare);
        let mut gone: Vec<usize> = removed.iter().map(|f| self.fin_index[f] as usize).collect();
        gone.sort_unstable();
        let read = |e: &Ex| canon(e.clone(), &bare);
        let plain: Vec<Ex> = placed.iter().map(|(_, e)| read(&e.ex)).collect();
        let negated: Vec<Ex> = placed
            .iter()
            .map(|(_, e)| read(e.neg.as_ref().expect("a negatable term")))
            .collect();
        let order = self.candidate_order(removed, placed);
        let sum = |s: &BagSummary, base: &[Ex], new: Vec<Ex>| {
            crate::count!("sum_rebuild_strict_sums", 1);
            match s.replace_many(base, &gone, &new, &bare) {
                // the sum is a factor of `-1 * (sum)` next, whose sign placement asks its trade
                // flip: decided here too, from the strict summary
                Ok(r) => {
                    if let Some(flip) = s.trade_flip(&r, &bare) {
                        #[cfg(feature = "sum-rebuild-differential")]
                        {
                            let full = sign_trade_flip_fresh(&r.sum, &bare);
                            crate::counters::bump("sum_rebuild_diff_trade_checked", 1);
                            if full != flip {
                                crate::counters::bump("sum_rebuild_diff_trade_mismatch", 1);
                                eprintln!(
                                    "SUM REBUILD DIFFERENTIAL STRICT TRADE FLIP MISMATCH {:?}",
                                    r.sum
                                );
                                if cfg!(test) {
                                    panic!(
                                        "sum rebuild differential mismatch: a strict trade flip"
                                    );
                                }
                            }
                        }
                        remember_sign_trade_flip(r.sum.clone(), flip, &bare);
                    }
                    r.sum
                }
                Err(_) => {
                    crate::count!("sum_rebuild_strict_sums_full", 1);
                    // in the candidate's order, as the whole sum is read
                    let items: Vec<Ex> = order
                        .iter()
                        .map(|&(p, k)| if p { new[k].clone() } else { base[k].clone() })
                        .collect();
                    add(items, &bare)
                }
            }
        };
        let sums = (
            sum(&side.plain_sum, &side.plain, plain),
            sum(&side.negated_sum, &side.negated, negated),
        );
        *cache.borrow_mut() = Some(sums.clone());
        sums
    }

    /// PERMISSIVE'S TIE BREAK (`orientation_decided`, `strict_price`) for the candidate sum, priced
    /// from strict's two sums ([`BagSummary::strict_sums`]), certificate-free: the sum and its
    /// negation `-1 * (negated terms)` (`flipped` false), or, for the sum of the negated terms (a
    /// trade flip's orientation, `flipped` true, every negated term's negation the term again),
    /// that sum and `-1 * (terms)`. `(price of the one, of the other)`.
    fn strict_prices(
        &self,
        removed: &FxHashSet<Fin>,
        placed: &[(usize, Elem)],
        cache: &RefCell<Option<(Ex, Ex)>>,
        flipped: bool,
        cx: &Cx,
    ) -> (u64, u64) {
        let view = cx.view;
        let bare = Cx::bare(view);
        let (plain, negated) = self.strict_sums(removed, placed, cache, cx);
        let (one, other) = if flipped {
            (negated, plain)
        } else {
            (plain, negated)
        };
        let a = complexity(&one, view);
        let b = complexity(&mul(vec![Ex::Num(Rat::NEG_ONE), other], &bare), view);
        // The incremental rebuild's differential gate: the two prices against `strict_price`'s own
        #[cfg(feature = "sum-rebuild-differential")]
        {
            let order = self.candidate_order(removed, placed);
            let term = |&(p, k): &(bool, usize)| {
                if p {
                    &placed[k].1
                } else {
                    self.fin_elem(self.fin[k])
                }
            };
            let terms: Vec<Ex> = order.iter().map(|o| term(o).ex.clone()).collect();
            let negs: Vec<Ex> = order
                .iter()
                .map(|o| term(o).neg.clone().expect("a negatable term"))
                .collect();
            let full = if flipped {
                (
                    strict_price(&negs, false, cx),
                    strict_price(&terms, true, cx),
                )
            } else {
                (
                    strict_price(&terms, false, cx),
                    strict_price(&negs, true, cx),
                )
            };
            crate::counters::bump("sum_rebuild_diff_strict_checked", 1);
            if full != (a, b) {
                crate::counters::bump("sum_rebuild_diff_strict_mismatch", 1);
                eprintln!(
                    "SUM REBUILD DIFFERENTIAL STRICT PRICE MISMATCH (flipped {flipped}) {:?} vs {full:?}",
                    (a, b)
                );
                if cfg!(test) {
                    panic!("sum rebuild differential mismatch: the strict prices are not strict_price's");
                }
            }
        }
        (a, b)
    }

    /// THE TRADE FLIP OF THE CANDIDATE SUM (`sign_trade_flip` of `r.sum`, as a product the sum is a
    /// factor of asks it), decided from the summary: the sum's terms negated one by one, in the
    /// sum's order, where the negated sum's own orientation files it bare and a sign may enter
    /// the sum (`Law::ClassSignTrade`), else no flip. The negated sum's orientation is read as
    /// [`add`]'s ([`TradeSums`]: the price of each negated term's negation, the sign keys, and in
    /// `permissive` strict's prices from strict's two sums of the candidate). `None` where the
    /// summary cannot decide it: a tie in the negated terms' order, or a negated term whose
    /// negation is not the term again where permissive's tie needs strict's prices.
    pub(crate) fn trade_flip(&self, r: &Replaced, cx: &Cx) -> Option<Option<Ex>> {
        let view = cx.view;
        // no flip of a sum holding a member that absorbs a negation (the sum holds no constant and
        // no infinity here), nor of one with a term that does not negate
        if r.sums.absorbs > 0 || r.sums.none > 0 {
            return Some(None);
        }
        let tb = self.trade_base(cx);
        let mut ts = tb.sums;
        for &f in &r.removed {
            let e = self.fin_elem(f);
            if let Some(n) = e.neg_data(cx) {
                ts.add(e, n, -1);
            }
        }
        for (_, e) in &r.placed {
            ts.add(e, e.neg_data(cx)?, 1);
        }
        // does the negated sum's own orientation turn it back (`flipped_orientation_wins`)?
        let wins = if ts.none > 0 {
            false
        } else {
            let delta = mu_sign() as i128 + ts.delta;
            if delta != 0 {
                delta < 0
            } else {
                let tie = if matches!(cx.mode, RuleMode::Permissive) {
                    if ts.not_back > 0 {
                        return None;
                    }
                    let (a, b) = self.strict_prices(&r.removed, &r.placed, &r.strict, true, cx);
                    a.cmp(&b)
                } else {
                    Ordering::Equal
                };
                match tie {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => (ts.cn + 1, ts.s2 + 1) < (ts.c, ts.s1),
                }
            }
        };
        if wins || !Law::ClassSignTrade.holds(&r.sum, cx) {
            return Some(None);
        }
        // the negated terms in the sum's order: the base's, and each placed one at its place
        if tb.tie {
            return None;
        }
        let key = |k: u32| self.fin_elem(self.fin[k as usize]).neg_data(cx);
        let mut at: Vec<(usize, &Elem, &NegData)> = Vec::with_capacity(r.placed.len());
        for (_, e) in &r.placed {
            let n = e.neg_data(cx)?;
            let p = tb
                .order
                .partition_point(|&k| key(k).is_some_and(|m| m.cmp(n, view) == Ordering::Less));
            if p < tb.order.len()
                && !r.removed.contains(&self.fin[tb.order[p] as usize])
                && key(tb.order[p]).is_some_and(|m| m.cmp(n, view) == Ordering::Equal)
            {
                return None;
            }
            at.push((p, e, n));
        }
        at.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(b.2, view)));
        if at
            .windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].2.cmp(w[1].2, view) == Ordering::Equal)
        {
            return None;
        }
        let mut out: Vec<Ex> = Vec::with_capacity(self.fin.len() + at.len());
        let mut next = at.iter().peekable();
        for (p, &k) in tb.order.iter().enumerate() {
            while let Some((_, e, _)) = next.next_if(|(q, _, _)| *q == p) {
                out.push(e.neg.clone().expect("a negatable term"));
            }
            let f = self.fin[k as usize];
            if !r.removed.contains(&f) {
                out.push(self.fin_elem(f).neg.clone().expect("a negatable term"));
            }
        }
        out.extend(next.map(|(_, e, _)| e.neg.clone().expect("a negatable term")));
        Some(Some(Ex::Add(out)))
    }

    /// What the search reads of the candidate sum ([`Vals`]), from its terms' (each term
    /// read once: the base's once per round), not by walking the sum.
    pub(crate) fn vals(&self, r: &Replaced, cx: &Cx) -> Vals {
        let order = self.candidate_order(&r.removed, &r.placed);
        let terms: Vec<Vals> = order
            .iter()
            .map(|&(p, k)| {
                if p {
                    r.placed[k].1.vals(cx)
                } else {
                    self.fin_elem(self.fin[k]).vals(cx)
                }
            })
            .collect();
        vals_by(&r.sum, cx, &mut |k| terms[k])
    }

    /// The round's base of the trade flips ([`TradeBase`]), built at its first use.
    fn trade_base(&self, cx: &Cx) -> std::rc::Rc<TradeBase> {
        if let Some(t) = self.trade.borrow().as_ref() {
            return t.clone();
        }
        let view = cx.view;
        let mut sums = TradeSums::default();
        let mut order: Vec<u32> = Vec::with_capacity(self.fin.len());
        for (k, &f) in self.fin.iter().enumerate() {
            let e = self.fin_elem(f);
            if let Some(n) = e.neg_data(cx) {
                sums.add(e, n, 1);
                order.push(k as u32);
            }
        }
        let key = |k: u32| {
            self.fin_elem(self.fin[k as usize])
                .neg_data(cx)
                .expect("a negated term")
        };
        order.sort_by(|&a, &b| key(a).cmp(key(b), view));
        let tie = order
            .windows(2)
            .any(|w| key(w[0]).cmp(key(w[1]), view) == Ordering::Equal);
        let t = std::rc::Rc::new(TradeBase { sums, order, tie });
        *self.trade.borrow_mut() = Some(t.clone());
        t
    }

    /// The round's strict side of the sum ([`StrictSide`]), built at its first use.
    fn strict_side(&self, bare: &Cx) -> std::rc::Rc<StrictSide> {
        if let Some(s) = self.strict.borrow().as_ref() {
            return s.clone();
        }
        crate::count!("sum_rebuild_strict_sides", 1);
        let read = |e: &Ex| canon(e.clone(), bare);
        let plain: Vec<Ex> = self
            .fin
            .iter()
            .map(|&f| read(&self.fin_elem(f).ex))
            .collect();
        // a term that does not negate leaves the orientation to its `None` (no tie is broken)
        let negated: Vec<Ex> = self
            .fin
            .iter()
            .map(|&f| match &self.fin_elem(f).neg {
                Some(n) => read(n),
                None => read(&self.fin_elem(f).ex),
            })
            .collect();
        let side = std::rc::Rc::new(StrictSide {
            plain_sum: BagSummary::build(&plain, bare),
            negated_sum: BagSummary::build(&negated, bare),
            plain,
            negated,
        });
        *self.strict.borrow_mut() = Some(side.clone());
        side
    }
}

/// A REPLACEMENT THE SUMMARY DECIDED ([`BagSummary::replace`]): the sum [`add`] returns, and what
/// the trade flip of that sum reads ([`BagSummary::trade_flip`]).
pub(crate) struct Replaced {
    pub(crate) sum: Ex,
    removed: FxHashSet<Fin>,
    placed: Vec<(usize, Elem)>,
    sums: Sums,
    strict: RefCell<Option<(Ex, Ex)>>,
}

/// THE TRADE FLIPS' BASE of a sum for one round: the reads of the negated sum's orientation summed
/// over the base's finished terms that negate ([`TradeSums`]), those terms' places in `fin` in the
/// order of their negations, and whether that order holds a tie.
struct TradeBase {
    sums: TradeSums,
    order: Vec<u32>,
    tie: bool,
}

/// PERMISSIVE'S STRICT SIDE of a sum for one round: the base's finished terms (in the sum's order)
/// and their negations, each read by strict's constructors (`canon` in the bare strict context),
/// and the summaries of the two sums they build there.
struct StrictSide {
    plain: Vec<Ex>,
    negated: Vec<Ex>,
    plain_sum: BagSummary,
    negated_sum: BagSummary,
}

/// WHAT THE SEARCH READS OF A CANDIDATE, each a fold over the node's children: its
/// price and whether it is a piece of a literal ([`priced`], `complexity`), how many of its products
/// nest a quantity's own powers ([`own_power_nestings`]) and the hash of its shape
/// ([`shape_hash_by`]). The search reads them of a candidate from the terms its sum's summary
/// already read ([`BagSummary::vals`]), instead of walking the whole state three times.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Vals {
    pub(crate) price: u64,
    pub(crate) piece: bool,
    pub(crate) nest: usize,
    pub(crate) hash: u64,
}

/// A bit mixer (splitmix64's finalizer) for [`shape_hash_by`].
fn mix(h: u64) -> u64 {
    let mut z = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// THE HASH OF A NODE'S SHAPE from its children's (`child`, by their place): a sum's children
/// combined without their order (a canonical sum's order is a function of its members), every other
/// node's in order, a leaf by its value. Equal expressions hash alike; the search's set of states
/// compares the states a hash meets.
pub(crate) fn shape_hash_by(e: &Ex, child: &mut dyn FnMut(usize) -> u64) -> u64 {
    match e {
        Ex::Add(v) => mix((0..v.len()).fold(0xADD0, |h, k| h.wrapping_add(mix(child(k))))),
        Ex::Mul(v) => (0..v.len()).fold(mix(0x3A1), |h, k| mix(h ^ child(k))),
        Ex::Fun(f, v) => {
            let head = {
                use std::hash::{Hash, Hasher};
                let mut h = rustc_hash::FxHasher::default();
                f.hash(&mut h);
                h.finish()
            };
            (0..v.len()).fold(mix(head ^ 0xF0), |h, k| mix(h ^ child(k)))
        }
        Ex::Pow(..) => mix(mix(0x90 ^ child(0)) ^ child(1)),
        leaf => mix(ex_hash(leaf)),
    }
}

/// The children of a node, in their place.
fn children(e: &Ex) -> Vec<&Ex> {
    match e {
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => v.iter().collect(),
        Ex::Pow(b, x) => vec![&**b, &**x],
        _ => Vec::new(),
    }
}

/// [`Vals`] of the node `e`, its children's read by `child` (by their place).
pub(crate) fn vals_by(e: &Ex, cx: &Cx, child: &mut dyn FnMut(usize) -> Vals) -> Vals {
    let kids = children(e);
    let kv: Vec<Vals> = (0..kids.len()).map(&mut *child).collect();
    // a child's place, read off its address among the node's children
    let place = |c: &Ex| {
        kids.iter()
            .position(|k| std::ptr::eq(*k, c))
            .expect("a child of the node")
    };
    let (price, piece) = match e {
        Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, v) => {
            let base = v.as_ptr() as usize;
            let at = |c: &Ex| (c as *const Ex as usize - base) / std::mem::size_of::<Ex>();
            priced_by(e, cx.view, &mut |c| {
                let k = at(c);
                (kv[k].price, kv[k].piece)
            })
        }
        _ => priced_by(e, cx.view, &mut |c| {
            let k = place(c);
            (kv[k].price, kv[k].piece)
        }),
    };
    let own = usize::from(matches!(e, Ex::Mul(_)) && nests_own_powers(e, cx));
    Vals {
        price,
        piece,
        nest: own + kv.iter().map(|v| v.nest).sum::<usize>(),
        hash: shape_hash_by(e, &mut |k| kv[k].hash),
    }
}

/// [`Vals`] of `e`, walked whole.
pub(crate) fn vals(e: &Ex, cx: &Cx) -> Vals {
    let kids = children(e);
    vals_by(e, cx, &mut |k| vals(kids[k], cx))
}

/// A group of terms sharing a number, decided as [`group_shared_numbers`] decides it: the written
/// group's finished term, or `None`.
fn decide_group<'e>(members: impl Iterator<Item = &'e Elem>, cx: &Cx) -> Option<Elem> {
    let mut group: Vec<Ex> = members.map(|e| e.ex.clone()).collect();
    group.sort_by(|a, b| add_term_cmp(a, b, cx.view));
    group_written(group, cx).map(|w| Elem::new(w, cx))
}
