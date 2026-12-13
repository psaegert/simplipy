//! `bessely(nu, x)`, `besseli(nu, x)` and `besselk(nu, x)` at arbitrary precision, for the table
//! and both high-precision evaluators: their REAL values at FINITE operands. The callers own NaN
//! and the infinities, where the reals' cells and float64's differ (`scipy_cell` gives
//! float64's).
//!
//! THE CELLS at finite operands:
//!
//! * a negative argument: Y and K have no real value (NaN); I has one at an integer order only,
//!   `I_n(-x) = (-1)^n I_n(x)`, and none otherwise;
//! * a zero argument: `K_nu(0) = +inf`; `Y_nu(0) = -inf` for `nu >= 0`, and at a negative order
//!   the limit `-sign(cos(nu pi)) inf` (`Y_-1(0) = +inf`); at a negative half-integer order,
//!   where `cos(nu pi)` changes sign, the limit taken in the order and the argument together does
//!   not exist: no value (NaN); `I_0(0) = 1`,
//!   `I_nu(0) = 0` for `nu > 0` and for a negative integer `nu`, and at a negative non-integer
//!   order the pole's one-sided limit, the infinity of the sign of `1/Gamma(nu + 1)`;
//! * an integer order reads its reflection (`Y_-n = (-1)^n Y_n`, `I_-n = I_n`), and K is even in
//!   its order.
//!
//! THE VALUE, within the last place of `p` bits (every error bound is held below `2^-(p + 16)`
//! of the value before the one final rounding), or `None` (Unresolved) where it cannot be had
//! within the caps (the order to `besselj::NU_CAP`, the argument to `X_CAP` for Y, `I_X_CAP` for
//! I and the I-difference of K, `K_X_CAP` for K):
//!
//! * Y: the Hankel expansion with `besselj`'s P and Q where x is large
//!   (`Y = sqrt(2/(pi x)) (P sin w + Q cos w)`, its remainders bounded by the first neglected
//!   terms, DLMF 10.17(iii)); at an integer order the series of DLMF 10.8.1; at a non-integer
//!   order `(J_nu cos(nu pi) - J_-nu) / sin(nu pi)` at the precision its cancellation needs.
//! * I: the power series `(x/2)^nu / Gamma(nu + 1) sum_k (x^2/4)^k / (k! (nu + 1)_k)`
//!   (`besselj::series`).
//! * K: the expansion `sqrt(pi/(2x)) e^-x sum_k a_k(nu)/x^k` (DLMF 10.40.2) where it reaches the
//!   target: for real `nu` and `x > 0` its remainder after `l >= |nu| - 1/2` terms is bounded by
//!   the first neglected term (DLMF 10.40(ii)), and it terminates at a half-integer order. Where
//!   it does not reach the target but x is still large against it (`k_temme`), Temme's
//!   normalisation read by Miller's backward recurrence (below). Else at an integer order the
//!   series of DLMF 10.31.1, at a non-integer one `pi (I_-nu - I_nu) / (2 sin(nu pi))` at the
//!   precision its cancellation needs (about `2x log2(e)` bits).
//!
//! THE BACKWARD RECURRENCE FOR K. Split `nu = n + mu` with `mu` in (-1/2, 1/2], and write
//! `z = 2x`, `a = mu + 1/2` and `U_k = U(a + k, 2mu + 1, z)` (Kummer's U, positive). Then
//! `K_mu(x) = sqrt(pi/(2x)) e^-x / S` with `S = sum_k C_k U_k/U_0`, `C_0 = 1`,
//! `C_k = C_(k-1) A_(k-1)/k` and `A_k = (k + 1/2)^2 - mu^2` (Temme 1975, J. Comput. Phys. 19; DLMF
//! 10.39.6), the ratios `U_k/U_0` read backward from an index N by
//! `U_(k-1) = (z + 2k) U_k - A_k U_(k+1)` (DLMF 13.3.7), `K_(mu+1)/K_mu =
//! (x + a + (mu^2 - 1/4) U_1/U_0)/x` (DLMF 13.3.10), and `K_nu` by the forward recurrence
//! `K_(m+1) = K_(m-1) + (2m/x) K_m`, whose terms are positive. The truncation is bracketed, not
//! estimated: the tail ratio `U_(N+1)/U_N` lies in `[1/(z + 2N + 2), 1/(z + a + N)]` (the
//! recurrence, then DLMF 13.4.4 under Chebyshev's association inequality and Jensen's), and the
//! tail of S past N is at most `(N + a)/(z - 1)` times its N-th term (a telescoping sum of Gamma
//! ratios). Every step is increasing in both, so the two runs from starts just outside those
//! bounds (rounded outwards) enclose K, and the value is their midpoint. Their rounding is bounded
//! a priori by `2^(1-wp) (6N^2 + 24N + 4n + 32)`; every coefficient is exact (`mu`, `mu^2`, `A_k`).
//!
//! The integer-order series need Euler's constant, read by Brent and McMillan's algorithm B1
//! (`euler_gamma`, its error below `pi e^(-4n)`).

use super::besselj::{
    approx, besselj_positive, hankel, hankel_growth, is_odd, log2_abs, series, small, BITS_CAP,
    NU_CAP, TERM_CAP, X_CAP,
};
use astro_float::{BigFloat, Consts, RoundingMode, INF_NEG, INF_POS, NAN};

const RM: RoundingMode = RoundingMode::ToEven;

/// The largest argument I is read at: its series costs about 1.4 x terms, and I grows like
/// `e^x` (`I_0(1e4)` is about `10^4339`).
pub(crate) const I_X_CAP: f64 = 1e4;
/// The largest argument K is read at: `e^-x` stays inside the float's exponent range well past
/// it.
pub(crate) const K_X_CAP: f64 = 1e8;

/// THE KERNELS' CAPS: is the Bessel head `name` (`besselj`, `bessely`, `besseli`, `besselk`) at
/// the order `nuf` and the positive argument `xf` past them, where it is Unresolved at every
/// precision? The order to `NU_CAP`; the argument to `X_CAP` (J, Y), `I_X_CAP` (I), `K_X_CAP`
/// (K). The kernels test their caps here, after their cells (a non-positive argument, an
/// infinite operand).
pub(crate) fn beyond_caps(name: &str, nuf: f64, xf: f64) -> bool {
    let x_cap = match name {
        "besseli" => I_X_CAP,
        "besselk" => K_X_CAP,
        _ => X_CAP,
    };
    nuf.abs() > NU_CAP || xf > x_cap
}

/// `(sin(pi nu), cos(pi nu))` at `wp` bits, each read off `nu`'s distance to the nearest of its
/// zeros, exactly (at the order's own bits, which carry it: `table::bessel_order`):
/// `sin(pi nu) = (-1)^n sin(pi (nu - n))` with `n` the nearest integer and
/// `cos(pi nu) = (-1)^(m+1) sin(pi (nu - m - 1/2))` with `m + 1/2` the nearest half-integer, so
/// each keeps the working precision however near `nu` lies to a zero of it (`sin` exactly 0 at an
/// integer, `cos` exactly 0 at a half-integer).
fn sincos_pi(nu: &BigFloat, wp: usize, cc: &mut Consts) -> (BigFloat, BigFloat) {
    let lnu = log2_abs(nu).unwrap_or(0).max(0) as usize;
    let fp = wp + lnu + nu.precision().unwrap_or(wp) + 8;
    let half = small(1, 64).div(&small(2, 64), 64, RM);
    let mut sin_pi = |r: &BigFloat| {
        if r.is_zero() {
            small(0, wp)
        } else {
            cc.pi(wp + 8, RM).mul(r, wp + 8, RM).sin(wp, RM, cc)
        }
    };
    let n = nu.add(&half, fp, RM).floor();
    let mut s = sin_pi(&nu.sub(&n, fp, RM));
    let m = nu.floor();
    let mut c = sin_pi(&nu.sub(&m, fp, RM).sub(&half, fp, RM));
    if is_odd(&n) {
        s = s.neg();
    }
    if !is_odd(&m) {
        c = c.neg();
    }
    (s, c)
}

/// `nu` a finite integer-valued order, as an integer (the caller capped it).
fn as_order(nu: &BigFloat) -> u64 {
    approx(nu).abs().round() as u64
}

/// The sign of `1/Gamma(nu + 1)` at a negative non-integer `nu`: positive above -1, and
/// `(-1)^ceil(-(nu + 1))` below.
fn reciprocal_gamma_positive(nu: &BigFloat, p: usize) -> bool {
    let z = nu.add(&small(1, p), nu.precision().unwrap_or(p) + 64, RM);
    !z.is_negative() || !is_odd(&z.neg().ceil())
}

// ------------------------------------------------------------------------------- Y

/// `Y_nu(x)` at finite operands (module documentation); `None` = Unresolved.
pub(crate) fn bessely(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    if x.is_negative() && !x.is_zero() {
        return Some(NAN);
    }
    if x.is_zero() {
        if !nu.is_negative() {
            return Some(INF_NEG);
        }
        let (_, c) = sincos_pi(nu, 64, cc);
        if c.is_zero() {
            // a negative half-integer order: the orders beside it tend to infinities of both
            // signs, so the joint limit does not exist
            return Some(NAN);
        }
        return Some(if c.is_negative() { INF_POS } else { INF_NEG });
    }
    if beyond_caps("bessely", approx(nu), approx(x)) {
        return None;
    }
    if nu.is_int() {
        let n = nu.abs();
        let v = y_positive(&n, x, p, cc)?;
        return Some(if nu.is_negative() && is_odd(&n) {
            v.neg()
        } else {
            v
        });
    }
    y_positive(nu, x, p, cc)
}

/// `Y_nu(x)` for `x > 0` and `nu >= 0` or a negative non-integer `nu`.
fn y_positive(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    let (nuf, xf) = (approx(nu), approx(x));
    if let Some(growth) = hankel_growth(nuf, xf, p) {
        if let Some(v) = hankel(nu, x, p, growth, true, cc) {
            return Some(v);
        }
    }
    if nu.is_int() {
        integer_order(as_order(nu), x, p, false, cc)
    } else {
        y_rotation(nu, x, p, cc)
    }
}

/// `(J_nu cos(nu pi) - J_-nu) / sin(nu pi)` for a non-integer `nu`, the numerator read at the
/// precision its cancellation needs (measured, and read again where it fell short); at a
/// half-integer order `-J_-nu / sin(nu pi)`, exactly.
fn y_rotation(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    let mut extra = 64usize;
    for _attempt in 0..3 {
        let wp = p + extra;
        if wp > BITS_CAP {
            return None;
        }
        let (s, c) = sincos_pi(nu, wp, cc);
        let jm = besselj_positive(&nu.neg(), x, wp, cc)?;
        let num = if c.is_zero() {
            jm.neg()
        } else {
            let jp = besselj_positive(nu, x, wp, cc)?;
            let a = jp.mul(&c, wp, RM);
            let num = a.sub(&jm, wp, RM);
            let big = log2_abs(&a)
                .unwrap_or(i64::MIN / 2)
                .max(log2_abs(&jm).unwrap_or(i64::MIN / 2));
            let Some(ln) = log2_abs(&num) else {
                extra += 128;
                continue;
            };
            let lost = (big - ln).max(0) as usize;
            if lost + 48 > extra {
                extra = lost + 96;
                continue;
            }
            num
        };
        return Some(num.div(&s, p, RM));
    }
    None
}

// ------------------------------------------------------------------------------- I

/// `I_nu(x)` at finite operands (module documentation); `None` = Unresolved.
pub(crate) fn besseli(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    let integer = nu.is_int();
    if x.is_negative() && !x.is_zero() {
        if !integer {
            return Some(NAN);
        }
        let v = besseli(nu, &x.abs(), p, cc)?;
        return Some(if is_odd(&nu.abs()) { v.neg() } else { v });
    }
    if x.is_zero() {
        if nu.is_zero() {
            return Some(small(1, p));
        }
        if !nu.is_negative() || integer {
            return Some(small(0, p));
        }
        return Some(if reciprocal_gamma_positive(nu, p) {
            INF_POS
        } else {
            INF_NEG
        });
    }
    if beyond_caps("besseli", approx(nu), approx(x)) {
        return None;
    }
    let nu = if integer { nu.abs() } else { nu.clone() };
    series(&nu, x, approx(&nu), approx(x), p, true, cc)
}

// ------------------------------------------------------------------------------- K

/// `K_nu(x)` at finite operands (module documentation); `None` = Unresolved.
pub(crate) fn besselk(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    if x.is_negative() && !x.is_zero() {
        return Some(NAN);
    }
    if x.is_zero() {
        return Some(INF_POS);
    }
    let nu = nu.abs();
    if beyond_caps("besselk", approx(&nu), approx(x)) {
        return None;
    }
    if let Some(v) = k_expansion(&nu, x, p, cc) {
        return Some(v);
    }
    if let Some(v) = k_temme(&nu, x, p, cc) {
        return Some(v);
    }
    k_from_series(&nu, x, p, cc)
}

/// K from the I-series (module documentation) for `nu >= 0`, `x > 0`: the series of DLMF 10.31.1
/// at an integer order, the I-difference at a non-integer one.
fn k_from_series(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    if nu.is_int() {
        integer_order(as_order(nu), x, p, true, cc)
    } else {
        k_from_i(nu, x, p, cc)
    }
}

/// K's expansion (module documentation) for `nu >= 0`, `x > 0`, where it is worth trying: a
/// half-integer order (it terminates), or x large enough for its smallest term, about `e^-2x`,
/// to reach the target while its terms first grow by no more than `4p` bits.
fn k_expansion(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    let (nuf, xf) = (approx(nu), approx(x));
    let two_nu = nu.mul(&small(2, 64), nu.precision().unwrap_or(64) + 8, RM);
    let half_integer = two_nu.is_int() && !nu.is_int();
    let growth = (nuf * nuf / (2.0 * xf) * std::f64::consts::LOG2_E).ceil();
    if !half_integer && !(xf > 0.35 * (p as f64 + 48.0) && growth <= 4.0 * p as f64) {
        return None;
    }
    let mag = |v: &BigFloat| log2_abs(v).unwrap_or(0).max(0) as usize;
    if growth > BITS_CAP as f64 {
        return None;
    }
    let wp = p + 96 + mag(x) + mag(nu) + growth.max(0.0) as usize;
    if wp > BITS_CAP {
        return None;
    }
    let mu = nu.mul(nu, wp, RM).mul(&small(4, wp), wp, RM);
    let kmin = (nuf - 0.5).max(0.0).ceil() as u64;
    let mut term = small(1, wp);
    let mut sum = small(0, wp);
    let mut least = i64::MAX;
    let mut most = 0i64;
    let mut k: u64 = 0;
    let remainder = loop {
        if term.is_zero() {
            break small(0, wp); // a half-integer order: the expansion terminates, exactly
        }
        let lt_ = log2_abs(&term)?;
        if k >= kmin {
            let target = log2_abs(&sum).unwrap_or(0) - p as i64 - 48;
            if lt_ < target {
                break term; // the first neglected term bounds the remainder
            }
            if lt_ > least.saturating_add(64) {
                return None; // the terms turned before reaching the target
            }
        }
        least = least.min(lt_);
        most = most.max(lt_);
        sum = sum.add(&term, wp, RM);
        let odd = small(2 * k + 1, wp);
        let f = mu.sub(&odd.mul(&odd, wp, RM), wp, RM);
        let d = small(8 * (k + 1), wp).mul(x, wp, RM);
        term = term.mul(&f, wp, RM).div(&d, wp, RM);
        k += 1;
        if k as usize > TERM_CAP {
            return None;
        }
    };
    // The truncation and the rounding of the sum against the value.
    let ls = log2_abs(&sum)?;
    let le = log2_abs(&remainder).unwrap_or(i64::MIN / 2);
    let lround = (64 - k.leading_zeros()) as i64 + 8 - wp as i64 + most.max(ls);
    if le.max(lround) > ls - p as i64 - 16 {
        return None;
    }
    let pi = cc.pi(wp, RM);
    let pre = pi
        .div(&x.mul(&small(2, wp), wp, RM), wp, RM)
        .sqrt(wp, RM)
        .mul(&x.neg().exp(wp, RM, cc), wp, RM);
    Some(pre.mul(&sum, p, RM))
}

/// `pi (I_-nu - I_nu) / (2 sin(nu pi))` for a non-integer `nu > 0`, the difference read at the
/// precision its cancellation needs (about `2x log2(e)` bits, measured, and read again where it
/// fell short).
fn k_from_i(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    let xf = approx(x);
    if xf > I_X_CAP {
        return None;
    }
    let mut extra = 64 + (2.9 * xf).ceil() as usize;
    for _attempt in 0..3 {
        let wp = p + extra;
        if wp > BITS_CAP {
            return None;
        }
        let (s, _) = sincos_pi(nu, wp, cc);
        let im = besseli(&nu.neg(), x, wp, cc)?;
        let ip = besseli(nu, x, wp, cc)?;
        let d = im.sub(&ip, wp, RM);
        let big = log2_abs(&im)
            .unwrap_or(i64::MIN / 2)
            .max(log2_abs(&ip).unwrap_or(i64::MIN / 2));
        let Some(ld) = log2_abs(&d) else {
            extra += 128;
            continue;
        };
        let lost = (big - ld).max(0) as usize;
        if lost + 48 > extra {
            extra = lost + 96;
            continue;
        }
        let pi = cc.pi(wp, RM);
        return Some(pi.mul(&d, wp, RM).div(&s.mul(&small(2, wp), wp, RM), p, RM));
    }
    None
}

// ----------------------------------------------------------- K by the backward recurrence

/// The share of `p + 48` from which `k_temme` reads K where the expansion declined (the
/// expansion's own threshold is 0.35): below it the I-series, whose cancellation costs about
/// `2.9 x` bits, is the cheaper reading, and the recurrence's length grows as x falls.
const TEMME_X_SHARE: f64 = 0.15;

/// `K_nu(x)` by the backward recurrence (module documentation) for `nu >= 0`, `x > 0`, where the
/// expansion declined: the midpoint of `temme_bracket`, rounded once to `p` bits.
fn k_temme(nu: &BigFloat, x: &BigFloat, p: usize, cc: &mut Consts) -> Option<BigFloat> {
    let (lo, hi, wp) = temme_bracket(nu, x, p, cc)?;
    Some(lo.add(&hi, wp, RM).div(&small(2, 64), p, RM))
}

/// The backward recurrence's enclosure of `K_nu(x)` (`temme_enclosure`) inside its region, `None`
/// outside it. THE REGION keeps the set of inputs that resolve what it was, the I-series' own: x
/// from `TEMME_X_SHARE (p + 48)` (and 2) to `I_X_CAP`, `2p + 3x + 200 <= BITS_CAP` (the I-series'
/// second reading fits), and an order that is an integer or at least `2^-p` from one (nearer, the
/// I-difference can cancel past its readings, and it stays the reader).
fn temme_bracket(
    nu: &BigFloat,
    x: &BigFloat,
    p: usize,
    cc: &mut Consts,
) -> Option<(BigFloat, BigFloat, usize)> {
    let xf = approx(x);
    if !(xf >= 2.0 && xf >= TEMME_X_SHARE * (p as f64 + 48.0) && xf <= I_X_CAP)
        || 2.0 * p as f64 + 3.0 * xf + 200.0 > BITS_CAP as f64
    {
        return None;
    }
    let (n_up, mu) = order_split(nu);
    if log2_abs(&mu).is_some_and(|e| e < 1 - p as i64) {
        return None; // 0 < |mu| < 2^-p
    }
    temme_enclosure(n_up, &mu, x, p, cc)
}

/// The enclosure of `K_(n_up + mu)(x)` by the backward recurrence, `(K_lo, K_hi, wp)`, certified
/// to `2^-(p + 16)` of K for its midpoint, for `mu` in (-1/2, 1/2] and `x >= 2`; `None` past the
/// caps, or where it does not close within three readings (each from a longer recurrence).
fn temme_enclosure(
    n_up: u64,
    mu: &BigFloat,
    x: &BigFloat,
    p: usize,
    cc: &mut Consts,
) -> Option<(BigFloat, BigFloat, usize)> {
    let xf = approx(x);
    // a = mu + 1/2 and 1/2 - mu, exact; 2x and mu^2, exact
    let half = small(1, 64).div(&small(2, 64), 64, RM);
    let a = mu.add(&half, beside_unit_bits(mu), RM);
    let b = half.sub(mu, beside_unit_bits(mu), RM);
    let z = x.mul(&small(2, 64), exact_bits(x) + 64, RM);
    let mu2 = mu.mul_full_prec(mu);
    let mut n = temme_plan(approx(&a), approx(&b), xf, p)?;
    for _attempt in 0..3 {
        // the rounding budget beta = u c, u = 2^(1 - wp) (module documentation), and 8 bits
        // beyond what its constants need
        let c = 6 * n * n + 24 * n + 4 * n_up + 32;
        let lc = (u64::BITS - (c - 1).leading_zeros()) as usize; // ceil(log2 c)
        let wp = p + 20 + lc + 2 + 8;
        if wp > BITS_CAP {
            return None;
        }
        let [(s_lo, r_lo), (s_hi, r_hi)] = if b.is_zero() {
            // a half-integer order: A_0 = 0, so S = 1, and K_(mu+1)'s r_1 term vanishes
            let (one, zero) = (small(1, 64), small(0, 64));
            [(one.clone(), zero.clone()), (one, zero)]
        } else {
            temme_runs(&z, &mu2, n, wp)?
        };
        // K_mu = sqrt(pi/(2x)) e^-x / S: the low end from the high run, and the high from the low
        let pre = cc
            .pi(wp, RM)
            .div(&z, wp, RM)
            .sqrt(wp, RM)
            .mul(&x.neg().exp(wp, RM, cc), wp, RM);
        let (mut lo, mut hi) = (pre.div(&s_hi, wp, RM), pre.div(&s_lo, wp, RM));
        if n_up > 0 {
            // K_(mu+1)/K_mu = (x + a + (mu^2 - 1/4) r_1)/x, decreasing in r_1 (mu^2 - 1/4 <= 0);
            // then the forward recurrence, increasing in both of its terms
            let quarter = small(1, 64).div(&small(4, 64), 64, RM);
            let c4 = mu2.sub(&quarter, beside_unit_bits(&mu2), RM);
            let xa = x.add(&a, wp, RM);
            let ratio = |r: &BigFloat| xa.add(&c4.mul(r, wp, RM), wp, RM).div(x, wp, RM);
            let mut lo1 = ratio(&r_hi).mul(&lo, wp, RM);
            let mut hi1 = ratio(&r_lo).mul(&hi, wp, RM);
            for m in 1..n_up {
                let f = mu
                    .add(&small(m, 64), wp, RM)
                    .mul(&small(2, 64), wp, RM)
                    .div(x, wp, RM);
                let next = lo.add(&f.mul(&lo1, wp, RM), wp, RM);
                lo = std::mem::replace(&mut lo1, next);
                let next = hi.add(&f.mul(&hi1, wp, RM), wp, RM);
                hi = std::mem::replace(&mut hi1, next);
            }
            (lo, hi) = (lo1, hi1);
        }
        // THE CERTIFICATE. The exact runs enclose K, K_lo* <= K <= K_hi*, and each computed end
        // is within beta of its exact run. The value is m = fl(K_lo + K_hi)/2, so with
        // w = |K_hi - K_lo|/K_lo and u <= beta/32 (c >= 32):
        //     |m - K|/K <= (1 + beta) (w/2 + (2 beta + u)(1 + w)) < w + 4 beta.
        // astro-float's exponent e(v) holds 2^(e(v) - 1) <= |v| < 2^e(v), and the difference is
        // rounded once, so w < 2^(e(K_hi - K_lo) + 1 - e(K_lo)) (1 + 2u), and
        // 4 beta <= 2^(3 - wp + ceil(log2 c)). Both at most 2^-(p + 18) puts |m - K|/K below
        // 2^-(p + 16) before the final rounding.
        let lw = match log2_abs(&hi.sub(&lo, wp, RM)) {
            None => i64::MIN / 2,
            Some(e) => e + 1 - log2_abs(&lo)?,
        };
        let lb = 3 - wp as i64 + lc as i64;
        if lw.max(lb) <= -(p as i64) - 18 {
            return Some((lo, hi, wp));
        }
        n = (n + n / 2 + 8).div_ceil(32) * 32;
    }
    None
}

/// The two backward runs of the recurrence from index `n` at `wp` bits, from the low and the
/// high tail start: `[(S, U_1/U_0); 2]`, read exactly the low run's below the true values and the
/// high run's above them (module documentation). In the division-free form, with
/// `y_k = U_k/(k! U_n)` and `w_k` the tail of S from k on over `C_k k! U_n`:
/// `y_(k-1) = (z + 2k) k y_k - A_k k (k+1) y_(k+1)` and `w_(k-1) = y_(k-1) + A_(k-1) w_k`, from
/// `y_n = 1`, `y_(n+1) = t/(n+1)` and `w_n = 1 + s` (t the tail ratio's start, s the tail sum's),
/// then `S = w_0/y_0` and `U_1/U_0 = y_1/y_0`. The coefficients are exact (`z + 2k`, `A_k`, and
/// their products with k and `k (k+1)`), so a step rounds three products and two sums per run.
fn temme_runs(
    z: &BigFloat,
    mu2: &BigFloat,
    n: u64,
    wp: usize,
) -> Option<[(BigFloat, BigFloat); 2]> {
    let (pz, pa) = (beside_unit_bits(z), beside_unit_bits(mu2));
    if pa > BITS_CAP {
        return None;
    }
    let (one, four) = (small(1, 64), small(4, 64));
    let (down, up) = (RoundingMode::Down, RoundingMode::Up);
    // A_k = (2k + 1)^2/4 - mu^2 and z + k, exact
    let a_of = |k: u64| {
        small((2 * k + 1) * (2 * k + 1), 64)
            .div(&four, 64, RM)
            .sub(mu2, pa, RM)
    };
    let shifted = |k: u64| z.add(&small(k, 64), pz, RM);
    // the starts, rounded outwards: t in 1/(z + 2n + 3) .. 1/(z + n - 1) and s in 0 .. (n + 2)/(z - 1)
    // lie outside the proved 1/(z + 2n + 2) .. 1/(z + a + n) and 0 .. (n + a)/(z - 1)
    let t_lo = one
        .div(&shifted(2 * n + 3), wp, down)
        .div(&small(n + 1, 64), wp, down);
    let t_hi = one
        .div(&shifted(n - 1), wp, up)
        .div(&small(n + 1, 64), wp, up);
    let s_hi = small(n + 2, 64)
        .div(&z.sub(&one, pz, RM), wp, up)
        .add(&one, wp, up);
    // (y_(k+1), y_k, w_k) of each run
    let mut runs = [[t_lo, one.clone(), one.clone()], [t_hi, one.clone(), s_hi]];
    let mut a_k = a_of(n);
    for k in (1..=n).rev() {
        let c1 = shifted(2 * k).mul_full_prec(&small(k, 64));
        let c2 = a_k.mul_full_prec(&small(k * (k + 1), 64));
        let a_m = a_of(k - 1);
        for [y1, y0, w] in runs.iter_mut() {
            let ym = c1.mul(y0, wp, RM).sub(&c2.mul(y1, wp, RM), wp, RM);
            *w = ym.add(&a_m.mul(w, wp, RM), wp, RM);
            *y1 = std::mem::replace(y0, ym);
        }
        a_k = a_m;
    }
    Some(runs.map(|[y1, y0, w]| (w.div(&y0, wp, RM), y1.div(&y0, wp, RM))))
}

/// The recurrence's start index N, planned in floats (no part of the certificate: an N too short
/// only fails it) and with IEEE operations alone, no libm, so every platform plans the same N:
/// from the first index where the proved bound on the terms of S and the tail past them,
/// `prod_(j<=k) A_(j-1)/(j (z + a + j - 1))` times `(k + a)/(z - 1)`, falls below `2^-(p + 26)`
/// (`None` if not by `TERM_CAP`), a float run of the recurrence reads the terms themselves, and N
/// is the first index where they fall below it, rounded up to a multiple of 32 (a difference in
/// the last bits rarely moves it). `af = a` and `bf = 1/2 - mu`, read off exact values, keep
/// `A_k = (k + bf)(k + af)` accurate beside a half-integer order; a term that underflows counts
/// as below the target (the certificate decides).
fn temme_plan(af: f64, bf: f64, xf: f64, p: usize) -> Option<u64> {
    let z = 2.0 * xf;
    let target = -(p as i64) - 26;
    let a_of = |k: f64| (k + bf) * (k + af);
    // the terms' running product as m 2^e, m in [1, 2), times the tail factor (and 4 to spare)
    // below the target? (v < 2^(e(v) + 1), so e + e(v) + 1 <= target suffices)
    let below = |m: f64, e: i64, k: f64| {
        let v = m * 4.0 * (k + af) / (z - 1.0);
        !v.is_normal() || e + binade(v).1 < target
    };
    let step = |m: f64, e: i64, rho: f64| {
        let v = m * rho;
        v.is_normal().then(|| {
            let (mv, ev) = binade(v);
            (mv, e + ev)
        })
    };
    let mut bound = None;
    let (mut m, mut e) = (1.0f64, 0i64);
    for k in 1..=TERM_CAP as u64 {
        let kf = k as f64;
        let Some(next) = step(m, e, a_of(kf - 1.0) / (kf * (z + af + kf - 1.0))) else {
            bound = Some(k);
            break;
        };
        (m, e) = next;
        if below(m, e, kf) {
            bound = Some(k);
            break;
        }
    }
    let nb = bound?;
    let mut rho = vec![0.0f64; nb as usize + 1];
    let mut r = 1.0 / (z + nb as f64 + af);
    for k in (1..=nb).rev() {
        let kf = k as f64;
        r = 1.0 / (z + 2.0 * kf - a_of(kf) * r);
        rho[k as usize] = a_of(kf - 1.0) * r / kf;
    }
    let (mut m, mut e) = (1.0f64, 0i64);
    let mut n = nb;
    for k in 1..=nb {
        let Some(next) = step(m, e, rho[k as usize]) else {
            n = k;
            break;
        };
        (m, e) = next;
        if below(m, e, k as f64) {
            n = k;
            break;
        }
    }
    Some(n.div_ceil(32) * 32)
}

/// `v = m 2^e` with m in [1, 2), exactly, for a positive normal float.
fn binade(v: f64) -> (f64, i64) {
    let bits = v.to_bits();
    let m = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
    (m, ((bits >> 52) & 0x7ff) as i64 - 1023)
}

/// `nu = n + mu` with `n = ceil(nu - 1/2)` and `mu` in (-1/2, 1/2], exactly, for `nu >= 0`.
fn order_split(nu: &BigFloat) -> (u64, BigFloat) {
    let half = small(1, 64).div(&small(2, 64), 64, RM);
    if nu.cmp(&half).is_some_and(|o| o <= 0) {
        return (0, nu.clone());
    }
    // nu > 1/2: nu - 1/2 and nu - n span at most the order's own bits and 11 more (nu <= NU_CAP)
    let fp = nu.precision().unwrap_or(64) + 64;
    let n = nu.sub(&half, fp, RM).ceil();
    (approx(&n) as u64, nu.sub(&n, fp, RM))
}

/// The bits `v` is exact at: its mantissa less its trailing zeros. astro-float multiplies whole
/// mantissas, so a short value held at a long precision costs a long product.
fn exact_bits(v: &BigFloat) -> usize {
    let (Some(d), Some(len)) = (v.mantissa_digits(), v.mantissa_max_bit_len()) else {
        return 64;
    };
    let word = len / d.len().max(1);
    let mut zeros = 0;
    for w in d {
        if *w == 0 {
            zeros += word;
        } else {
            zeros += w.trailing_zeros() as usize;
            break;
        }
    }
    len.saturating_sub(zeros).max(1)
}

/// A precision at which `v` plus a number whose bits lie between `2^-8` and `2^62` is exact:
/// `v`'s own bits, the span between them and 1, and 72 more.
fn beside_unit_bits(v: &BigFloat) -> usize {
    exact_bits(v) + log2_abs(v).map_or(0, |e| e.unsigned_abs() as usize) + 72
}

// ------------------------------------------------------------- integer orders, Y and K

/// `Y_n(x)` (`k_kind = false`, DLMF 10.8.1) or `K_n(x)` (DLMF 10.31.1) for an integer `n >= 0`
/// and `x > 0`, read at the precision the series' cancellation needs (measured: the largest
/// contribution against the value, and read again where it fell short):
///
/// * `Y_n = ((x/2)^n sum_k c_k t_k - (x/2)^-n F) / pi`, `t_k = (-x^2/4)^k / (k! (n+k)!)`,
///   `c_k = 2 ln(x/2) + 2 gamma - H_k - H_(n+k)`, `F = sum_(k<n) (n-k-1)!/k! (x^2/4)^k`;
/// * `K_n = (x/2)^-n G / 2 + (-1)^(n+1) (x/2)^n sum_k c_k u_k`, `u_k = (x^2/4)^k / (k! (n+k)!)`,
///   `c_k = ln(x/2) + gamma - (H_k + H_(n+k))/2`, `G = sum_(k<n) (n-k-1)!/k! (-x^2/4)^k`.
fn integer_order(
    n: u64,
    x: &BigFloat,
    p: usize,
    k_kind: bool,
    cc: &mut Consts,
) -> Option<BigFloat> {
    let xf = approx(x);
    let mut extra = 64 + ((if k_kind { 2.9 } else { 1.45 }) * xf).ceil() as usize;
    for _attempt in 0..3 {
        let wp = p + extra;
        if wp > BITS_CAP {
            return None;
        }
        let (value, biggest, terms) = integer_order_sum(n, x, wp, k_kind, cc)?;
        let Some(lv) = log2_abs(&value) else {
            extra += 128;
            continue;
        };
        let lost = (biggest - lv).max(0) as usize + (64 - terms.leading_zeros() as usize);
        if lost + 48 <= extra {
            return Some(value.add(&small(0, p), p, RM));
        }
        extra = lost + 96;
    }
    None
}

/// The sums of `integer_order` at `wp` bits: `(value, log2 of the largest contribution, terms)`.
fn integer_order_sum(
    n: u64,
    x: &BigFloat,
    wp: usize,
    k_kind: bool,
    cc: &mut Consts,
) -> Option<(BigFloat, i64, u64)> {
    let half = x.div(&small(2, wp), wp, RM);
    let lh = half.ln(wp, RM, cc);
    let g = euler_gamma(wp, cc);
    let h = half.powi(n as usize, wp, RM); // (x/2)^n
    let q = half.mul(&half, wp, RM); // x^2/4
    let mut biggest = i64::MIN / 2;
    fn note(v: &BigFloat, biggest: &mut i64) {
        if let Some(l) = log2_abs(v) {
            *biggest = (*biggest).max(l);
        }
    }
    // the finite part, F or G, over (x/2)^n
    let mut finite = small(0, wp);
    if n > 0 {
        let mut fact = small(1, wp); // (n-1)!
        for i in 2..n {
            fact = fact.mul(&small(i, wp), wp, RM);
        }
        let mut term = fact.div(&h, wp, RM);
        for k in 0..n {
            note(&term, &mut biggest);
            finite = finite.add(&term, wp, RM);
            if k + 1 < n {
                let step = q.div(&small((k + 1) * (n - k - 1), wp), wp, RM);
                term = term.mul(&step, wp, RM);
                if k_kind {
                    term = term.neg();
                }
            }
        }
    }
    // the infinite part, sum_k c_k t_k (Y) or c_k u_k (K), times (x/2)^n
    let mut nfact = small(1, wp);
    for i in 2..=n {
        nfact = nfact.mul(&small(i, wp), wp, RM);
    }
    let mut t = small(1, wp).div(&nfact, wp, RM).mul(&h, wp, RM);
    let mut hk = small(0, wp); // H_k
    let mut hnk = small(0, wp); // H_(n+k)
    for j in 1..=n {
        hnk = hnk.add(&small(1, wp).div(&small(j, wp), wp, RM), wp, RM);
    }
    let two = small(2, wp);
    let (base, halfh) = if k_kind {
        (lh.add(&g, wp, RM), true)
    } else {
        (lh.add(&g, wp, RM).mul(&two, wp, RM), false)
    };
    let mut sum = small(0, wp);
    let mut k: u64 = 0;
    loop {
        let hs = hk.add(&hnk, wp, RM);
        let c = if halfh {
            base.sub(&hs.div(&two, wp, RM), wp, RM)
        } else {
            base.sub(&hs, wp, RM)
        };
        let ct = c.mul(&t, wp, RM);
        note(&ct, &mut biggest);
        sum = sum.add(&ct, wp, RM);
        // the next term: t_(k+1) = t_k (-+ x^2/4) / ((k+1)(n+k+1))
        let den = (k + 1) as f64 * (n + k + 1) as f64;
        let ratio = approx(&q) / den;
        t = t
            .mul(&q, wp, RM)
            .div(&small((k + 1) * (n + k + 1), wp), wp, RM);
        if !k_kind {
            t = t.neg();
        }
        k += 1;
        hk = hk.add(&small(1, wp).div(&small(k, wp), wp, RM), wp, RM);
        hnk = hnk.add(&small(1, wp).div(&small(n + k, wp), wp, RM), wp, RM);
        // past the peak, with the ratio below 1/2 (and c_k growing like ln k), the tail is
        // below twice the next contribution: stop once that is below the working precision
        if ratio < 0.5 {
            let lc = log2_abs(&t).unwrap_or(i64::MIN / 2)
                + log2_abs(&base.abs().add(&hk.add(&hnk, wp, RM), wp, RM)).unwrap_or(0)
                + 1;
            if lc < biggest - wp as i64 - 4 {
                break;
            }
        }
        if k as usize > TERM_CAP {
            return None;
        }
    }
    let value = if k_kind {
        let s = if n % 2 == 1 { sum } else { sum.neg() }; // (-1)^(n+1)
        finite.div(&two, wp, RM).add(&s, wp, RM)
    } else {
        let pi = cc.pi(wp, RM);
        sum.sub(&finite, wp, RM).div(&pi, wp, RM)
    };
    Some((value, biggest, n + k))
}

/// Euler's constant at `p` bits, by Brent and McMillan's algorithm B1: with `A_0 = -ln N`,
/// `B_0 = 1`, `B_k = B_(k-1) N^2/k^2` and `A_k = (A_(k-1) N^2/k + B_k)/k`, `gamma` is
/// `sum A_k / sum B_k` within `pi e^(-4N)`; N is chosen for `2^-(p + 64)`. Every term is
/// read at `p + 64 + log2(terms)` bits; the sums are cut past `k = 2N`, where the terms fall
/// by more than four each, once a term is below the working precision. Cached per thread at
/// the largest precision asked.
pub(crate) fn euler_gamma(p: usize, cc: &mut Consts) -> BigFloat {
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(usize, BigFloat)>> =
            const { std::cell::RefCell::new(None) };
    }
    if let Some(g) = CACHE.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|(q, _)| *q >= p)
            .map(|(_, g)| g.add(&small(0, p), p, RM))
    }) {
        return g;
    }
    let q = p.max(256);
    let wp = q + 80;
    let n = ((wp as f64 + 4.0) * std::f64::consts::LN_2 / 4.0).ceil() as u64 + 1;
    let nf = small(n, wp);
    let n2 = nf.mul(&nf, wp, RM);
    let mut a = nf.ln(wp, RM, cc).neg();
    let mut b = small(1, wp);
    let mut u = a.clone();
    let mut v = b.clone();
    let mut k: u64 = 1;
    loop {
        let kf = small(k, wp);
        b = b.mul(&n2, wp, RM).div(&kf.mul(&kf, wp, RM), wp, RM);
        a = a
            .mul(&n2, wp, RM)
            .div(&kf, wp, RM)
            .add(&b, wp, RM)
            .div(&kf, wp, RM);
        u = u.add(&a, wp, RM);
        v = v.add(&b, wp, RM);
        let small_b = log2_abs(&b).unwrap_or(i64::MIN / 2) < log2_abs(&v).unwrap_or(0) - wp as i64;
        let small_a = log2_abs(&a).unwrap_or(i64::MIN / 2) < log2_abs(&u).unwrap_or(0) - wp as i64;
        if k > 2 * n && small_b && small_a {
            break;
        }
        k += 1;
    }
    let g = u.div(&v, q, RM);
    CACHE.with(|c| *c.borrow_mut() = Some((q, g.clone())));
    g.add(&small(0, p), p, RM)
}

// ------------------------------------------------------------------- float64's cells

/// float64's (scipy's) value of `name` where an operand is NaN or infinite, for the
/// IEEE-faithful evaluators; `None` at finite operands (the kernels above read those).
pub(crate) fn scipy_cell(name: &str, nu: &BigFloat, x: &BigFloat, p: usize) -> Option<BigFloat> {
    let finite = |v: &BigFloat| !v.is_nan() && !v.is_inf();
    if finite(nu) && finite(x) {
        return None;
    }
    Some(match name {
        // yv: NaN off x >= 0; -inf at a zero argument; NaN at an infinite argument or order
        "bessely" => {
            if !nu.is_nan() && x.is_zero() {
                INF_NEG
            } else {
                NAN
            }
        }
        // iv: NaN at a NaN or infinite argument; 0 at an infinite order (SciPy reads -inf as an
        // integer order)
        "besseli" => {
            if nu.is_nan() || x.is_nan() || x.is_inf() {
                NAN
            } else {
                small(0, p)
            }
        }
        // kv: +inf at a zero argument whatever the order; NaN at a negative or NaN argument and
        // at an infinite order; 0 at +inf
        "besselk" => {
            if x.is_zero() {
                INF_POS
            } else if x.is_nan() || x.is_negative() || nu.is_nan() || nu.is_inf() {
                NAN
            } else {
                small(0, p)
            }
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use astro_float::Radix;

    fn bf(s: &str, p: usize, cc: &mut Consts) -> BigFloat {
        BigFloat::parse(s, Radix::Dec, p, RM, cc)
    }

    /// `m 2^e` exactly, `m` a decimal integer.
    fn exact(m: &str, e: &str, cc: &mut Consts) -> BigFloat {
        let mut v = BigFloat::parse(m, Radix::Dec, 4 * m.len() + 64, RM, cc);
        if !v.is_zero() {
            v.set_exponent(v.exponent().unwrap() + e.parse::<i32>().unwrap());
        }
        v
    }

    /// `2^-k` exactly.
    fn tiny(k: i32) -> BigFloat {
        let mut v = small(1, 64);
        v.set_exponent(1 - k);
        v
    }

    /// `a` at most `b` within `2^-(p + 27)` of `b`.
    fn at_most(a: &BigFloat, b: &BigFloat, p: usize) -> bool {
        a.cmp(b).is_some_and(|o| o <= 0)
            || log2_abs(&a.sub(b, 2 * p + 256, RM)).unwrap() < log2_abs(b).unwrap() - p as i64 - 27
    }

    /// `a` and `b` within the last place of `p` bits of `b`.
    fn same_place(a: &BigFloat, b: &BigFloat, p: usize) -> bool {
        let rel = a.sub(b, 2 * p + 256, RM).div(b, 2 * p + 256, RM);
        rel.is_zero() || log2_abs(&rel).unwrap() <= -(p as i64)
    }

    /// arb's K (`besselk_arb.txt`, FLINT's `arb_hypgeom_bessel_k`, its ball below 2^-(p + 40); every
    /// number exact, `m e` = m 2^e): the shipped rules' arguments (cosh 8, sinh 8 and exp 7 at the
    /// precision the judge reads them at) and full mantissas across the backward recurrence's
    /// region, at short orders and at long ones (the table's exact rationals 3/10, 27/10, 507/10 and
    /// 1007/10 at p + 64 bits, and pi at p bits), so that mu, mu^2 and A_k carry full mantissas, and
    /// at a thousand forward steps. The recurrence resolves each within the last place, its
    /// bracket encloses arb's value (each end within its rounding budget), and `besselk` agrees.
    #[test]
    fn k_temme_agrees_with_arb() {
        let mut cc = Consts::new().unwrap();
        let mut xs = std::collections::HashMap::new();
        let mut nus = std::collections::HashMap::new();
        let mut checked = 0;
        for line in include_str!("besselk_arb.txt").lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f[0] {
                "x" => {
                    xs.insert(f[1], exact(f[2], f[3], &mut cc));
                }
                "nu" => {
                    nus.insert(f[1], exact(f[2], f[3], &mut cc));
                }
                _ => {
                    let (nu, x) = (&nus[f[1]], &xs[f[2]]);
                    let p: usize = f[3].parse().unwrap();
                    let want = exact(f[4], f[5], &mut cc);
                    let case = format!("K_{}({}) at {p} bits", f[1], f[2]);
                    let (lo, hi, wp) = temme_bracket(nu, x, p, &mut cc)
                        .unwrap_or_else(|| panic!("{case}: unresolved"));
                    assert!(
                        at_most(&lo, &want, p) && at_most(&want, &hi, p),
                        "{case}: arb's value outside the bracket"
                    );
                    let got = lo.add(&hi, wp, RM).div(&small(2, 64), p, RM);
                    assert!(same_place(&got, &want, p), "{case}: {got}");
                    let via = besselk(nu, x, p, &mut cc).unwrap();
                    assert!(same_place(&via, &want, p), "{case}: besselk {via}");
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 58);
    }

    /// THE RESOLVED SET: the backward recurrence resolves only where the I-series does. Across its
    /// region and the region's edges (x beside `TEMME_X_SHARE (p + 48)` and beside the expansion's
    /// `0.35 (p + 48)`), at integer orders, at orders beside an integer (from `2^-(p - 2)` to
    /// `2^-2p` off it, on both sides), beside a half-integer, and at plain ones, with arguments of
    /// a full mantissa: wherever the recurrence resolves, so does the I-series, and the two agree
    /// within the last place. (The I-series resolving where the recurrence declines is its own
    /// reading, unchanged.)
    #[test]
    fn k_temme_resolves_only_where_the_series_does() {
        let mut cc = Consts::new().unwrap();
        let mut both = 0;
        for p in [64usize, 300] {
            let pf = p as f64 + 48.0;
            let third = small(1, 64).div(&small(3, 64), p, RM);
            let mut xs = Vec::new();
            for share in [TEMME_X_SHARE, 0.25, 0.35] {
                // below and above share (p + 48) by less than a unit, full mantissas
                let (below, above) = ((share * pf).floor() - 1.0, (share * pf).ceil());
                for v in [below, above] {
                    xs.push(BigFloat::from_f64(v, 64).add(&third, p, RM));
                }
            }
            let ki = p as i32;
            let mut orders = vec![small(0, 64), small(1, 64), small(4, 64)];
            for k in [ki - 2, ki - 1, ki, ki + 1, 2 * ki] {
                orders.push(tiny(k));
                for n in [1u64, 4] {
                    orders.push(small(n, 64).add(&tiny(k), k as usize + 128, RM));
                    orders.push(small(n, 64).sub(&tiny(k), k as usize + 128, RM));
                }
            }
            for h in ["0.5", "3.5"] {
                let h = bf(h, 64, &mut cc);
                orders.push(h.add(&tiny(40), 128, RM));
                orders.push(h.sub(&tiny(40), 128, RM));
            }
            for s in ["0.3", "2.7", "37.25"] {
                orders.push(bf(s, p + 64, &mut cc));
            }
            for x in &xs {
                for nu in &orders {
                    if let Some(t) = k_temme(nu, x, p, &mut cc) {
                        let s = k_from_series(nu, x, p, &mut cc);
                        let s = s.unwrap_or_else(|| panic!("K_{nu}({x}) at {p}: series None"));
                        assert!(same_place(&t, &s, p), "K_{nu}({x}) at {p}: {t} vs {s}");
                        both += 1;
                    }
                }
            }
        }
        assert!(both > 100, "{both}");
    }

    /// `besselk` reads the backward recurrence inside its region where the expansion declines, and
    /// the I-series outside it: below `TEMME_X_SHARE (p + 48)`, and at an order within `2^-p` of an
    /// integer.
    #[test]
    fn besselk_reads_the_recurrence_in_its_region() {
        let mut cc = Consts::new().unwrap();
        let p = 300;
        let x_in = bf("100.25", p, &mut cc);
        let x_out = bf("40.25", p, &mut cc);
        let near = small(2, 64).add(&tiny(p as i32 + 1), p + 128, RM);
        for (nu, x, inside) in [
            (small(0, 64), &x_in, true),
            (bf("0.3", p, &mut cc), &x_in, true),
            (small(0, 64), &x_out, false),
            (bf("0.3", p, &mut cc), &x_out, false),
            (near, &x_in, false),
        ] {
            let got = besselk(&nu, x, p, &mut cc).unwrap();
            let t = k_temme(&nu, x, p, &mut cc);
            assert_eq!(t.is_some(), inside, "K_{nu}({x})");
            let want = t.unwrap_or_else(|| k_from_series(&nu, x, p, &mut cc).unwrap());
            assert!(got.cmp(&want) == Some(0), "K_{nu}({x}): {got} vs {want}");
        }
    }

    #[test]
    fn euler_gamma_reads_its_digits() {
        let mut cc = Consts::new().unwrap();
        // 250 digits (830 bits)
        let want = bf(
            "0.57721566490153286060651209008240243104215933593992359880576723488486772677766467\
             0936947063291746749514631447249807082480960504014486542836224173997644923536253500\
             3337429373377376739427925952582470949160087352039481656708532331517766115286211995\
             01508",
            900,
            &mut cc,
        );
        for p in [100usize, 300, 600] {
            let g = euler_gamma(p, &mut cc);
            let rel = g.sub(&want, 900, RM).div(&want, 900, RM).abs();
            assert!(
                log2_abs(&rel).unwrap_or(-10_000) <= -(p as i64),
                "p={p}: {g}"
            );
        }
    }
}
