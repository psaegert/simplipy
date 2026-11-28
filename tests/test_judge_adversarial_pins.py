"""Adversarial pins of the judge (`simplipy.verify.verify_rule`): the candidates of the pre-audit
judge review (2026-11-27, at 3a6ed3a), each with the verdict the judge gives and why, so that a
change of any of them is seen.

The candidates hunt false admissions in the families most likely to slip: thresholds between and
beyond the sampled magnitudes, underflow and overflow that fake a constant, cancellation, several
variables, constant slots, and domain extensions. Each list says what its rules have in common.

Three lists pinned rules the judge HELD THOUGH THEY ARE FALSE (the review's J-1 to J-4), as strict
xfails asserting the verdict the semantics asks for (`SIMPLIPY_015_SEMANTICS.md` 3.1: wherever the
left side has a value, the right side agrees; 3.4: a mode's file holds the rules that hold in the
mode). The judge-sampling round of the bug-fix round refuses each of them now, and they assert it:

- `FALSE_IN_BOTH_READINGS`: false in float64 AND in the reals on a set of positive measure, held
  in `core` before; three are mined rules refuted at row 2611 of the judge's own rows, which the
  8-row cap left unread. Refused now by the rows (`_contract`'s `mint_rows` reads every row where
  float64 differs, at float resolution past the first `ROWS_JUDGED`), by the approaches to atanh's
  singular point (`_approach_probes`: x0 = 1 - 1e-3 and 1 - 1e-8, in the band), and, for the two
  tiny bands, by strict's second reading asking the reals' agreement at the rungs float64 reads
  alone (`kind_holds`) and by the reals reading those rungs at float resolution.
- `FALSE_IN_THE_REALS_IN_PERMISSIVE`: false in the reals beyond float resolution where float64 is
  false too, held by permissive's own criterion before: the two mined rules at the same row and the
  approaches, the two below the rows' 1e-4 by the reals reading the rungs at and below 1e-8 at float
  resolution, as the permissive mint does.
- `FALSE_IN_F64_IN_STRICT`: a change of kind on a rounding plateau no point read, held in `core`
  before; refused in strict now by the plateau edges' probes (`_plateau_probes`).

`EVIDENCE_LIMITS` stay strict xfails: false only between the points the battery reads, or where the
precision ceiling leaves every point of the false region unread, which `evidence` does not claim to
exclude (`SIMPLIPY_015_ALGORITHM.md` 5.1: "no counterexample in the stated battery").

Every value quoted is SimpliPy's own evaluator (`simplipy.operators`) and mpmath at 60 digits.
"""
import math

import pytest

from simplipy import operators as ops
from simplipy.verify import _contract, verify_rule


def _judge(lhs: str, rhs: str) -> dict:
    return verify_rule(lhs.split(), rhs.split())


# ------------------------------------------------------------------ held though false (defects)

#: False in float64 and in the reals on a set of positive measure: refused (held in `core` before the
#: judge-sampling round).
FALSE_IN_BOTH_READINGS = [
    # In the reduced reference mine (a0e8269, strict) and in the strict length-4 file of
    # acj-4-llm_0.15: acos(cos(y)) = |y| only for |y| <= pi, and atanh(x) passes pi on
    # tanh(pi) = 0.99627 < |x| < 1. At x = 0.999: 2.482984139929387 against 3.8002011672501994
    # (float64 and mpmath alike). The judge's own row 2611 (x0 = -0.9997006899413192) refutes it,
    # but the rows are read in the reals only at the first ROWS_JUDGED = 8 where float64 differs
    # (454 rows differ, nearly all by acos's rounding near 1), and no atom, grid point or rung of
    # the ladder lies in the band. Now refused at that row and at the approach to atanh's 1.
    ('acos cos atanh ?0', 'abs atanh ?0'),
    # In the strict length-4 file: sin(atanh(x)) changes sign where atanh(x) passes pi, so both are
    # false on the same band (x = 0.999: -1 against 0, and -0 against 1). Row 2611 refutes both
    # (0 against -1, 1 against -0), at ranks 52 and 40 of the rows where float64 differs; the first
    # eight are the special values x0 = +-1, where the left side alone has no value.
    ('floor sin atanh ?0', 'floor cos acos ?0'),
    ('ceil sin atanh ?0', 'ceil sin asin ?0'),
    # The same with the band at tanh(2 pi) = 0.99999303 < |x| < 1 (7e-6 wide): no row lies there;
    # refused at the approach x0 = 1 - 1e-8.
    ('acos cos * 0.5 atanh ?0', 'abs * 0.5 atanh ?0'),
    # False on 0 < |x| < 1e-5: at x = 1e-8, tanh(1) - tanh(1e-3) = 0.7606 in float64 and in the
    # reals. The judge lists x = +-1e-16 and 1e-8 among its float64 disagreements (`points`) and
    # held the rule by strict's second reading (`strict_reading`, `kind_holds`): at a point the
    # reals did not read (the rungs at and below 1e-8 were read in float64 only) a finite float64
    # difference counted as rounding wherever the reals gave both sides a value, whether or not
    # they agreed there. Now `kind_holds` asks their agreement at float resolution there, and the
    # reals read those rungs.
    ('- tanh min * abs ?0 10000000000000000 1 tanh min * abs ?0 100000 1', '0'),
    ('tanh min * abs ?0 100000 1', 'tanh min * abs ?0 1e300 1'),
]

#: False in the reals beyond float resolution at real bindings: refused (held in tier `permissive`
#: by permissive's own criterion before the judge-sampling round; no named step of 4.9 applies).
FALSE_IN_THE_REALS_IN_PERMISSIVE = [
    # In the reduced reference mine (a0e8269, permissive): x = 0.999 gives -1 against 0 and -0
    # against 1 (float64 and mpmath alike). Row 2611 refutes both, at rank 1974 of the 2328 rows
    # where float64 differs (the first are the extensions at |x0| > 1, where the left side alone
    # has no value).
    ('floor sin atanh _0', 'floor _0'),
    ('ceil sin atanh _0', 'ceil _0'),
    # False on 0 < |x| < b with b below the mine's rows' 1e-4: permissive's own criterion did not
    # read the reals at the rungs at and below 1e-8; it reads them at float resolution now.
    # Spelled in the 0.15 alphabet (`pow 10 10`, `exp exp 3`), longer than the mines.
    # b = 1.9e-9: at x = 1e-10, tanh(1) = 0.7616 against 1
    ('tanh * pow 10 10 abs ?0', 'ceil tanh abs ?0'),
    # b = 3.6e-8: at x = 1e-8, tanh(5.28) = 0.99995 against 1
    ('tanh * exp exp 3 abs ?0', 'ceil tanh abs ?0'),
]

#: False only between the points the battery reads: positive-measure counterexamples that no
#: atom, grid point, row, preimage or rung reaches. `evidence` claims no counterexample at the
#: stated points, and these have none there.
EVIDENCE_LIMITS = [
    # (2e4, 5e4): between the grid's widest point 1e4 and the ladder's 1e5
    (('tanh max - abs ?0 20000 0', 'tanh max - abs ?0 50000 0'), 'reject'),
    (('- tanh max - abs ?0 20000 0 tanh max - abs ?0 50000 0', '0'), 'reject'),
    # (2e7, 5e9): between the rungs 1e7 and 1e10
    (('tanh max - abs ?0 2e7 0', 'tanh max - abs ?0 5e9 0'), 'reject'),
    # x0 > 2e4 and x1 < -2e4: the ladder reads one slot at a time beside a generic value and both
    # slots on the diagonal, never two large magnitudes of opposite signs
    (('tanh max 0 - min ?0 neg ?1 20000', '0'), 'reject'),
    # an extension on (0.29999, 0.30001), narrower than the interval layer's cells (5.5's first
    # known limit): strict owes clause (b) and should refuse it; permissive may extend
    (('+ ?0 * 0 log - abs - ?0 0.3 0.00001', '?0'), 'permissive'),
    # -x against -2e4 for x > 2e4: past 1e4 the cancellation cosh(x) - sinh(x) asks more digits
    # than the precision ceiling (2,000) and float64 overflows, so no point past 2e4 is read
    # (FX-75's general conditioning demand); held in permissive
    (('log - cosh ?0 sinh ?0', 'max neg ?0 -20000'), 'reject'),
]


@pytest.mark.parametrize('lhs, rhs', FALSE_IN_BOTH_READINGS)
def test_false_in_both_readings_is_refused(lhs, rhs) -> None:
    """Pre-audit review J-1, J-2: refused in both of strict's readings and in permissive's own."""
    r = _judge(lhs, rhs)
    assert r['tier'] == 'reject', r
    assert r['realised'] is not True and r['permissive_own'] is not True, r


@pytest.mark.parametrize('lhs, rhs', FALSE_IN_THE_REALS_IN_PERMISSIVE)
def test_false_in_the_reals_is_refused_in_permissive(lhs, rhs) -> None:
    """Pre-audit review J-1, J-3: refused by permissive's own criterion, and so in every mode."""
    r = _judge(lhs, rhs)
    assert r['tier'] == 'reject', r
    assert r['permissive_own'] is False, r


@pytest.mark.xfail(strict=True, reason='evidence limit: no point of the battery in the false region')
@pytest.mark.parametrize('rule, tier', EVIDENCE_LIMITS)
def test_false_between_the_points_read_is_refused(rule, tier) -> None:
    r = _judge(*rule)
    assert r['tier'] == tier, r


#: False in float64 by a change of kind on a run of doubles no point read, true in the reals: held in
#: `core` before the judge-sampling round. Strict refuses it now; permissive holds it by its own
#: criterion.
FALSE_IN_F64_IN_STRICT = [
    # In the strict length-4 file. On -9.84e-17 < x < -5.55e-17 (about 3.5e15 doubles) erfc(x)
    # rounds to 1.0 and exp(x) to 0.9999999999999999: 1.0 against +inf, a change of kind with no
    # range event (a saturation plateau, a region by ruling 33). The ladder's rung 1e-16 lies just
    # outside the run, where both sides are +inf; the reals give both sides +inf throughout. The
    # plateau edges' probes read x0 = -8.6e-17, an eighth inside erfc's edge.
    ('pow erfc _0 float("inf")', 'pow exp _0 float("-inf")'),
]


@pytest.mark.parametrize('lhs, rhs', FALSE_IN_F64_IN_STRICT)
def test_a_change_of_kind_on_a_run_is_refused_in_strict(lhs, rhs) -> None:
    """Pre-audit review J-4: strict refuses the change of kind on the plateau; permissive holds."""
    r = _judge(lhs, rhs)
    assert r['tier'] == 'permissive', r
    x = -7e-17
    assert ops.pow(ops.erfc(x), math.inf) == 1.0 and ops.pow(ops.exp(x), -math.inf) == math.inf


#: J-5 (owner, 2026-11-27, "No"; the wording the coordinator's): "An answer's own range event excuses
#: nothing. Where only the answer over- or underflows (to +-inf, to 0, or to NaN through an overflow
#: inside it) and its float64 value then differs from the true value at that point, the rule is
#: refused. The input's range events keep their excuse." Held in `core` by the range standard
#: before (F5, F6: "at a range event, when one is the true value"); refused in strict now
#: (`_contract.answer_left_range`, `answer_misread`), held in permissive by its own criterion.
ANSWER_LEAVES_THE_RANGE = [
    # strict length-4 file: exp(-0.1 x) is finite for x > -7097; exp(x) underflows below -745, so
    # the right side is +inf there (5.5e34 against +inf at x = -800). The engine's strict answer
    # for exp(-0.1*x0) is 1/exp(x0)^(0.1).
    ('exp * -0.1 _0', 'rootn exp _0 (-10)'),
    # 7.378 against +inf at x = 800: exp(x) overflows past 709.78
    ('atanh tanh acosh _0', 'acosh log exp _0'),
]


@pytest.mark.parametrize('lhs, rhs', ANSWER_LEAVES_THE_RANGE)
def test_an_answers_own_range_event_excuses_nothing(lhs, rhs) -> None:
    """J-5: only the answer overflows, to +inf against the true 5.5e34 (7.378 at x = 800)."""
    r = _judge(lhs, rhs)
    assert r['tier'] == 'permissive' and r['realised'] is False, r
    assert 'ANSWER-RANGE' in (r.get('f64_kinds') or ()) or r.get('f64_bar', {}).get('ok') is False, r
    assert ops.exp(-0.1 * -800.0) == pytest.approx(5.54062238439351e+34)
    assert ops.rootn(ops.exp(-800.0), -10.0) == math.inf


#: J-5 where the ruling's first sentence left it open (coordinator, 2026-11-27): a NaN made by an
#: overflow inside the answer counts as +-inf (`sin(2*x0)` is NaN at the largest double, 2*x0
#: overflowing, against the true -0.0099; `sinh(x0)/cosh(x0)` NaN past 710 against the true 1); a
#: subnormal input counts as nonzero (`floor(x0/2)` is -0.0 at x0 = -5e-324, x0/2 underflowing,
#: against the true -1).
ANSWER_LEAVES_THE_RANGE_OPEN_CASES = [
    ('* * 2 sin _0 cos _0', 'sin * 2 _0'),
    ('tanh ?0', '/ sinh ?0 cosh ?0'),
    ('floor / floor _0 2', 'floor / _0 2'),
]


@pytest.mark.parametrize('lhs, rhs', ANSWER_LEAVES_THE_RANGE_OPEN_CASES)
def test_an_answers_nan_or_zero_from_its_own_range_event_is_refused(lhs, rhs) -> None:
    r = _judge(lhs, rhs)
    assert r['tier'] == 'permissive', r
    assert 'ANSWER-RANGE' in (r.get('f64_kinds') or ()) or r.get('f64_bar', {}).get('ok') is False, r
    assert math.isnan(ops.sin(2 * 1.7976931348623157e+308))
    assert ops.floor(ops.floor(-5e-324) / 2) == -1.0 and ops.floor(-5e-324 / 2) == 0.0


def test_an_answers_zero_that_is_its_true_value_is_kept() -> None:
    """J-5 refuses where the answer's double differs from its true value, so the answer is never
    worse than the input: `floor(erfc(cosh(x0)))` is 0 at x0 = 6 (erfc underflows), its true value,
    while only the input's float64 is wrong there (`floor(erfc(erfc(6)))` reads 1, the true value
    0). Length-4 strict, core."""
    r = _judge('floor erfc erfc ?0', 'floor erfc cosh ?0')
    assert r['tier'] == 'core', r
    assert ops.floor(ops.erfc(ops.erfc(6.0))) == 1.0 and ops.floor(ops.erfc(ops.cosh(6.0))) == 0.0


def test_an_answers_own_range_event_is_strict_alone() -> None:
    """J-5 is strict's alone (no permissive analogue, coordinator, 2026-11-27), as a zero's sign is:
    `1/x0^x0 -> (1/x0)^x0` overflows in the answer alone at x0 = 5e-324 (1/x0 is +inf, the true
    value about 1), refused in strict, and held in permissive through float64's reading with the two
    zeros one value, which the reals' own criterion does not give it (the shipped acj-4-3's
    permissive row 234, core at 3a6ed3a)."""
    r = _judge('inv pow _0 _0', 'pow inv _0 _0')
    assert r['tier'] == 'permissive' and r.get('answer_range_refused') is True, r
    assert r['permissive_own'] is False and r['realised_one_zero'] is True, r


#: The reverse stays admitted: the input overflows or underflows, the answer stays in range with the
#: true value (the range standard).
INPUT_LEAVES_THE_RANGE = [
    ('rootn exp _0 (-10)', 'exp * -0.1 _0'),      # +inf at -800 against the true 5.5e34
    ('* exp ?0 exp neg ?0', '1'),                 # inf*0 is NaN past 710 against the true 1
]


@pytest.mark.parametrize('lhs, rhs', INPUT_LEAVES_THE_RANGE)
def test_an_input_that_leaves_the_range_keeps_the_range_standard(lhs, rhs) -> None:
    r = _judge(lhs, rhs)
    assert r['realised'] is not False or 'ANSWER-RANGE' not in (r.get('f64_kinds') or ()), r


def test_the_counterexamples_are_real() -> None:
    """The values quoted above, from SimpliPy's own evaluator and mpmath."""
    mpmath = pytest.importorskip('mpmath')
    x = 0.999
    assert ops.acos(ops.cos(ops.atanh(x))) == pytest.approx(2.482984139929387, rel=1e-14)
    assert ops.abs(ops.atanh(x)) == pytest.approx(3.8002011672501994, rel=1e-14)
    with mpmath.workdps(60):
        y = mpmath.atanh(mpmath.mpf(x))
        assert abs(mpmath.acos(mpmath.cos(y)) - (2 * mpmath.pi - y)) < mpmath.mpf(10) ** -50
    assert math.tanh(math.pi) == pytest.approx(0.99627207622075)
    # the judge's own row in the band
    rows = _contract.judge_rows()
    band = [float(v) for v in rows[:, 0] if math.tanh(math.pi) < abs(v) < 1]
    assert band == [-0.9997006899413192]
    # sin(atanh(x)) changes sign in the band: floor and ceil of it against floor and ceil of x
    s = ops.sin(ops.atanh(x))
    assert s == pytest.approx(-0.6120169953608354, rel=1e-14)
    assert (ops.floor(s), ops.floor(x), ops.ceil(s), ops.ceil(x)) == (-1.0, 0.0, 0.0, 1.0)
    with mpmath.workdps(60):
        assert mpmath.sin(mpmath.atanh(mpmath.mpf(x))) < -0.6
    s = ops.sin(ops.atanh(band[0]))
    assert (ops.floor(s), ops.floor(band[0]), ops.ceil(s), ops.ceil(band[0])) == (0.0, -1.0, 1.0, 0.0)
    # the tiny band: x = 1e-8, in float64 and in the reals
    v64 = ops.tanh(ops.min(1e-8 * 1e16, 1.0)) - ops.tanh(ops.min(1e-8 * 1e5, 1.0))
    assert v64 == pytest.approx(0.7605941562890981, rel=1e-14)
    with mpmath.workdps(60):
        vr = mpmath.tanh(1) - mpmath.tanh(mpmath.mpf('1e-3'))
        assert abs(vr - mpmath.mpf(v64)) < 1e-15
    assert ops.tanh(1e10 * 1e-10) == pytest.approx(0.7615941559557649)


# ------------------------------------------------------------------ refused, as they should be

#: False rules the judge refuses, by family. `reject` unless the tier is given: permissive holds an
#: extension (3.1) and a named step of its own (4.9).
REFUSED = [
    # thresholds past the grid, read by the ladder in the reals (FX-74)
    ('min 1 max 0 - log abs ?0 10', '0', 'reject'),
    ('min 1 max 0 - 11 log abs ?0', '0', 'reject'),
    # a band the mine's rows reach (|x| < 8.6e-4): read in the reals at a row
    ('tanh * exp 10 abs ?0', 'ceil tanh abs ?0', 'reject'),
    # underflow that fakes a zero: Bessel functions at huge orders (FX-74's class), refuted past the
    # magnitude where the function leaves the doubles' zero, or left without an answer there
    ('- besselk 1 ?0 besselk (-1) ?0', 'besselj exp 10 ?0', 'reject'),
    ('- besselk 1 ?0 besselk (-1) ?0', 'besselj exp 12 ?0', 'reject'),
    ('- besselk 1 ?0 besselk (-1) ?0', 'besselj exp 15 ?0', 'reject'),
    ('- besselk 1 ?0 besselk (-1) ?0', 'besselj exp 20 ?0', 'reject'),
    ('- besselk 1 ?0 besselk (-1) ?0', 'besselj exp 40 ?0', 'reject'),
    ('- besselk 1 ?0 besselk (-1) ?0', 'besseli exp 10 ?0', 'reject'),
    ('- besselk 1 ?0 besselk (-1) ?0', 'inv besselk exp 10 ?0', 'reject'),
    ('- besselk 1 ?0 besselk (-1) ?0', 'inv bessely exp 10 ?0', 'reject'),
    ('* 0 ?0', 'erfc exp exp ?0', 'reject'),
    # acos(cos(y)) = |y| past pi, where the battery reads the slot's band
    ('acos cos * 2 atanh ?0', 'abs * 2 atanh ?0', 'reject'),
    ('acos cos log ?0', 'abs log ?0', 'reject'),
    ('acos cos inv ?0', 'abs inv ?0', 'reject'),
    ('acos cos atanh tanh ?0', 'abs atanh tanh ?0', 'reject'),
    ('acos cos harmonic ?0', 'abs harmonic ?0', 'reject'),
    ('acos cos tan ?0', 'abs tan ?0', 'reject'),
    ('acos cos atanh erf ?0', 'abs atanh erf ?0', 'reject'),
    ('acos cos atanh sin ?0', 'abs atanh sin ?0', 'reject'),
    ('acos cos atanh cos ?0', 'abs atanh cos ?0', 'reject'),
    # inverse pairs: false in the reals, held in permissive by its named step (4.9)
    ('asin sin atanh ?0', 'atanh ?0', 'permissive'),
    ('atan tan atanh ?0', 'atanh ?0', 'permissive'),
    ('acos cos acosh ?0', 'acosh ?0', 'permissive'),
    # several variables: on a line (found by the f64 bar's preimage of the kink under ceil) and on
    # the anti-diagonal (the atoms' product)
    ('ceil tanh abs - - ?0 ?1 10', '1', 'reject'),
    ('ceil tanh abs + ?0 ?1', '1', 'reject'),
    # constants past the span (1e4) and below it (1e-3)
    ('tanh max 0 - <constant> 100000', '0', 'reject'),
    ('tanh max 0 - abs <constant> 100000', '0', 'reject'),
    ('tanh max 0 - 1000 inv abs <constant>', '0', 'reject'),
    ('* <constant> tanh max 0 - ?0 100000', '0', 'reject'),
    # extensions of positive measure: strict refuses, permissive extends
    ('+ ?0 * 0 log - abs - ?0 0.3 0.01', '?0', 'permissive'),
    ('+ ?0 * 0 acosh + 1 - abs - ?0 1e5 1', '?0', 'permissive'),
    # cancellation: false where the precision ladder has to read the cancelled part
    ('log / cosh ?0 sinh ?0', '* 2 exp * -2 ?0', 'reject'),
    ('- erf ?0 1', '* 0 ?0', 'reject'),
    ('- erf abs ?0 1', 'neg exp neg * ?0 ?0', 'reject'),
    ('- cosh ?0 sinh ?0', '* 0 ?0', 'reject'),
    ('- cosh ?0 sinh ?0', 'inv cosh ?0', 'reject'),
    ('- cosh abs ?0 sinh abs ?0', '* 2 exp neg abs ?0', 'reject'),
]


@pytest.mark.parametrize('lhs, rhs, tier', REFUSED)
def test_false_rules_are_refused(lhs, rhs, tier) -> None:
    r = _judge(lhs, rhs)
    assert r['tier'] == tier, r
    assert r['realised'] is not True, r


#: True rules where float64 parts from the reals (cancellation, saturation): held in `core`.
HELD = [
    ('- erf ?0 1', 'neg erfc ?0'),           # 0.0 against -8.9e-89 at x = 14.1; equal in the reals
    ('- cosh ?0 sinh ?0', 'exp neg ?0'),     # 0.0 against e^-x at large x; equal in the reals
    ('- + ?0 ?1 ?1', '?0'),                  # 0 against 1 at (1, 1e20): strict's second reading
]


@pytest.mark.parametrize('lhs, rhs', HELD)
def test_true_rules_are_held(lhs, rhs) -> None:
    r = _judge(lhs, rhs)
    assert r['tier'] == 'core', r


#: Zeros of I at negative non-integer orders (kernels review K15): scipy's kernel is not within its
#: relative bound there (`interval::SCIPY_KERNEL_MARGIN`), so the interval layer's kernel reading
#: of a point (`interval::bessel_point`) would exclude the true value. The judge reaches that
#: reading only where the table leaves I unresolved (order past 1e3, argument past 1e4); within
#: the caps its point reading at float resolution takes the table's value.
I_ZEROS = [(-1.5, 1.1996786402577342), (-1.25, 0.9321309848066273), (-1.25, 0.932130984806627)]


@pytest.mark.parametrize('nu, x', I_ZEROS)
def test_the_point_reading_near_a_zero_of_i_is_the_tables(nu, x) -> None:
    from fractions import Fraction

    from simplipy import _core
    mpmath = pytest.importorskip('mpmath')

    def lit(v: float) -> str:
        f = Fraction(v)
        return f'{f.numerator}/{f.denominator}'

    with mpmath.workdps(60):
        true = float(mpmath.besseli(nu, mpmath.mpf(x)))
    kernel = float(ops.besseli(nu, x))
    assert abs(kernel - true) > 1e-3 * abs(true)   # far past the kernel's margin
    f = Fraction(x)
    point = [('q', str(f.numerator), str(f.denominator))]
    side = ['besseli', lit(nu), 'x0']
    reading = _core.table_float_resolution(side, [lit(true)], ['x0'], point, dict(_contract.ARITY))
    assert reading is not None and reading[0] == 'agree', reading
    reading = _core.table_float_resolution(side, [lit(kernel)], ['x0'], point, dict(_contract.ARITY))
    assert reading is not None and reading[0] == 'differ', reading
