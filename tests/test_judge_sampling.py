"""The judge's sampling round (bug-fix round before the final 0.15 re-mine, review J-1 to J-4, N-5,
K15r): every point float64 alone reads is read in the reals too, at float resolution, and the reading
at float resolution is an enclosure's or the true value's double, never an artifact of a bound read
for a value.

- strict's second reading asks the reals' agreement where float64's two sides differ
  (`_contract.kind_holds`);
- the judge reads every row of its own where float64 differs (`mint_rows`), the approaches to a
  head's singular point (`_approach_probes`), the edges of a head's rounding plateaus
  (`_plateau_probes`) and the magnitude ladder's rungs at and below 1e-8 in the reals, at float
  resolution alone (FX-75);
- the reading at float resolution: the interval layer's trig bounds per endpoint, a value read
  inside the band of its bound at both ends of the band (`table::Ctx::saturate_edge`), and the
  Bessel point readings on the function's own scale.
The rules these readings now refuse are pinned in `tests/test_judge_adversarial_pins.py`."""
import math
from fractions import Fraction

import pytest

from simplipy import _core
from simplipy.verify import _contract, verify_rule


def reading(lhs: str, rhs: str, x: float) -> tuple | None:
    """The core's reading at float resolution of `lhs` against `rhs` at the double x0 = `x`."""
    f = Fraction(x)
    return _core.table_float_resolution(lhs.split(), rhs.split(), ['x0'],
                                        [('q', str(f.numerator), str(f.denominator))],
                                        dict(_contract.ARITY))


def test_the_second_reading_asks_the_reals_agreement() -> None:
    assert _contract.kind_holds('REAL-CHANGE', lambda: True, lambda: True) is True
    assert _contract.kind_holds('REAL-CHANGE', lambda: True, lambda: False) is False
    assert _contract.kind_holds('REAL-CHANGE', lambda: True, lambda: None) is None
    # a side without a real value decides first, and a change of kind is never rounding
    assert _contract.kind_holds('REAL-CHANGE', lambda: False, lambda: True) is False
    assert _contract.kind_holds('INF-CHANGE', lambda: True, lambda: True) is False


def test_a_trig_image_bounds_each_endpoint() -> None:
    """`cos` on an interval whose ends both read 1.0 in float64, exactly at 0 and rounded at the
    other end: the image is no point (`floor(cos(atan(x)))` is 0 at the smallest normal, where the
    image [1, 1] read 1 and refused `floor(cos(atan(x0))) -> 0^|x0|`, a true identity)."""
    x = 2.2250738585072014e-308
    assert reading('floor cos atan x0', '0', x) != ('differ', math.nan, math.nan)
    r = reading('floor cos atan x0', '0', x)
    assert r is None or r[0] == 'agree' or (r[0] == 'doubles' and r[1:] == (0.0, 0.0)), r


@pytest.mark.parametrize('lhs, rhs, x', [
    ('ceil erf x0', '0', -10.0),            # erf 2e-45 from -1: read at 140 digits
    ('ceil erf x0', '0', -18.98),           # 1e-158 from -1
    ('- 1 erf x0', 'erfc x0', 10.0),        # a cancellation of the band's content
    ('atanh tanh x0', 'x0', 30.0),          # tanh 1.7e-26 from 1
    ('asinh erf x0', 'asinh -1', -1e10),    # past every affordable precision: both ends agree
    ('tanh cosh x0', '1', -10.0),           # at the root, the value's double
    ('ceil erf x0', '0', -1e10),            # past every affordable precision: -1 at the bound,
    ('- 1 erf x0', 'erfc x0', 1e10),        # 0 at the band's edge; read by an enclosure or not
    ('floor tanh cosh x0', '0', -10.0),     # at all, never at the bound alone
])
def test_a_value_inside_the_band_is_never_read_at_the_bound_alone(lhs, rhs, x) -> None:
    """A bounded function read inside the band of its bound below another head: its true value
    lies between the bound and the band's inner edge, and the reading is that value's double only
    where both ends give it (`table::Ctx::saturate_edge`), else the precision its distance to the
    bound demands, else nothing. Each pair here agrees in the reals."""
    r = reading(lhs, rhs, x)
    assert r is None or r[0] == 'agree' or (
        r[0] == 'doubles' and _core.table_f64_agree(r[1], r[2]) == 'eq'), r


def test_a_real_difference_through_a_jump_is_read() -> None:
    r = reading('ceil erf x0', '-1', -10.0)          # 0 against -1
    assert r is not None and (r[0] == 'differ' or (
        r[0] == 'doubles' and _core.table_f64_agree(r[1], r[2]) != 'eq')), r


@pytest.mark.parametrize('lhs, rhs', [
    ('ceil tanh ?0', 'ceil erf ?0'),        # float64's erf saturates on (-19.06, -5.92): -1 vs -0
    ('floor tanh ?0', 'floor erf ?0'),
    ('pow sin !0 float("inf")', '0'),       # 1 against 0 where sin rounds to 1.0
])
def test_rounding_magnified_by_a_jump_stays_strict(lhs, rhs) -> None:
    """Ruling 24: true in the reals, float64's kinds kept: strict's second reading holds them, now
    asking the reals' agreement at every point where float64 differs."""
    r = verify_rule(lhs.split(), rhs.split())
    assert r['tier'] == 'core', r


@pytest.mark.parametrize('lhs, rhs', [
    ('sin + _0 <constant>', 'cos + <constant> _0'),
    ('sin - <constant> _0', 'cos + <constant> _0'),
])
def test_a_fitted_constant_agrees_within_its_witness(lhs, rhs) -> None:
    """At x0 = -C, sin(x0 + C) is 0 and cos(D + x0) the residue of the fitted D = C - pi/2 in its
    last digits: no disagreement of the reals, which know D to the polish's precision and no finer
    (`witness_band`). Length-4 strict, core; the second reading's agreement had moved them to
    permissive."""
    r = verify_rule(lhs.split(), rhs.split())
    assert r['tier'] == 'core' and r['realised_kinds'] is True, r


def test_a_difference_that_turns_on_an_input_zeros_sign_is_strict_alone() -> None:
    """At the mint row x0 = -0, `tanh(-log(x0))` is 1 and `tanh(log(1/x0))` NaN (1/-0 is -inf); at +0
    both are 1. Float64's readings with the two zeros one value agree there and strict reads the
    sign (ruling 29; a `!` slot can bind a -0 on a region), so strict refuses it. Permissive held it
    through f64 until ruling 48 (the shipped acj-4-3's permissive row 449): float64's agreement at
    +0 rests on 1/(+0) = +inf, which the float64 permissive includes reads as no value, where the
    left side is 1. Its own criterion refuses it there too: held in neither mode."""
    r = verify_rule('tanh neg log !0'.split(), 'tanh log inv !0'.split())
    assert r['realised_one_zero'] is True and r['realised'] is False, r
    assert r['division_refused'] is True and r['tier'] == 'reject', r


def test_a_probe_the_reals_leave_unread_counts_neither_way() -> None:
    """`log(exp(x0)*exp(-x0)) -> 0` at exp's rounding plateau edges (x0 = -5.55e-17): float64 gives
    -1.1e-16, and no affordable reading places the left side's exact 0 (the decay test is off at a
    slot this small, FX-75). A sampled point the reals leave unread counts neither way: core."""
    r = verify_rule('log * exp ?0 exp neg ?0'.split(), ['0'])
    assert r['tier'] == 'core' and r['realised_kinds'] is True, r


def test_the_approach_and_plateau_probes() -> None:
    tree = _contract.parse('acos cos atanh ?0'.split())
    kinds = {k for k, _ in _contract._approach_probes(tree)}
    assert kinds == {'unit'}                # acos's argument and atanh's
    assert _contract._approach_level(1, -1, 1e-3) == 0.999
    assert _contract._approach_level(1, -1, 0) == math.nextafter(1.0, 0.0)
    assert _contract._approach_level(0, 1, 0) == 5e-324
    assert _contract._approach_level('pi/2', -1, 0) == math.pi / 2       # fl(pi/2) < pi/2
    tree = _contract.parse('/ 1 - ?0 3'.split())
    assert _contract._approach_probes(tree) == [('zero', tree[2])]
    lo, hi = _contract._plateau_edges('exp')
    assert math.exp(math.nextafter(lo, 0.0)) == 1.0 and math.exp(math.nextafter(hi, 0.0)) == 1.0
    assert math.exp(lo * 1.01) < 1.0 and math.exp(hi * 1.01) > 1.0
    assert abs(_contract._plateau_edges('erfc')[0] + 9.84e-17) < 1e-19
    assert _contract._plateau_probes(_contract.parse('pow erfc _0 float("inf")'.split())) == [
        ('erfc', ('slot', '_0'))]


def test_the_rows_past_the_judged_ones_are_read() -> None:
    """Row 2611 (x0 = -0.9997006899413192), the 390th of 454 rows where float64 differs, refutes
    `acos(cos(atanh(x0))) -> abs(atanh(x0))` in the reals: 1.88 against 4.40."""
    assert _contract.ROWS_JUDGED < 390
    r = verify_rule('acos cos atanh ?0'.split(), 'abs atanh ?0'.split())
    assert r['tier'] == 'reject' and r['reals_valued_holds'] is False, r


#: A TRUE RULE THE ROUND REFUSES IN PERMISSIVE, accepted for the final re-mine and recorded so it is
#: not lost silently: `atanh(acosh(cosh(_0))) -> abs(atanh(_0))` (reduced reference and length-4
#: strict, core before the round). Strict refuses it rightly: float64 gives the left side +inf at the
#: doubles beside +-1 (acosh(cosh(1 - 2^-53)) rounds to 1.0, atanh(1.0) is +inf) against 18.71, a
#: change of kind at a `_` slot (ruling 23 (b)). Permissive held it only through strict (`core`); its
#: own criterion owes a reading at the slot's atoms +-1, where both sides are +inf in the reals, but no
#: affordable reading places acosh(cosh(1)) at exactly 1, so the owed points stay unread (4.10) and
#: permissive refuses with uncertainty.
ACCEPTED_LOSS = ('atanh acosh cosh _0', 'abs atanh _0')


def test_the_accepted_permissive_loss_is_pinned() -> None:
    r = verify_rule(*(side.split() for side in ACCEPTED_LOSS))
    assert r['tier'] == 'reject' and r['realised'] is False, r
    assert r['permissive_own'] is None, r
    assert {'_0': 1.0} in r['unread_owed']['permissive'], r


def test_the_accepted_losss_twin_is_read_at_the_double_beside_1() -> None:
    """`atanh(acosh(cosh(x0))) -> atanh(abs(x0))`, which the reduced length-4 mine picked once the
    accepted loss was refused: abs(x0) is a composite argument of atanh, read at the double beside 1
    by the approach probes' crossing (x0 = 1 - 2^-53, where float64 gives +inf against 18.71 on
    glibc 2.39), and refused in strict as the twin is (on a math library whose acosh(cosh(1)) is
    below 1, at x0 = +-1 instead)."""
    r = verify_rule('atanh acosh cosh _0'.split(), 'atanh abs _0'.split())
    assert r['realised'] is False, r


def test_a_probe_where_an_argument_is_exactly_the_singular_point_is_read_exactly() -> None:
    """The crossing of acos's argument atanh(tanh(x0)) at the double beside 1 lands on x0 = 1, where
    the argument is exactly 1 in the reals: bound as the exact rational 1 (as the battery binds
    its atoms), the ladder reads acos(1) = 0 on both sides; at working precision it straddled the
    domain's edge and read the true rule as false (length-4 strict, core)."""
    r = verify_rule('acos atanh tanh _0'.split(), 'acos tan atan _0'.split())
    assert r['tier'] == 'core' and r['reals_valued_holds'] is True, r


@pytest.mark.xfail(strict=True, reason='owed points +-1 unread in the reals (acosh(cosh(1)) is not '
                                       'placed at 1): permissive refuses a true rule with uncertainty')
def test_the_accepted_permissive_loss_should_hold_in_permissive() -> None:
    r = verify_rule(*(side.split() for side in ACCEPTED_LOSS))
    assert r['tier'] == 'permissive', r
