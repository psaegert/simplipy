"""Strict (`f64`) holds a rule with variables where float64's two sides agree (both undefined,
the same infinity, or within 8 units in the last place, the two zeros one value), or where the
reals hold the rule at every point where they give both sides a value and float64's two sides
agree in kind -- both finite -- there, and agree so at every other point. The second admits the
identities float64 only rounds, however far a jump or a pole magnifies the rounding; it admits
nothing false in the reals, and no difference where the reals have no value to round. Where the
reals give one side no value, float64's agreement alone decides. The judge decides it in one place
(`_contract.strict_reading`, `kind_holds`), which every reader of the verdict reads."""
import pytest

from simplipy.verify import MODE_TIERS, _contract, effective_tier, verify_rule

ADMITTED = [
    ('sin + x0 np.pi', 'neg sin x0'),
    ('tan + x0 np.pi', 'tan x0'),
    ('exp + x0 log 2', '* 2 exp x0'),
    ('- + x0 1 x0', '1'),
    ('- pow + x0 1 2 pow x0 2', '+ * 2 x0 1'),
    ('floor + x0 1', '+ floor x0 1'),
    ('floor tanh abs x0', '0'),
    ('sinh asinh x0', 'x0'),
]

#: True in the reals wherever they give both sides a value, and float64's two sides agree at every
#: point where they give one side none.
ADMITTED_POINTWISE = [
    # at t = -inf (`t = log(floor(x))` on [0, 1)) the left side has no real value (1/0) and the
    # right side is +inf; float64 gives +inf on both sides
    ('inv pow 3 _0', 'pow / 1 3 _0'),
    ('pow / 1 3 _0', 'inv pow 3 _0'),
    # at _0 = pi/2 the reals give the left side no value (tan(pi/2)); float64 gives
    # 6.123233995736766e-17 on both sides at its double
    ('cos atan tan _0', 'abs cos _0'),
]

REFUSED = [
    # +inf against x0 from x0 = 19.06: a change of kind
    ('atanh tanh x0', 'x0'),
    # NaN against x0 for x0 < 0: a change of kind on a set of positive measure
    ('exp log x0', 'x0'),
    # false in the reals
    ('sin + x0 1', 'sin x0'),
    ('- pow + x0 1 2 pow x0 2', '* 2 x0'),
    # 1 against -1 on x0 > 0, where the reals give neither side a value (1/0): float64's agreement
    # decides there
    ('tanh / 1 - abs x0 x0', 'tanh neg / 1 - x0 abs x0'),
]

#: False in the reals where no affordable rung reads them apart, and refuted at float resolution:
#: for x0 > 74.7 atan(atan(x0)) passes 1, while erf(x0) lies within 1e-2400 of it.
FALSE_PAST_THE_LADDER = [
    ('ceil atan atan x0', 'ceil erf x0'),
    ('floor atan atan x0', 'floor erf x0'),
    ('ceil atan atan !0', 'ceil erf !0'),
    ('floor atan atan !0', 'floor erf !0'),
]


#: False in the reals only past the grid's widest point, |x| = 1e4: the slots' magnitude
#: ladder, which the reals read as they read the grid, refutes them, in both modes.
FALSE_PAST_THE_GRID = [
    ('min 10 log ?0', 'log ?0'),            # past e^10 = 22,026: 10 against 11.5 at 1e5
    ('min ?0 exp 10', '?0'),                # 22,026 against 1e5 at 1e5
    ('max -10 asinh ?0', 'asinh ?0'),       # -10 against -12.2 at -1e5
    ('mod acosh !0 10', 'acosh !0'),        # 2.2 against 12.2 at 1e5
]

#: False in the reals at a point where an operation leaves float64's range and no rung of the
#: precision ladder reads the true values: read at float resolution, or, where one side alone left
#: the range, by the range standard's letter, that side's true value against the other side's
#: double.
FALSE_AT_AN_UNREAD_RANGE_EVENT = [
    # -9.9 against -8 at x0 = -1e4, where exp underflows: the true values, at float resolution
    ('min -8 asinh ?0', 'min (-8) exp ?0'),
    # 0 against -0.0022 at x0 = 1e5, where the Bessel K functions underflow and besselj(e^10, x0),
    # read by no rung, stays in range: neither the left side's double nor its true value, 0
    ('- besselk 1 ?0 besselk (-1) ?0', 'besselj exp 10 ?0'),
]

#: False in the reals where `log(exp(x))` passes through a magnitude past every affordable precision
#: (exp(1e4) is 10^4343): a magnitude a log reads sizes no reading, so the reals read 1e4 and refute
#: them, in both modes.
FALSE_THROUGH_A_LOG = [
    ('min ?0 exp 9', 'log exp ?0'),         # 8103.08 against 1e4 at 1e4
    ('max ?0 sinh -9', 'log exp ?0'),       # -4051.54 against -1e4 at -1e4
    ('min 9 acosh ?0', 'acosh log exp ?0'),
    ('mod acosh ?0 9', 'acosh log exp ?0'),
]


@pytest.mark.parametrize('lhs, rhs', FALSE_THROUGH_A_LOG)
def test_a_magnitude_a_log_reads_is_read(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['verdict'] == 'KILL' and r['reals_valued_holds'] is False, r
    assert r['realised'] is False and r['permissive'] is False and r['tier'] == 'reject', r


@pytest.mark.parametrize('lhs, rhs', FALSE_PAST_THE_GRID)
def test_the_reals_read_the_slots_magnitude_ladder(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['verdict'] == 'KILL' and r['reals_valued_holds'] is False, r
    assert any(abs(next(iter(p.values()))) > 1e4 for p in r['points']), r
    assert r['realised'] is False and r['permissive'] is False and r['tier'] == 'reject', r


@pytest.mark.parametrize('lhs, rhs', FALSE_AT_AN_UNREAD_RANGE_EVENT)
def test_an_unread_range_event_is_read_at_float_resolution(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['realised_float64'] is False and r['realised'] is not True, r
    assert r['permissive'] is not True and r['tier'] == 'reject', r


def test_the_range_reading_reads_one_sides_true_value_against_the_others_double() -> None:
    lhs, rhs = '- besselk 1 ?0 besselk (-1) ?0'.split(), 'besselj exp 10 ?0'.split()
    tl, tr = _contract.parse(lhs, number=True), _contract.parse(rhs, number=True)
    exact = lambda: {'?0': _contract.mpf(1e5)}  # noqa: E731
    # no rung reads besselj(e^10, x) at all, and neither does the reading at float resolution
    assert _contract._point_verdict(tl, tr, exact)[0] is None
    assert _contract._float_resolution(tl, tr, exact) is None
    assert _contract.range_reading(tl, tr, {'?0': _contract.F(1e5)}) is False
    # where the true values agree, the range standard admits: exp(x)/exp(x) at x = 800
    tl, tr = _contract.parse('/ exp ?0 exp ?0'.split(), number=True), _contract.parse(['1'], number=True)
    assert _contract.range_reading(tl, tr, {'?0': _contract.F(800.0)}) is True


#: True in the reals, and float64's two sides finite, at every magnitude: the ladder's readings
#: keep them (strict by its second reading where float64 rounds them apart).
HELD_AT_EVERY_MAGNITUDE = [
    ('acos sin atan _0', 'atan2 1 _0'),     # 0 against 1e-8 at 1e8 in float64; equal in the reals
    ('tan atan asinh ?0', 'asinh ?0'),      # tan near pi/2 magnifies atan's rounding
    ('asinh sinh ?0', '?0'),                # sinh overflows past 710.48: the true value stands
    ('floor + x0 1', '+ floor x0 1'),
]


@pytest.mark.parametrize('lhs, rhs', HELD_AT_EVERY_MAGNITUDE)
def test_the_ladder_keeps_what_is_true_in_the_reals(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['reals_valued_holds'] is True and r['realised'] is True and r['tier'] == 'core', r


@pytest.mark.parametrize('lhs, rhs', ADMITTED)
def test_strict_admits_the_identities_float64_only_rounds(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['realised'] is True and r['tier'] == 'core', r
    assert r['verdict'] in _contract.HOLDS_IN_THE_REALS, r
    assert r['realised_kinds'] is True, r


@pytest.mark.parametrize('lhs, rhs', ADMITTED_POINTWISE)
def test_where_the_reals_give_one_side_no_value_float64_decides(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['reals_valued_holds'] is True and r['realised_kinds'] is True, r
    assert r['realised'] is True and r['tier'] == 'core', r


@pytest.mark.parametrize('lhs, rhs', FALSE_PAST_THE_LADDER)
def test_a_counterexample_at_float_resolution_refutes_the_reals(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    # a `!` slot reads 2 against 1 at +inf first, atan(pi/2) being 1.0038
    clause = 'a-nonfinite-binding' if '!' in lhs else 'a-float-resolution'
    assert (r['verdict'], r['clause']) == ('KILL', clause), r
    assert r['reals_valued_holds'] is False and r['realised'] is False, r
    assert r['tier'] == 'reject', r


@pytest.mark.parametrize('lhs, rhs', REFUSED)
def test_strict_refuses_a_change_of_kind_and_whatever_is_false_in_the_reals(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['realised'] is not True and effective_tier(r) not in ('core',), r


def test_the_two_readings_and_the_reals_decide_strict() -> None:
    read = _contract.strict_reading
    assert read(True, False, False) is True               # (a) alone
    assert read(False, True, True) is True                # (b)
    assert read(False, True, False) is False              # false in the reals
    assert read(False, False, True) is False              # a change of kind
    assert read(False, True, None) is None                # the reals reached no answer
    assert read(None, None, True) is None
    # a fully numeric rule's one point: the reals' verdict is their reading there
    assert [_contract.reals_hold(v) for v in ('CERTIFIED', 'ENGINE-MISALIGN', 'KILL',
                                              'UNRESOLVED-COVERAGE')] == [True, True, False, None]


def test_the_range_standard_reads_overflowed_terms_through_their_true_value() -> None:
    """At x = 800 both terms of `besseli(1, -x) + besseli(1, x)` overflow and float64 gives
    -inf + inf = NaN; the true value 0 is accepted there. A kernel's NaN is no range event:
    `besseli(1, x)` is NaN for 0 < |x| <= 2.2250738585072014e-308, where the true value is
    finite, so the rule gives a value where float64's left side has none on an interval, and
    strict refuses it; permissive, on the reals' values, holds it."""
    from simplipy import _core
    from simplipy import operators
    lhs, rhs = '+ besseli 1 neg x0 besseli 1 x0'.split(), ['0']
    tl, tr = _contract.parse(lhs, number=True), _contract.parse(rhs, number=True)
    v, _ = _contract._point_verdict(tl, tr, lambda: {'?0': _contract.mpf(800)})
    assert v == 'eq'
    assert _core.range_event('besseli', [1.0, 800.0], float(operators.besseli(1.0, 800.0)))
    tiny = 2.2250738585072014e-308
    assert operators.besseli(1.0, tiny) != operators.besseli(1.0, tiny)        # NaN
    assert not _core.range_event('besseli', [1.0, tiny], float(operators.besseli(1.0, tiny)))
    r = verify_rule(lhs, rhs)
    assert r['realised'] is False and r['permissive'] is True and r['tier'] == 'permissive', r


def test_the_second_reading_reads_kind_only_where_the_reals_give_both_sides_a_value() -> None:
    r = verify_rule('tanh / 1 - abs x0 x0'.split(), 'tanh neg / 1 - x0 abs x0'.split())
    assert r['verdict'] in _contract.HOLDS_IN_THE_REALS, r
    assert (r['realised_float64'], r['realised_kinds'], r['tier']) == (False, False, 'permissive'), r
    assert _contract.kind_holds('REAL-CHANGE', lambda: True) is True
    assert _contract.kind_holds('REAL-CHANGE', lambda: False) is False
    assert _contract.kind_holds('REAL-CHANGE', lambda: None) is None
    assert _contract.kind_holds('INF-CHANGE', lambda: True) is False


def test_a_ground_rule_is_read_on_each_modes_value() -> None:
    # one point: float64's 1.0000000000000002 is no 1, but the reals give both sides the value 1
    # and float64's two values are both finite, so f64 holds it too
    r = verify_rule('exp sin np.pi'.split(), ['1'])
    assert r['realised'] is True and r['tier'] == 'core', r
    # where float64's kind differs from the reals', only float64's own double holds in f64
    r = verify_rule('tan asin 1'.split(), ['0'])
    assert r['realised'] is False, r


@pytest.mark.parametrize('lhs, rhs', [ADMITTED[0], ADMITTED[5]])
def test_the_mine_licenses_what_strict_holds(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert effective_tier(r) in MODE_TIERS['strict'] and effective_tier(r) in MODE_TIERS['permissive']


#: A `!` binding is finite but on a null set, its +-inf; a `$` binding is finite and nonzero but on
#: 0 and +-inf. There a value the left side has is read, while an extension and a zero's sign are
#: not. The rules refused only there hold with a `?` slot.
REFUSED_AT_A_SORTS_NULL_SET = [
    # +inf against 1.633123935319537e16 at +inf
    ('tan atan !0', '!0'),
    # 1 against 0 at -inf: 0^0
    ('pow 0 exp !0', '0'),
    # 0 against 1 at -inf
    ('ceil erf exp !0', '1'),
]

HELD_AT_A_SORTS_NULL_SET = [
    # +0 against -0 at +inf: a zero's sign
    ('- erf !0 1', 'neg erfc !0'),
    # the left side has no value at +-inf, and at 0 and +-inf: an extension
    ('- !0 !0', '0'),
    ('/ $0 $0', '1'),
]


@pytest.mark.parametrize('lhs, rhs', REFUSED_AT_A_SORTS_NULL_SET)
def test_a_value_at_a_sorts_null_set_is_read(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['realised'] is False and r['tier'] == 'permissive', r
    assert any(abs(p['!0']) == float('inf') for _, p in r['unrealised']), r
    q = verify_rule(lhs.replace('!', '?').split(), rhs.replace('!', '?').split())
    assert q['realised'] is True and q['tier'] == 'core', q


@pytest.mark.parametrize('lhs, rhs', HELD_AT_A_SORTS_NULL_SET)
def test_an_extension_and_a_zeros_sign_at_a_sorts_null_set_are_not(lhs, rhs) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['realised'] is True and r['tier'] == 'core', r


def test_a_dollar_slots_zero_is_read() -> None:
    """floor(exp(-abs(x))) is 0 wherever x is nonzero, and 1 at x = 0."""
    r = verify_rule('floor exp neg abs $0'.split(), ['0'])
    assert r['realised'] is False and r['tier'] == 'reject', r


def test_a_pattern_is_refused_at_an_infinite_binding_its_instance_holds_at_its_pole() -> None:
    """`a*(b + c) -> a*b + a*c` with `a` a `!` slot: at a = -inf, b = -1.7, c = +inf the left side
    is -inf and the right side -inf*(-1.7) + -inf*inf has no value. Its instance
    `(x1 + x2)/x0 -> x1/x0 + x2/x0` has no value on the right side at x0 = 0 where x1 and x2 differ
    in sign, an isolated two-signed pole of the left side, where strict promises no value."""
    r = verify_rule('* !0 + _1 _2'.split(), '+ * !0 _1 * !0 _2'.split())
    assert r['realised'] is False, r
    assert any(abs(p['!0']) == float('inf') for _, p in r['unrealised']), r
    r = verify_rule('/ + x1 x2 x0'.split(), '+ / x1 x0 / x2 x0'.split())
    assert r['realised'] is True and r['tier'] == 'core', r
    assert 'LIMIT' in r['f64_kinds'], r
