"""Pre-audit reinforcement of the canon and simplify (canon angle, 2026-11-27, frozen at 3a6ed3a).

Each class here was probed by differential fuzzing against float64 and an independent mpmath
oracle; the tests pin what holds, with fixed seeds, on the constructors alone (vocab32's operators,
no rules), so they are fast and need no staged asset:

* ``confine.sibling`` (FX-76) is sound: a member confines only the base it is NaN below, read only
  through the operations that propagate NaN, never through an exponent or ``besselk``'s order, never
  a base that is ``+0`` on a region where the merge would cancel exponents (``t^(3/2)*t^(-1/2)``
  fills a NaN there), never a base that is ``-0`` on a region, and never the merge's own confiner.
* The confinement never leaks between calls: no decision taken under one is remembered
  (``memo_free``), so an answer does not depend on what the engine simplified before.
* A seeded fuzz over roots, fractional powers, ``log``/``acosh`` confiners, zeros, signs, poles and
  nested sums and products: every strict answer keeps float64's kind at random points of the input
  space, every answer is a fixpoint, and no answer prices above its input in strict.
* Known defects found by the audit were pinned as strict ``xfail`` tests, so a fix flips them
  (canon-1 to canon-10 in the audit report). Fixed by the fix round's signs stream (the tests stay,
  as plain tests, with further cases): canon-4, a negative power of a zero product re-read to
  another state; canon-5, a negative half power of a sum that is -0 on a region turned +inf into
  -inf; canon-6, the infix printer wrote pow(-0.0, t) as -0.0^t; canon-8, a negated sum inside max
  priced one sign above its input; canon-9, an odd root merged with its radicand's powers only on a
  second call; canon-10, permissive multiplied out only on a second call. Fixed by the fix round's
  ground-evaluation stream:
  canon-1, strict read the members of a product one by one, so a fully numeric factor lost the
  value strict gives it alone; canon-2, permissive's complexity read a fully numeric part as
  written while simplify read its value first; canon-3, (-0.0)^3 stayed unfolded; canon-7, an
  infinity a fold makes absorbed a numeric factor only on a second call.
"""
import math
import os
import random
import warnings

import mpmath
import numpy as np
import pytest
import yaml

from simplipy import SimpliPyEngine

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARS = ['x1', 'x2', 'x3']


@pytest.fixture(scope='module')
def engine() -> SimpliPyEngine:
    with open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32', 'config.yaml')) as f:
        ops = yaml.safe_load(f)['operators']
    for name, arity in {'besselk': 2}.items():
        ops.setdefault(name, {'realization': f'simplipy.operators.{name}', 'alias': [],
                              'arity': arity, 'commutative': False})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return SimpliPyEngine(operators=ops, rules=[], rules_permissive=[])


def values(engine: SimpliPyEngine, expression: str, points: np.ndarray) -> np.ndarray:
    f = engine.as_callable(expression, variables=VARS)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        v = f(*[points[:, i].copy() for i in range(3)])
    v = np.asarray(v, dtype=float)
    return np.full(len(points), float(v)) if v.ndim == 0 else v


def kinds(v: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(v), 0, np.where(np.isinf(v), np.sign(v) * 2, 1))


def grid(seed: int, n: int = 64) -> np.ndarray:
    """Random points of the input space, none of them special: every variable on both sides of 0
    and of 1, at several magnitudes."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-4, 4, size=(n, 3))
    pts[: n // 4] = rng.choice([-1, 1], size=(n // 4, 3)) * 10 ** rng.uniform(-3, 2, size=(n // 4, 3))
    return pts


def assert_strict_keeps_kinds(engine: SimpliPyEngine, expression: str, answer: str,
                              points: np.ndarray) -> None:
    """Strict's answer keeps float64's kind of the input at every point (a region-level property:
    the points are random, so none of them is an isolated point of the input)."""
    vi, vo = values(engine, expression, points), values(engine, answer, points)
    bad = np.nonzero(kinds(vi) != kinds(vo))[0]
    assert not len(bad), (f'{expression} -> {answer}: kind changes at {points[bad[0]].tolist()} '
                          f'({vi[bad[0]]} against {vo[bad[0]]})')
    both = np.isfinite(vi) & np.isfinite(vo)
    with np.errstate(all='ignore'):
        close = np.abs(vi - vo) <= 1e-9 * np.maximum(np.abs(vi), np.abs(vo)) + 1e-12
    bad = np.nonzero(both & ~close)[0]
    assert not len(bad), (f'{expression} -> {answer}: value changes at {points[bad[0]].tolist()} '
                          f'({vi[bad[0]]} against {vo[bad[0]]})')


def test_the_kind_check_fails_on_a_planted_unsound_merge(engine) -> None:
    """The gate can fail: merging a product's own halves gives x1^3 a value on x1 < 0."""
    with pytest.raises(AssertionError, match='kind changes'):
        assert_strict_keeps_kinds(engine, 'x1^(3/2)*x1^(3/2)', 'x1^3', grid(1))
    with pytest.raises(AssertionError, match='kind changes'):
        assert_strict_keeps_kinds(engine, '(ceil(x1) + ceil(x2))^(-1/2)',
                                  '1/(ceil(x1) + ceil(x2))^(1/2)',
                                  np.array([[-0.5, -0.5, 0.0], [0.5, 0.5, 0.0]]))


# ---------------------------------------------------------------- confinement (FX-76)

# Each sibling below is NaN below a base other than x1, or not NaN wherever x1 < 0 (an exponent,
# besselk's order, a symbolic exponent), so it licenses no merge of x1's powers: the product
# x1^(3/2)*x1^(3/2) keeps its halves (x1^3 has a value on x1 < 0, where the input has none).
NOT_A_CONFINER_OF_X1 = [
    'log(-x1)', 'log(x1^2)', 'log(abs(x1))', 'rootn(x1^2, 2)', 'log(x1 + 1)', 'acosh(x1^2 + 1)',
    'rootn(-x1, 2)', '(x1 - 1)^(1/2)', 'x2^(rootn(x1, 2))', 'besselk(rootn(x1, 2), x2)',
    'rootn(x1, 2)^x2', 'log(exp(x1))', 'exp(x1)^(1/2)', 'rootn(x1, 3)',
]


@pytest.mark.parametrize('sibling', NOT_A_CONFINER_OF_X1)
def test_a_sibling_that_does_not_confine_x1_licenses_no_merge(engine, sibling) -> None:
    expression = f'{sibling} + x1^(3/2)*x1^(3/2)'
    answer = engine.simplify(expression, mode='strict')
    assert 'x1^3' not in answer.replace(' ', ''), answer
    assert_strict_keeps_kinds(engine, expression, answer, grid(1))


@pytest.mark.parametrize('expression', [
    # each product's own halves confine x1, and merging both would take both confiners
    'x1^(1/2)*x1^(1/2) + x1^(3/2)*x1^(3/2)',
    'x1^(1/2)*x1^(1/2) + sin(x1^(3/2)*x1^(3/2))',
    '(x1^(1/2)*x1^(1/2) + 1)*(x1^(3/2)*x1^(3/2) + 1)',
    # a base +0 on a region: an exponent-cancelling merge would fill float64's 0*inf there
    'rootn(floor(x1), 2) + floor(x1)^(3/2)*floor(x1)^(-1/2)',
    'rootn(max(x1, 0), 2) + max(x1, 0)^(3/2)*max(x1, 0)^(-1/2)',
    'rootn(abs(x1) - x1, 2) + (abs(x1) - x1)^(3/2)*(abs(x1) - x1)^(-1/2)',
    'rootn(floor(x1), 2) + floor(x1)^(1/2)*floor(x1)^(-1/2)',
    # a base -0 on a region (ceil on (-1, 0)): its powers part on that zero's sign
    'rootn(ceil(x1), 2) + ceil(x1)^(3/2)*ceil(x1)^(3/2)',
    '1/(rootn(ceil(x1), 2) + ceil(x1)^(3/2)*ceil(x1)^(3/2))',
])
def test_confinement_never_gives_the_input_a_value_on_a_region(engine, expression) -> None:
    answer = engine.simplify(expression, mode='strict')
    assert_strict_keeps_kinds(engine, expression, answer, grid(2))
    assert engine.simplify(answer, mode='strict') == answer


@pytest.mark.parametrize('expression', [
    'x1^(3/2)*(x1^(3/2) + x1)', 'x1^(5/2) + x1^(3/2)*x1^(3/2)', 'log(x1)*x1^(1/2)*x1^(1/2)',
    'max(rootn(x1, 2), x1^(3/2)*x1^(3/2))', 'atan2(rootn(x1, 2), x1^(3/2)*x1^(3/2))',
    'mod(x1^(3/2)*x1^(3/2), rootn(x1, 2) + 1)', 'besselk(x2, rootn(x1, 2)) + x1^(3/2)*x1^(3/2)',
    '0*rootn(x1, 2) + x1^(3/2)*x1^(3/2)', 'acosh(x1) + x1^(1/3)*x1^(2/3)',
    'rootn(x1, 2) + (x1^(3/2))^(2/3)', 'rootn(x1, 2) + rootn(x1, 2)^2',
    'rootn(x1, 2) + (rootn(x1, 3))^(3/2)', 'rootn(x1, 2)*rootn(x1, 3)^2',
    'rootn(x1, 4)*rootn(x1, 3)', 'x1^(3/2)/rootn(x1, 3)^2', 'rootn(x1, 4) + (x1^(1/2))^(-2)',
    'sin(rootn(x1, 2)) + exp(x1^(3/2)*x1^(3/2))', 'x2*rootn(x1, 2) + x2*x1^(3/2)*x1^(3/2)',
])
def test_confined_merges_keep_float64s_kinds(engine, expression) -> None:
    answer = engine.simplify(expression, mode='strict')
    assert_strict_keeps_kinds(engine, expression, answer, grid(3))
    assert engine.simplify(answer, mode='strict') == answer


def test_no_decision_under_a_confinement_leaks_into_another_call(engine) -> None:
    """The memos hold no confined base (``memo_free``): a confined product asked before, after and
    between unconfined ones gets one answer, and so does every unconfined one."""
    confined = ['x1^(5/2) + x1^(3/2)*x1^(3/2)', 'log(x1) + x1^(3/2)*x1^(3/2)',
                'rootn(x1, 2) + x1*x1^(1/2)*x1^(1/2)', 'rootn(x1, 2) + (x1^(3/2))^(2/3)']
    plain = ['x1^(3/2)*x1^(3/2)', 'x1^(3/2)*x1^(3/2) + 1', 'x1*x1^(1/2)*x1^(1/2)',
             '(x1^(3/2))^(2/3)', 'sin(x1^(3/2)*x1^(3/2))', 'x1^(1/2)*x1^(1/2) - x1']
    order = confined + plain
    for mode in ('strict', 'permissive'):
        first = {e: engine.simplify(e, mode=mode) for e in order}
        for e in reversed(order):
            assert engine.simplify(e, mode=mode) == first[e], (mode, e)
        rng = random.Random(5)
        for _ in range(3):
            shuffled = order[:]
            rng.shuffle(shuffled)
            for e in shuffled:
                assert engine.simplify(e, mode=mode) == first[e], (mode, e)
    # and the plain products stay unmerged in strict, whatever came before
    assert 'x1^3' not in engine.simplify('x1^(3/2)*x1^(3/2)', mode='strict').replace(' ', '')


# ---------------------------------------------------------------- seeded fuzz

NUMS = ['1', '2', '3', '-1', '1/2', '1/3', '3/2', '0.5', '2.7']
FRAC = ['1/2', '3/2', '1/3', '2/3', '5/2', '-1/2', '-3/2', '4/3', '5/6', '1/4']
HEADS = ['log', 'acosh', 'exp', 'abs', 'sin', 'cos', 'atan', 'sinh', 'tanh', 'asinh', 'floor',
         'ceil', 'neg']


def _random_expression(r: random.Random, d: int) -> str:
    """A random expression in which every subexpression holds a variable (no fully numeric part,
    whose strict value is ruling 24's)."""
    if d <= 0 or r.random() < 0.2:
        return r.choice(['x1', 'x1', 'x2', 'x3'])
    k = r.choice(['+', '+', '-', '*', '*', '/', 'powf', 'powi', 'rootn', 'head', 'head', 'head',
                  'max', 'zero', 'share', 'mulout', 'confine', 'confine'])
    sub = lambda: _random_expression(r, d - 1)  # noqa: E731
    if k in '+-*/':
        return f'({sub()} {k} {sub()})'
    if k == 'powf':
        return f'({sub()})^({r.choice(FRAC)})'
    if k == 'powi':
        return f'({sub()})^({r.choice(["2", "3", "-1", "-2"])})'
    if k == 'rootn':
        return f'rootn({sub()}, {r.choice(["2", "3", "4", "-2", "-3"])})'
    if k == 'head':
        h = r.choice(HEADS)
        return f'(-{sub()})' if h == 'neg' else f'{h}({sub()})'
    if k == 'max':
        return f'{r.choice(["max", "min", "atan2"])}({sub()}, {sub()})'
    if k == 'zero':
        return f'(0*{sub()})'
    if k == 'share':
        c = r.choice(['2', '1/3', '3.71649'])
        return f'({c}*{sub()} + {c}*{sub()})'
    if k == 'mulout':
        t = _random_expression(r, d - 2)
        return f'({t}*({t} + {_random_expression(r, d - 2)}))'
    t = r.choice(['x1', 'x2', _random_expression(r, max(d - 3, 0))])
    conf = r.choice([f'({t})^(1/2)', f'log({t})', f'acosh({t})', f'rootn({t}, 4)'])
    a, b = r.choice(FRAC), r.choice(FRAC + ['2', '-1'])
    merge = r.choice([f'({t})^({a})*({t})^({b})', f'(({t})^({a}))^({b})',
                      f'({t})^({a})*rootn({t}, 3)^2', f'({t})^({a})*(({t})^({b}) + {sub()})'])
    wrap = r.choice(['+', '*', 'max', 'atan2'])
    return f'({conf} {wrap} {merge})' if wrap in '+*' else f'{wrap}({conf}, {merge})'


def _fuzz_cases(seed: int, n: int) -> list[str]:
    r = random.Random(seed)
    return [_random_expression(r, r.choice([2, 3, 4])) for _ in range(n)]


@pytest.mark.parametrize('seed', [11, 12, 13])
def test_fuzz_strict_keeps_kinds_and_is_a_fixpoint(engine, seed) -> None:
    points = grid(seed, 48)
    for expression in _fuzz_cases(seed, 120):
        answer = engine.simplify(expression, mode='strict')
        assert engine.simplify(answer, mode='strict') == answer, expression
        assert engine.complexity(answer, mode='strict') <= engine.complexity(expression, mode='strict'), \
            expression
        vi, vo = values(engine, expression, points), values(engine, answer, points)
        bad = np.nonzero(kinds(vi) != kinds(vo))[0]
        assert not len(bad), (f'{expression} -> {answer}: kind changes at '
                              f'{points[bad[0]].tolist()} ({vi[bad[0]]} against {vo[bad[0]]})')


@pytest.mark.parametrize('seed', [21, 22])
def test_fuzz_permissive_is_a_fixpoint_and_never_dearer(engine, seed) -> None:
    for expression in _fuzz_cases(seed, 120):
        answer = engine.simplify(expression, mode='permissive')
        assert engine.simplify(answer, mode='permissive') == answer, expression
        assert engine.complexity(answer, mode='permissive') <= \
            engine.complexity(expression, mode='permissive'), expression


# ---------------------------------------------------------------- fixed in the fix round

@pytest.mark.parametrize('expression, answer', [
    ('x1*(sin(np.pi)/sin(np.pi))', 'x1'),
    ('2*x1 + x1*(sin(np.pi)/sin(np.pi))', '3*x1'),
    ('x1*(floor(tanh(100))/floor(tanh(100)))', 'x1'),
])
def test_a_fully_numeric_factor_keeps_its_strict_value_inside_a_product(
        engine, expression, answer) -> None:
    # canon-1 (0 at 3a6ed3a): a product's fully numeric members are one part, read whole
    assert engine.simplify('sin(np.pi)/sin(np.pi)', mode='strict') == '1'
    assert engine.simplify('floor(tanh(100))/floor(tanh(100))', mode='strict') == '1'
    assert engine.simplify(expression, mode='strict') == answer


@pytest.mark.parametrize('expression', ['1/(x1*sin(np.pi))', 'x2/(x1*sin(np.pi)*x3)',
                                        'x1*tan(asin(1))*sin(np.pi)'])
def test_a_product_keeps_float64s_kind_of_its_fully_numeric_part(engine, expression) -> None:
    # canon-1b (inf/x1 at 3a6ed3a): the reciprocal of a product reads the reciprocal of its fully
    # numeric part, 1/sin(np.pi) = 8.2e15 in float64, no 1/0; and a part float64 reads as 2 is no 0
    answer = engine.simplify(expression, mode='strict')
    assert 'inf' not in answer and answer != '0', answer
    assert_strict_keeps_kinds(engine, expression, answer, grid(6))
    assert engine.simplify(answer, mode='strict') == answer


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_an_infinity_absorbs_its_numeric_factors_in_one_call(engine, mode) -> None:
    # canon-7 (a second call moved it at 3a6ed3a): log(0) and pi are one part of the product
    answer = engine.simplify('x1*log(0)*np.pi', mode=mode)
    assert engine.simplify(answer, mode=mode) == answer


@pytest.mark.parametrize('expression', [
    # a second call moved this one at 3a6ed3a (the signs stream's fuzz, seeds 9101-9108)
    'atan2(((0*(rootn(3, 4)/((5/2) - x1))))^((-2)), (x3*(((1/3)*(x1 - floor(1))) + ((1/3)*x3))))',
    # ... and this one once a product's fully numeric part was read whole, but an atan2
    # argument's was not
    'atan2(x1, ((((-2)*(x2*2.7)) + ((-2)*rootn(3, 2)))*(abs((((5/2))^((2/3)))^(0.5)) + '
    '(-((5/2))^((1/3))))))',
    'atan2(x1, x2*log(0)*np.pi)',
])
def test_an_atan2_arguments_fully_numeric_part_is_read_whole(engine, expression) -> None:
    # canon-1's class: an atan2 argument is rebuilt from its members, its fully numeric part whole
    answer = engine.simplify(expression, mode='strict')
    assert engine.simplify(answer, mode='strict') == answer


@pytest.mark.xfail(strict=True, reason='open (fix round, new issue): a state the walk reaches holds '
                   'log(0), built from log(0*(1.5 + x2) + 0*x1) outside the rule steps and rebuilds, and '
                   '-inf is no cheaper; the next call\'s parse reads log(0) as -inf')
def test_a_part_a_step_builds_fully_numeric_reads_as_the_parse_reads_it(engine) -> None:
    # the signs stream's fuzz (seeds 9101-9108; a second call moved it at 3a6ed3a): the walk
    # builds log(0) from log(0*(1.5 + x2) + 0*x1), which the parse reads as -inf
    expression = '(log(((0*(1.5 + x2)) + (0*x1))) - ((rootn(x2, 2) - rootn(np.pi, (-3))))^((-2)))'
    answer = engine.simplify(expression, mode='strict')
    assert 'log' not in answer and 'inf' in answer, answer
    assert engine.simplify(answer, mode='strict') == answer


# FX-78 L1a: every number the input writes keeps its spelling; a pure number that already spells its
# nearest double keeps its exact value (the shorter double is reopened, coming soon: no fixpoint); a
# landed number never lands again.
@pytest.mark.parametrize('expression, answer', [
    # a sum: exactly 7.233387400889929
    ('x1 + 1.000602477555869 + 6.23278492333406', 'x1 + 7.233387400889929'),
    # a quotient (t81_train 46070's shape): exactly 14.413620268465229
    ('x1*28.827240536930458/2', '14.413620268465229*x1'),
])
def test_a_computed_value_lands_on_the_shorter_float(engine, expression, answer) -> None:
    assert engine.simplify(expression, mode='permissive') == answer
    assert engine.simplify(answer, mode='permissive') == answer


@pytest.mark.parametrize('expression, literal, exact', [
    # a pure sum that spells its nearest double keeps it
    ('x1 + 1.000602477555869 + 6.23278492333406', '7.233387400889929',
     lambda: mpmath.mpf('1.000602477555869') + mpmath.mpf('6.23278492333406')),
    # a pure quotient that spells its nearest double keeps it
    ('x1*28.827240536930458/2', '14.413620268465229', lambda: mpmath.mpf('28.827240536930458') / 2),
    # L1a, a pure fully numeric part the ground evaluator folds
    ('x1 - 5.103636245534446*cos(1)', '2.757506431774477',
     lambda: mpmath.mpf('5.103636245534446') * mpmath.cos(1)),
    # a coefficient that is a quotient by a pure decimal, landed as a decimal (L2's reciprocal
    # placement is reopened, coming soon: no fixpoint without a written-divisor clause)
    ('x1/(4*3.1415926535897*8.854e-12)', '8987742437.988483',
     lambda: 1 / (4 * mpmath.mpf('3.1415926535897') * mpmath.mpf('8.854e-12'))),
])
def test_this_rounds_landings_are_made_from_the_exact_source(engine, expression, literal, exact) -> None:
    # every landing choice this round adds is made at the answer from the number's exact pure
    # source, so its literal is one of the two doubles around the input's true value
    answer = engine.simplify(expression, mode='permissive')
    assert literal in answer, answer
    with mpmath.workdps(60):
        value = exact()
        y = float(value)
        around = {y}
        if mpmath.mpf(y) != value:
            around.add(math.nextafter(y, math.inf if value > mpmath.mpf(y) else -math.inf))
    assert float(literal) in around, (literal, around)
    assert engine.simplify(answer, mode='permissive') == answer


@pytest.mark.parametrize('expression', ['x1 + 6.286223954398879', '6.286223954398879*x1'])
def test_a_written_literal_keeps_its_spelling(engine, expression) -> None:
    # 6.286223954398879 is the shortest spelling of its own double, whose neighbour
    # 6.28622395439888 prints shorter: a written literal is not a computed part
    assert '6.286223954398879' in engine.simplify(expression, mode='permissive')


# canon-1b (owner, 2026-11-28: admit): ruling 24 reads the maximal fully numeric part alone, and a part
# (b) writes as its real value keeps that value where a further operation reads it across a region;
# where the maximal part itself holds the further operation, (a) decides as before
PER_STEP_ZERO_ROWS = [
    ('log(x1*sin(np.pi))', lambda x: -math.inf),
    ('(x1*sin(np.pi))^0.5', lambda x: 0.0),
    ('rootn(x1*sin(np.pi), 2)', lambda x: 0.0),
    ('acosh(x1*sin(np.pi) + 1)', lambda x: 0.0),
    ('floor(x1*sin(np.pi))', lambda x: 0.0),
    ('x1*sin(np.pi)', lambda x: 0.0),
    ('x1 + sin(np.pi)', lambda x: x),
]


def _values(engine, answer, xs):
    f = engine.as_callable(answer, variables=['x1'])
    with np.errstate(all='ignore'):
        v = np.asarray(f(np.asarray(xs, dtype=float)), dtype=float)
    return np.broadcast_to(v, (len(xs),))


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
@pytest.mark.parametrize('expression, real', PER_STEP_ZERO_ROWS)
def test_a_per_step_zero_keeps_its_real_value_across_a_region(engine, mode, expression, real) -> None:
    xs = [-2.0, -0.5, 0.5, 2.0]
    answer = engine.simplify(expression, mode=mode)
    for x, v in zip(xs, _values(engine, answer, xs)):
        assert v == real(x), (expression, mode, answer, x, v)
    assert engine.simplify(answer, mode=mode) == answer


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_a_per_step_zero_under_atan2_keeps_its_sign_in_strict(engine, mode) -> None:
    # atan2 reads the sign of a zero: the real atan2(0, -1) is pi, while float64 reads x1*sin(np.pi)
    # with x1's sign; strict keeps that sign (atan2(0*x1, -1) is -pi for x1 < 0, as the input is in
    # float64), permissive reads the real value
    xs = [-2.0, -0.5, 0.5, 2.0]
    expression = 'atan2(x1*sin(np.pi), -1)'
    answer = engine.simplify(expression, mode=mode)
    got = _values(engine, answer, xs)
    if mode == 'strict':
        assert list(got) == [math.atan2(x * math.sin(math.pi), -1) for x in xs], answer
    else:
        assert list(got) == [math.pi] * len(xs), answer
    assert engine.simplify(answer, mode=mode) == answer


def test_a_maximal_part_holding_the_further_operation_is_read_by_a(engine) -> None:
    # the contrast row: log(sin(np.pi)) is one maximal part, whose real value -inf float64 does not
    # share, so strict keeps float64's -36.63870901270898; permissive reads the real -inf
    strict = engine.simplify('log(sin(np.pi))', mode='strict')
    assert list(_values(engine, strict, [1.0])) == [-36.63870901270898], strict
    assert engine.simplify('log(sin(np.pi))', mode='permissive') == '-inf'


@pytest.mark.parametrize('expression, value', [
    ('log(cos(np.pi/2))^3', -52028.1941997554),
    ('log(tan(0.5*sin(np.pi)/2)) - 2', -40.025003373828866),
])
def test_at_a_real_pole_strict_keeps_float64s_value(engine, expression, value) -> None:
    # ruling 24: where float64's kind of the part differs from the real one only (a) remains, and
    # the part keeps float64's value; at 3a6ed3a (b) compared float64's kinds of the two sides only,
    # and a member with the same real -inf stood for the part (the cube and the -2 dropped)
    answer = engine.simplify(expression, mode='strict')
    assert list(_values(engine, answer, [1.0])) == [value], answer
    assert engine.simplify(answer, mode='strict') == answer


def test_the_judges_ground_check_reads_the_real_kind_too() -> None:
    # one definition: the judge's and verify-mine's ground check refuse the pole's member, and a
    # per-step zero with a finite real value is still admitted, in the engine as in the check
    from simplipy import _core
    from simplipy.verify import _contract
    arity = dict(_contract.ARITY)
    pole = _core.ground_rule_verdict('pow log cos / np.pi 2 3'.split(), 'log cos / np.pi 2'.split(), arity)
    assert not (pole[0] or pole[1]), pole
    zero = _core.ground_rule_verdict('sin np.pi'.split(), ['0'], arity)
    assert zero[1], zero


def test_a_per_step_zero_beside_a_variable_is_still_admitted(engine) -> None:
    assert engine.simplify('sin(np.pi)*x1', mode='strict') == '0'


@pytest.mark.parametrize('expression', ['x1^(0/0)', '2^(0/0)', 'x1**(0/0)'])
def test_a_zero_over_zero_exponent_is_no_zero_exponent(engine, expression) -> None:
    # the infix reader read `x**(0/N)` as 1 without asking N: `x1^(0/0)` was 1 in both modes; 0/0
    # is NaN in float64 (pow(x, nan) is NaN but at x = 1) and has no value in the reals (ruling 11)
    xs = [-2.0, 0.5, 1.0, 2.0]
    strict = engine.simplify(expression, mode='strict')
    want = [float(np.power(2.0 if expression.startswith('2') else x, np.nan)) for x in xs]
    got = list(_values(engine, strict, xs))
    assert all((math.isnan(g) and math.isnan(w)) or g == w for g, w in zip(got, want)), (strict, got)
    # permissive: 0/0 has no value; the answer keeps it as NaN, read by float64 as NaN but where
    # IEEE's pow(1, nan) is 1
    permissive = engine.simplify(expression, mode='permissive')
    assert 'nan' in permissive, permissive
    assert all(math.isnan(v) for x, v in zip(xs, _values(engine, permissive, xs)) if x != 1.0), permissive
    for mode, answer in (('strict', strict), ('permissive', permissive)):
        assert engine.simplify(answer, mode=mode) == answer


@pytest.mark.parametrize('expression', ['(-0.0)^3', '(0*(-2))^3'])
def test_a_fully_numeric_odd_power_of_a_negative_zero_folds(engine, expression) -> None:
    # canon-3 (unfolded at 3a6ed3a): pow(-0.0, 3) is priced as the -0 it is, its sign bit kept
    answer = engine.simplify(expression, mode='strict')
    assert answer == '-0.0'
    assert engine.simplify(answer, mode='strict') == answer
    assert engine.complexity(answer, mode='strict') <= engine.complexity(expression, mode='strict')


@pytest.mark.parametrize('expression', ['x1 + 0*tan(asin(1))', 'x1*tan(asin(1))/tan(asin(1))',
                                        'x1 + 0/sin(np.pi)'])
def test_permissive_answer_never_prices_above_a_fully_numeric_input(engine, expression) -> None:
    # canon-2 (dearer at 3a6ed3a): complexity reads a fully numeric part whole, as simplify does
    answer = engine.simplify(expression, mode='permissive')
    assert engine.complexity(answer, mode='permissive') <= engine.complexity(expression, mode='permissive')


# ---------------------------------------------------------------- fixed in the fix round: signs, the printer

# canon-5: a negative half power of a base that is -0 on a region (sums included) is written over
# `rootn`, which reads no zero's sign, never as `1/(sum)^(1/2)`, whose `pow(-0, 0.5)` numpy reads
# as `sqrt(-0) = -0` (so -inf where the input is +inf, on all of (-1, 0)^2); and numpy's square
# root spelled `pow(sum, 0.5)` stays the call it is (-0 there).
@pytest.mark.parametrize('expression', ['(ceil(x1) + ceil(x2))^(-1/2)', 'rootn(ceil(x1) + ceil(x2), -2)',
                                        'rootn(0*x1 + 0*x2, -2)', '1/rootn(ceil(x1) + ceil(x2), 2)',
                                        '1/pow(ceil(x1) + ceil(x2), 0.5)', '(-ceil(x1) - ceil(x2))^(-1/2)',
                                        'x3*sin(ceil(x1) + ceil(x2))^(-1/2)'])
def test_a_negative_half_power_keeps_the_sign_of_its_pole_on_a_region(engine, expression) -> None:
    points = np.array([[-0.5, -0.5, 0.5], [-0.25, -0.75, 0.5], [-0.9, -0.1, 0.5], [0.5, -0.5, 0.5]])
    answer = engine.simplify(expression, mode='strict')
    assert np.array_equal(values(engine, expression, points), values(engine, answer, points),
                          equal_nan=True), answer
    assert engine.simplify(answer, mode='strict') == answer


# canon-6: a power of the written negative zero is bracketed in both infix printers, as a power of
# any negative literal is.
@pytest.mark.parametrize('expression', ['(0*(-2))^x2', 'rootn((0*(-np.pi))^(0*x3), 2)', '(-0.0)^(x2 + 1)',
                                        'x1*(0*(-2))^x2', '1/(0*(-2))^x2'])
def test_an_infix_answer_reads_back_to_its_own_value(engine, expression) -> None:
    points = grid(4, 16)
    answer = engine.simplify(expression, mode='strict')
    tokens = engine.simplify(engine.to_prefix(expression), mode='strict')
    assert engine.simplify(answer, mode='strict') == answer
    assert engine.simplify(engine.to_prefix(answer), mode='strict') == list(tokens)
    vi, vo = values(engine, expression, points), values(engine, answer, points)
    assert np.array_equal(kinds(vi), kinds(vo))
    shown = engine.prettify(answer)
    assert np.array_equal(kinds(values(engine, shown, points)), kinds(vo)), shown


# canon-7, OOA-1: an infinity absorbs the positive numbers pi and e beside it as it absorbs a
# literal coefficient, however the product is built.
@pytest.mark.parametrize('mode', ['strict', 'permissive'])
@pytest.mark.parametrize('expression', ['x1*log(0)*np.pi', 'x1*(-inf)*np.pi', 'x1*log(0)*np.e',
                                        'np.e/(x1*0)', 'np.pi*x1*log(0)'])
def test_an_infinity_absorbs_pi_and_e_beside_it_in_one_call(engine, mode, expression) -> None:
    answer = engine.simplify(expression, mode=mode)
    assert engine.simplify(answer, mode=mode) == answer
    assert 'pi' not in answer and 'e*' not in answer, answer


# canon-8, S-3: a negated sum whose zero the place reads (inside max, beside a sibling) is printed
# as the negation it is, `-(a + b)`, never as the flipped sum `-a - b`, which reads back as another
# state, one sign dearer.
@pytest.mark.parametrize('expression', ['max(x1, -(min(x1, -0.5) + 1))', 'max(x1, -(max(x1, x2)*tanh(3) + x2))',
                                        'max(x1, -(max(x1, x2)*sin(3) + x2))'])
def test_a_negated_sum_inside_a_lattice_head_never_prices_above_its_input(engine, expression) -> None:
    for spelled in (expression, engine.to_prefix(expression)):
        answer = engine.simplify(spelled, mode='strict')
        assert engine.complexity(answer, mode='strict') <= engine.complexity(expression, mode='strict')
        assert engine.simplify(answer, mode='strict') == answer


# canon-4: a negative fractional power of a zero product is the reciprocal of the positive power,
# the route its print re-reads by, in one call.
@pytest.mark.parametrize('expression', ['(0*acosh(x1))^(-1/2)', '(0*x3)^(-3/2)', '(0*acosh(x1))^(-1/4)',
                                        '(0*log(x1))^(-1/3)', '1/rootn(0*acosh(x1), 2)'])
def test_a_negative_power_of_a_zero_product_is_a_fixpoint(engine, expression) -> None:
    answer = engine.simplify(expression, mode='strict')
    assert engine.simplify(answer, mode='strict') == answer
    assert engine.complexity(answer, mode='strict') <= engine.complexity(expression, mode='strict')
    points = grid(7, 32)
    assert np.array_equal(kinds(values(engine, expression, points)), kinds(values(engine, answer, points)))


# canon-9: an odd root's powers fold among themselves before they merge with the radicand's
# (FX-72), a class whose members merged into a base outside it is not undone by the opposite-sums
# decision, and a negative power of an even root composes as its print re-reads.
@pytest.mark.parametrize('expression', [
    'rootn(x2, 3)/(x2^(3/4)*rootn(x2, 3)^2*floor(log(x2)))',
    '(min(sin(x1^1.5*rootn(x1, 3)), acosh(x1))^(-1/2))^(1/4)',
    'rootn(x2, 3)*x2^(-3/4)*rootn(x2, 3)^(-2)',
    'x2^(-3/4)*(rootn(x2, 3)*rootn(x2, 3)^(-2))',
])
def test_a_root_merges_with_its_radicands_powers_in_one_call(engine, expression) -> None:
    answer = engine.simplify(expression, mode='strict')
    assert engine.simplify(answer, mode='strict') == answer
    assert 'rootn(x2' not in answer, answer


# canon-10: a factoring the search proposes is compared as its print reads back, so permissive
# multiplies a factor out over a sum that holds it (ruling 38, R1) in one call, as strict does.
@pytest.mark.parametrize('expression', ['(x1*x2)*((5/2 - x1)^2 + (x1/x2 + x1))',
                                        '(x1*x2)*((x1 - 1)^2 + x1/x2 + x1)'])
def test_permissive_multiplies_out_in_one_call(engine, expression) -> None:
    answer = engine.simplify(expression, mode='permissive')
    assert engine.simplify(answer, mode='permissive') == answer
    assert answer == engine.simplify(expression, mode='strict')


# The fresh 300k fuzz (the generator above, seeds 9101-9108), after the classes above closed: a power whose
# exponent folds to the written negative zero is 1 in that call (float64's `pow(x, -0)` is 1), and a state
# the search builds is answered as its print reads back (a distributed zero's term sign).
@pytest.mark.parametrize('expression, answer', [
    ('x3^(0*(-2))', '1'), ('(x1*x3)^(0*(-2))', '1'), ('x2^(-log(1))', '1'),
    ('cosh(0*(2*x1 - log(x3)))', None),
])
def test_the_fuzz_classes_are_fixpoints_in_one_call(engine, expression, answer) -> None:
    got = engine.simplify(expression, mode='strict')
    assert engine.simplify(got, mode='strict') == got
    if answer is not None:
        assert got == answer
    assert engine.complexity(got, mode='strict') <= engine.complexity(expression, mode='strict')
