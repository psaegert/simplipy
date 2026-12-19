"""A negative literal past float64's range stays as written in `strict`, as the positive one does.

`strict` holds a literal with no normal double (`1e-400`, which float64 reads as 0; `1e400`, read
as inf) as the leaf it is written as, since such a value has no faithful float. A negative one is
that leaf with its sign as structure, -1 times the unsigned leaf, and stays as written for the same
reason, from an infix string as from a token list.
"""
import os

import numpy as np
import pytest
import yaml

from simplipy import SimpliPyEngine

VOCAB32 = os.path.join(os.path.dirname(__file__), 'fixtures', 'vocab32', 'config.yaml')
MODES = ('strict', 'permissive')


@pytest.fixture(scope='module')
def bare() -> SimpliPyEngine:
    """The vocab32 operators with an empty rule set per mode: the core alone."""
    with open(VOCAB32) as f:
        ops = yaml.safe_load(f)['operators']
    return SimpliPyEngine(operators=ops, rules=[], rules_permissive=[])


def _same_answer(engine: SimpliPyEngine, infix: str, prefix: list[str], mode: str) -> str:
    """The answer to the string `infix`, after checking that the string reads as a token list
    `simplify` answers as it answers `prefix`."""
    tokens = engine.simplify(engine.read_infix(infix), mode=mode)
    assert tokens == engine.simplify(prefix, mode=mode), (infix, prefix, mode)
    answer = engine.simplify(infix, mode=mode)
    assert engine.simplify(answer, mode=mode) == answer, (infix, mode)
    return answer


@pytest.mark.parametrize('infix, prefixes, strict', [
    # 0.15.2: '-0.0' in strict (the negation folded to float64's double, the leaf did not)
    ('-1e-400', (['-1e-400'], ['neg', '1e-400'], ['*', '-1', '1e-400']), '-1e-400'),
    ('-1e-330', (['-1e-330'], ['neg', '1e-330']), '-1e-330'),
    # 0.15.2: 'x0' in strict
    ('x0 - 1e-400', (['-', 'x0', '1e-400'], ['+', 'x0', '-1e-400']), 'x0 - 1e-400'),
    # 0.15.2: 'max(-0.0, x0)' in strict
    ('max(x0, -1e-400)', (['max', 'x0', '-1e-400'],), 'max(x0, -1e-400)'),
    # 0.15.2: '-inf' in strict: an overflowing literal stays as written for the same reason
    ('-1e400', (['-1e400'], ['neg', '1e400']), '-1e400'),
    ('x0 - 1e309', (['-', 'x0', '1e309'], ['+', 'x0', '-1e309']), 'x0 - 1e309'),
])
def test_a_negative_literal_past_the_doubles_stays_as_written(bare, infix, prefixes, strict) -> None:
    """A literal with no normal double has no faithful float, so `strict` keeps it as written,
    the negative one as the positive one: `-1e-400` as `1e-400`. `permissive` kept both already."""
    for prefix in prefixes:
        assert _same_answer(bare, infix, prefix, 'strict') == strict
        assert _same_answer(bare, infix, prefix, 'permissive') == strict


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('infix, answer', [
    ('1e-400', '1e-400'), ('1e-330', '1e-330'), ('x0 + 1e-400', '1e-400 + x0'),
    ('1e400', '1e400'), ('x0 + 1e309', '1e309 + x0'),
])
def test_the_positive_literal_stays_as_written_as_it_did(bare, mode, infix, answer) -> None:
    """The contrast the negative literal now follows, unchanged from 0.15.2."""
    assert bare.simplify(infix, mode=mode) == answer


@pytest.mark.parametrize('infix, strict', [
    ('2*(-1e-400)', '-0.0'),
    ('sin(-1e-400)', '-0.0'),
    ('1/(-1e-400)', '-inf'),
    ('-1e-400 - 1e-400', '-0.0'),
    ('-1e309*2', '-inf'),
])
def test_an_operation_on_it_is_still_float64s(bare, infix, strict) -> None:
    """Only the literal stays: a product, a function or a sum of it is a part float64 computes,
    and `strict` writes that part's double, as in 0.15.2."""
    assert bare.simplify(infix, mode='strict') == strict


def test_the_kept_literal_keeps_float64s_value(bare) -> None:
    """The kept leaf evaluates as float64 reads it, -0.0 and -inf, so the answer's value is the
    input's."""
    for tokens, want in ((['neg', '1e-400'], -0.0), (['neg', '1e400'], -np.inf)):
        answer = bare.simplify(tokens, mode='strict')
        got = float(np.asarray(bare.as_callable(answer, variables=['x0'])(np.array([1.0]))).ravel()[0])
        assert got == want and np.signbit(got) == np.signbit(want), (tokens, answer, got)


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('tokens', [['neg', '1e-400'], ['neg', '1e400'], ['-', 'x0', '1e-400'],
                                    ['max', 'x0', 'neg', '1e-400']])
def test_the_answers_are_fixed_points(bare, mode, tokens) -> None:
    answer = bare.simplify(tokens, mode=mode)
    assert bare.simplify(answer, mode=mode) == answer
    assert bare.complexity(answer, mode=mode) <= bare.complexity(tokens, mode=mode)


Q313 = '1' + '0' * 313  # 10^313, read by float64 as inf
Q310 = '1' + '0' * 310


@pytest.mark.parametrize('tokens, strict', [
    # float64 reads the denominator as inf and computes 0; the part is 1.37085999584293e-299
    (['/', '137085999584293', Q313], ['1.37085999584293e-299']),
    # the product underflows to 0 before the third factor; the part is 1e-100
    (['*', '*', '1e-200', '1e-200', '1e300'], ['1e-100']),
    # the part's double, 3e-310, is below the normal doubles: no faithful float, as written
    (['/', '3', Q310], ['/', '3', Q310]),
    (['/', 'x0', Q313], ['/', 'x0', Q313]),
])
def test_a_finite_value_reached_through_a_range_event_is_the_parts(bare, tokens, strict) -> None:
    """A part whose float64 evaluation overflows or underflows on the way and comes back finite
    is written as its value's double, not float64's: `strict` folded `137085999584293/10^313` to
    0, the quotient of the numerator by an infinite denominator, while the part's double is
    1.37085999584293e-299. Where the value's double is no normal one, the part stays as written.
    `permissive` keeps the exact value, as it did."""
    answer = bare.simplify(tokens, mode='strict')
    assert answer == strict
    assert bare.simplify(answer, mode='strict') == answer
    assert bare.complexity(answer, mode='strict') <= bare.complexity(tokens, mode='strict')


@pytest.mark.parametrize('tokens, strict', [
    # float64's value is the double of the part's value, as in 0.16.2: 1e-400, exp(-1000) and
    # -2e-400 are 0, 0 and -0.0 as doubles; 1/(-1e-400) is -inf and 10^400/10^399 is 10
    (['/', '1', '1e400'], ['0']),
    (['exp', '-1000'], ['0']),
    (['*', '2', '-1e-400'], ['-0.0']),
    (['/', '1', '-1e-400'], ['float("-inf")']),
    (['/', '1' + '0' * 400, '1' + '0' * 399], ['10']),
])
def test_float64s_value_stands_where_it_is_the_parts_double(bare, tokens, strict) -> None:
    assert bare.simplify(tokens, mode='strict') == strict


@pytest.mark.parametrize('tokens', [
    ['ceil', 'pow', '0.5', '-1e-300'],                 # no range event
    ['ceil', 'pow', '0.5', '-1e-308'],                 # a subnormal literal
    ['ceil', 'pow', '0.5', '*', '1e-200', '-1e-110'],  # a subnormal result on the way
])
def test_a_subnormal_loses_no_value_so_float64s_rounding_stands(bare, tokens) -> None:
    """Gradual underflow keeps a value: float64 reads 0.5^-1e-308 as 1.0 by its rounding, as it
    reads 0.5^-1e-300, so strict's answer is float64's ceiling, 1, where the reals' is 2."""
    assert bare.simplify(tokens, mode='strict') == ['1']
    assert bare.simplify(tokens, mode='permissive') == ['2']
