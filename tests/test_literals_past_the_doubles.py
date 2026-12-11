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
