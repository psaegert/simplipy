"""The float64 that permissive includes reads a division by an exact zero as no value.

Permissive includes float64 as it reads numbers: with one zero, and with a division by an exact
zero (a divisor, `inv`, the base of `pow` or `rootn` at a negative exponent) as no value, as in its
own values. A rule strict holds only because float64 gives such a division a signed infinity is of
the tier `strict`: strict serves it, permissive does not inherit it. The nine rules of the length-4
strict file this makes tier `strict`, and the composition that gave a wrong permissive answer, are
pinned here."""
import os

import pytest
import yaml

from simplipy import SimpliPyEngine, _core
from simplipy.verify import _contract, licensed, verify_rule

REPO = os.path.join(os.path.dirname(__file__), '..')

#: The nine rules (h1b 176-180, 2208, 2211, 4026, 4481 of the judge's final re-judge), each with
#: the point where float64 agrees through a division by an exact zero and permissive reads none.
NINE = [
    ('* -0.1 log ?0', 'log rootn ?0 (-10)'),
    ('/ neg log ?0 2', 'log rootn ?0 (-2)'),
    ('/ neg log ?0 4', 'log rootn ?0 (-4)'),
    ('/ neg log ?0 6', 'log rootn ?0 (-6)'),
    ('/ neg log ?0 8', 'log rootn ?0 (-8)'),
    ('exp * float("-inf") ?0', 'pow 0 ?0'),
    ('exp / float("-inf") ?0', 'pow 0 inv ?0'),
    ('pow float("inf") neg _0', 'pow 0 _0'),
    ('atan pow float("inf") _0', 'atan2 1 pow 0 _0'),
]


@pytest.fixture(scope='module')
def vocab():
    """A rule-less engine over the vocab32 vocabulary."""
    config = os.path.join(REPO, 'tests', 'fixtures', 'vocab32', 'config.yaml')
    return yaml.safe_load(open(config))['operators']


@pytest.mark.parametrize('lhs, rhs', NINE + [
    # float64's 1/tanh(0) is inf, so both sides are 0 at x0 = 0; read as no value, the right side
    # has none where the left side is 0
    ('* 2 / tanh ?0 + 1 pow tanh ?0 2', '/ 2 + tanh ?0 inv tanh ?0'),
])
def test_a_rule_resting_on_a_division_by_zero_is_strict_alone(vocab, lhs, rhs) -> None:
    d = verify_rule(lhs.split(), rhs.split())
    assert d['realised'] is True and d['division_refused'] is True, d
    assert d['permissive'] is not True and d['permissive_own'] is not True, d
    assert d['tier'] == 'strict', d
    assert _contract.judged_reading(d, 'permissive') is not True
    engine = SimpliPyEngine(operators=vocab, rules=[])
    assert licensed(lhs.split(), rhs.split(), 'strict', engine, detail=d)['holds']
    assert not licensed(lhs.split(), rhs.split(), 'permissive', engine, detail=d)['licensed']


def test_the_bar_names_the_point() -> None:
    """The core's reading at the bar's probes and magnitude ladder (`_core.division_bar`), which
    the permissive mint's float64 route reads too: the first point where it refuses."""
    arity = dict(_contract.ARITY)
    first = _core.division_bar('* -0.1 log x0'.split(), 'log rootn x0 (-10)'.split(), ['x0'], '?',
                               arity, ladder=True)
    assert first == [0.0]
    first = _core.division_bar('exp / float("-inf") x0'.split(), 'pow 0 inv x0'.split(), ['x0'],
                               '?', arity, ladder=True)
    assert first is not None and first[0] < 0
    # only the left side divides: it has no value so read, and nothing is owed (an extension)
    assert _core.division_bar('inv * 0 x0'.split(), '/ float("inf") x0'.split(), ['x0'], '?',
                              arity, ladder=True) is None


@pytest.mark.parametrize('lhs, rhs, tier', [
    # only the left side divides by an exact zero: permissive's own criterion holds it as an extension
    ('inv * 0 ?0', '/ float("inf") ?0', 'core'),
    # permissive's own extensions resting on a division by zero having no value stay
    ('pow 0 inv ?0', '0', 'permissive'),
    ('pow 0 log ?0', 'floor inv ?0', 'permissive'),
])
def test_the_other_side_of_the_ruling(lhs, rhs, tier) -> None:
    d = verify_rule(lhs.split(), rhs.split())
    assert d['tier'] == tier, d


def test_the_composition_no_longer_reaches_a_wrong_value(vocab) -> None:
    """`exp(-inf/x1)` is +inf for x1 < 0. Held through float64, `exp(-inf/x) -> 0^(1/x)` and then
    permissive's own extension `0^(1/x) -> 0` gave `0`. The first rule is strict's alone now, so a
    permissive set built from the rules the mode licenses keeps the input; strict, whose float64
    reads 0^(-1) as +inf, still takes the rule."""
    first, second = ('exp / float("-inf") ?0', 'pow 0 inv ?0'), ('pow 0 inv ?0', '0')
    engine = SimpliPyEngine(operators=vocab, rules=[])
    assert licensed(*map(str.split, first), 'strict', engine)['holds']
    assert not licensed(*map(str.split, first), 'permissive', engine)['holds']
    assert verify_rule(*map(str.split, second))['tier'] == 'permissive'
    # the set the inclusion used to allow composes the two readings into a wrong value
    both = SimpliPyEngine(operators=vocab, rules=[list(map(str.split, first))],
                          rules_permissive=[list(map(str.split, r)) for r in (first, second)])
    assert str(both.simplify('exp(-inf/x1)', mode='permissive')) == '0'
    # the set the mode licenses keeps the input; strict still takes the rule
    served = SimpliPyEngine(operators=vocab, rules=[list(map(str.split, first))],
                            rules_permissive=[list(map(str.split, second))])
    assert str(served.simplify('exp(-inf/x1)', mode='permissive')) != '0'
    assert str(served.simplify('exp(-inf/x1)', mode='strict')) == '0^(1/x1)'


def test_the_dominance_check_exempts_a_strict_step(vocab) -> None:
    """The dominance check (permissive's answer no dearer than strict's) exempts a row whose strict
    answer rests on a step of the tier `strict`: such a row is not compared. Strict writes
    `-log(x1)/2` as `log(1/x1^(1/2))` (+inf on both sides at x1 = 0 in float64, where 0^(-1/2) has
    no value in permissive); permissive, which does not inherit the rule, keeps the input."""
    from simplipy.mining import _strict_answer_rests_on_a_strict_step, assert_permissive_dominates
    rule = [s.split() for s in ('/ neg log ?0 2', 'log rootn ?0 (-2)')]
    engine = SimpliPyEngine(operators=vocab, rules=[rule], rules_permissive=[])
    expr = '/ neg log x1 2'.split()
    assert engine.simplify(expr, mode='strict') != engine.simplify(expr, mode='permissive')
    assert _strict_answer_rests_on_a_strict_step(engine, expr)
    assert assert_permissive_dominates(engine, [expr]) == []
