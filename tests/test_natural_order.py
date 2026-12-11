"""Names take the natural order in a canonical answer: a run of digits compares as its number.

The operands of a sum, a product, `max` and `min` stand in one canonical order. Variables in it
are ordered by their index, `x2` before `x10`, in both modes and every token form. Before 0.16
names compared byte by byte, so `x10` came before `x2`: `x2 + x10` was answered `x10 + x2`.
"""
import os

import pytest
import yaml

from simplipy import SimpliPyEngine

VOCAB32 = os.path.join(os.path.dirname(__file__), 'fixtures', 'vocab32', 'config.yaml')
MODES = ('strict', 'permissive')


@pytest.fixture(scope='module')
def bare() -> SimpliPyEngine:
    """The vocab32 operators with an empty rule set per mode: the core's order alone."""
    with open(VOCAB32) as f:
        ops = yaml.safe_load(f)['operators']
    return SimpliPyEngine(operators=ops, rules=[], rules_permissive=[])


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('written, answer', [
    ('x10 + x2', 'x2 + x10'),
    ('x2 + x10', 'x2 + x10'),
    ('x10 + x9', 'x9 + x10'),
    ('x12 + x3', 'x3 + x12'),
    ('x10 + x2 + x1', 'x1 + x2 + x10'),
    ('x20 + x11 + x3 + x0', 'x0 + x3 + x11 + x20'),
    ('x1 + x2', 'x1 + x2'),
])
def test_variables_take_their_index_order_in_a_sum(bare, mode, written, answer) -> None:
    assert bare.simplify(written, mode=mode) == answer


@pytest.mark.parametrize('mode', MODES)
def test_every_bag_and_token_form_takes_the_index_order(bare, mode) -> None:
    assert bare.simplify(['*', 'x10', 'x3'], mode=mode) == ['*', 'x3', 'x10']
    assert bare.simplify(['max', 'x10', 'x2'], mode=mode) == ['max', 'x2', 'x10']
    assert bare.simplify(['min', 'x2', 'x10'], mode=mode) == ['min', 'x2', 'x10']
    assert bare.simplify(['<add>', 'x10', 'x2', '</add>'], mode=mode) == ['<add>', 'x2', 'x10', '</add>']


@pytest.mark.parametrize('mode', MODES)
def test_the_order_is_one_answer_for_every_written_order(bare, mode) -> None:
    """Each permutation of the operands gives the one answer: the order is canonical."""
    import itertools
    names = ['x1', 'x2', 'x10', 'x11', 'x20']
    answers = {bare.simplify(' + '.join(p), mode=mode) for p in itertools.permutations(names)}
    assert answers == {'x1 + x2 + x10 + x11 + x20'}
