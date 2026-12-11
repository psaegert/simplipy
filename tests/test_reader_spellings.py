"""The infix reader and the token list read one expression alike.

An infix string and the prefix list of the same expression give the same answer, in both modes:
the short placeholder `<c>` is a token of the infix reader as it is a leaf of a token list, and
the infix negation of the integer zero is the negation `['neg', '0']`, float64's -0 in `strict`.
"""
import os

import pytest
import yaml

from simplipy import SimpliPyEngine
from simplipy.normalization import to_expression, to_skeleton

VOCAB32 = os.path.join(os.path.dirname(__file__), 'fixtures', 'vocab32', 'config.yaml')
MODES = ('strict', 'permissive')


@pytest.fixture(scope='module')
def bare() -> SimpliPyEngine:
    """The vocab32 operators with an empty rule set per mode: the reader and the core alone."""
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


# ------------------------------------------------------------------------------------------
# `<c>`, the short placeholder, in an infix string.
# ------------------------------------------------------------------------------------------
def test_the_infix_reader_reads_the_short_placeholder_as_a_token_list_holds_it(bare) -> None:
    """`<c>` is one token, kept as written. 0.15.2 refused it: "the infix reader has no token for
    the character '<' at position 4 of "x0*(<c> - <c>)"", while the token list
    `['*', 'x0', '-', '<c>', '<c>']` was read."""
    assert bare.read_infix('x0*(<c> - <c>)') == ['*', 'x0', '-', '<c>', '<c>']
    assert bare.read_infix('<c>*sin(x0) + <c>') == ['+', '*', '<c>', 'sin', 'x0', '<c>']
    # wherever `<constant>` stands, `<c>` reads as it does
    for text in ('2*<c>', '(x0)<c>', '-<c>', '<c>^2', 'pow(x0, <c>)', '<c>/(x0 + <c>)'):
        long = [t.replace('<c>', '<constant>') for t in bare.read_infix(text)]
        assert long == bare.read_infix(text.replace('<c>', '<constant>')), text


def test_each_placeholder_is_a_constant_of_its_own_in_every_form(bare) -> None:
    """`x0*(<c> - <c>)` is a constant times `x0`, as `x0*(<constant> - <constant>)` is, from the
    infix string as from the prefix list. 0.15.2 gave `['*', '<constant>', 'x0']` for the list
    and raised the reader's ValueError for the string."""
    spelled = 'x0*(<constant> - <constant>)'
    for read in (to_expression, to_skeleton):
        assert read('x0*(<c> - <c>)', bare) == read(spelled, bare) == '<constant> * x0'
        assert read(['*', 'x0', '-', '<c>', '<c>'], bare) == ['*', '<constant>', 'x0']
        assert read('<c>', bare) == '<constant>'
        assert read('sin(<c>)*x0', bare) == read('sin(<constant>)*x0', bare)


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('infix, prefix', [
    ('x0*(<c> - <c>)', ['*', 'x0', '-', '<c>', '<c>']),
    ('<c>', ['<c>']),
    ('sin(<c>)', ['sin', '<c>']),
    ('<c>*x0 + <c>', ['+', '*', '<c>', 'x0', '<c>']),
])
def test_simplify_answers_the_infix_placeholder_as_the_token_list(bare, mode, infix, prefix) -> None:
    """`simplify` reads `<c>` from a string as it reads it from a token list. 0.15.2 raised the
    reader's ValueError for the string and answered the list."""
    _same_answer(bare, infix, prefix, mode)


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('short', [
    'x0*(<c> - <c>)', '<c>', 'sin(<c>)', '<c>*x0 + <c>', '<c>/(x0 + <c>)',
    ['*', 'x0', '-', '<c>', '<c>'], ['+', '*', '<c>', 'x0', '<c>'],
])
def test_the_short_placeholder_is_the_placeholder_in_answers_and_prices(bare, mode, short) -> None:
    """`<c>` and `<constant>` spell one fitted constant: `simplify`, `complexity` and
    `written_complexity` give the same answer and price for both. 0.15.2 read `<c>` in a token
    list as a symbol of its own, so `['*', 'x0', '-', '<c>', '<c>']` was `['0']` while
    `['*', 'x0', '-', '<constant>', '<constant>']` is a constant times `x0`."""
    def long(e):
        return e.replace('<c>', '<constant>') if isinstance(e, str) else [
            '<constant>' if t == '<c>' else t for t in e]
    assert bare.simplify(short, mode=mode) == bare.simplify(long(short), mode=mode)
    assert bare.complexity(short, mode=mode) == bare.complexity(long(short), mode=mode)
    assert bare.written_complexity(short) == bare.written_complexity(long(short))
    assert bare.simplify(['*', 'x0', '-', '<c>', '<c>'], mode=mode) != ['0']
    # the conversions are notation and keep the spelling as written
    written = short if isinstance(short, str) else bare.to_infix(short)
    assert bare.to_prefix(written).count('<c>') == written.count('<c>') > 0


def test_a_lone_angle_bracket_is_still_refused(bare) -> None:
    """Only the two placeholder spellings and `<constant_NAME>` open with `<`."""
    for text in ('<x0', 'x0 < 1', '<cc>', '<c'):
        with pytest.raises(ValueError, match='no token for'):
            bare.read_infix(text)


# ------------------------------------------------------------------------------------------
# `-(0)` and `-0` in an infix string.
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize('infix', ['-(0)', '-0', '- 0', 'neg(0)'])
def test_the_infix_negation_of_the_integer_zero_is_the_negation(bare, infix) -> None:
    """The reader writes `neg 0`, as the token list `['neg', '0']` is: an integer has one zero,
    so the integer literal `-0` (the token) is +0 and is no spelling of the negation. 0.15.2
    folded the negation into that literal: `-(0)` read as `['-0']`."""
    assert bare.read_infix(infix) == ['neg', '0']
    assert bare.to_prefix(infix) == ['neg', '0']


@pytest.mark.parametrize('infix, prefix, strict, permissive', [
    # 0.15.2: '0' in strict for each of the first three
    ('-(0)', ['neg', '0'], '-0.0', '0'),
    ('-0', ['neg', '0'], '-0.0', '0'),
    ('-(0)/2', ['/', 'neg', '0', '2'], '-0.0', '0'),
    # 0.15.2: 'inf' in strict
    ('1/(-(0))', ['/', '1', 'neg', '0'], '-inf', 'nan'),
    ('1/(-0)', ['/', '1', 'neg', '0'], '-inf', 'nan'),
    # unchanged: a float spelling keeps its zero's sign, as it did
    ('-(0.0)', ['neg', '0.0'], '-0.0', '0'),
    ('-0.0', ['-0.0'], '-0.0', '0'),
    ('-(-(0))', ['neg', 'neg', '0'], '0', '0'),
    ('x0 + -(0)', ['+', 'x0', 'neg', '0'], 'x0', 'x0'),
    ('2^-0', ['pow', '2', 'neg', '0'], '1', '1'),
])
def test_strict_answers_the_infix_negative_zero_as_the_token_list(bare, infix, prefix, strict,
                                                                  permissive) -> None:
    """`strict` follows float64, where `-(0)` is -0.0, as `['neg', '0']` is; `permissive` has one
    zero and answers 0 for both, as it did."""
    assert _same_answer(bare, infix, prefix, 'strict') == strict
    assert _same_answer(bare, infix, prefix, 'permissive') == permissive


@pytest.mark.parametrize('tokens, infix', [
    # 0.15.2 rendered the first four with the sign: `-0`, `1/-0`, `-00`, `x0 + -0`
    (['-0'], '0'), (['inv', '-0'], '1/0'), (['-00'], '00'), (['+', 'x0', '-0'], 'x0 + 0'),
    # unchanged
    (['inv', '-0.0'], '1/-0.0'), (['inv', 'neg', '0'], '1/(-0)'), (['-5'], '-5'),
    (['inv', '-1e-400'], '1/-1e-400'),
])
def test_a_rendered_zero_reads_back_with_its_sign(bare, tokens, infix) -> None:
    """The infix text `-0` is the negation of 0, so the integer token `-0`, which is the integer
    0, renders as the `0` it is, and every rendering reads back as its token list's value in
    `strict`. 0.15.2 rendered `['inv', '-0']` (`inf` in `strict`) as `1/-0`, which reads as
    `-inf` once the reader reads `-0` as the negation."""
    assert bare.prefix_to_infix(tokens) == infix
    assert bare.simplify(bare.read_infix(infix), mode='strict') == bare.simplify(tokens, mode='strict')


def test_the_integer_token_minus_zero_stays_the_integer_zero(bare) -> None:
    """The token `-0` in a list is the integer 0 in both modes, as in 0.15.2; `convert_expression`
    does not write `neg 0` as that token, and still folds every other negated numeral."""
    for mode in MODES:
        assert bare.simplify(['-0'], mode=mode) == ['0']
    assert bare.convert_expression(['neg', '0']) == ['neg', '0']
    assert bare.convert_expression(['neg', '00']) == ['neg', '00']
    assert bare.convert_expression(['neg', '0.0']) == ['-0.0']
    assert bare.convert_expression(['neg', '-0.0']) == ['0.0']
    assert bare.convert_expression(['neg', '5']) == ['-5']
    assert bare.convert_expression(['neg', '-5']) == ['5']
    assert bare.convert_expression(['neg', '1e-400']) == ['-1e-400']
