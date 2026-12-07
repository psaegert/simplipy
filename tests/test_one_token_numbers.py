"""Every number is ONE token, in both token forms.

In the engine every literal is one exact rational, and the measure prices the value by one
codeword (the argmin of the fraction, decimal and reciprocal codewords). Both token forms write
each number as ONE token spelling that codeword -- an integer, a decimal, a fraction ``p/q`` or
the reciprocal codeword ``1/c`` of a terminating decimal ``c`` -- so every reader of literal
positions (``masking.literal_sites``, ``mask_fittable``, a refiner that fits one parameter per
literal) sees one parameter per number, and the explicit and the tagged answer hold the same
literals. A product's coefficient is one literal: a factor with its sign inside it, or, where its
codeword is a reciprocal (``1/q``, ``1/c``), the divisor ``q`` with the sign as ``neg``; a unit
coefficient writes no literal. The infix text keeps its spelling (``4*x1/9``).

Pinned here, on synthetic expressions:
* each case's explicit and tagged answer, its literal sites, and that it re-reads to itself;
* dialect parity: both answers hold the same literal values;
* the reciprocal token ``1/c`` reads as one exact number, and every evaluator reads it at its
  nearest double, rounded once (never ``1/float(c)``);
* the tagged bag whose one member is its inverse section, ``<mul> <div> x1 </mul>``;
* a partition of numbers the domain keeps apart round-trips member for member.
"""
from fractions import Fraction

import pytest

from simplipy import masking
from simplipy.utils import evaluator_literal, is_numeric_string, literal_float
from conftest import acj_config_path, legacy_from_config

MODES = ('strict', 'permissive')

# (input, explicit answer, tagged answer, literal sites)
CASES = [
    ('4/9*x1', '* 4/9 x1', '<mul> 4/9 x1 </mul>', ['4/9']),
    ('1.5*x1', '* 3/2 x1', '<mul> 3/2 x1 </mul>', ['3/2']),
    ('-0.75*x1', '* -3/4 x1', '<mul> -3/4 x1 </mul>', ['-3/4']),
    ('4*x1/(9*x2)', '/ * 4/9 x1 x2', '<mul> 4/9 x1 <div> x2 </mul>', ['4/9']),
    ('4/(9*x1)', '/ 4/9 x1', '<mul> 4/9 <div> x1 </mul>', ['4/9']),
    ('x1 + 1/3', '+ x1 1/3', '<add> x1 1/3 </add>', ['1/3']),
    ('x1 + 0.2', '+ x1 0.2', '<add> x1 0.2 </add>', ['0.2']),
    ('0.3*x1', '* 0.3 x1', '<mul> 0.3 x1 </mul>', ['0.3']),
    ('x1 + 100/101', '+ x1 1/1.01', '<add> x1 1/1.01 </add>', ['1/1.01']),
    ('x1**(1/3)', 'pow x1 1/3', 'pow x1 1/3', ['1/3']),
    ('x1**(3/2)', 'pow x1 3/2', 'pow x1 3/2', ['3/2']),
    ('x1**(-3/2)', 'inv pow x1 3/2', '<mul> <div> pow x1 3/2 </mul>', ['3/2']),
    ('exp(1/3)', 'exp 1/3', 'exp 1/3', ['1/3']),
    ('x1/6', '/ x1 6', '<mul> x1 <div> 6 </mul>', ['6']),
    ('-x1/6', '/ neg x1 6', 'neg <mul> x1 <div> 6 </mul>', ['6']),
    ('1/(6*x1*x2)', 'inv * 6 * x1 x2', '<mul> <div> 6 x1 x2 </mul>', ['6']),
    ('-1/(6*x1)', 'neg inv * 6 x1', 'neg <mul> <div> 6 x1 </mul>', ['6']),
    ('-x1*x2', 'neg * x1 x2', 'neg <mul> x1 x2 </mul>', []),
    ('1/x1', 'inv x1', '<mul> <div> x1 </mul>', []),
    ('-1/x1', 'neg inv x1', 'neg <mul> <div> x1 </mul>', []),
    ('x1*100/101', '/ x1 1.01', '<mul> x1 <div> 1.01 </mul>', ['1.01']),
    ('(x1+x2)/7', '/ + x1 x2 7', '<mul> <add> x1 x2 </add> <div> 7 </mul>', ['7']),
    # the rule beyond the two tables
    ('x1 - 4/9', '- x1 4/9', '<add> x1 <sub> 4/9 </add>', ['4/9']),
    ('-4/9*x1', '* -4/9 x1', '<mul> -4/9 x1 </mul>', ['-4/9']),
    ('4/9*(x1+x2)', '* 4/9 + x1 x2', '<mul> 4/9 <add> x1 x2 </add> </mul>', ['4/9']),
    ('0.2*x1', '* 0.2 x1', '<mul> 0.2 x1 </mul>', ['0.2']),
    ('-x1/(6*x2)', '/ neg x1 * 6 x2', 'neg <mul> x1 <div> 6 x2 </mul>', ['6']),
    ('100/(101*x2)', 'inv * 1.01 x2', '<mul> <div> 1.01 x2 </mul>', ['1.01']),
    ('-100/(101*x2)', 'neg inv * 1.01 x2', 'neg <mul> <div> 1.01 x2 </mul>', ['1.01']),
    ('-1/(x1+x2)', 'neg inv + x1 x2', 'neg <mul> <div> <add> x1 x2 </add> </mul>', []),
    ('x2 - 1/x1', '- x2 inv x1', '<add> x2 <sub> <mul> <div> x1 </mul> </add>', []),
    ('x2 - x1/6', '- x2 / x1 6', '<add> x2 <sub> <mul> x1 <div> 6 </mul> </add>', ['6']),
    ('x1**(100/101)', 'pow x1 1/1.01', 'pow x1 1/1.01', ['1/1.01']),
    ('4*pi/9', '* 4/9 np.pi', '<mul> 4/9 np.pi </mul>', ['4/9', 'np.pi']),
]
IDS = [c[0] for c in CASES]


@pytest.fixture(scope='module')
def engine():
    return legacy_from_config(acj_config_path())


def _sites(tokens, engine):
    return [v for _, v, _ in masking.literal_sites(list(tokens), engine)]


def _answers(engine, infix, mode):
    written = list(engine.to_prefix(infix))
    explicit = list(engine.simplify(written, mode=mode))
    tagged = list(engine.simplify(list(engine.to_tagged(written)), mode=mode))
    return explicit, tagged


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('infix, explicit, tagged, sites', CASES, ids=IDS)
def test_each_number_is_one_token_in_both_forms(engine, mode, infix, explicit, tagged, sites):
    got_explicit, got_tagged = _answers(engine, infix, mode)
    assert got_explicit == explicit.split()
    assert got_tagged == tagged.split()
    assert _sites(got_explicit, engine) == sites
    assert _sites(got_tagged, engine) == sites
    # each answer re-reads to itself
    assert list(engine.simplify(got_explicit, mode=mode)) == got_explicit
    assert list(engine.simplify(got_tagged, mode=mode)) == got_tagged


@pytest.mark.parametrize('infix', [c[0] for c in CASES], ids=IDS)
def test_both_forms_hold_the_same_literals(engine, infix):
    for mode in MODES:
        explicit, tagged = _answers(engine, infix, mode)
        assert sorted(_sites(explicit, engine)) == sorted(_sites(tagged, engine))


def test_the_infix_text_keeps_its_spelling(engine):
    assert engine.simplify('4/9*x1') == '4*x1/9'
    assert engine.simplify('x1 + 1/3') == 'x1 + 1/3'
    assert engine.simplify('x1 + 100/101') == 'x1 + 1/1.01'
    assert engine.simplify('-1/(6*x1)') == '-1/6/x1'


class TestTheReciprocalToken:
    """`1/c`, `c` a terminating decimal, is ONE numeral: one exact number, read at its nearest
    double."""

    @pytest.mark.parametrize('token', ['1/1.01', '-1/1.04', '1/6.283185307179586', '1/2.5e-3',
                                       '7/1.04'])
    def test_it_is_a_numeral(self, token):
        assert is_numeric_string(token)

    @pytest.mark.parametrize('token', ['1/-1.04', '1/+1.04', '1/0.0', '1/0e3', '0.5/3', '1e2/3',
                                       '1/1.04/2'])
    def test_malformed_spellings_stay_refused(self, token, engine):
        assert not is_numeric_string(token)
        assert not engine.is_valid(['+', 'x1', token])

    def test_it_reads_as_one_exact_number(self, engine):
        for mode in MODES:
            assert list(engine.simplify(['+', 'x1', '1/1.01'], mode=mode)) == ['+', 'x1', '1/1.01']
            assert list(engine.simplify(['+', 'x1', '/', '100', '101'], mode=mode)) == \
                ['+', 'x1', '1/1.01']
            assert list(engine.simplify(['*', '101', '1/1.01'], mode=mode)) == ['100']

    def test_every_evaluator_reads_it_at_its_nearest_double(self, engine):
        # 1/1.04 is a token whose two-rounding quotient is another double than its nearest
        nearest = float(Fraction(100, 104))
        assert 1 / 1.04 != nearest
        assert literal_float('1/1.04') == nearest
        assert literal_float('-1/1.04') == -nearest
        assert evaluator_literal('1/1.04') == repr(nearest)
        assert engine.as_callable(['+', 'x1', '1/1.04'])(0.0) == nearest
        assert engine.as_callable(['*', '1/1.04', 'x1'])(1.0) == nearest
        assert [float(t) for t in engine.evaluate_constants(['*', '1', '1/1.04'])] == [nearest]
        # the two-token quotient `/ 1 1.04` is float64's quotient of the two doubles
        assert engine.as_callable(['+', 'x1', '/', '1', '1.04'])(0.0) == 1 / 1.04

    def test_an_integer_over_an_integer_is_correctly_rounded(self):
        assert literal_float('4/9') == 4 / 9
        assert evaluator_literal('4/9') == '4/9'

    def test_strict_reads_a_lone_quotient_of_literals_as_its_one_token(self, engine):
        # Alone, a quotient of two literals is the one exact number its token denotes, read at
        # its nearest double, which can be the double beside float64's quotient of the two
        # literals: `/ 1 3.7` is the token `1/3.7`, at its price. A product writes the reciprocal
        # 1/c as its divisor, which float64 divides by.
        assert 1 / 3.7 != float(Fraction(10, 37))
        for tokens in (['/', '1', '3.7'], ['inv', '3.7'], ['pow', '3.7', '-1'], ['1/3.7']):
            assert list(engine.simplify(tokens, mode='strict')) == ['1/3.7']
            assert engine.complexity(tokens, mode='strict') == \
                engine.complexity(['1/3.7'], mode='strict')
        assert engine.simplify('x1 + 1/3.7', mode='strict') == 'x1 + 1/3.7'
        c = '32.21378754356854'
        nearest = float(1 / Fraction(c))
        assert 1 / float(c) != nearest
        cases = [
            (['*', 'x1', 'inv', c], ['/', 'x1', c]),
            (['*', 'x1', '/', '1', c], ['/', 'x1', c]),
            # the token's double has a shorter decimal than the token: strict writes it
            (['+', 'x1', 'inv', c], ['+', 'x1', repr(nearest)]),
            (['+', 'x1', '/', '1', c], ['+', 'x1', repr(nearest)]),
            (['+', 'x1', '1/' + c], ['+', 'x1', repr(nearest)]),
            (['+', 'x1', 'inv', '1.01'], ['+', 'x1', '1/1.01']),
        ]
        for tokens, answer in cases:
            got = list(engine.simplify(tokens, mode='strict'))
            assert got == answer, tokens
            assert list(engine.simplify(got, mode='strict')) == got
        assert engine.as_callable(['+', 'x1', '1/' + c], variables=['x1'])(0.0) == nearest

    def test_a_folds_number_alone_is_float64s_double_or_its_exact_value(self, engine):
        # 1/(2*26.67079852507132) is no quotient of two literals: strict folds the part to
        # float64's double or its exact value, the cheaper. The exact value is cheaper; it is one
        # token, read at its nearest double, written as that double's decimal, the cheaper
        # spelling, and the answer reads back as itself.
        c = '53.34159705014264'
        nearest = float(1 / Fraction(c))
        assert 1 / float(c) != nearest
        tokens = ['+', 'x1', 'inv', '*', '2', '26.67079852507132']
        got = list(engine.simplify(tokens, mode='strict'))
        assert got == ['+', 'x1', repr(nearest)]
        assert list(engine.simplify(got, mode='strict')) == got
        assert list(engine.simplify(['inv', '*', '2', '1.85'], mode='strict')) == ['1/3.7']
        # where float64's double is the cheaper, the part is float64's double
        a, b = '2.7167019109484434', '3.1415926535897'
        assert list(engine.simplify(['inv', '*', a, b], mode='strict')) == \
            [repr(1 / (float(a) * float(b)))]


class TestTheLoneReciprocalBag:
    """`<mul> <div> x1 </mul>` is 1/x1: the reciprocal's tagged spelling without a literal."""

    def test_it_reads(self, engine):
        bag = ['<mul>', '<div>', 'x1', '</mul>']
        assert engine.is_valid(bag)
        for mode in MODES:
            assert list(engine.simplify(bag, mode=mode)) == bag
            assert list(engine.simplify(['neg'] + bag, mode=mode)) == ['neg'] + bag
        assert list(engine.to_prefix(bag)) == ['inv', 'x1']
        assert list(engine.to_tagged(['inv', 'x1'])) == bag
        assert list(engine.to_tagged(['neg', 'inv', 'x1'])) == ['neg'] + bag
        assert list(engine.simplify(['<mul>', '<div>', 'pow', 'x1', '3/2', '</mul>'])) == \
            ['<mul>', '<div>', 'pow', 'x1', '3/2', '</mul>']

    @pytest.mark.parametrize('tokens', [['<mul>', 'x1', '</mul>'], ['<add>', '<sub>', 'x1', '</add>'],
                                        ['<add>', 'x1', '</add>'], ['<mul>', '<div>', '</mul>']])
    def test_no_other_one_member_bag_reads(self, engine, tokens):
        assert not engine.is_valid(tokens)

    def test_a_fraction_token_stays_one_token_in_the_conversion(self, engine):
        assert list(engine.to_tagged(['exp', '1/3'])) == ['exp', '1/3']
        assert list(engine.to_tagged(['*', '4/9', 'x1'])) == ['<mul>', '4/9', 'x1', '</mul>']


@pytest.mark.parametrize('mode', MODES)
def test_a_partition_round_trips_member_for_member(engine, mode):
    # 10^200/3 twice: the product leaves the number domain, so the bag keeps both members
    atom = '1' + '0' * 200 + '/3'
    for inp in (['*', atom, '*', atom, 'x1'], ['<mul>', atom, atom, 'x1', '</mul>']):
        out = list(engine.simplify(inp, mode=mode))
        assert out.count(atom) == 2, out
        assert list(engine.simplify(out, mode=mode)) == out
        assert _sites(out, engine) == [atom, atom]
