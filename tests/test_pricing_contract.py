"""THE PRICING CONTRACT, pinned where the docs state it.

`complexity()` and `written_complexity()` state worked examples and invariants in their docstrings
and in `docs/guides/simplify.md` ("The written price"). This file reads the guide's table itself and
asserts every row in both prices, and pins each stated invariant through the public API, in both
modes where the statement is about every mode, so a doc that drifts from the code fails here.

The last two classes record the counterexamples to the descent bound
``complexity(simplify(e, mode=m), mode=m) <= complexity(e, mode=m)`` found in both modes; each is
closed and pinned: the bound holds and the answer is a fixpoint.
"""

import os
import random
import re
import warnings

import pytest
import yaml

from simplipy import SimpliPyEngine

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODES = ['strict', 'permissive']
MILLI = 1000


@pytest.fixture(scope='module')
def engine() -> SimpliPyEngine:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return SimpliPyEngine.from_config(os.path.join(_ROOT, 'tests', 'fixtures', 'vocab32', 'config.yaml'))


def _bits(cell: str) -> int:
    """A price cell of the guide's table (bits, up to three decimals) in milli-bits."""
    return round(float(cell) * MILLI)


def _guide_table() -> list[tuple[str, int, int]]:
    """The rows `| `expression` | written | complexity |` of the guide's section "The written
    price", read from the page itself."""
    with open(os.path.join(_ROOT, 'docs', 'guides', 'simplify.md')) as f:
        text = f.read()
    section = text.split('## The written price', 1)[1].split('\n## ', 1)[0]
    rows = re.findall(r'^\| `([^`]+)` \| ([0-9.]+) \| ([0-9.]+) \|$', section, flags=re.M)
    return [(expression, _bits(written), _bits(canonical)) for expression, written, canonical in rows]


_TABLE = _guide_table()


def test_the_guide_table_is_read_whole() -> None:
    # the parser above must not silently read nothing (or half the table)
    assert len(_TABLE) == 21
    assert _TABLE[0] == ('x0 + 0', 11000, 6000)
    assert _TABLE[-1] == ('x0*x1/(4*np.pi*x2*x3**2)', 45907, 47907)


@pytest.mark.parametrize('expression, written, canonical', _TABLE)
def test_every_row_of_the_guide_table_holds(engine: SimpliPyEngine, expression: str, written: int,
                                            canonical: int) -> None:
    assert engine.written_complexity(expression) == written
    assert engine.complexity(expression) == canonical


class TestTheWrittenDocstring:
    """The worked examples of `SimpliPyEngine.written_complexity`'s docstring, as written there:
    (expression, written price, complexity or None where the docstring gives none)."""

    @pytest.mark.parametrize('expression, written, canonical', [
        ('x0 + 0', 11000, 6000), ('x0 + x0', 15000, 11585), ('exp(1)', 8000, 4000),
        ('-(x0 - x1)', 17000, 16000), ('sqrt(x0)', 12000, None), ('x0**0.5', 12585, None),
        ('x0 - x0/1 + 2', 23585, 2585), ('6.674e-11*x0*x1/x2**2', 45197, 45197),
        ('x0*x1/(4*np.pi*x2*x3**2)', 45907, 47907),
        ('-1/x0', 10000, None), ('3/4', 10322, 5322), ('0.75', 5322, 5322), ('x0**(3/2)', 18585, 13585),
        ('3/4*x0', 16322, None), ('4*x0/3', 16322, 14322), ('2*x0*3', 14585, None), ('1/2', 3585, None),
        ('-x0 - x1', 17000, 16000),
    ])
    def test_the_examples(self, engine: SimpliPyEngine, expression: str, written: int,
                          canonical: int | None) -> None:
        assert engine.written_complexity(expression) == written
        if canonical is not None:
            assert engine.complexity(expression) == canonical

    def test_the_prefix_examples_of_the_agreement_paragraph(self, engine: SimpliPyEngine) -> None:
        assert engine.written_complexity(['inv', '*', 'x0', 'x1']) == 18000
        assert engine.complexity(['inv', '*', 'x0', 'x1']) == 21000
        assert engine.written_complexity(['/', 'neg', '*', 'x0', 'x1', 'x2']) == 28000
        assert engine.complexity(['/', 'neg', '*', 'x0', 'x1', 'x2']) == 25000

    def test_the_identifications(self, engine: SimpliPyEngine) -> None:
        w = engine.written_complexity
        # `x/y**2` holds y^-2 and `x/y**-2` holds y^2: the division's sign merges into the number
        assert w('x0/x1**2') == engine.complexity('x0/x1**2')
        assert w('x0/x1**-2') == engine.complexity('x0*x1**2')
        # `x/3` holds the literal 1/3, as complexity prices it
        assert w('x0/3') == engine.complexity('x0/3') == 13000
        # a written `-inf`, and `inf` as a subtrahend, is the symbol float("-inf"), 8 bits
        assert w('-inf') == w(['float("-inf")']) == 8000
        assert w('x0 - inf') == w('x0 + -inf') == 17000
        # max/min with more than two arguments is one call; two nested calls written are two
        assert w('max(x0, x1, x2)') == 26000
        assert w('max(max(x0, x1), x2)') == 34000

    def test_every_digit_is_charged(self, engine: SimpliPyEngine) -> None:
        w = engine.written_complexity
        # `6.674000000000001e-11` costs its 16 digits, more than `6.674e-11`
        assert w('6.674000000000001e-11') == 58322
        assert w('6.674e-11') == 17612
        # a literal of any length, beyond the 1,100-bit cap too, is priced by its spelling
        long = '1.' + '3' * 3000
        assert w(long) == engine.complexity(long) > 9_000_000

    @pytest.mark.parametrize('token, price', [
        ('np.pi', 4000), ('np.e', 4000), ('float("inf")', 8000), ('float("-inf")', 8000),
        ('float("nan")', 8000), ('<constant>', 67000), ('<constant_g>', 67000), ('x0', 6000),
    ])
    def test_the_symbols_are_priced_as_complexity_prices_them(self, engine: SimpliPyEngine, token: str,
                                                              price: int) -> None:
        assert engine.written_complexity([token]) == price
        for mode in _MODES:
            assert engine.complexity([token], mode=mode) == price

    @pytest.mark.parametrize('token', ['inf', 'nan', 'Infinity', '1e', '1/0'])
    def test_a_reserved_numeric_spelling_is_refused(self, engine: SimpliPyEngine, token: str) -> None:
        with pytest.raises(ValueError, match='reserved numeric spelling'):
            engine.written_complexity([token])

    def test_the_token_cap(self, engine: SimpliPyEngine) -> None:
        # a chain is read to the nesting limits and refused one level more; past 4,096 tokens
        # the token cap refuses first, never recursed into
        assert engine.written_complexity(['neg'] * 199 + ['x0']) == 199 * MILLI + 6000
        with pytest.raises(ValueError, match='nested too deeply'):
            engine.written_complexity(['neg'] * 200 + ['x0'])
        with pytest.raises(ValueError, match='too long'):
            engine.written_complexity(['neg'] * 4096 + ['x0'])


class TestTheComplexityDocstring:
    """The invariants `SimpliPyEngine.complexity`'s docstring states, through the public API."""

    @pytest.mark.parametrize('mode', _MODES)
    @pytest.mark.parametrize('signed, unsigned', [
        ('-x1', 'x1'),                  # a negation standing alone: one bit, no product head
        ('x1 - x2', 'x1 + x2'),         # the sign of a subtrahend
        ('-x1*x2', 'x1*x2'),            # the coefficient -1 beside other factors
        ('-2', '2'),                    # a literal's sign
        ('x0*(-3)', 'x0*3'),            # a coefficient's sign
        ('x0**-2', 'x0**2'),            # an exponent's sign
        ('x0 - 2.5', 'x0 + 2.5'),       # a sum's constant term
        ('-np.pi', 'np.pi'),
        ('-sin(x0)', 'sin(x0)'),
        ('x0/(-x1)', 'x0/x1'),
        ('-1e400', '1e400'),            # a literal beyond float64's range
    ])
    def test_a_sign_costs_one_bit_wherever_it_sits(self, engine: SimpliPyEngine, mode: str, signed: str,
                                                   unsigned: str) -> None:
        assert engine.complexity(signed, mode=mode) == engine.complexity(unsigned, mode=mode) + MILLI

    @pytest.mark.parametrize('mode', _MODES)
    def test_where_the_sign_sits_is_not_a_question_of_price(self, engine: SimpliPyEngine, mode: str) -> None:
        assert engine.complexity('-x1*tanh(3)', mode=mode) == engine.complexity('x1*tanh(-3)', mode=mode)

    @pytest.mark.parametrize('mode', _MODES)
    def test_a_coefficient_one_is_free(self, engine: SimpliPyEngine, mode: str) -> None:
        for spelling in ('1*x0', '1.0*x0', 'x0*1'):
            assert engine.complexity(spelling, mode=mode) == engine.complexity('x0', mode=mode) == 6000

    @pytest.mark.parametrize('mode', _MODES)
    def test_an_exponent_minus_one_is_division(self, engine: SimpliPyEngine, mode: str) -> None:
        c = lambda e: engine.complexity(e, mode=mode)  # noqa: E731
        assert c('x0**-1') == c('1/x0') == c('inv(x0)') == c('x0') + 3000  # the Pow head, no sign
        assert c('x1*x0**-1') == c('x1/x0')

    def test_the_readings_differ_by_mode(self, engine: SimpliPyEngine) -> None:
        # strict follows float64 (tanh saturates); permissive follows the reals
        assert engine.complexity('atanh(tanh(x0))') == 22000
        assert engine.complexity('atanh(tanh(x0))', mode='permissive') == 6000
        # past an overflow the true value is accepted in strict too
        assert engine.complexity('exp(x0)/exp(x0)') == 2000

    @pytest.mark.parametrize('mode', _MODES)
    def test_a_ground_constant_is_read_as_written(self, engine: SimpliPyEngine, mode: str) -> None:
        literal = '0.1000000000000000055511151231257827'
        assert engine.complexity(f'sin({literal})', mode=mode) == 6000 + engine.written_complexity(literal)

    @pytest.mark.parametrize('mode', _MODES)
    def test_the_reading_lands_a_literal_on_the_value_its_mode_admits(
            self, engine: SimpliPyEngine, mode: str) -> None:
        # A literal at the root, a coefficient, a sum's constant or a power's operand is read at the
        # value its mode admits, the price of its double's shortest spelling here: the code book
        # charges the 34 digits written (written_complexity) only to the spelling itself.
        literal = '0.1000000000000000055511151231257827'
        assert engine.complexity(literal, mode=mode) == engine.complexity('0.1', mode=mode) == 3000
        assert engine.complexity(f'x0*{literal}', mode=mode) == engine.complexity('x0*0.1', mode=mode)
        assert engine.written_complexity(literal) == 115753
        # the measure fingerprint's long-literal probe: float64's double of it, cheaper than its 64 digits
        probe = '0.0766541268471677307861497420516056347394916180597539647375669841'
        assert engine.complexity(probe, mode=mode) == engine.complexity(repr(float(probe)), mode=mode)

    def test_permissive_lands_on_the_cheaper_of_the_two_doubles_around_a_literal(
            self, engine: SimpliPyEngine) -> None:
        # 0.3000000000000000444 lies between the doubles 0.29999999999999998890 (`0.3`) and
        # 0.30000000000000004441 (`0.30000000000000004`, the nearest): strict reads float64's double,
        # permissive the one that prints shorter, which here is not the nearest
        literal = '0.3000000000000000444'
        assert engine.complexity(literal) == engine.complexity('0.30000000000000004')
        assert engine.complexity(literal, mode='permissive') == engine.complexity('0.3') == 4000
        assert engine.simplify(literal, mode='permissive') == '0.3'

    @pytest.mark.parametrize('mode', _MODES)
    def test_the_free_constant_dominates_every_f64_literal(self, engine: SimpliPyEngine, mode: str) -> None:
        # the supremum of the codeword minimum over float64 shortest spellings, at
        # 8.9002954340287245e-308, plus the sign and selector bits, is 66.649 bits; ceiled, 67
        assert engine.complexity('-8.9002954340287245e-308', mode=mode) == 66649
        assert engine.complexity('<constant>', mode=mode) == 67000
        # a literal beyond float64's range is no fittable value and may price below it
        assert engine.complexity('1e-400', mode=mode) == 10647


# The counterexamples to `complexity(simplify(e, mode=m), mode=m) <= complexity(e, mode=m)` found
# against 3a6ed3a, all closed (input price -> answer price at 3a6ed3a, milli-bits): complexity reads
# every fully numeric part as the walk does, whole, so the walk starts at the reading (the first four
# groups); the last three are closed by the placement of signs and reciprocals.
_CLOSED_DESCENT_COUNTEREXAMPLES = [
    # The reading took the absorbing element (0*u = 0, 1^u = 1, u^0 = 1) over a ground
    # subtree it read as written, while the walk folded that subtree to an undefined value first
    ('permissive', '0*cot(np.pi)'),                                          # 2000 -> 8000
    ('permissive', 'pow(1, sqrt(log(6.674e-11)))'),                          # 2000 -> 8000
    ('permissive', 'pow(pow(-2, np.pi), 0)'),                                # 2000 -> 8000
    # The reading took the true value past an overflow the reals cannot read (0*u = 0, a
    # finite addend beside an infinity), while the walk folded the overflowing ground part to
    # float64's infinity first; both read float64's value now
    ('strict', '0*pow(3, 123456789012345678901234567890)'),                  # 2000 -> 8000
    ('strict', 'exp(123456789012345678901234567890)*0'),                     # 2000 -> 8000
    ('strict', 'pow(10, 123456789012345678901234567890) + x0/-0.0'),         # 17000 -> 28000
    # The reading dropped `abs` over a power of a ground base it took as nonnegative (rootn,
    # asin of a positive), while the walk folded that base to NaN first and kept the abs
    ('strict', 'abs(pow(pow(-2, 0.5), x1))'),                                # 21170 -> 23000
    ('strict', 'abs(pow(asin(1.5), x2))'),                                   # 21585 -> 23000
    # The reading landed the reciprocal of an integer coefficient on a double, the walk kept
    # the exact integer
    ('strict', '1/(pow(log(-1e400), x1)/123456789012345678901234567890)'),   # 75242 -> 118318
    # The walk joined the reciprocals of a product holding floor/ceil into
    # one reciprocal, and the joined product read distributed (x0*(x0 - 1) as x0^2 - x0): a join
    # ships only where the state it reads back as is no dearer
    ('permissive', '1/(x0*(x0 - 1)*floor(x2))'),                             # 44000 -> 44585
    ('permissive', '1.5/(x0*(x0 - 1)*floor(x2))'),                           # 48585 -> 49170
    ('permissive', '1.5/(x0*(x0 - 1)*ceil(x2))'),                            # 48585 -> 49170
    # The print of the state re-read one sign dearer (inside max, beside a
    # sibling): a negated sum whose zero the place reads is printed as the negation it is
    ('strict', 'max(x1, -(max(x1, x2)*tanh(3) + x2))'),                      # 58000 -> 59000
    # A named constant used twice read as a variable and grouped the shared
    # number, and the walk, once C^0 = 1 left one use, read it as a fitted constant and spread the
    # number: a term holding a fitted constant it does not multiply shares its number as any term does
    ('strict', '(pow(<constant_g>, x2) + x0)*6.674e-11 + pow(<constant_g>, 0)'),      # 110612 -> 128224
    ('permissive', '(pow(<constant_g>, x2) + x0)*6.674e-11 + pow(<constant_g>, 0)'),  # 110612 -> 128224
]


class TestTheDescentBound:
    @pytest.mark.parametrize('mode', _MODES)
    @pytest.mark.parametrize('expression', [
        'x0 + 0', 'x0*x0', 'x0 - x0/1 + 2', '-(x0 - x1)', '3/4*x0', 'x0*x1/(4*np.pi*x2*x3**2)',
        '1.5/(x0*(x0 - 1)*x1)', '1.5/(x0*(x0 - 1)*abs(x2))', '0*log(-1)', 'pow(1, log(-1))',
        'x0*0.1000000000000000055511151231257827', 'x0*0.30000000000000004*0.30000000000000004',
        'sin(asin(x1/x0))/(x0 - 1)', '(x0**2)**(1/2)', 'atanh(tanh(x0))', '0*cot(np.pi)',
        'pow(1, sqrt(log(6.674e-11)))', '1/(x0*(x0 - 1)*floor(x2))',
    ])
    def test_the_bound_holds(self, engine: SimpliPyEngine, mode: str, expression: str) -> None:
        answer = engine.simplify(expression, mode=mode)
        assert engine.complexity(answer, mode=mode) <= engine.complexity(expression, mode=mode)

    @pytest.mark.parametrize('mode, expression', _CLOSED_DESCENT_COUNTEREXAMPLES)
    def test_the_closed_counterexamples(self, engine: SimpliPyEngine, mode: str, expression: str) -> None:
        got = engine.simplify(expression, mode=mode)
        assert engine.complexity(got, mode=mode) <= engine.complexity(expression, mode=mode)
        assert engine.simplify(got, mode=mode) == got


@pytest.fixture(scope='module')
def abs_inverse_engine() -> SimpliPyEngine:
    """vocab32's operators serving one rule in each mode, `inv abs _0 -> abs inv _0` (a rule of
    both files of the default engine)."""
    with open(os.path.join(_ROOT, 'tests', 'fixtures', 'vocab32', 'config.yaml')) as f:
        ops = yaml.safe_load(f)['operators']
    rule = [['inv', 'abs', '_0'], ['abs', 'inv', '_0']]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return SimpliPyEngine(operators=ops, rules=[rule], rules_permissive=[rule])


class TestTheSearchNeverReturnsAboveItsStart:
    """The search starts from the chain's landed fixpoint and returns the cheapest state its
    states read back as. The fixpoint's own read-back can hold again a sum the root's landing
    released: `1/abs(sin(S))` read back as `abs(1/sin(S))`, whose inverse reads the zero of `S`,
    so `S = sin(x0) - 2*(x0 + ceil(x0))` stayed held as `sin(x0) + 2*(-x0 - ceil(x0))`, one sign
    dearer than the input. The search returns its start wherever its answer prices above it."""

    @pytest.mark.parametrize('expression', [
        '1/abs(sin(sin(x0) - 2*(x0 + ceil(x0))))',
        '1/abs(sin(x0) - 2*(x0 + ceil(x0)))',
        '1/abs(sin(x1^2 - 2*(x1 + ceil(x1))))',
        '0.5379453335046421*x0/abs(sin(sin(x0) - 0.17486450806465534*(x0 + rootn(1/(x0^5*(x0 + tan(x0))), 3)^5)))',
    ])
    @pytest.mark.parametrize('mode', _MODES)
    def test_a_held_sum_under_an_inverse_never_prices_above_its_input(
            self, abs_inverse_engine: SimpliPyEngine, mode: str, expression: str) -> None:
        got = abs_inverse_engine.simplify(expression, mode=mode)
        assert abs_inverse_engine.complexity(got, mode=mode) <= \
            abs_inverse_engine.complexity(expression, mode=mode)
        assert abs_inverse_engine.simplify(got, mode=mode) == got

    @pytest.mark.parametrize('mode', _MODES)
    def test_a_seeded_family_of_held_sums_under_an_inverse(
            self, abs_inverse_engine: SimpliPyEngine, mode: str) -> None:
        # 1/abs(f(g - c*(x + h))): 11 of these 120 priced one sign above their input in strict
        r = random.Random(7)
        heads = ['sin', 'cos', 'tan', 'exp', 'tanh', 'atan']
        gs = ['sin(x0)', 'x0^2', 'cos(x0)', 'exp(x0)', 'x1', 'ceil(x1)']
        hs = ['ceil(x0)', 'floor(x0)', 'abs(x1)', 'ceil(x1)', 'rootn(x0 + tan(x0), 3)', 'x1^2']
        cs = ['2', '3', '1/3', '2.7', '0.17486450806465534']
        for _ in range(120):
            f, g, c = r.choice(heads), r.choice(gs), r.choice(cs)
            h, x = r.choice(hs), r.choice(['x0', 'x1'])
            expression = f'1/abs({f}({g} - {c}*({x} + {h})))'
            got = abs_inverse_engine.simplify(expression, mode=mode)
            assert abs_inverse_engine.complexity(got, mode=mode) <= \
                abs_inverse_engine.complexity(expression, mode=mode), (expression, got)


class TestANamedConstantMeansNothingBesideAnArbitraryNumber:
    """The walk reads a literal on the recognition list as its entry (`3.141592653589793` is `pi`)
    only where the number it is part of holds no arbitrary number: a literal that is neither on the
    list nor an exact number: an integer or a small fraction (numerator at most 10^6 in magnitude,
    denominator at most 1000), or an integer of at most 10^6 in magnitude times a power of ten (a
    power of ten makes no number arbitrary). An arbitrary number and a named constant make one arbitrary number, and there the
    literal is read as written, so the answer is that one number, the input's own reading. The
    number a literal is part of: the one exact arithmetic makes of the rational members of its
    product, or its sum (literals, and sums, products, quotients and integer powers of them),
    whatever the bracketing. A root of the literal beside an arbitrary member is no part of that
    number and keeps the name. A constant written as a name stays as written."""

    _C, _PI, _E = '0.638550856814101', '3.141592653589793', '2.718281828459045'

    @pytest.mark.parametrize('expression, strict, permissive', [
        # an arbitrary number times a named constant is that one number, in both modes
        (f'{_C}*{_PI}*x1', '2.0060666807106475*x1', '2.006066680710647*x1'),
        (f'{_C}*{_E}*x1', '1.7357611906247243*x1', '1.7357611906247243*x1'),
        (f'{_PI}*x1*{_C}', '2.0060666807106475*x1', '2.006066680710647*x1'),
        (f'-{_C}*{_PI}*x1', '-2.0060666807106475*x1', '-2.006066680710647*x1'),
        (f'{_C}*{_PI}*{_E}*x1', '5.453054604852906*x1', '5.453054604852906*x1'),
        (f'{_C}*{_PI}^2*x1', '6.302244346731832*x1', '6.302244346731831*x1'),
        (f'56470453368.651*x0/{_PI}', '17975103584.522358*x0', '17975103584.52236*x0'),
        (f'x1 + {_C} + {_PI}', 'x1 + 3.780143510403894', 'x1 + 3.780143510403894'),
        (f'x1 + {_C}*{_PI}', 'x1 + 2.0060666807106475', 'x1 + 2.006066680710647'),
        (f'x1*{_C}*{_PI}^-2', '0.06469872862823366*x1', '0.06469872862823367*x1'),
        # an exact number beside it keeps the name
        (f'2*{_PI}*x1', '2*pi*x1', '2*pi*x1'),
        (f'0.5*{_PI}*x1', 'pi*x1/2', 'pi*x1/2'),
        (f'1.5*{_PI}*x1', '3*pi*x1/2', '3*pi*x1/2'),
        (f'0.1*{_PI}*x1', '0.1*pi*x1', '0.1*pi*x1'),
        (f'2.5*{_PI}*x1', '5*pi*x1/2', '5*pi*x1/2'),
        (f'1.7*{_PI}*x1', '1.7*pi*x1', '1.7*pi*x1'),
        (f'4/3*{_PI}*x1', '4*pi*x1/3', '4*pi*x1/3'),
        (f'{_PI}*{_E}*x1', 'pi*e*x1', 'pi*e*x1'),
        (f'x1 + 0.5 + {_PI}', 'x1 + 1/2 + pi', 'x1 + 1/2 + pi'),
        # outside the number an arbitrary number is part of, the name stands
        (f'{_C}*x1 + {_PI}', '0.638550856814101*x1 + pi', '0.638550856814101*x1 + pi'),
        (f'{_C}*sin({_PI}*x1)', '0.638550856814101*sin(pi*x1)', '0.638550856814101*sin(pi*x1)'),
        (f'{_C}*{_PI}^x1', '0.638550856814101*pi^(x1)', '0.638550856814101*pi^(x1)'),
        (f'{_C}*x1/sqrt({_PI})', '0.638550856814101*x1/pi^(1/2)', '0.638550856814101*x1/pi^(1/2)'),
        (f'{_C}*sqrt({_PI})*x1', '0.638550856814101*x1*rootn(pi, 2)', '0.638550856814101*x1*rootn(pi, 2)'),
        (f'x1*{_C}*{_PI}^(3/2)', '0.638550856814101*pi^(3/2)*x1', '0.638550856814101*pi^(3/2)*x1'),
        # a constant written as a name is no literal
        (f'{_C}*pi*x1', '0.638550856814101*pi*x1', '0.638550856814101*pi*x1'),
    ])
    def test_a_name_is_read_only_where_no_arbitrary_number_is_beside_it(
            self, engine: SimpliPyEngine, expression: str, strict: str, permissive: str) -> None:
        for mode, answer in (('strict', strict), ('permissive', permissive)):
            assert engine.simplify(expression, mode=mode) == answer
            assert engine.simplify(answer, mode=mode) == answer
            assert engine.complexity(answer, mode=mode) <= engine.complexity(expression, mode=mode)

    @pytest.mark.parametrize('mode', _MODES)
    @pytest.mark.parametrize('number, named', [
        # exact: a small fraction, or an integer of at most 10^6 times a power of ten
        ('0.1', True), ('1.7', True), ('2.5', True), ('4/3', True), ('1000000', True), ('0.001', True),
        ('0.0001', True), ('2.0e-7', True), ('6.0e-7', True), ('3.71649', True), ('10^(-4)', True),
        # arbitrary: more digits than that
        ('1000001', False), ('149896229', False), ('6.62607015e-34', False), (_C, False),
        ('4472.13595499958', False), ('56470453368.651', False), ('5.31251268768e-11', False),
    ])
    def test_the_line_is_the_exact_numbers(
            self, engine: SimpliPyEngine, mode: str, number: str, named: bool) -> None:
        assert ('pi' in engine.simplify(f'{number}*{self._PI}*x1', mode=mode)) is named

    @pytest.mark.parametrize('mode', _MODES)
    @pytest.mark.parametrize('expression', [
        f'{_C}*{_PI}*rootn(x0*x1/x2, 2)', f'sin({_C})*{_PI}*x1', f'x1 + {_C} + 2*{_PI}',
        f'(x1 + {_C}) - (x2 + {_PI})', f'x1*sin({_PI}/7)*{_C}', '2.5*1.4142135623730951*x0',
        '0.7*0.3333333333333333*x0', f'{_C}*0.3333333333333333*x1',
    ])
    def test_the_answer_never_prices_above_its_input(
            self, engine: SimpliPyEngine, mode: str, expression: str) -> None:
        got = engine.simplify(expression, mode=mode)
        assert engine.complexity(got, mode=mode) <= engine.complexity(expression, mode=mode)
        assert engine.simplify(got, mode=mode) == got
