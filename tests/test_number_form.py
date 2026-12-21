"""`number_form`: the form `prettify` writes a number in, on its own at a place.

Pinned here:
* the documented examples, and how the place and the mode change the answer;
* the drift guard: on seeded numbers of every kind (short and long decimals, round integers,
  fractions, multiples of pi, values a hair from a short number, random floats), at each place,
  digits 1 to 6, in both modes, `number_form` agrees with what `prettify` writes for an
  expression that holds the number there (`c*x1`, `x1 + c`, `x1^c`):
  - 'exact' and 'pi': a precision does not affect the display (prettify's promise: a number
    written exactly is not affected);
  - 'exact': a wider budget writes the same display (the core's one spelling);
  - 'pi': the display writes the symbol pi;
  - 'sum' and 'float': the display changes at precision 1 or at a wider budget (but a float
    whose float64 has one significant digit), and writes no pi;
  - the guard catches an answer turned into another form;
* the sign, the input types and the reading of `simplify`'s answer;
* the API: argument checks. (The source guard, that nothing inside SimpliPy calls it, is
  `test_prettify.py`'s.)
"""
import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from conftest import acj_config_path
from conftest import legacy_from_config  # noqa: E402

CONFIG = acj_config_path()
PI = '3.141592653589793'
FORMS = {'exact', 'pi', 'sum', 'float'}
PLACES = ('coefficient', 'alone', 'exponent')
# A budget wide enough to write every exact spelling the guard's numbers have.
WIDE = 60


@pytest.fixture(scope='module')
def eng():
    from conftest import require_or_skip
    require_or_skip(CONFIG, 'acj-4-3 config not staged')
    return legacy_from_config(CONFIG)


# ---------------------------------------------------------------- the documented examples
@pytest.mark.parametrize('number, form', [
    ('22/7', 'exact'),            # 3 digits
    ('1/12', 'exact'),            # 3 digits, the numerator 1 counted
    ('3/1234', 'float'),          # 5 digits
    ('0.05', 'exact'),            # 1 digit: leading zeros do not count
    ('2.5e307', 'exact'),         # 2 digits: an exponent's do not count
    (1e23, 'exact'),
    ('1e23', 'exact'),
    ('355/113', 'float'),         # 6 digits: written 3.1415929203539825
    (2 * float(PI), 'pi'),        # 2*pi
    ('0.159154943091895', 'float'),
    ('1.000000000000000000003', 'sum'),  # 1 + 3e-21
    ('0.30000000000000004', 'sum'),      # 0.3 + 4e-17
    ('1905', 'float'),            # a float that writes as an integer, beyond the budget
    (0, 'exact'),
    ('0', 'exact'),
])
def test_examples(eng, number, form):
    assert eng.number_form(number) == form


def test_three_over_123(eng):
    # 3/123 is 1/41 (2 digits): the number is read, not its text
    assert eng.number_form('3/123') == eng.number_form('1/41') == 'exact'
    assert eng.number_form('3/1234') == 'float'  # 3/1234 counts 5


def test_the_documented_docstring_examples(eng):
    assert eng.number_form('22/7') == 'exact'
    assert eng.number_form(1e23) == 'exact'
    assert eng.number_form('355/113') == 'float'
    assert eng.number_form(2 * 3.141592653589793) == 'pi'
    assert eng.number_form('1.000000000000000000003') == 'sum'


def test_digits(eng):
    assert eng.number_form('22/7', digits=2) == 'float'
    assert eng.number_form('22/7', digits=3) == 'exact'
    assert eng.number_form('1/2', digits=1) == 'float'   # 1/2 counts 2, written 0.5
    assert eng.number_form('355/113', digits=6) == 'exact'
    assert eng.number_form('1.000000000000000000003', digits=1) == 'float'  # a sum needs 2
    # significant digits only: 1000 counts 1, as 1e6 does, 2500 counts 2, 1/200 counts 2
    assert eng.number_form('1000', digits=1) == 'exact'
    assert eng.number_form('1e6', digits=1) == 'exact'  # written 1e6
    assert eng.number_form('2500', digits=2) == 'exact'
    assert eng.number_form('2500', digits=1) == 'float'
    assert eng.number_form('0.005', digits=2) == 'exact'  # written x1/200
    assert eng.number_form('0.005', digits=1) == 'float'
    assert eng.number_form('33/40', digits=3) == 'exact'
    # x1^(1/n) is held as the root rootn(x1, n), its index written as a number on its own
    assert eng.number_form('1/4', digits=1, place='exponent') == 'exact'
    assert eng.prettify('x1^(1/4)', digits=1, precision=1) == 'rootn(x1, 4)'
    assert eng.number_form('1/450', digits=1, place='exponent') == 'float'  # 450 counts 2
    assert eng.prettify('x1^(1/450)', digits=1, precision=1) == 'rootn(x1, 400)'
    assert eng.number_form('1/450', digits=2, place='exponent') == 'exact'
    assert eng.number_form('1/300', digits=1, place='exponent') == 'exact'  # 300 counts 1
    assert eng.prettify('x1^(1/300)', digits=1, precision=1) == 'rootn(x1, 300)'
    # x1^(-1/4) holds the number -1/4, at digits=1 the float 0.25, shortened at a precision
    assert eng.number_form('-1/4', digits=1, place='exponent') == 'float'
    assert eng.prettify('x1^(-1/4)', digits=1) == '1/rootn(x1, 4)'
    assert eng.prettify('x1^(-1/4)', digits=1, precision=1) == '1/x1^0.2'


def test_the_place_decides_the_spelling(eng):
    # outside an exponent an integer over a decimal is written where it is shorter
    # (7/6283.185306, 11 digits); an exponent writes no such ratio: there it is p/q, 17 digits
    c = '7/6283.185306'
    assert eng.number_form(c, digits=11, place='coefficient') == 'exact'
    assert eng.number_form(c, digits=11, place='alone') == 'exact'
    assert eng.number_form(c, digits=11, place='exponent') == 'float'
    assert eng.prettify(f'x1 + {c}', digits=11) == f'x1 + {c}'
    assert eng.prettify(f'x1^({c})', digits=11) != f'x1^({c})'


def test_the_mode_reads_the_numeral_where_it_stands(eng):
    # strict reads the literal at its value and shows it as its float 0.30000000000000004,
    # which is written as a short sum; permissive reads it in a product or a sum as 0.3
    long = '0.3000000000000000444'
    assert eng.number_form(long, mode='strict') == 'float'
    assert eng.prettify(f'{long}*x1', mode='strict') == '(0.3 + 4e-17)*x1'
    assert eng.number_form(long, mode='permissive') == 'exact'
    assert eng.prettify(f'{long}*x1', mode='permissive') == '0.3*x1'
    for place in PLACES:
        assert eng.number_form(long, place=place, mode='permissive') == 'exact'
    assert eng.number_form('0.30000000000000004', mode='strict') == 'sum'  # the float itself


def test_pi(eng):
    assert eng.number_form(math.pi) == 'pi'
    assert eng.number_form(PI) == 'pi'
    assert eng.number_form(2 * math.pi) == 'pi'  # 6.283185307179586, exactly twice the literal
    assert eng.number_form('1.5707963267948965') == 'pi'  # exactly half the literal
    # pi is recognised by exact arithmetic: a float one rounding off a multiple is a float
    assert eng.number_form(math.pi / 2) == 'float'  # 1.5707963267948966
    assert eng.number_form(1 / (2 * math.pi)) == 'float'
    assert eng.number_form(f'1/(2*{PI})') == 'pi'


# ---------------------------------------------------------------- the drift guard
def _numbers(seed, n):
    """`n` seeded numbers of every kind the display spells differently, as infix text."""
    rng = random.Random(seed)
    out = []
    kinds = ('decimal', 'round', 'fraction', 'round_fraction', 'pi', 'pi_over', 'pi_float', 'near',
             'float', 'big_fraction')
    for i in range(n):
        kind = kinds[i % len(kinds)]
        sign = rng.choice(('', '-'))
        if kind == 'decimal':  # k significant digits at any scale
            k = rng.randint(1, 8)
            m = rng.randint(10 ** (k - 1), 10 ** k - 1)
            text = f'{m}e{rng.randint(-30, 30)}'
        elif kind == 'round':  # an integer with trailing zeros
            text = str(rng.randint(1, 999) * 10 ** rng.randint(0, 8))
        elif kind == 'fraction':
            text = str(Fraction(rng.randint(1, 2000), rng.randint(2, 2000)))
        elif kind == 'round_fraction':
            f = Fraction(rng.randint(1, 99) * 10 ** rng.randint(0, 4), rng.randint(2, 99) * 10 ** rng.randint(0, 4))
            text = str(f)
        elif kind == 'pi':  # an exact multiple of the literal pi, as an exact decimal
            c = Fraction(rng.randint(1, 400), rng.choice((1, 2, 4, 5, 8, 10, 16, 20, 25, 40, 100)))
            text = _decimal(Fraction(PI) * c)
        elif kind == 'pi_over':  # the literal pi over an exact number, exactly
            c = Fraction(rng.randint(1, 400), rng.randint(1, 40))
            text = str(c / Fraction(PI))
        elif kind == 'pi_float':  # a float that is exactly the literal pi times 2^k
            text = repr(float(PI) * 2 ** rng.randint(1, 5))
        elif kind == 'near':  # a hair from a short number
            base = rng.choice((1, 2, 10, 0.5, 2.5, 1000, 3e20))
            text = str(Fraction(base) + Fraction(rng.randint(1, 99), 10 ** rng.randint(15, 25)))
        elif kind == 'float':
            text = repr(rng.uniform(-1, 1) * 10 ** rng.uniform(-12, 12))
            sign = ''
        else:  # a fraction whose parts outgrow every budget
            text = str(Fraction(rng.randint(10 ** 10, 10 ** 12), rng.randint(10 ** 10, 10 ** 12)))
        out.append(f'{sign}{text}' if not text.startswith('-') else text)
    return out


def _decimal(f):
    """The exact decimal text of a fraction whose denominator divides a power of ten."""
    with localcontext() as ctx:
        ctx.prec = 80
        d = Decimal(f.numerator) / Decimal(f.denominator)
    assert Fraction(d) == f
    return format(d, 'f')


def _carrier(text, place):
    return {'coefficient': f'({text})*x1', 'alone': f'x1 + ({text})', 'exponent': f'x1^({text})'}[place]


def _value(text):
    return Fraction(text)


def _one_digit_float(eng, text, mode, place):
    """Does the number's float64, as the mode reads it, have one significant digit (`1000`,
    `0.5`), or in an exponent `1/n` the root index `n` (`x1^(1/300)` is `rootn(x1, 300)`)? A
    'float' display of such a number is the same text at every precision, and where it is the
    text of its exact spelling too (`1000` and `300` count 4 and 3 digits), at every budget:
    the display cannot tell the forms apart there, and the budget's count decides (pinned by
    `test_examples` and `test_digits`). `permissive` can read a literal as a shorter number
    than its value, as `simplify` answers."""
    values = [Fraction(text)]
    try:
        values.append(Fraction(eng.simplify(text, mode=mode)))
    except ValueError:  # a multiple of pi, written with the symbol
        pass
    if place == 'exponent':
        values += [1 / v for v in values if v and (1 / v).denominator == 1]
    for v in values:
        y = abs(float(v))
        if y != 0 and len(Decimal(repr(y)).normalize().as_tuple().digits) == 1:
            return True
    return False


def disagreement(eng, text, place, digits, mode, form=None):
    """`None` where `number_form` (or the `form` given) agrees with what `prettify` writes for
    the carrier that holds the number at `place`, else what was seen."""
    if form is None:
        form = eng.number_form(text, digits=digits, place=place, mode=mode)
    carrier = _carrier(text, place)
    shown = eng.prettify(carrier, digits=digits, mode=mode)
    short = eng.prettify(carrier, digits=digits, precision=1, mode=mode)
    wide = eng.prettify(carrier, digits=WIDE, mode=mode)
    if form == 'exact':  # unaffected by a precision, the core's one spelling at every budget
        ok = shown == short == wide
    elif form == 'pi':  # pi factored out, unaffected by a precision
        ok = shown == short and 'pi' in shown
    else:  # 'sum' or 'float': shortened at a precision, or the exact value at a wide budget
        moves = shown != short or shown != wide or (form == 'float' and _one_digit_float(eng, text, mode, place))
        ok = moves and 'pi' not in shown
    return None if ok else (text, place, digits, form, shown, short, wide)


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_the_drift_guard(eng, mode):
    checked = {f: 0 for f in FORMS}
    disagreements = []
    for text in _numbers(20261215, 180):
        for place in PLACES:
            for digits in range(1, 7):
                checked[eng.number_form(text, digits=digits, place=place, mode=mode)] += 1
                seen = disagreement(eng, text, place, digits, mode)
                if seen:
                    disagreements.append(seen)
    assert disagreements == [], disagreements[:10]
    assert all(checked[f] > 0 for f in FORMS), checked  # the guard reaches every form


def test_the_drift_guard_catches_a_wrong_answer(eng):
    # every answer turned into another form is caught, but where the display cannot tell the
    # forms apart (a number whose float64 has one significant digit)
    flip = {'exact': 'float', 'pi': 'float', 'sum': 'exact', 'float': 'exact'}
    caught = missed = 0
    for text in _numbers(20261215, 60):
        for place in PLACES:
            for digits in (1, 3):
                form = eng.number_form(text, digits=digits, place=place)
                if disagreement(eng, text, place, digits, 'strict', form=flip[form]):
                    caught += 1
                else:
                    assert _one_digit_float(eng, text, 'strict', place), (text, place, digits, form)
                    missed += 1
    assert caught > 10 * missed, (caught, missed)


def test_the_drift_guard_on_the_answers_of_simplify(eng):
    # as numbers are displayed: prettify(simplify(c)); strict writes a literal longer than a
    # float as its double, so the answer can be another number than the one given
    disagreements = []
    for text in _numbers(7, 90):
        for mode in ('strict', 'permissive'):
            answer = eng.simplify(text, mode=mode)
            if 'pi' in answer:  # simplify writes a multiple of the literal with the symbol pi
                continue
            for place in PLACES:
                for digits in (1, 3, 5):
                    seen = disagreement(eng, answer, place, digits, mode)
                    if seen:
                        disagreements.append(seen)
    assert disagreements == [], disagreements[:10]


# ---------------------------------------------------------------- sign and input types
def test_the_sign_does_not_count(eng):
    for text in _numbers(11, 90):
        bare = text.lstrip('-')
        for place in PLACES:
            assert eng.number_form('-' + bare, place=place) == eng.number_form(bare, place=place), text


def test_input_types_agree(eng):
    assert eng.number_form(1000) == eng.number_form('1000')
    assert eng.number_form(np.int64(22)) == eng.number_form('22') == 'exact'
    assert eng.number_form(Fraction(22, 7)) == eng.number_form('22/7') == 'exact'
    assert eng.number_form(Fraction(-5, 21)) == eng.number_form('5/21') == 'exact'
    assert eng.number_form(0.1) == eng.number_form('0.1') == 'exact'
    assert eng.number_form(np.float64(2.5)) == eng.number_form('5/2') == 'exact'
    assert eng.number_form(-0.0) == eng.number_form(0.0) == 'exact'
    assert eng.number_form(0.1 + 0.2) == eng.number_form('0.30000000000000004') == 'sum'
    assert eng.number_form(10 ** 23) == eng.number_form(1e23) == 'exact'  # written 1e23
    # the sign matters in an exponent: x1^(1/3200) is rootn(x1, 3200), x1^(-1/3200) holds -1/3200
    for n in (Fraction(-1, 3200), '-1/3200', -1 / 3200, '-0.0003125'):
        assert eng.number_form(n, digits=2, place='exponent') == 'float', n
    for n in (Fraction(1, 3200), '1/3200', 1 / 3200):
        assert eng.number_form(n, digits=2, place='exponent') == 'exact', n


# ---------------------------------------------------------------- every finite number
def _float_sweep():
    """Finite float64s across the whole range: for every decimal exponent from 1e-324 to 1e308 a
    random mantissa of each length 1 to 17, and for every binary exponent from 2^-1074 (the
    subnormals) to 2^1023 a random significand; the signs alternate. Seeded."""
    rng = random.Random(20261216)
    out = []
    for e10 in range(-324, 309):
        for length in range(1, 18):
            m = rng.randrange(10 ** (length - 1), 10 ** length)
            out.append(float(f'{m}e{e10 - length + 1}'))
    for e2 in range(-1074, 1024):
        out.append(math.ldexp(1 + rng.random(), e2) if e2 > -1074 else 5e-324)
    out = [x for x in out if x != 0 and math.isfinite(x)]
    return [x if i % 2 else -x for i, x in enumerate(out)]


def _carrier_tokens(token, place):
    return {'coefficient': ['*', token, 'x1'], 'alone': ['+', 'x1', token], 'exponent': ['pow', 'x1', token]}[place]


def test_every_finite_float_has_a_form(eng):
    """No raise anywhere in float64's range, the subnormals and the numbers beyond the f64 number
    domain's cap (numerator or denominator beyond 2^1022: 7e307, 1.37085999584293e-299) included,
    at each place, in both modes, as a float and as its exact Fraction; and where the answer is
    'exact', the display writes the number at precision 1 as at full precision, and reads back to
    the expression's canonical form."""
    floats = _float_sweep()
    assert len(floats) > 12_000
    exact = 0
    for i, x in enumerate(floats):
        for mode in ('strict', 'permissive'):
            for place in PLACES:
                form = eng.number_form(x, place=place, mode=mode)
                assert form in FORMS, (x, place, mode, form)
                if form == 'exact' and (i + PLACES.index(place)) % 5 == 0:
                    c = _carrier_tokens(repr(abs(x)), place)
                    shown = eng.prettify(c, form='infix', mode=mode)
                    assert eng.prettify(c, precision=1, form='infix', mode=mode) == shown, (x, place, mode)
                    assert eng.simplify(eng.to_prefix(shown), mode=mode) == eng.simplify(c, mode=mode), (x, place, mode)
                    exact += 1
        place = PLACES[i % 3]
        assert eng.number_form(Fraction(x), place=place) in FORMS, (x, place)
    assert exact > 1000


def test_numbers_beyond_the_f64_domain(eng):
    # the f64 number domain holds no number with a numerator or denominator beyond 2^1022; such a
    # literal is classified by its exact value, by the same rules
    assert eng.number_form(Fraction(137085999584293, 10 ** 313)) == 'float'  # 1.37085999584293e-299
    assert eng.number_form(1.37085999584293e-299) == 'float'
    assert eng.number_form(1.37085999584293e-299, digits=15) == 'exact'
    assert eng.number_form(1.37085999584293e308) == 'float'
    for short in (7e307, '5e307', 5e-324, '5e-324', 2.5e-309, 1e-299, 1e299):
        for place in PLACES:
            assert eng.number_form(short, place=place) == 'exact', (short, place)
    assert eng.number_form(Fraction(5e-324)) == 'float'  # its exact binary value, 751 digits
    # beyond the exact domain's cap (2^1100) by the digits alone
    assert eng.number_form(10 ** 400) == eng.number_form(Fraction(1, 10 ** 400)) == 'exact'
    assert eng.number_form('1e400') == eng.number_form('1/1e400') == 'exact'
    assert eng.number_form(3 ** 700) == eng.number_form(Fraction(1, 3 ** 700)) == 'float'
    assert eng.number_form(Fraction(2 ** 1100 + 1, 3)) == 'float'
    # text read as a quotient by an integer beyond the cap is that quotient, in either mode
    text = '137085999584293/1' + '0' * 313
    assert eng.number_form(text, mode='strict') == eng.number_form(text, mode='permissive') == 'float'
    # Python's own limit on an int's decimal string, 4,300 digits, is the reader's
    with pytest.raises(ValueError):
        eng.number_form(10 ** 5000)


# ---------------------------------------------------------------- the API
def test_api(eng):
    with pytest.raises(ValueError):
        eng.number_form('22/7', digits=0)
    with pytest.raises(TypeError):
        eng.number_form('22/7', digits=True)
    with pytest.raises(TypeError):
        eng.number_form('22/7', digits=2.5)
    with pytest.raises(ValueError):
        eng.number_form('22/7', place='numerator')
    with pytest.raises(TypeError):
        eng.number_form('22/7', place=1)
    with pytest.raises(ValueError):
        eng.number_form('22/7', mode='real')
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError):
            eng.number_form(bad)
    for not_a_number in ('x1', 'sin(2)', '2*pi', 'inf', ''):
        with pytest.raises(ValueError):
            eng.number_form(not_a_number)
    for wrong in (True, None, [1], 1j):
        with pytest.raises(TypeError):
            eng.number_form(wrong)
