"""The description-length guide (docs/guides/description-length.md) against the measure.

1. Every price in a table of the page is what the function it names returns: a column `bits`
   is ``complexity()`` in both modes, a column `strict bits` or `permissive bits` is
   ``complexity()`` in that mode, and a column `written bits` is ``written_complexity()``.
   Each listed part costs what the page says, and the parts add up to the price.
2. Every `read as` cell (in both modes) and every `strict reads` or `permissive reads` cell (in
   its mode) is the same canonical state as its row's formula.
3. The symbol table is the measure's: every symbol of the vocabulary costs its row, in an
   engine with rules and in one without.
4. Each number's code is the cheapest code the number has, and the number formula L(v) of the
   page gives ``complexity()`` of numbers held exactly.
5. Every price, reading and output stated in the prose.
6. The guarantee and the census on the 400 templates of the verification corpus, the 66.649-bit
   maximum, and prices that do not depend on the rules.

The page's code blocks run in tests/test_doc_examples.py.

Two readings are the same canonical state when neither is below the other in the mode's
reduction ordering, which compares the certified readings ``complexity()`` prices and is a total
order on states.
"""
import inspect
import math
import os
import random
import re
import struct
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(REPO, 'docs', 'guides', 'description-length.md')
BASE_CONFIG = os.path.join(REPO, 'assets', 'engines', 'base_0.15', 'config.yaml')
MODES = ('strict', 'permissive')
_RULE_MODE = {'strict': 'default', 'permissive': 'permissive'}

# --------------------------------------------------------------------------------------------
# The page's tables and formula
# --------------------------------------------------------------------------------------------

MILLI = 1000
#: A fraction whose reduced denominator is at most this has no reciprocal code.
BOUND = 24
#: c(s), in bits: the page's symbol table.
SYMBOLS = {'variable': 6, 'sum': 3, 'product': 3, 'power': 3, 'sign': 1, 'pi': 4, 'e': 4,
           'inf': 8, '-inf': 8, 'nan': 8, '<constant>': 67, '<constant_NAME>': 67}
FUNCTIONS = {**{f: 6 for f in ('exp', 'log', 'abs', 'sin', 'cos', 'tan', 'rootn')},
             **{f: 8 for f in ('asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'asinh', 'acosh',
                               'atanh')}}
OTHER_FUNCTION = 8
#: The operators that are no function of the symbol table.
ARITHMETIC = {'+', '-', '*', '/', 'neg', 'inv', 'pow'}
#: The page's odd functions (and `rootn` with an odd index).
ODD = {'sin', 'tan', 'asin', 'atan', 'sinh', 'tanh', 'asinh', 'atanh', 'erf'}


def ell(x) -> int:
    """l(x) = max(1, log2(1 + |x|)) in milli-bits, rounded to the nearest milli-bit."""
    m = abs(int(x)) + 1
    b = m.bit_length()
    frac = math.log2(m / (1 << (b - 1))) if b <= 1000 else math.log2((m >> (b - 60)) / (1 << 59))
    return max(MILLI, round(MILLI * ((b - 1) + frac)))


def decimal_parts(v):
    """(m, k) with v = +-m * 10^k and m not ending in 0, or None: no finite decimal, v = 0 or k = 0."""
    v = Fraction(v)
    if v == 0:
        return None
    p, q = abs(v.numerator), v.denominator
    a = b = 0
    rest = q
    while rest % 2 == 0:
        rest, a = rest // 2, a + 1
    while rest % 5 == 0:
        rest, b = rest // 5, b + 1
    if rest != 1:
        return None
    if q == 1:
        m, k = p, 0
        while m % 10 == 0:
            m, k = m // 10, k + 1
    else:
        k = -max(a, b)
        m = p * 2 ** (max(a, b) - a) * 5 ** (max(a, b) - b)
    return None if k == 0 else (m, k)


def codes(v) -> dict:
    """The codes a number has, each without the selector and the sign bit, in milli-bits."""
    v = Fraction(v)
    p, q = abs(v.numerator), v.denominator
    out = {'fraction': ell(p) + (ell(q) if q != 1 else 0)}
    d = decimal_parts(v)
    if d:
        out['decimal'] = ell(d[0]) + ell(d[1])
    if q > BOUND and p != 0:
        r = decimal_parts(Fraction(q, p))
        if r:
            out['reciprocal'] = MILLI + ell(r[0]) + ell(r[1])
    return out


def L(v) -> int:
    """L(v) = 1 + [v < 0] + the cheapest code, in milli-bits."""
    v = Fraction(v)
    return MILLI + (MILLI if v < 0 else 0) + min(codes(v).values())


def _bits(value) -> int:
    return round(float(value) * MILLI)


# --------------------------------------------------------------------------------------------
# Engines and the page
# --------------------------------------------------------------------------------------------

def _require(error, what):
    if os.environ.get('SIMPLIPY_TEST_REQUIRE_ASSETS'):
        pytest.fail(f'SIMPLIPY_TEST_REQUIRE_ASSETS is set but {what} cannot be loaded: {error}')
    pytest.skip(f'{what} cannot be loaded: {error}')


@pytest.fixture(scope='module')
def engine():
    import simplipy as sp
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return sp.SimpliPyEngine.load('acj-4-llm_0.16', install=True)
    except Exception as error:  # noqa: BLE001 -- an unreachable asset is reported
        _require(error, 'acj-4-llm_0.16')


@pytest.fixture(scope='module')
def bare():
    """An engine without rules over the same vocabulary."""
    import simplipy as sp
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e = sp.SimpliPyEngine.from_config(BASE_CONFIG)
    assert e._core.mode_rules_len(rule_mode='default') == 0
    return e


def _tokens(engine, expression):
    return engine._core.parse(expression, True, False) if isinstance(expression, str) else list(expression)


def same_state(engine, a, b, mode) -> bool:
    """Do `a` and `b` read to one canonical state in `mode`?"""
    ta, tb = _tokens(engine, a), _tokens(engine, b)
    rm = _RULE_MODE[mode]
    return (not engine._core.ac_ordered_below_in(ta, tb, rule_mode=rm)
            and not engine._core.ac_ordered_below_in(tb, ta, rule_mode=rm))


def page_text() -> str:
    with open(PAGE) as f:
        return f.read()


def page_tables(marker):
    """Every markdown table that follows `marker` on the page: (header, rows), each column named
    without its "(info only)" note."""
    lines = page_text().split('\n')
    tables = []
    for i, line in enumerate(lines):
        if line.strip() != marker:
            continue
        rows = []
        for row in lines[i + 1:]:
            if not row.startswith('|'):
                break
            rows.append([cell.strip() for cell in row.strip().strip('|').split('|')])
        # a column's name, read without the objective note every header carries
        tables.append(([re.sub(r'\s*\(info only\)$', '', name).lower() for name in rows[0]], rows[2:]))
    assert tables, f'no {marker} on the page'
    return tables


def _code(cell) -> str:
    m = re.match(r'^`([^`]+)`', cell)
    assert m, f'the cell names no expression: {cell!r}'
    return m.group(1)


def _price_columns(header):
    """{column index: (function, modes)} for the columns that print a price."""
    out = {}
    for i, name in enumerate(header):
        if name == 'bits':
            out[i] = ('complexity', MODES)
        elif name == 'written bits':
            out[i] = ('written', (None,))
        elif name.endswith(' bits') and name.split()[0] in MODES:
            out[i] = ('complexity', (name.split()[0],))
    return out


def _reading_columns(header):
    out = {}
    for i, name in enumerate(header):
        if name == 'read as':
            out[i] = MODES
        elif name.endswith(' reads') and name.split()[0] in MODES:
            out[i] = (name.split()[0],)
    return out


def price_rows():
    """(expression, function, mode, printed price in milli-bits) for every printed price."""
    out = []
    for header, rows in page_tables('<!-- price-table -->'):
        columns = _price_columns(header)
        assert columns, f'a price table without a price column: {header}'
        for row in rows:
            for i, (function, modes) in columns.items():
                for mode in modes:
                    out.append((_code(row[0]), function, mode, _bits(row[i])))
    return out


def part_rows():
    out = []
    for header, rows in page_tables('<!-- price-table -->'):
        if 'parts' in header:
            assert 'bits' in header
            out += [(_code(r[0]), _bits(r[header.index('bits')]), r[header.index('parts')]) for r in rows]
    return out


def reading_rows():
    out = []
    for header, rows in page_tables('<!-- price-table -->'):
        for i, modes in _reading_columns(header).items():
            for row in rows:
                printed = re.search(r'printed `([^`]+)`', row[i])
                for mode in modes:
                    out.append((_code(row[0]), _code(row[i]), mode, printed and printed.group(1)))
    return out


def code_rows():
    out = []
    for header, rows in page_tables('<!-- price-table -->'):
        if 'code' in header:
            out += [(_code(r[0]), _bits(r[header.index('bits')]), r[header.index('code')]) for r in rows]
    return out


PRICE_ROWS = price_rows()
PART_ROWS = part_rows()
READING_ROWS = reading_rows()
CODE_ROWS = code_rows()


def _price(engine, function, expression, mode):
    if function == 'written':
        return engine.written_complexity(expression)
    return engine.complexity(expression, mode=mode)


# --------------------------------------------------------------------------------------------
# 1. the price tables
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('expression,function,mode,printed', PRICE_ROWS,
                         ids=[f'{r[0]}|{r[1]}|{r[2]}' for r in PRICE_ROWS])
def test_every_printed_price_is_the_functions_price(engine, expression, function, mode, printed):
    assert _price(engine, function, expression, mode) == printed


def test_the_page_has_its_tables():
    assert len(PRICE_ROWS) >= 150 and len(PART_ROWS) >= 20 and len(READING_ROWS) >= 60
    assert len(CODE_ROWS) >= 20


def _parts(cell):
    """[(name, milli-bits)] from a parts cell: `sum 3 + `x1` 6 + ...`."""
    out = []
    for piece in cell.split(' + '):
        m = re.match(r'^(`[^`]+`|[a-z]+) (\d+(?:\.\d+)?)$', piece.strip())
        assert m, f'unreadable part {piece!r}'
        out.append((m.group(1), _bits(m.group(2))))
    return out


def _is_number(text) -> bool:
    try:
        Fraction(text)
    except (ValueError, ZeroDivisionError):
        return False
    return True


@pytest.mark.parametrize('expression,printed,parts', PART_ROWS, ids=[r[0] for r in PART_ROWS])
def test_every_listed_part_costs_its_price_and_the_parts_add_up(engine, expression, printed, parts):
    total = 0
    for name, price in _parts(parts):
        if not name.startswith('`'):
            assert price == SYMBOLS[name] * MILLI, name
        else:
            symbol = name.strip('`')
            if symbol in FUNCTIONS:
                assert price == FUNCTIONS[symbol] * MILLI, symbol
            else:
                for mode in MODES:
                    assert engine.complexity(symbol, mode=mode) == price, (symbol, mode)
                if _is_number(symbol):
                    assert L(symbol) == price, symbol
        total += price
    assert total == printed
    for mode in MODES:
        assert engine.complexity(expression, mode=mode) == total, mode


# --------------------------------------------------------------------------------------------
# 2. the readings
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('typed,shown,mode,printed', READING_ROWS,
                         ids=[f'{r[0]}|{r[2]}' for r in READING_ROWS])
def test_every_read_as_cell_is_the_typed_formulas_reading(engine, typed, shown, mode, printed):
    assert same_state(engine, typed, shown, mode)
    assert engine.complexity(shown, mode=mode) == engine.complexity(typed, mode=mode)
    if printed:
        assert engine.simplify(typed, mode=mode) == printed


# --------------------------------------------------------------------------------------------
# 3. the symbol table
# --------------------------------------------------------------------------------------------

def _head_price(engine, name, arity) -> int:
    """A function's own price: f(x1, ..., xn) less its arguments' 6 bits each."""
    return engine.complexity([name] + [f'x{i + 1}' for i in range(arity)]) - 6 * MILLI * arity


def test_the_symbol_table_is_the_measures_table(engine, bare):
    (header, rows), = page_tables('<!-- symbol-table -->')
    arity = dict(engine.operator_arity)
    functions = {f for f, a in arity.items() if f not in ARITHMETIC}
    seen = set()
    for e in (engine, bare):
        assert dict(e.operator_arity) == arity
        for row in rows:
            bits = _bits(row[1])
            text = row[0]
            if 'variable' in text:
                assert {e.complexity(v) for v in ('x1', 'x12', 'x99')} == {bits}
                seen.add('variable')
            if 'a sum, a product, a power' in text:
                assert e.complexity('x1 + x2') - 2 * 6000 == bits
                assert e.complexity('x1*x2') - 2 * 6000 == bits
                assert e.complexity('x1^x2') - 2 * 6000 == bits
                seen |= {'sum', 'product', 'power'}
            if 'minus sign' in text:
                assert e.complexity('-x1') - e.complexity('x1') == bits
                assert e.complexity('x1 - x2') - e.complexity('x1 + x2') == bits
                seen.add('sign')
            if 'any other function' in text:
                others = functions - set(FUNCTIONS)
                assert others, 'the vocabulary has no other function'
                for f in others:
                    assert _head_price(e, f, arity[f]) == bits, f
                seen.add('other')
            for name in re.findall(r'`([^`]+)`', text):
                if name in FUNCTIONS:
                    assert FUNCTIONS[name] * MILLI == bits
                    assert _head_price(e, name, arity[name]) == bits, name
                    seen.add(name)
                elif name == '<constant_NAME>':
                    assert e.complexity('<constant_g>') == bits
                    seen.add(name)
                elif name in SYMBOLS:
                    assert SYMBOLS[name] * MILLI == bits
                    assert e.complexity(name) == bits, name
                    seen.add(name)
    assert seen == set(FUNCTIONS) | set(SYMBOLS) | {'other'}, 'a symbol is missing from the page'


# --------------------------------------------------------------------------------------------
# 4. numbers
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('number,printed,cell', CODE_ROWS, ids=[r[0] for r in CODE_ROWS])
def test_every_number_row_names_its_cheapest_code(number, printed, cell):
    v = Fraction(number)
    have = codes(v)
    kind = cell.split()[0].rstrip(',')
    assert kind in have, (number, have)
    others = [c for k, c in have.items() if k != kind]
    if 'the only code' in cell:
        assert not others, (number, have)
    else:
        assert 'the cheapest code' in cell
        assert others and have[kind] < min(others), (number, have)
    assert ('sign bit' in cell) == (v < 0)
    shown = re.search(r'\\\((.+?)\\\)', cell)
    if shown:
        decimal = re.fullmatch(r'(\d+) \\cdot 10\^\{(-?\d+)\}', shown.group(1))
        if kind == 'decimal':
            assert decimal and decimal_parts(v) == (int(decimal.group(1)), int(decimal.group(2)))
        elif kind == 'reciprocal':
            one, c = shown.group(1).split('/')
            assert one == '1' and 1 / abs(v) == Fraction(c)
        else:
            assert abs(v) == Fraction(shown.group(1))
    assert L(v) == printed


def test_the_formula_prices_numbers(engine):
    """L(v) is complexity() of a number in strict, which holds it exactly: random fractions
    whose float64 values cost more, every small fraction across the bound 24, and the page's
    numbers; permissive, which can read a number at a float64 value near it, never prices one
    above L(v). written_complexity() prices a decimal by L(v) of the exact value written, every
    digit counted."""
    rng = random.Random(15)
    numbers = [Fraction(p, q) for q in range(1, 41) for p in (1, 2, 3, 4, 5, 8, 10, 16, 20, 25, 40, 50, 100)]
    while len(numbers) < 1500:
        p = rng.randint(0, 10 ** rng.randint(1, 8))
        q = rng.choice([rng.randint(1, 10 ** rng.randint(1, 8)), 2 ** rng.randint(0, 20) * 5 ** rng.randint(0, 10)])
        numbers.append(Fraction(p, q) * (-1 if rng.random() < 0.3 else 1))
    numbers += [Fraction(t) for t in ('6.674e-11', '1e-320', '100/981', '0.30000000000000004', '3.141592653589793')]
    for v in numbers:
        spelling = str(v)
        assert engine.complexity(spelling) == L(v), spelling
        assert engine.complexity(spelling, mode='permissive') <= L(v), spelling
    for _ in range(1000):
        digits = rng.randint(1, 40)
        m = rng.randint(1, 10 ** digits - 1)
        k = rng.randint(-60, 60)
        sign = '-' if rng.random() < 0.3 else ''
        assert engine.written_complexity(f'{sign}{m}e{k}') == L(Fraction(f'{sign}{m}e{k}')), (sign, m, k)


def test_strict_reads_a_long_literal_at_float64s_value_where_that_costs_less(engine):
    """A literal with more digits than float64 keeps, not a whole number: strict prices the
    cheaper of the literal and float64's value in its shortest decimal; permissive never more
    than the literal."""
    rng = random.Random(16)
    checked = 0
    while checked < 600:
        digits = rng.randint(18, 30)
        m = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        k = rng.randint(-40, -1)
        v = Fraction(m) * Fraction(10) ** k
        if v.denominator == 1:
            continue
        spelling = f'{m}e{k}'
        assert engine.complexity(spelling) == min(L(v), L(Fraction(repr(float(v))))), spelling
        assert engine.complexity(spelling, mode='permissive') <= L(v), spelling
        checked += 1


def test_no_float64_number_costs_more_than_66_649_bits():
    """L of a float64 number in its shortest decimal spelling: 66.649 bits at most, on random
    floats and the floats around the maximum, and below 67 by the bound m < 10^17, |k| <= 343
    of a shortest spelling."""
    rng = random.Random(67)
    floats = [struct.unpack('<d', struct.pack('<Q', rng.getrandbits(64)))[0] for _ in range(20000)]
    x = 2.0 ** -1020
    for _ in range(2000):
        x = math.nextafter(x, 0.0)
        floats.append(x)
    worst = max(L(Fraction(repr(-abs(x)))) for x in floats if math.isfinite(x) and x)
    assert worst == 66649
    assert 2 * MILLI + ell(10 ** 17) + ell(343) < 67 * MILLI


def test_every_printed_price_has_three_decimals_or_none():
    for _, rows in page_tables('<!-- price-table -->'):
        for row in rows:
            for cell in row[1:]:
                bare_cell = re.sub(r'`[^`]*`|\\\(.*?\\\)', '', cell)
                for number in re.findall(r'(?<![\w.`/^-])\d+(?:\.\d+)?(?![\w.`/])', bare_cell):
                    assert re.fullmatch(r'\d+(\.\d{3})?', number), (row[0], cell)


# --------------------------------------------------------------------------------------------
# 5. the prose
# --------------------------------------------------------------------------------------------

def test_the_prose(engine, bare):
    text = ' '.join(page_text().split())
    c = engine.complexity
    w = engine.written_complexity

    def same(a, b, modes=MODES):
        return all(same_state(engine, a, b, m) for m in modes)

    def cs(expression):  # complexity in both modes, when they agree
        prices = {c(expression, mode=m) for m in MODES}
        assert len(prices) == 1, expression
        return prices.pop()

    from simplipy.engine import DEFAULT_ENGINE, Mode

    sin2 = repr(math.sin(2.0))
    whole = [(a, b) for a in (2, 3, -1, -2) for b in (2, 3, -1, -3)]
    signature = inspect.signature(engine.complexity).parameters
    with np.errstate(all='ignore'):
        saturated = np.tanh(20.0) == 1.0 and np.isinf(np.arctanh(np.tanh(20.0)))
    claims = [
        # the introduction
        ("`install=True` downloads `acj-4-llm_0.16`, SimpliPy's default engine",
         [DEFAULT_ENGINE == 'acj-4-llm_0.16']),
        ('The description length does not depend on the rule sets: an engine without rules gives each '
         'formula the description length that `acj-4-llm_0.16` gives it',
         [bare._core.mode_rules_len(rule_mode='default') == 0,
          engine._core.mode_rules_len(rule_mode='default') > 0]),
        ('`complexity()` depends on the mode, `strict` (the default) or `permissive`',
         [signature['mode'].default == Mode.strict]),
        ('`written_complexity()` takes no mode',
         [list(inspect.signature(engine.written_complexity).parameters) == ['expression']]),
        # a message
        ('a sum or a product costs 3 bits, `sin` 6 bits, and `asin` 8 bits',
         [cs('x1 + x2') - 12000 == 3000, cs('x1*x2') - 12000 == 3000,
          cs('sin(x1)') - 6000 == 6000, cs('asin(x1)') - 6000 == 8000]),
        ('`2` costs 2.585 bits, `3.14` costs 10.884 bits, and `3.141592653589793` costs 56.480 bits',
         [cs('2') == 2585, cs('3.14') == 10884, cs('3.141592653589793') == 56480]),
        ('choosing among 3 equally likely options takes \\(\\log_2 3 \\approx 1.585\\) bits',
         [round(math.log2(3), 3) == 1.585]),
        ('`pi*x1` costs 13 bits and `3.141592653589793*x1` costs 65.480 bits, although their values agree '
         'to 16 digits, and `simplify` turns the second into the first',
         [cs('pi*x1') == 13000, cs('3.141592653589793*x1') == 65480, repr(math.pi) == '3.141592653589793',
          len('3141592653589793') == 16,
          all(engine.simplify('3.141592653589793*x1', mode=m) == 'pi*x1' for m in MODES)]),
        # reading
        ('removes the grouping of sums and products and puts their parts in a fixed order',
         [same('x2 + x1', 'x1 + x2'), same('(x1 + x2) + x3', 'x1 + (x2 + x3)'), same('x2*x1', 'x1*x2'),
          same('(x1*x2)*x3', 'x1*(x2*x3)')]),
        ('collects like terms and like factors',
         [same('x1 + x1', '2*x1'), same('x1*x1', 'x1^2'), same('x1*x2 + 3*x1*x2', '4*x1*x2'),
          same('x1^2*x1^3', 'x1^5')]),
        ('drops a factor 1, a term 0 and an exponent 1, and reads `x1^0` as `1` and `0*x1` as `0`',
         [same(e, 'x1') for e in ('1*x1', 'x1*1', 'x1 + 0', '0 + x1', 'x1^1', 'x1/1')]
         + [same('x1^0', '1'), same('0*x1', '0')]),
        ('merges a power of a power into one power when both exponents are whole numbers, as '
         '`(x3^2)^-1` becomes `x3^-2`',
         [same(f'({x}^{a})^{b}', f'{x}^{a * b}')
          for x in ('x1', '(x1 + x2)', 'sin(x1)') for a, b in whole]
         + [same('(x3^2)^-1', 'x3^-2'), not same('(x1^2)^(1/2)', 'x1', ('strict',))]),
        ('in `strict`, a number\'s numerator and denominator are at most \\(2^{1022} \\approx 4.5 \\cdot '
         '10^{307}\\), and a literal outside that range, such as `1e-320`, is kept as written, and so is a '
         'product of numbers whose value would fall outside it, such as `1e200*1e200`',
         [round(2 ** 1022 / 10 ** 307, 1) == 4.5,
          c('2^1022') == c(str(2 ** 1022)) == L(2 ** 1022), c(f'1/{2 ** 1022}') == L(Fraction(1, 2 ** 1022)),
          c('2^1023') == 3000 + L(2) + L(1023) != L(2 ** 1023),
          engine._core.ac_canonical_keys([['1e-320']], rule_mode='default')[0] == ['1e-320'],
          Fraction('1e-320').denominator > 2 ** 1022,
          not same('1e200*1e200', '1e400', ('strict',)), c('1e200*1e200') == 3000 + 2 * L(10 ** 200)]),
        ('in `strict`, reads a number that is not a whole number at the value float64, 64-bit floating '
         'point, reads it as, written as its shortest decimal, where that costs less than the number as '
         'written; `permissive` can read such a number at another value near it',
         [same('0.1000000000000000055511151231257827', '0.1', ('strict',)),
          c('12345678901234567890') == L(12345678901234567890),
          same('0.3000000000000000444', '0.3', ('permissive',)),
          not same('0.3000000000000000444', '0.3', ('strict',))]),
        ('computes a power, a root or the absolute value of a number where the result is a number: '
         '`abs(-2)`, `rootn(4, 2)` and `8^(1/3)` are read as `2`',
         [same(e, '2') for e in ('abs(-2)', 'rootn(4, 2)', '8^(1/3)')]),
        ('writes `exp(1)` as `e`; `pi` and `e` are the two mathematical constants SimpliPy writes by name',
         [same('exp(1)', 'e'), cs('e') == cs('pi') == 4000]),
        ('writes a power with the exponent \\(1/2\\), or another even unit fraction, as a root: `x1^(1/2)` '
         'as `rootn(x1, 2)` and `x1^(1/4)` as `rootn(x1, 4)`',
         [same(f'x1^(1/{k})', f'rootn(x1, {k})') for k in (2, 4, 6)]
         + [not same(f'x1^(1/{k})', f'rootn(x1, {k})') for k in (3, 5)]),
        ('drops a number that multiplies a `<constant>` or is added to it',
         [cs('<constant> + 2') == cs('<constant>/2') == cs('<constant>') == 67000,
          same('2*<constant>*x1', '<constant>*x1'), same('x1 + <constant> + 2', 'x1 + <constant>')]),
        ('`x1*(x1 + 1)` is read as `x1 + x1^2`, while `x1*(x2 + x3)` stays a product',
         [same('x1*(x1 + 1)', 'x1 + x1^2'), not same('x1*(x2 + x3)', 'x1*x2 + x1*x3'),
          cs('x1*(x2 + x3)') == 24000]),
        ('applies a few more identities that the mode accepts, such as `rootn(x1^3, 3)` and `log(exp(x1))` '
         'read as `x1`',
         [same('rootn(x1^3, 3)', 'x1'), same('log(exp(x1))', 'x1')]),
        ('`0.1 + 0.2` is read as \\(3/10\\): SimpliPy adds \\(1/10\\) and \\(1/5\\) exactly',
         [same('0.1 + 0.2', '3/10'), Fraction('0.1') + Fraction('0.2') == Fraction(3, 10)]),
        ('`0.1000000000000000055511151231257827` is the value float64 holds for `0.1`, to 34 digits. float64 '
         'reads it as that value, whose shortest decimal is `0.1`, so it costs 3 bits',
         [str(Decimal(0.1)).startswith('0.1000000000000000055511151231257827'),
          len('1000000000000000055511151231257827') == 34,
          float('0.1000000000000000055511151231257827') == 0.1, cs('0.1000000000000000055511151231257827') == 3000]),
        ('numbers are exact, so dividing by \\(9.81\\) multiplies by its exact reciprocal, \\(100/981\\), '
         'which costs least written as the divisor `9.81`',
         [1 / Fraction('9.81') == Fraction(100, 981),
          min(codes(Fraction(100, 981)), key=codes(Fraction(100, 981)).get) == 'reciprocal',
          all(engine.simplify('x1/9.81', mode=m) == 'x1/9.81' for m in MODES)]),
        ('`x1^(1/2)` costs 14.585 bits because it is read as `rootn(x1, 2)`, and `x1*(x1 + 1)` costs 20.585 '
         'because it is read as `x1 + x1^2`',
         [cs('x1^(1/2)') == cs('rootn(x1, 2)') == 14585, cs('x1*(x1 + 1)') == cs('x1 + x1^2') == 20585]),
        ('prices them at 12.585 and 20 bits', [w('x1^(1/2)') == 12585, w('x1*(x1 + 1)') == 20000]),
        ('The fixed form can cost more than the typed one, as `x1^(1/2)` shows',
         [w('x1^(1/2)') < cs('x1^(1/2)')]),
        ('`acos(-1)` is read as written, at 11 bits, and simplification turns it into `pi`, at 4',
         [cs('acos(-1)') == w('acos(-1)') == 11000, same('acos(-1)', 'acos(-1)'),
          all(engine.simplify('acos(-1)', mode=m) == 'pi' for m in MODES), cs('pi') == 4000]),
        # the modes
        ('`strict` keeps `atanh(tanh(x1))`: float64\'s `tanh` rounds to exactly 1 for large arguments, '
         'where `atanh` is infinite',
         [saturated, not same('atanh(tanh(x1))', 'x1', ('strict',))]),
        ('`acosh(cosh(x1))` is `abs(x1)` in the real numbers, and `permissive`, which also accepts identities '
         'that hold only up to sign, reads it as `x1`',
         [same('acosh(cosh(x1))', 'abs(x1)', ('strict',)), same('acosh(cosh(x1))', 'x1', ('permissive',))]),
        ('`strict` reads a function applied to a number, such as `sin(0)`, as written, and so does '
         '`permissive` except for a few such applications it reads as their value',
         [c(f'{f}({v})') == w(f'{f}({v})') for f, v in (('sin', 0), ('cos', 0), ('exp', 0), ('log', 1),
                                                        ('tanh', 0), ('sin', 2), ('exp', 'log(2)'))]
         + [c('sin(2)', mode='permissive') == w('sin(2)'), c('sin(0)', mode='permissive') < w('sin(0)')]),
        (f'Simplification turns `sin(0)` into `0` in both modes, and keeps `sin(2)` in both, because the '
         f'value of `sin(2)`, {sin2}, costs more',
         [engine.simplify('sin(0)', mode=m) == '0' for m in MODES]
         + [engine.simplify('sin(2)', mode=m) == 'sin(2)' for m in MODES]
         + [L(Fraction(sin2)) > cs('sin(2)')]),
        ('`0.3000000000000000444` lies between two float64 values. `strict` reads it as the nearer, '
         '`0.30000000000000004`; `permissive` takes the other, whose shortest spelling, `0.3`, is shorter',
         [repr(float('0.3000000000000000444')) == '0.30000000000000004',
          repr(math.nextafter(float('0.3000000000000000444'), 0)) == '0.3',
          abs(Fraction('0.3000000000000000444') - Fraction(0.30000000000000004))
          < abs(Fraction('0.3000000000000000444') - Fraction(0.3)),
          Fraction(0.3) < Fraction('0.3000000000000000444') < Fraction(0.30000000000000004),
          same('0.3000000000000000444', '0.30000000000000004', ('strict',)),
          same('0.3000000000000000444', '0.3', ('permissive',))]),
        ('An engine without rules reads these the same way, so this is reading, not a rewrite',
         [bare.complexity(e, mode=m) == c(e, mode=m)
          for e in ('atanh(tanh(x1))', 'acosh(cosh(x1))', 'rootn(x1^2, 2)', 'sin(0)', 'exp(log(2))',
                    '0.3000000000000000444') for m in MODES]
         + [same_state(bare, 'atanh(tanh(x1))', 'x1', 'permissive'),
            not same_state(bare, 'atanh(tanh(x1))', 'x1', 'strict')]),
        # minus signs
        ('On a number it is the number\'s sign bit: `-2` costs 3.585 bits and `2` costs 2.585',
         [cs('-2') == 3585, cs('2') == 2585]),
        ('On a product it is one bit: `-x1*x2` costs 16 bits and `x1*x2` 15',
         [cs('-x1*x2') == 16000, cs('x1*x2') == 15000]),
        ('`-x1` costs 7 bits, one more than `x1`, and `x1 - x2` costs 16 bits, one more than `x1 + x2`',
         [cs('-x1') == 7000 == cs('x1') + 1000, cs('x1 - x2') == 16000 == cs('x1 + x2') + 1000]),
        ('On `inf`, a minus sign gives the symbol `-inf`, which costs 8 bits, as `inf` does',
         [cs('-inf') == cs('inf') == 8000]),
        ('`-x1 - x2 - x3` is read as `-(x1 + x2 + x3)`, one sign instead of three, and `-(x1 - x2)` as `x2 - x1`',
         [same('-x1 - x2 - x3', '-(x1 + x2 + x3)'), same('-(x1 - x2)', 'x2 - x1'),
          cs('-x1 - x2 - x3') == 22000 == cs('x1 + x2 + x3') + 1000]),
        ('`x1 - x2 - x3` and `-(-x1 + x2 + x3)` keep two signs either way, and both read as `x1 - x2 - x3`',
         [same('x1 - x2 - x3', '-(-x1 + x2 + x3)'), cs('x1 - x2 - x3') == cs('x1 + x2 + x3') + 2000]
         + [engine.simplify(e, mode=m) == 'x1 - x2 - x3'
            for e in ('x1 - x2 - x3', '-(-x1 + x2 + x3)') for m in MODES]),
        ('`sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`, `asinh`, `atanh`, `erf`, and `rootn` with an odd index',
         [same(f'x2*{f}(-x1)', f'-x2*{f}(x1)') == (f in ODD)
          for f, a in dict(engine.operator_arity).items() if a == 1 and f not in ARITHMETIC]
         + [same(f'x2*rootn(-x1, {k})', f'-x2*rootn(x1, {k})') == (k % 2 == 1) for k in (2, 3, 4, 5)]),
        ('`sin(-x1)` is read as `-sin(x1)`, and `x1*sin(-x2)` as `-x1*sin(x2)`. `-tanh(x1 - x2)` is read as '
         '`tanh(x2 - x1)`, one sign instead of two',
         [same('sin(-x1)', '-sin(x1)'), same('x1*sin(-x2)', '-x1*sin(x2)'),
          same('-tanh(x1 - x2)', 'tanh(x2 - x1)'), cs('-tanh(x1 - x2)') == cs('tanh(x1 + x2)') + 1000]),
        ('A minus sign on a function of a number stays with the number: `-sin(2)` is read as `sin(-2)`, and '
         '`-x1*tanh(3)` as `x1*tanh(-3)`',
         [same('-sin(2)', 'sin(-2)'), same('-x1*tanh(3)', 'x1*tanh(-3)'),
          all(engine.simplify('-x1*tanh(3)', mode=m) == 'x1*tanh(-3)' for m in MODES)]),
        ('An odd power takes a minus sign out of its base: `(-x1)^3` is read as `-x1^3`. An even power drops '
         'a minus sign on its base, and `cos`, `cosh` and `abs` drop one on their argument: `(-x1)^2` is '
         'read as `x1^2`, and `cos(-x1)` as `cos(x1)`',
         [same(f'(-{u})^{n}', f'-{u}^{n}') for u in ('x1', 'sin(x1)', 'exp(x1)') for n in (3, 5, -3)]
         + [same(f'(-{u})^{n}', f'{u}^{n}') for u in ('x1', 'sin(x1)', 'exp(x1)') for n in (2, 4, -2)]
         + [same(f'{f}(-x1)', f'{f}(x1)') for f in ('cos', 'cosh', 'abs')]),
        ('so `-(x1 + x2 + x3)` prints as `-x1 - x2 - x3`',
         [engine.simplify('-(x1 + x2 + x3)', mode=m) == '-x1 - x2 - x3' for m in MODES]),
        # the formula
        ('A sum, a product and a power each count once, however many terms or factors they have',
         [cs('x1 + x2 + x3 + x4') == 3000 + 4 * 6000, cs('x1*x2*x3*x4') == 3000 + 4 * 6000]),
        ('The exponent \\(-1\\) of a power, as in `x1/x2` or `1/x1`, is division: it is not a number \\(v\\) '
         'and costs nothing',
         [cs('x1/x2') - cs('x1*x2') == 3000, cs('1/x1') == cs('x1^-1') == 3000 + 6000,
          cs('(x1 + x2)^-1') == 3000 + cs('x1 + x2')]),
        ('\\(0.25\\) is \\(25 \\cdot 10^{-2}\\), and \\(1000\\) is \\(1 \\cdot 10^{3}\\)',
         [decimal_parts(Fraction('0.25')) == (25, -2), decimal_parts(1000) == (1, 3)]),
        ('\\(1/3\\) has none, and neither has \\(7\\), whose \\(k\\) would be 0',
         [decimal_parts(Fraction(1, 3)) is None, decimal_parts(7) is None]),
        ('\\(100/981\\) is \\(1/9.81\\), and its 1 costs \\(\\ell(1) = 1\\) bit',
         [codes(Fraction(100, 981))['reciprocal'] == MILLI + ell(981) + ell(-2), ell(1) == 1000]),
        ('\\(10/27\\) is \\(1/2.7\\), while \\(10/23\\) has no reciprocal code',
         ['reciprocal' in codes(Fraction(10, 27)), 'reciprocal' not in codes(Fraction(10, 23)),
          cs('10/27') == L(Fraction(10, 27)), cs('10/23') == L(Fraction(10, 23)),
          # with a reciprocal code 10/23 would cost less: the bound is what keeps it out
          MILLI + MILLI + ell(23) + ell(-1) < cs('10/23')]),
        ('\\(\\ell(1) = 1\\), \\(\\ell(2) = 1.585\\), \\(\\ell(3) = 2\\)',
         [ell(1) == 1000, ell(2) == 1585, ell(3) == 2000]),
        ('it is never below 1 bit, which matters only for the number 0',
         [ell(0) == 1000, cs('0') == 2000, math.log2(1 + 1) == 1]),
        ('`complexity()` rounds each logarithm to three decimal places before the sum',
         [cs('6.674e-11') == MILLI + ell(6674) + ell(14)]),
        ('A literal kept as written, such as `1e-320`, is measured from its value by the same codes',
         [c('1e-320') == L(Fraction('1e-320')) == 10326]),
        ('So `1000` and `0.001` both cost 4 bits', [cs('1000') == cs('0.001') == 4000]),
        # the symbol table
        ('For sums, products, powers, `rootn` and the inverse and hyperbolic functions, its bits are within '
         'one bit of what their frequencies give in a corpus of 400 templates', []),  # the census test
        ('6 bits, whatever its name and however many variables a formula has',
         [cs('x1') == cs('x12') == cs('x99') == 6000,
          cs(' + '.join(f'x{i}' for i in range(1, 18))) == 3000 + 17 * 6000]),
        ('they cost less than the cheapest formula for either value, `acos(-1)` at 11 bits and `exp(1)` at 8',
         # any other formula holds an operator or a function and a part: at least 3 + 2 bits
         [cs('pi') == cs('e') == 4000 < min(SYMBOLS['sum'], *FUNCTIONS.values()) * MILLI + L(0),
          w('acos(-1)') == 11000, w('exp(1)') == 8000]),
        ('A minus sign costs one bit, the bit that tells an expression from its negation',
         [cs('-x1') - cs('x1') == 1000, cs('-sin(x1)') - cs('sin(x1)') == 1000]),
        ('`<constant>` costs 67 bits: the largest \\(L(v)\\) of a float64 number written in its shortest decimal '
         'spelling is 66.649 bits, the cost of `-8.9002954340287245e-308`, and 67 is that, rounded up',
         [L(Fraction('-8.9002954340287245e-308')) == cs('-8.9002954340287245e-308') == 66649,
          repr(-8.9002954340287245e-308) == '-8.9002954340287245e-308',
          math.ceil(66.649) == SYMBOLS['<constant>'] == 67, cs('<constant>') == 67000]),
        ('costs 67 bits at every occurrence too',
         [cs('<constant_g>') == 67000, cs('<constant_g>*x1 + <constant_g>') == 3000 + 3000 + 67000 * 2 + 6000]),
        ('The table is part of SimpliPy and the same for every engine',
         [bare.complexity(e) == c(e) for e in ('x1', 'pi', 'e', 'inf', 'nan', '<constant>', 'x1 + x2', 'x1*x2',
                                               'x1^x2', '-x1', *(f'{f}(x1)' for f in FUNCTIONS if f != 'rootn'))]),
        ('`x1/x2` costs 3 bits more than `x1*x2`. SimpliPy reads a division as a product with a power, '
         '`x1*x2^-1`, and pays for the power; its exponent \\(-1\\) is free',
         [cs('x1/x2') - cs('x1*x2') == 3000, same('x1/x2', 'x1*x2^-1')]),
        ('`1/x1` is the power `x1^-1` alone, 3 bits more than `x1`',
         [same('1/x1', 'x1^-1'), cs('1/x1') - cs('x1') == 3000]),
        # numbers
        ('`0.5` and `1/2` cost the same', [cs('0.5') == cs('1/2') == 3585]),
        ('Ten is the selector bit and two whole numbers of 1 bit each, 3 bits; seven is the selector bit and '
         '3 bits for 7, 4 bits',
         [ell(1) == 1000, ell(7) == 3000, L(10) == cs('10') == 3000, L(7) == cs('7') == 4000]),
        ('writing the 6 costs 2.807 bits', [ell(6) == 2807]),
        ('`0.5` costs more than `0.1`. One half is cheapest as the fraction \\(1/2\\), while one tenth is '
         '\\(1 \\cdot 10^{-1}\\), as cheap as `10`',
         [cs('0.5') > cs('0.1') == cs('10')]),
        ('`0.001` costs the same as `1000`: both write the whole numbers 1 and 3, and the sign of \\(k\\) is free',
         [cs('0.001') == cs('1000'), decimal_parts(Fraction('0.001')) == (1, -3)]),
        ('`100/981` costs 13.525 bits as \\(1/9.81\\), one bit more than `9.81`; its fraction code would cost '
         '17.598',
         [cs('100/981') == 13525 == cs('9.81') + 1000, MILLI + codes(Fraction(100, 981))['fraction'] == 17598]),
        ('`0.30000000000000004` costs 59.906 bits where `0.3` costs 4',
         [cs('0.30000000000000004') == 59906, cs('0.3') == 4000]),
        ('`3.141592653589793` is measured as the decimal it is, although simplification recognizes it as `pi`',
         [cs('3.141592653589793') == L(Fraction('3.141592653589793')),
          all(engine.simplify('3.141592653589793', mode=m) == 'pi' for m in MODES)]),
        # a fitted formula
        ('A template is measured with its slots, at 67 bits each', [cs('<constant>*x1 + <constant>') == 146000]),
        ('The table shows a template and one fit of it',
         [repr(float(t)) == t for t in ('1.9871384520976654', '0.4140937651248972')]),
        # the written price
        ('`(x1 + x2) + x3` costs 21 bits, as `x1 + x2 + x3` does',
         [w('(x1 + x2) + x3') == w('x1 + x2 + x3') == w('x1 + (x2 + x3)') == 21000]),
        ('in `x1*x2/(4*pi*x3)` the divisor `4*pi*x3` is a product of its own',
         [w('x1*x2/(4*pi*x3)') == 3000 + 6000 + 6000 + 3000 + w('4*pi*x3')]),
        ('`x1/3` is `x1` times the number \\(1/3\\), 13 bits',
         [w('x1/3') == 3000 + 6000 + L(Fraction(1, 3)) == 13000]),
        ('so `3/4` costs 10.322 bits where `0.75` costs 5.322, while `1/2` is one number, 3.585 bits',
         [w('3/4') == 3000 + L(3) + L(Fraction(1, 4)) == 10322, w('0.75') == 5322, w('1/2') == 3585]),
        ('`sqrt(x1)` costs 12 bits written', [w('sqrt(x1)') == 12000 == w('rootn(x1, 2)') - L(2)]),
        ('every operator, function, variable, sign and number written is charged',
         [w('x1 + 0') > w('x1'), w('1*x1') > w('x1'), w('-(-x1)') == w('x1') + 2000]),
        ('Two spellings of one canonical form have one `complexity()` and can have two written prices, and '
         'neither price bounds the other',
         [same('x1*x1', 'x1^2'), w('x1*x1') != w('x1^2'), w('x1 + 0') > cs('x1 + 0'),
          w('x1*x2/(4*pi*x3)') < cs('x1*x2/(4*pi*x3)')]),
        ('`x1*x2/(4*pi*x3)` costs 34.322 bits written and 35.322 in its canonical form, which divides by each '
         'factor apart, `x1*x2/4/pi/x3`',
         [w('x1*x2/(4*pi*x3)') == 34322, cs('x1*x2/(4*pi*x3)') == 35322 == w('x1*x2/4/pi/x3'),
          same('x1*x2/(4*pi*x3)', 'x1*x2/4/pi/x3'),
          all(engine.simplify('x1*x2/(4*pi*x3)', mode=m) == 'x1*x2/4/pi/x3' for m in MODES)]),
        ('simplification can raise it: `x1*(x1 + 1)` costs 20 bits written, and its simplified form, '
         '`x1 + x1^2`, 20.585',
         [w('x1*(x1 + 1)') == 20000, engine.simplify('x1*(x1 + 1)') == 'x1 + x1^2', w('x1 + x1^2') == 20585]),
        # worked examples
        ('Its division by `x3^2` is the power `(x3^2)^-1`, which reading merges into `x3^-2`; the exponent '
         '\\(-2\\) costs 3.585 bits',
         [same('x1/x3^2', 'x1*(x3^2)^-1'), same('x1/x3^2', 'x1*x3^-2'), cs('-2') == 3585]),
        ('In `x1*exp(-x2/x3)`, the minus sign costs one bit',
         [cs('x1*exp(-x2/x3)') - cs('x1*exp(x2/x3)') == 1000]),
        ('`x1^2 + 2*x1*x2 + x2^2` costs more than twice `(x1 + x2)^2`. Both have the same value',
         [cs('x1^2 + 2*x1*x2 + x2^2') > 2 * cs('(x1 + x2)^2'),
          all((a + b) ** 2 == a ** 2 + 2 * a * b + b ** 2 for a in range(-3, 4) for b in range(-3, 4))]),
        ('it costs 91.590 bits instead of 40.695. The decimal costs 57.480 bits, where `2` and `pi` cost 2.585 '
         'and 4, and simplification turns the decimal into `2*pi`',
         [cs('6.283185307179586*rootn(x1/9.81, 2)') == 91590, cs('2*pi*rootn(x1/9.81, 2)') == 40695,
          repr(2 * math.pi) == '6.283185307179586', cs('6.283185307179586') == 57480,
          all(engine.simplify('6.283185307179586*rootn(x1/9.81, 2)', mode=m) == '2*pi*rootn(x1/9.81, 2)'
              for m in MODES)]),
        # calling
        ("In tokens, `pi` and `e` are written with NumPy's names, `np.pi` and `np.e`; a token `pi` costs 6 bits, "
         'as a variable does',
         [c(['np.pi']) == c('pi') == 4000, c(['np.e']) == c('e') == 4000, c(['pi']) == c(['e']) == c('x1') == 6000]),
        ('Both return an integer, in thousandths of a bit',
         [type(c('pi*x1')) is int, type(w('pi*x1')) is int, type(c(['*', 'np.pi', 'x1'])) is int]),
        # what it does not measure
        ('`sin(x1)` costs 12 bits and `asin(x1)` costs 14, with the same number of tokens in the same shape',
         [cs('sin(x1)') == 12000, cs('asin(x1)') == 14000, c(['sin', 'x1']) == 12000, c(['asin', 'x1']) == 14000]),
        # the users, checked against their own documentation, not here
        ('[Flash-ANSR](https://flash-ansr.readthedocs.io/en/stable/getting_started/) ranks its candidates', []),
        ('[srbf](https://srbf.readthedocs.io/en/stable/metrics/) reports the description length of each '
         'predicted and each true formula, and their ratio', []),
    ]
    missing = [snippet for snippet, _ in claims if snippet not in text]
    assert not missing, f'the page no longer says: {missing}'
    for snippet, checks in claims:
        assert all(checks), snippet


# --------------------------------------------------------------------------------------------
# 6. the corpus, and the rules
# --------------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def corpus():
    from simplipy.verify import default_corpus
    rows = [list(row) for row in default_corpus()]
    assert len(rows) == 400
    return rows


def test_the_symbol_table_follows_the_corpus_where_the_page_says(engine, corpus):
    """Sums, products, powers, rootn and the inverse and hyperbolic functions cost within one bit
    of log2(1/f) over the 400 templates, where pi and e never occur and a variable costs more
    than its frequency gives."""
    assert not any(t in ('pi', 'e', 'np.pi', 'np.e') for row in corpus for t in row)
    census = engine._core.ac_node_census(corpus)
    total = sum(census.values())
    page = {'Add': SYMBOLS['sum'], 'Mul': SYMBOLS['product'], 'Pow': SYMBOLS['power'],
            **{f'Fun:{f}': bits for f, bits in FUNCTIONS.items() if f == 'rootn' or bits == 8}}
    for kind, bits in page.items():
        assert abs(math.log2(total / census[kind]) - bits) < 1, kind
    assert math.log2(total / census['Leaf']) < SYMBOLS['variable']


def test_simplification_never_raises_the_description_length_on_the_corpus(engine, corpus):
    raised = 0
    for tokens in corpus:
        for mode in MODES:
            answer = engine.simplify(tokens, mode=mode)
            assert engine.complexity(answer, mode=mode) <= engine.complexity(tokens, mode=mode), (tokens, mode)
        raised += engine.written_complexity(engine.simplify(tokens)) > engine.written_complexity(tokens)
    assert raised > 0  # the written price has no such guarantee


def test_the_rules_do_not_change_a_price(bare):
    for expression, function, mode, printed in PRICE_ROWS:
        assert _price(bare, function, expression, mode) == printed, (expression, function, mode)
