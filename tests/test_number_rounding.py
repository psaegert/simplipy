"""Where the engine turns an exact literal into an f64, it rounds ONCE, to the nearest f64.

The deployed evaluator reads every literal correctly rounded (Python's ``float`` of a
decimal and ``int / int`` true division both round once), so any engine path that reads
a literal as an f64 has to land on the same double. Rounding the numerator and the
denominator separately and then dividing is off by an ulp or two once either leaves 53
bits, and a function of that argument can amplify the slip far beyond an ulp. The nearest
double is certified by exact midpoint tests at every magnitude a 128-bit fraction can have,
tiny ones included (a first version built the midpoints as 128-bit fractions and gave up
below about 2^-11).
"""

import math
import random
from fractions import Fraction

import numpy as np
import pytest
import yaml

from simplipy import Mode
from simplipy.engine import SimpliPyEngine
from conftest import acj_config_path

# Each fraction has a component beyond 53 bits; its correctly rounded f64 differs from
# float(p) / float(q). The last two are below 2^-11, where midpoints need denominators
# beyond 128 bits.
FRACTIONS = [
    (9161892985817857, 100000),
    (2 * 10**29, 426738538271436458205631863649),
    (673107593011939307760027002528, 810572757194796821120128085049),
    (8159658314, 59197280150402860313),
    (1, 3 * 10**37 + 7),
]


def small_decimals(seed: int, n: int) -> list[str]:
    """Shortest-repr decimals spread over magnitudes 1e-20 .. 1e-3."""
    rng = random.Random(seed)
    return [repr(rng.uniform(1, 10) * 10.0 ** -rng.randrange(3, 21)) for _ in range(n)]


@pytest.fixture(scope='module')
def bare():
    return SimpliPyEngine(operators=yaml.safe_load(open(acj_config_path()))['operators'], rules=[])


class TestF64FoldReadsTheNearestDouble:
    """`f64_fold` evaluates a ground function at the f64 nearest to its literal, with the
    system libm the deployed evaluator uses; a fully numeric part is float64's double of it."""

    def test_a_large_argument_folds_to_the_evaluators_value(self, bare) -> None:
        # sin amplifies the double rounding of 9161892985817857 / 10^5 into a 3e-6 error:
        # the fold gave -0.9807961394411915.
        (folded,) = bare.simplify(['sin', '91618929858.17857'], mode=Mode.strict)
        assert float(folded) == math.sin(float('91618929858.17857'))

    # (the last fraction is left out: its fold is not cheaper than the fraction, so it stays)
    @pytest.mark.parametrize('p, q', FRACTIONS[:4])
    @pytest.mark.parametrize('fn', ['log', 'sin', 'atan'])
    def test_every_fold_reads_float64s_double_of_the_part(self, bare, fn, p, q) -> None:
        # `fn(p/q)` spelled with a quotient of two literals is one fully numeric part, valued
        # whole: float64's double of it in the written order, the function of float(p)/float(q),
        # as the deployed evaluator computes it, not of the correctly rounded p/q, which the
        # deployed evaluator does not compute.
        tokens = [fn, '/', str(p), str(q)]
        (folded,) = bare.simplify(tokens, mode=Mode.strict)
        assert float(folded) == getattr(math, fn)(float(p) / float(q))
        deployed = bare.as_callable(tokens, variables=['x0'])
        assert float(folded) == float(np.asarray(deployed(np.array([1.0]))).ravel()[0])

    @pytest.mark.parametrize('fn', ['sin', 'atan'])
    def test_small_arguments_fold_to_the_evaluators_value(self, bare, fn) -> None:
        # e.g. sin(4.7164035732078835e-06) folded to 4.716403573190399e-06, Python gives ...398
        for lit in ['4.7164035732078835e-06', '6.013849055450248e-10'] + small_decimals(0, 150):
            (folded,) = bare.simplify([fn, lit], mode=Mode.strict)
            assert float(folded) == getattr(math, fn)(float(lit)), (fn, lit, folded)


class TestFractionLeaves:
    """A one-token fraction `p/q` is read as Python's `int / int`: correctly rounded."""

    @pytest.mark.parametrize('p, q', FRACTIONS)
    def test_the_constant_folder_reads_the_nearest_double(self, bare, p, q) -> None:
        assert bare.evaluate_constants(['*', f'{p}/{q}', '1']) == [repr(float(Fraction(p, q)))]

    @pytest.mark.parametrize('p, q', FRACTIONS + [
        (10**40 + 1, 3 * 10**40),
        # beyond i128 and 2.27 ulps from float(p) / float(q): a one-ulp bracket misses it
        (88524220207673979580413052837552725604400, 89201998976178365554424057804963117690730),
    ])
    def test_the_interval_leaf_encloses_the_fraction(self, bare, p, q) -> None:
        # The old reader took float(p) / float(q) and bracketed it by one ulp, which
        # missed 673107593011939307760027002528/810572757194796821120128085049 (1.5 ulps
        # away). Components beyond i128 cannot be certified and get a four-ulp bracket.
        box = bare._core.interval_value_set_box([f'{p}/{q}'], [0.0], [1.0])
        lo, hi = box[4], box[5]
        assert Fraction(lo) <= Fraction(p, q) <= Fraction(hi)

    @pytest.mark.parametrize('tok', [
        '10182333997706870151/10000',  # reads ...687.0, denotes ...687.0151
        '2311319199101329.25',  # reads ...329.0
        '9245276796405317/4',
    ])
    def test_a_non_integer_that_reads_as_an_integer_is_not_a_point(self, bare, tok) -> None:
        box = bare._core.interval_value_set_box([tok], [0.0], [1.0])
        value = Fraction(*map(int, tok.split('/'))) if '/' in tok else Fraction(tok)
        assert Fraction(box[4]) <= value <= Fraction(box[5])
        assert box[4] < box[5]

    @pytest.mark.parametrize('tok', ['7', '-12', '2.0', '1e3', '(-1)'])
    def test_an_integer_literal_stays_a_point(self, bare, tok) -> None:
        box = bare._core.interval_value_set_box([tok], [0.0], [1.0])
        assert box[4] == box[5]

    @pytest.mark.parametrize('expression', [
        ['/', '6400000000000', '54365636569181'],
        ['6400000000000/54365636569181'],
        ['+', 'x1', '/', '6400000000000', '54365636569181'],
        ['+', 'x1', '6400000000000/54365636569181'],
    ])
    def test_a_fraction_the_input_spells_reads_as_float64_reads_that_spelling(self, bare, expression) -> None:
        # strict prints the number as the reciprocal codeword `1/8.49463071393453125`, which float64
        # reads at 0.11772142117486133; the input's spelling, a literal over a literal or one
        # fraction token, reads at the fraction's nearest double, 0.11772142117486134
        got = bare.simplify(expression, mode=Mode.strict)
        assert '0.11772142117486134' in got, got
        assert '0.11772142117486133' not in got, got


# Strict's numbers: every number strict builds outside the ground evaluator (a group spread, like terms
# collected, a coefficient or constant term combined, a quotient or a reciprocal placed, a power distributed) is
# float64's value of the operation that builds it on its operands' doubles, or the operation's exact value where that
# is no dearer; never the exact value's nearest double where float64's value is another.


class _Lit:
    """A drawn literal: its spelling, float64's double of it and its exact value."""

    def __init__(self, s: str) -> None:
        self.s, self.d, self.x = s, np.float64(s), Fraction(s)


def _draw_literal(rng: random.Random) -> str:
    """A decimal of 6 to 16 significant digits, magnitudes 1e-3 .. 1e3, no integer."""
    while True:
        v = rng.uniform(1, 10) * 10.0 ** rng.randint(-3, 3)
        s = repr(float(f'{v:.{rng.randint(6, 16)}g}'))
        if not float(s).is_integer():
            return s


def _pow(d, k: int) -> np.float64:
    """The deployed evaluator's `pow` (`numeric::aligned_pow`): numpy's square and reciprocal, else the system libm's
    `pow`, which numpy's own vectorized power need not match bit for bit."""
    if k == 2:
        return d * d
    if k == -1:
        return 1 / d
    return np.float64(math.pow(float(d), k))


def _mul(a, b, c):
    return [(a.d * b.d, a.x * b.x)]


def _add(a, b, c):
    return [(a.d + b.d, a.x + b.x)]


def _div(a, b, c):
    return [(a.d / b.d, a.x / b.x)]


def _spread_divisor(a, b, c):
    """`(x1 + b)/a`: the coefficient `1/a` lands on the product first (`x1/a` where `1/a` is the cheaper spelling,
    float64's `1/a` as a decimal where that is), and the spread then multiplies `b` by it: float64's `b/a`, or `b`
    times that decimal."""
    return [(b.d / a.d, b.x / a.x), (b.d * (1 / a.d), b.x / a.x)]


def _three(a, b, c):
    """Three like terms, as the input nests them: the first two collected first (float64's sum, or their exact sum
    where cheaper), then the third."""
    total = a.x + b.x + c.x
    return [(first + c.d, total) for first in (a.d + b.d, np.float64(float(a.x + b.x)))]


def _power(k):
    return lambda a, b, c: [(_pow(a.d, k), a.x ** k)]


# (path, input, [(operand slots, the readings of the part: [(float64's value, exact value)], a last number)]); each
# step writes float64's value of its operation on its operands as written, or its exact value where cheaper, so a
# number the engine builds in two steps has a reading for each way it may write its first step, and no other
_BUILD_PATHS = [
    ('a group spread, a literal', '{a}*(x1 + {b})', [('ab', _mul, True)]),
    ('a group spread, a coefficient', '{a}*({b}*x1 + x2)', [('ab', _mul, True)]),
    ('a group spread, a negative coefficient', 'x1 - {a}*(x2 - {b})', [('ab', _mul, True)]),
    ('a group spread, a divisor', '(x1 + {b})/{a} + x2', [
        ('a', lambda a, b, c: [(1 / a.d, 1 / a.x)], False),
        ('ab', _spread_divisor, True)]),
    ('a group spread, then a constant term', '{a}*(x1 + {b}) + {c}', [
        ('ab', _mul, False),
        ('abc', lambda a, b, c: [(a.d * b.d + c.d, a.x * b.x + c.x),
                                 (np.float64(float(a.x * b.x)) + c.d, a.x * b.x + c.x)], True)]),
    ('like terms', '{a}*x1 + {b}*x1', [('ab', _add, True)]),
    ('like terms, three', '{a}*x1 + {b}*x1 + {c}*x1', [('abc', _three, True)]),
    ("a product's coefficient", 'x1*{a}*{b}', [('ab', _mul, True)]),
    ("a quotient's coefficient", 'x1*{a}/{b}', [('ab', _div, True)]),
    ('a reciprocal coefficient', 'x1/{a}', [('a', lambda a, b, c: [(1 / a.d, 1 / a.x)], True)]),
    ('a reciprocal times an integer', '3*x1/{a}', [('a', lambda a, b, c: [(3 / a.d, 3 / a.x)], True)]),
    ('a distributed square', '({a}*x1)**2', [('a', _power(2), True)]),
    ('a distributed cube', 'x1*({a}*x2)**3', [('a', _power(3), True)]),
    ('a distributed inverse square', '({a}*x1)**(-2)', [('a', _power(-2), True)]),
    ('a fully numeric product', '{a}*{b} + x1', [('ab', _mul, True)]),
    ('a fully numeric power', 'x1 + {a}**2', [('a', _power(2), True)]),
    ('a negation of like terms', '-({a}*x1) - {b}*x1', [('ab', _add, True)]),
    ('a negation of a group spread', '-({a}*(x1 + {b}))', [('ab', _mul, True)]),
    ('a power of a power', '(abs(x1)**{a})**{b}', [('ab', _mul, True)]),
    ('like bases', 'abs(x1)**{a}*abs(x1)**{b}', [('ab', _add, True)]),
]
_ARITY = {'+': 2, '-': 2, '*': 2, '/': 2, 'pow': 2, 'neg': 1, 'inv': 1, 'abs': 1}


def _tree(tokens: list[str]):
    it = iter(tokens)

    def node():
        head = next(it)
        return (head, tuple(node() for _ in range(_ARITY.get(head, 0))))
    return node()


def _tokens(n) -> list[str]:
    return [n[0]] + [t for k in n[1] for t in _tokens(k)]


def _exact(token: str):
    """The exact value of a number token (a decimal, or the one token of a fraction `p/q` or of a reciprocal `1/c`),
    else None."""
    num, _, den = token.partition('/')
    try:
        return Fraction(num) / Fraction(den) if den else Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def _numeric(n) -> bool:
    head, kids = n
    if kids:
        return all(_numeric(k) for k in kids)
    return _exact(head) is not None


def _value(n):
    """(float64's value as the deployed evaluator reads it, the exact value or None) of a numeric node; a one-token
    number reads at its nearest double."""
    head, kids = n
    if not kids:
        x = _exact(head)
        return (np.float64(float(x)) if '/' in head else np.float64(head)), x
    vals = [_value(k) for k in kids]
    (d0, x0), *rest = vals
    if head == 'neg':
        return -d0, -x0
    if head == 'inv':
        return 1 / d0, (1 / x0 if x0 else None)
    (d1, x1), = rest
    if head == '+':
        return d0 + d1, x0 + x1
    if head == '-':
        return d0 - d1, x0 - x1
    if head == '*':
        return d0 * d1, x0 * x1
    if head == '/':
        return d0 / d1, (x0 / x1 if x1 else None)
    exact = x0 ** int(x1) if x1.denominator == 1 and (x0 or x1 > 0) else None
    return (_pow(d0, int(d1)) if exact is not None else np.power(d0, d1)), exact


def _numeric_parts(n, out):
    """The answer's own numbers: its maximal fully numeric subtrees, and a coefficient spelled as a divisor, `x/d` the
    coefficient `1/d` and `n*x/d` the coefficient `n/d`."""
    head, kids = n
    if _numeric(n):
        out.append(n)
    elif head == '/' and _numeric(kids[1]):
        num, den = kids
        if num[0] == '*' and _numeric(num[1][0]):
            out.append(('/', (num[1][0], den)))
            _numeric_parts(num[1][1], out)
        else:
            out.append(('/', (('1', ()), den)))
            _numeric_parts(num, out)
    else:
        for k in kids:
            _numeric_parts(k, out)
    return out


def _admitted(engine, part, readings) -> bool:
    """Is the answer's numeric `part` float64's value of the input part (one of its `readings`), or the part's exact
    value no dearer than float64's value as a decimal? A coefficient written as a divisor is priced as its one token,
    `1/d` or, of two integers, `n/d`."""
    d, x = _value(part)
    spelled = _tokens(part)
    while spelled and spelled[0] == 'neg':
        spelled = spelled[1:]
    spelled = [spelled[0].lstrip('-')] + spelled[1:]
    if len(spelled) == 3 and spelled[0] == '/' and (spelled[1] == '1' or all(t.isdigit() for t in spelled[1:])):
        spelled = [f'{spelled[1]}/{spelled[2]}']
    for yd, yx in readings:
        if abs(float(d)) == abs(float(yd)):
            return True
        if x is not None and abs(x) == abs(yx) and engine.complexity(spelled, mode=Mode.strict) <= \
                engine.complexity([repr(abs(float(yd)))], mode=Mode.strict):
            return True
    return False


def _build_violations(engine, path, template, parts, rng):
    """The strict answer to one drawn input of `template`, checked both ways: each of the answer's own numeric parts
    that is no input literal is admitted for some part of the input, and each final part of the input whose operands
    the answer no longer all holds is admitted by some numeric part of the answer. The answer is its own fixpoint."""
    lits = {k: _Lit(_draw_literal(rng)) for k in 'abc'}
    expression = template.format(**{k: v.s for k, v in lits.items()})
    tokens = ['pow' if t == '**' else t for t in engine.infix_to_prefix(expression)]
    answer = engine.simplify(tokens, mode=Mode.strict)
    problems = []
    if engine.simplify(answer, mode=Mode.strict) != answer:
        problems.append('no fixpoint')
    readings = {slots: f(*lits.values()) for slots, f, _ in parts}
    inputs = {(abs(v.x)) for v in lits.values()}
    own = [p for p in _numeric_parts(_tree(list(answer)), [])
           if _value(p)[1] is None or (abs(_value(p)[1]) not in inputs and _value(p)[1].denominator != 1)]
    for p in own:
        if not any(_admitted(engine, p, r) for r in readings.values()):
            problems.append(f'answer part {" ".join(_tokens(p))} is no admitted value of any input part')
    leaves = {t.lstrip('-') for t in answer}
    for slots, _, final in parts:
        if final and not all(lits[k].s in leaves for k in slots) \
                and not any(_admitted(engine, p, readings[slots]) for p in own):
            problems.append(f'input part {slots} has no admitted value in the answer')
    return [f'{path}: {expression} -> {" ".join(answer)}: {m}' for m in problems]


class TestStrictBuildsEveryNumberAtFloat64sValue:
    """Strict's numbers on every path strict builds a number outside the ground evaluator, both ways: input
    parts to the answer's numbers and the answer's own numeric parts to the input's."""

    @pytest.mark.parametrize('path, template, parts', _BUILD_PATHS, ids=[p[0] for p in _BUILD_PATHS])
    def test_every_number_is_float64s_value_or_the_exact_value(self, bare, path, template, parts) -> None:
        rng = random.Random(f'r3a:{path}')
        problems = [m for _ in range(40) for m in _build_violations(bare, path, template, parts, rng)]
        assert not problems, '\n'.join(problems[:10])

    @pytest.mark.parametrize('expression, answer, never', [
        # a witness: float64's product, not the exact
        # product's nearest double 4.068063675227544, on the spread path as on the others
        ('0.9998480063522432*(x1 + 4.068682089059823)', None, '4.068063675227544'),
        ('x1*0.9998480063522432*4.068682089059823', ['*', '4.0680636752275445', 'x1'], '4.068063675227544'),
        ('0.9998480063522432*4.068682089059823 + x1', ['+', 'x1', '4.0680636752275445'], '4.068063675227544'),
        # the exact value where it is cheaper: float64's 0.1*0.2 is 0.020000000000000004, 3*0.1 0.30000000000000004
        ('0.1*0.2 + x1', ['+', 'x1', '0.02'], '0.020000000000000004'),
        ('3*(x1 + 0.1)', None, '0.30000000000000004'),
        # at equal price, the real value: float64's 2.6270042399318903 prices the same
        ('0.6161904304948905*x1 + 2.010813809437*x1', ['*', '2.6270042399318905', 'x1'], '2.6270042399318903'),
    ])
    def test_the_witness_rows(self, bare, expression, answer, never) -> None:
        got = bare.simplify(bare.infix_to_prefix(expression), mode=Mode.strict)
        if answer is not None:
            assert got == answer, got
        assert never not in got, got
