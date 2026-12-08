# mypy: ignore-errors
#!/usr/bin/env python
"""The contract judge: `holds(L, R, mode)` for a rewrite rule, on THE TABLE.

A single implementation of the criterion (below): every soundness
instrument (the rule-completeness gate, the mine's gates, verify-mine) reads it. Every value at a
point is THE TABLE's (`rust/table.rs`, read through `_core.TableExpr`): the reals' exact or
high-precision values with the limit rule at poles and infinite arguments (`log(0)` is -inf,
`pow(-inf, 0)` is 1, `mod(0, inf)` is undefined) and a division by zero undefined however it is
written (`1/0`, `pow(0, -2)`, `mod(1, 0)`), and f64's evaluator values with the range
standard. The judge keeps its procedure -- the precision ladder, the constant
fitting, the sampled points -- and owns none of the values.

The criterion, per mode:
  - (a) agreement: at every binding the sorts quantify over where `L` has a value, finite or
    infinite, `R` has an agreeing one (real: equal; f64: FLOAT64'S AGREEMENT, both undefined, the
    same infinity, or both finite and at most 8 units in the last place apart, the two zeros one
    value, or the true value at a range event). A disagreement at any such point fails the rule,
    whatever its measure: an infinity is a value like any other, and an enclosing `atan` or `1/.`
    turns it into a finite one.
  - (b) no invented function: the bindings where `L` is undefined and `R` has a value form a
    set of measure zero, one that lies on lower-dimensional cells of the interval layer's
    partition of the real input space. A certified cell of positive measure, each cell read in
    the mode's values (`_core.table_extension_width`; in f64 a saturation plateau is such a
    cell), refuses the rule, never a fraction of a grid. In f64 an extension at a double the
    judge reads is a null event only where it is isolated along a `?` slot (its neighbouring
    doubles are no extension). A `_` slot bound to +-inf or NaN is a point of its sort's
    domain: nothing is excused there.
  - the range standard (f64): at a point where an operation of a side overflows or underflows,
    that side's value is float64's or its true value, the reals' value of the whole side there.
    So `-I_1(x) + I_1(x)`, which float64 evaluates at x = 800 to -inf + inf = NaN, has the value
    0 there, and `besseli(1, -x) + besseli(1, x) -> 0` agrees at that point. A range event is an
    infinite double where the true value is finite, or a zero or subnormal one where it is
    nonzero; a kernel's NaN is float64's value, not a range event: `besseli(1, x)` is NaN for
    0 < |x| <= 2.2250738585072014e-308, so the same rule gives a value where float64's left side
    has none on an interval, and it holds in permissive alone.
  - permissive: clause (a) alone, over the real-valued bindings (every slot any real number).
  - constants are independent symbols; at constants where `L` is not finite nothing is owed.
  - a ground rule has one point, and no tolerance: if `L` is undefined, `R` must be too.

Precision honesty:
  - Battery points are exact table values (pi/2 is pi/2, rebuilt per rung); f64 renderings of
    transcendentals are NOT the contract's points.
  - Every non-eq point verdict is CONFIRMED at a second rung; rung disagreement ->
    Unresolved (the point is skipped, never convicted).
"""
import contextlib
import functools
import itertools
import math
import struct
import re
import threading
from fractions import Fraction
from typing import Any
import mpmath as _mpmath
import numpy as np
from mpmath import isnan as misnan, isinf as misinf
from mpmath.libmp import from_rational as _from_rational

from . import _exact
from ._modes import MODES, ModeKeyed, judge_mode
from .. import operators as _operators


class _Registers(threading.local):
    """THE JUDGE'S STATE, ONE PER THREAD, so that concurrent judgments neither share nor see each
    other's: the mpmath context a judgment computes in (`context`, None outside one), this
    thread's context, built once (`owned`), and the scratch registers of one judgment -- the
    snaps a table reading met (`snaps`), the intermediates' magnitudes a ladder sizes its rungs
    by and the least distance of a bounded function inside its band to its bound (`mag_sink`),
    the left side's kind at the last point resolved (`lhs_kind`) and the
    precision the last polished witness is good to (`polish_dps`)."""

    def __init__(self) -> None:
        self.context: Any = None
        self.owned: Any = None
        self.snaps = 0
        self.mag_sink: list = []
        self.lhs_kind: Any = None
        self.polish_dps: Any = None


_LOCAL = _Registers()


class _Precision:
    """mpmath's context as the judge reads it: the judgment's own while one runs in this thread
    (`_own_precision`), else mpmath's global one (the judge's parts called on their own read
    the caller's precision, as before)."""
    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        return getattr(_LOCAL.context or _mpmath.mp, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(_LOCAL.context or _mpmath.mp, name, value)


mp: Any = _Precision()


@contextlib.contextmanager
def _own_precision():
    """A judgment's precision and registers are its own: the thread's mpmath context, at the
    default precision, and empty registers, for the judgment's duration. A caller's
    `mpmath.mp` is never touched, and concurrent judgments in other threads never meet. A
    judgment inside one keeps the outer one's context and restores its precision."""
    if _LOCAL.context is not None:
        dps = _LOCAL.context.dps
        try:
            yield
        finally:
            _LOCAL.context.dps = dps
        return
    if _LOCAL.owned is None:
        _LOCAL.owned = _mpmath.MPContext()
    _LOCAL.owned.dps = 15
    _LOCAL.context = _LOCAL.owned
    _LOCAL.snaps, _LOCAL.mag_sink, _LOCAL.lhs_kind, _LOCAL.polish_dps = 0, [], None, None
    try:
        yield
    finally:
        _LOCAL.context = None


def _mpmath_mpf(v: Any = 0) -> Any:
    """mpmath's own `mpf` constructor, in the judge's context (`mp`)."""
    return mp.mpf(v)


def mpf(v: Any = 0) -> Any:
    """mpmath's `mpf` in the judge's context (`mp`), a `Fraction` read through its numerator and
    denominator and rounded once at the working precision: mpmath before 1.4 builds no `mpf`
    from a `Fraction`, and the judge runs on every mpmath the package supports (1.3 among
    them)."""
    if isinstance(v, Fraction):
        return mp.make_mpf(_from_rational(v.numerator, v.denominator, mp.prec, 'n'))
    return _mpmath_mpf(v)

# No `np.seterr(all='ignore')` here -- that call is PROCESS-WIDE and ran at
# import, silently changing the embedder's numpy error handling because this module
# was imported. The deployed-check evaluator scopes `np.errstate` around its own
# operator applications instead (see `d_eval`); the host's configuration survives.
F = np.float64

try:  # the CORE serialization language, read from the engine's own table:
    from simplipy._core import core_serialization_ops as _core_ops  # type: ignore[attr-defined]
    _CORE_ARITY = {t: s['arity'] for t, s in _core_ops().items()}
except Exception:  # pragma: no cover  (missing/unbuilt extension)
    _CORE_ARITY = {}

#: The judge's vocabulary is DELIBERATELY broader than the engine's: it keeps the deleted
#: 0.11 hyper-operator spellings, because a generation-2 config may still declare those
#: names as operators (the mining test vocabularies declare `pow2`, and the Rust evaluator
#: has kernels for them), so rules spelled with them stay judgeable (pinned by
#: `test_legacy_hyperop_spellings_remain_judgeable`). Only the CORE half is derived --
#: that is the half that must never drift from the engine; the rest is this module's own
#: and is listed explicitly.
ARITY = {**_CORE_ARITY,
         'abs': 1, 'exp': 1, 'log': 1,
         'sin': 1, 'cos': 1, 'tan': 1, 'asin': 1, 'acos': 1, 'atan': 1,
         'sinh': 1, 'cosh': 1, 'tanh': 1, 'asinh': 1, 'acosh': 1, 'atanh': 1,
         'pow2': 1, 'pow3': 1, 'pow4': 1, 'pow5': 1,
         'pow1_2': 1, 'pow1_3': 1, 'pow1_4': 1, 'pow1_5': 1,
         'div2': 1, 'div3': 1, 'div4': 1, 'div5': 1,
         'mult2': 1, 'mult3': 1, 'mult4': 1, 'mult5': 1,
         # the 0.15 heads
         'floor': 1, 'ceil': 1, 'erf': 1, 'erfc': 1, 'harmonic': 1,
         'max': 2, 'min': 2, 'mod': 2, 'atan2': 2,
         'besselj': 2, 'bessely': 2, 'besseli': 2, 'besselk': 2}
SLOT_RE = re.compile(r'^([?!_$])(\d+)$')

#: A dummy variable `x<k>`, which the judge reads as the data slot `?<k>`.
DUMMY_RE = re.compile(r'^x(\d+)$')

#: A variable's name as the judge reads one: a letter, then letters, digits or underscores.
_NAME_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_]*$')


def slot_key(t):
    """The slot a token reads as: a slot (`?0`, `_1`, ...) is itself, a dummy variable `x<k>` is
    the data slot `?<k>`; None for any other token."""
    if SLOT_RE.match(t):
        return t
    m = DUMMY_RE.match(t)
    return f'?{m.group(1)}' if m else None


def _well_formed(tokens):
    """Is `tokens` one prefix expression, every token that is no operator a leaf?"""
    need = 1
    for t in tokens:
        if need == 0:
            return False
        need += ARITY.get(t, 0) - 1
    return need == 0


def variables_as_dummies(lhs, rhs):
    """The rule `lhs -> rhs` with every variable spelled as a dummy `x<k>`, so that what a variable
    is called decides nothing, as in the engine: a variable is a name that is no operator, no
    literal, no `<constant>` and no slot (`v1`, `x_1`, `alpha`), and each that is no dummy takes, in
    order of first appearance over both sides, the dummy past every dummy the rule holds. A name
    the judge reads as nothing else is a variable; any other token stays as it is (and is refused
    as a shape where it is read). A side that is no expression with its names read as variables
    keeps its names, so its refusal names the token the judge cannot read (`frobnicate x0`)."""
    if not (_well_formed(lhs) and _well_formed(rhs)):
        return list(lhs), list(rhs)
    taken = [int(m.group(1)) for t in list(lhs) + list(rhs) if (m := DUMMY_RE.match(t))]
    nxt = max(taken) + 1 if taken else 0
    rename = {}
    for t in list(lhs) + list(rhs):
        if t in rename or t in ARITY or slot_key(t) is not None or not _NAME_RE.match(t):
            continue
        try:
            literal_value(t)
            continue
        except UnsupportedToken:
            pass
        rename[t] = f'x{nxt}'
        nxt += 1
    if not rename:
        return list(lhs), list(rhs)
    return [rename.get(t, t) for t in lhs], [rename.get(t, t) for t in rhs]

#: The 0.15 heads. A rule spelled with one answers to the core's f64 bar for its float64
#: realisation (`_core.f64_bar`, ANDed into `realised` by `judge_rule`): float64 parts from the
#: reals at a step head's jump (`floor(x + 1)` at x = -1e-17), at a zero's sign `atan2` reads,
#: and at a pole of `harmonic`, points the battery and the grid below do not reach.
NEW_HEADS = frozenset({'floor', 'ceil', 'erf', 'erfc', 'harmonic', 'max', 'min', 'mod', 'atan2',
                       'besselj', 'bessely', 'besseli', 'besselk'})


class Unresolved(Exception):
    """the point cannot be judged honestly at working precision -- skip, never convict"""


#: The ordinary working precision, and the ceiling an operand-scaled escalation may
#: reach. Past the ceiling a point is UNRESOLVED -- never convicted -- because the
#: judge has run out of evidence, and "skip, never convict" is the house rule.
BASE_DPS = 50
MAX_DPS = 2000


def source_defined(value):
    """THE CONSTANT-COLLAPSE CRITERION, the one definition every gate reads: is the SOURCE
    defined at this value, i.e. finite (element-wise over an array; mpmath values too)?

    A target `<constant>` is fitted to data, and a fitted expression is finite on the data,
    so a source constant at which the source is NaN or infinite is never the fit. A collapse
    therefore owes a witness exactly where the source is finite, and nothing elsewhere: the
    evidence gate's rule, which counts source-finite rows only. `acos(c) -> c` holds for
    |c| <= 1 and is vacuous beyond. A source finite at no probed constant
    (`log(neg(cosh(c)))`) has no evidence at all and gets no rule. Read by the witness fit
    below (`_fit_target_env`), the sort ladder's ground tier and the const-bearing witness
    bar (`simplipy.promotion`)."""
    with np.errstate(over='ignore', invalid='ignore'):
        return np.isfinite(np.asarray(value, dtype=np.float64))


# ---------------------------------------------------------------- literal acceptor
class UnsupportedToken(ValueError):
    """a leaf token outside the accepted numeric grammar -- REFUSED, never evaluated.

    This module adjudicates rule sets it did not produce (`verify_ruleset` documents a
    path to a JSON file as input), so a leaf token is untrusted data, not code. The
    grammar below is the whole of what a literal may be; anything else is refused
    fail-closed and the rule is bucketed UNSUPPORTED-SHAPE."""


#: the longest literal read: a fraction of two 4,300-digit components, signs and parentheses
_MAX_LITERAL_CHARS = 2 * 4300 + 8

try:  # THE TABLE: each mode's values, defined once in the compiled core (`rust/table.rs`)
    from simplipy import _core as _table  # type: ignore[attr-defined]
    _TABLE_OK = hasattr(_table, 'TableExpr')
except Exception:  # pragma: no cover  (missing/unbuilt extension)
    _table, _TABLE_OK = None, False


def literal_value(t):
    """The exact value a literal token denotes, as THE TABLE reads it in real
    (`_core.table_literal_real`): a decimal or `p/q` numeral as the exact `Fraction` it spells
    (`-0.1` is -1/10, not the double 0.1000000000000000055511151231257827), `np.pi` and
    `np.e` as their constants, the `float("...")` spellings as the infinities and NaN. Total:
    a value or a refusal (`UnsupportedToken`), never an `eval`. A rule file is untrusted input,
    so the spelling is bounded before anything is built: more than 4,300 digits or a decimal
    exponent beyond 1,000,000 is refused (every spelling the engine emits reads: it keeps a
    written `2.827881176741212e-244756` as it is)."""
    if len(t) > _MAX_LITERAL_CHARS:
        raise UnsupportedToken(f'literal too long to read: {t[:40]!r}...')
    spec = _table.table_literal_real(t)
    if spec is None:
        raise UnsupportedToken(f'not an accepted literal: {t!r}')
    kind, a, b = spec
    if kind == 'q':
        return Fraction(int(a), int(b))
    if kind == 'd':  # m * 10^k, an exponent past the exact readers' 4,000 (at most 1e6)
        k = int(b)
        return Fraction(int(a)) * (Fraction(10) ** k)
    if kind == 'pi':
        return math.pi
    if kind == 'e':
        return math.e
    if kind == 'inf':
        return math.inf if a == '+' else -math.inf
    return math.nan


# ---------------------------------------------------------------- parse
def _constant_names(tokens, cname, number):
    """The name of each `<constant>` of `tokens`, in order: `cname` for all of them, or with
    `number` one symbol each (`<C_L>` gives `<C_L0>`, `<C_L1>`, ...: every constant is its own
    symbol)."""
    names, k = [], 0
    for t in tokens:
        if t == '<constant>':
            names.append(f'{cname[:-1]}{k}>' if number else cname)
            k += 1
    return names


def parse(tokens, cname='<C>', arity=None, number=False):
    arity = ARITY if arity is None else arity
    consts = iter(_constant_names(tokens, cname, number))
    toks = [next(consts) if t == '<constant>' else t for t in tokens]
    pos = 0

    def rec():
        nonlocal pos
        t = toks[pos]; pos += 1
        if t in arity:
            return (t,) + tuple(rec() for _ in range(arity[t]))
        if SLOT_RE.match(t) or t.startswith('<C'):
            return ('slot', t)
        if DUMMY_RE.match(t):
            return ('slot', slot_key(t))
        return ('lit', literal_value(t), t)

    tree = rec()
    if pos != len(toks):
        raise ValueError('trailing tokens')
    return tree


def slots_of(tokens, cname='<C>', number=False):
    out = {}
    consts = iter(_constant_names(tokens, cname, number))
    for t in tokens:
        m = SLOT_RE.match(t)
        if m:
            out[t] = m.group(1)
        elif DUMMY_RE.match(t):
            out[slot_key(t)] = '?'
        elif t == '<constant>':
            out[next(consts)] = 'c'
    return out


# ---------------------------------------------------------------- contract evaluator
NAN, PINF, NINF = mpf('nan'), mpf('inf'), mpf('-inf')


class TV:
    """A value THE TABLE carries exactly -- a rational, a rational multiple of pi, e, an infinity
    or undefined -- as its interchange spec `(kind, a, b)` (`table::val_spec`). The judge binds
    the sorts' atoms and the constant battery as `TV`s, so a point the table decides is decided
    (`asin(1)` is exactly pi/2, and `tan` there a pole). `float()` is its nearest double, `+v`
    is `v`, and arithmetic is mpmath's on its reading at the current precision."""
    __slots__ = ('spec',)

    def __init__(self, spec):
        self.spec = tuple(spec)

    def mpf(self):
        return _from_spec(self.spec)

    def __float__(self):
        kind, a, b = self.spec
        if kind == 'q':
            return float(Fraction(int(a), int(b)))
        if kind == 'inf':
            return math.inf if a == '+' else -math.inf
        if kind == 'nan':
            return math.nan
        with mp.workdps(40):
            return float(_from_spec(self.spec))

    def __pos__(self):
        return self

    def __neg__(self):
        return -self.mpf()

    def __repr__(self):
        return f'TV{self.spec}'

    def __eq__(self, other):
        return isinstance(other, TV) and self.spec == other.spec

    def __hash__(self):
        return hash(self.spec)

    def _other(self, o):
        return o.mpf() if isinstance(o, TV) else o

    def __add__(self, o):
        return self.mpf() + self._other(o)

    def __radd__(self, o):
        return self._other(o) + self.mpf()

    def __sub__(self, o):
        return self.mpf() - self._other(o)

    def __rsub__(self, o):
        return self._other(o) - self.mpf()

    def __mul__(self, o):
        return self.mpf() * self._other(o)

    def __rmul__(self, o):
        return self._other(o) * self.mpf()

    def __truediv__(self, o):
        return self.mpf() / self._other(o)

    def __rtruediv__(self, o):
        return self._other(o) / self.mpf()

    def __lt__(self, o):
        return self.mpf() < self._other(o)

    def __gt__(self, o):
        return self.mpf() > self._other(o)


def tv_of_float(x):
    """A double as the exact value it is (`Fraction(x)`), or its infinity / NaN."""
    x = float(x)
    if x != x:
        return TV(('nan', '', ''))
    if math.isinf(x):
        return TV(('inf', '+' if x > 0 else '-', ''))
    q = Fraction(x)
    return TV(('q', str(q.numerator), str(q.denominator)))


def _spec(v):
    """A binding's interchange spec: a `TV` as it is, an mpf as its exact binary value, a
    float, int or Fraction as the exact number it is."""
    if isinstance(v, TV):
        return v.spec
    if isinstance(v, (Fraction, int)) and not isinstance(v, bool):
        q = Fraction(v)
        return ('q', str(q.numerator), str(q.denominator))
    if not hasattr(v, '_mpf_'):
        return tv_of_float(v).spec
    if misnan(v):
        return ('nan', '', '')
    if misinf(v):
        return ('inf', '+' if v > 0 else '-', '')
    sign, man, exp, _bc = v._mpf_
    if man == 0:
        return ('q', '0', '1')
    return ('m', ('-' if sign else '') + format(int(man), 'x'), str(exp))


def _from_spec(spec):
    """A spec's value as an mpf at the current precision."""
    kind, a, b = spec
    if kind == 'q':
        return mpf(int(a)) if b == '1' else mpf(int(a)) / mpf(int(b))
    if kind == 'pi':
        return mpf(int(a)) * mp.pi / mpf(int(b))
    if kind == 'e':
        return +mp.e
    if kind == 'inf':
        return PINF if a == '+' else NINF
    if kind == 'nan':
        return NAN
    if kind == 'd':
        return mpf(int(a)) * mpf(10) ** int(b)
    return mp.ldexp(mpf(int(a, 16)), int(b))


def _tree_tokens(tree, names, extra):
    """`tree` back as prefix tokens for the table: a slot is its name, a literal its spelling
    (or, built without one, its exact value), and a literal holding an mpf a hidden name whose
    value rides in `extra`."""
    op = tree[0]
    if op == 'slot':
        names.setdefault(tree[1], None)
        return [tree[1]]
    if op == 'lit':
        if len(tree) > 2:
            return [tree[2]]
        v = tree[1]
        if isinstance(v, float) and v == math.pi:
            return ['np.pi']
        if isinstance(v, float) and v == math.e:
            return ['np.e']
        if isinstance(v, (Fraction, int, float)) and not isinstance(v, bool):
            if isinstance(v, float) and (v != v or math.isinf(v)):
                return ['float("nan")' if v != v else
                        ('float("inf")' if v > 0 else 'float("-inf")')]
            q = Fraction(v)
            return [f'{q.numerator}/{q.denominator}']
        name = f'<lit{len(extra)}>'
        extra[name] = v
        names.setdefault(name, None)
        return [name]
    out = [op]
    for child in tree[1:]:
        out += _tree_tokens(child, names, extra)
    return out


_COMPILED: dict = {}


def _compiled(tree):
    """`tree` compiled against the table (`_core.TableExpr`), with its free names in order and
    the values of its hidden literal names. Cached per tree."""
    hit = _COMPILED.get(tree)
    if hit is None:
        names, extra = {}, {}
        tokens = _tree_tokens(tree, names, extra)
        expr = _table.TableExpr(tokens, list(names), dict(ARITY))
        hit = (expr, tuple(names), extra)
        if len(_COMPILED) > 50_000:
            _COMPILED.clear()
        _COMPILED[tree] = hit
    return hit


def c_eval(tree, env):
    """Evaluate under the contract semantics: THE TABLE's real values (`_core.TableExpr`), at the
    current precision. `env` binds each slot to a `TV`, an mpf or a number. Raises `Unresolved`
    where the table cannot judge the point honestly at this precision; records a snap
    (`_LOCAL.snaps`) and the intermediates' magnitudes (`_LOCAL.mag_sink`) for the ladder."""
    expr, names, extra = _compiled(tree)
    args = [_spec(extra[n] if n in extra else env[n]) for n in names]
    spec, unresolved, snapped, inf_node, mag, small, band = expr.eval_real(args, mp.dps)
    if snapped:
        _LOCAL.snaps += 1
    if _LOCAL.mag_sink:
        m, sm, bd = _from_spec(mag), _from_spec(small), _from_spec(band)
        if m > _LOCAL.mag_sink[-1][0]:
            _LOCAL.mag_sink[-1][0] = m
        if sm != 0 and (_LOCAL.mag_sink[-1][1] == 0 or sm < _LOCAL.mag_sink[-1][1]):
            _LOCAL.mag_sink[-1][1] = sm
        if bd != 0 and (_LOCAL.mag_sink[-1][2] == 0 or bd < _LOCAL.mag_sink[-1][2]):
            _LOCAL.mag_sink[-1][2] = bd
    if unresolved:
        raise Unresolved()
    return _from_spec(spec)


#: A reading at float resolution not taken yet (`_float_reading` gives None where it reads nothing).
_UNASKED = object()


def _float_resolution(tl, tr, env, extends=False):
    """PERMISSIVE'S READING AT FLOAT RESOLUTION of `tl` against `tr` at the point `env()`
    builds (`_float_reading`), the two sides' values as the doubles nearest to them: True where they
    agree (within 8 units in the last place), or, with `extends`, where the left side has no value
    there (permissive may give one); False where they disagree; None where nothing was read."""
    reading = _float_reading(tl, tr, env)
    if reading is None:
        return None
    return reading == 'agree' or (extends and reading == 'extends')


def _float_reading(tl, tr, env, enclosure_only=False):
    """THE READING AT FLOAT RESOLUTION of `tl` against `tr` at the point `env()` builds
    (`_core.table_float_resolution`), the two sides' values as the doubles nearest to them: 'agree'
    where they agree (within 8 units in the last place), 'extends' where the left side has no value
    there and the right side has one, 'differ' where they disagree otherwise, None where nothing was
    read. Permissive's own criterion reads a point so, and so does strict's second reading at a
    point the reals read nowhere else (`kind_holds`).

    Running out of precision never reads as equality. The reading is decided by a rigorous
    bound first, the interval layer's enclosure of both sides at the point (`x^2 + 1 + 1e-3000`
    agrees with `x^2 + 1` at every point, whose reals' readings would demand 6,050 digits), else
    by the table's readings at the precision the point's magnitudes demand and at twice that (a
    bounded function inside its boundary band reads as the working float's value at the root,
    `tanh(cosh(-10))` as 1, and below another head at the precision its distance to the bound
    demands, `ceil(erf(-10))` as 0 at 140 digits, never as `ceil(-1)`); a point that demands more
    than the ceiling is unread (`((x + 1e-3000) - x) * 1e3000`, 1 in the reals and 0 at any
    affordable precision). With `enclosure_only`, the enclosure alone: 'agree', 'differ', or None
    where it cannot tell."""
    def exact(v):
        # a binding that holds a double is that double exactly, a point of the enclosure
        if hasattr(v, '_mpf_') and not (misnan(v) or misinf(v)) and mpf(float(v)) == v:
            return Fraction(float(v))
        return v

    names, extra = {}, {}
    tokens = [_tree_tokens(t, names, extra) for t in (tl, tr)]
    order = list(names)
    # the bindings at the ordinary working precision at least: a fitted witness re-rounded at a
    # caller's float precision (15 digits) is off by its last place, which a cancellation in the
    # rule magnifies past float resolution (`c - acos(x) -> d + asin(x)` at c = 0.01, x = 1)
    with mp.workdps(max(mp.dps, BASE_DPS)):
        e = env()
        # read inside: a lazy constant (`mp.pi`, a battery constant) takes its value at the
        # precision it is read at
        try:
            specs = [_spec(exact(extra[n] if n in extra else e[n])) for n in order]
        except KeyError:
            return None
    reading = _table.table_float_resolution(tokens[0], tokens[1], order, specs, dict(ARITY),
                                            enclosure_only=enclosure_only)
    if reading is None:
        return None
    kind, a, b = reading
    if kind in ('agree', 'differ'):
        return kind
    if _table.table_f64_agree(a, b) == 'eq':
        return 'agree'
    return 'extends' if a != a else 'differ'


def _required_dps(mag, small=None):
    """Precision that a cancellation between intermediates of size `mag` (the largest)
    and `small` (the smallest nonzero) can demand.

    Adding two numbers of magnitude 10^k whose true sum is 10^-k destroys about 2k
    significant digits, so the working precision has to carry them before any correct
    digit survives. Measured against the case that motivated this: at t = -20,
    `cosh(25t) + sinh(25t)` has intermediates near e^500 ~ 10^217, and the sum only
    becomes representable somewhere past dps 400 -- which is what `2 * 217 + 50` gives.

    A SMALL INTERMEDIATE COSTS THE SAME AS A LARGE ONE, and for the same reason: it is
    the RATIO the precision has to carry, not the size. `cos x = 1 - x^2/2 + ...` at
    x = exp(-300) = 5.1e-131 puts the whole content of the answer 261 digits below the 1
    it sits next to, so the output is exactly 1.0 at dps 50, at dps 120 and at dps 250,
    and `acos` of that is 0 at all three. Three rungs reading a manufactured 0 is not
    three opinions; it convicted `acos(cos(exp(c))) -> c_t`, true for every c by
    construction. Sized from the small end, rung 2 lands at 312 and the identity
    resolves.

    Derived, not tuned: the 2 is the two-sided digit loss, `k` is measured from the
    actual intermediates rather than guessed from the expression, and `BASE_DPS` is the
    ordinary working precision that must survive on top.
    """
    return min(MAX_DPS, _demanded_dps(mag, small))


def _demanded_dps(mag, small=None):
    """`_required_dps` BEFORE the ceiling: what the point asks for, not what it gets.

    The two differ exactly where the ceiling binds, and there the difference is the
    whole finding -- a rung clamped to `MAX_DPS` is not the rung that was asked for, and
    reading it as though it were is how the judge convicted past its own evidence.
    """
    k = 0
    try:
        if mag is not None and mag > 1:
            k = max(k, int(mp.floor(mp.log10(mag))) + 1)
        if small is not None and 0 < small < 1:
            k = max(k, -int(mp.floor(mp.log10(small))))
    except Exception:
        return BASE_DPS
    return BASE_DPS + 2 * max(0, k)


# ---------------------------------------------------------------- deployed evaluator
#: THE f64 STANDARD: f64 promises the evaluator's value wherever nothing overflows or
#: underflows. The constructors already work this way: `x1*x2/x2 -> x1`,
#: `exp(x1)/exp(x1) -> 1` and `rootn(exp(800.5), 2) -> exp(1601/4)` give the TRUE value where an
#: intermediate leaves the float range. So at a sample point where an operation of EITHER side
#: overflows or underflows, a rewrite may give the evaluator's value or the true one: wherever
#: the contract finds the two sides equal at such a point, the deployed lane reads it as
#: agreement without comparing the floats. A rewrite that gives neither value at a range event
#: (`exp(1000) -> 5`) is still refused, and one that reproduces the evaluator there
#: (`exp(1000) -> inf`) is still realised. The events are IEEE 754's and defined once, in the
#: core (`numeric::RangeKind`): an overflow (finite operands and finite exact value, float
#: +-inf: `exp(800)`) or an underflow (nonzero exact value, float zero or subnormal:
#: `exp(-800)`); neither a pole (`1/0`, `log(0)`, `atanh(1)`) nor an exact zero (`x - x`) is
#: one, so `atanh(tanh(20))` is compared: `tanh` saturates to 1.0 inside the range.


def d_eval(tree, env, in_range=None):
    """Evaluate under the deployed engine's float64 algebra: THE TABLE's f64 values (the core's
    own kernels, each literal the double nearest to it, a written `-0.0` keeping its sign).

    With `in_range` (a one-element list), an operation that overflows or underflows (the range
    standard, `numeric::RangeKind`) sets `in_range[0] = False`."""
    expr, names, extra = _compiled(tree)
    v, ok = expr.eval_f64([float(extra[n] if n in extra else env[n]) for n in names])
    if in_range is not None and not ok:
        in_range[0] = False
    return F(v)


# ---------------------------------------------------------------- comparison
def cls_mp(v):
    if misnan(v):
        return ('nan',)
    if misinf(v):
        return ('inf', 1 if v > 0 else -1)
    return ('fin', v)


def cls_np(v):
    v = F(v)
    if np.isnan(v):
        return ('nan',)
    if np.isinf(v):
        return ('inf', 1 if v > 0 else -1)
    return ('fin', float(v))  # quotient zeros: -0 == 0


#: The gap ladder for the FINITE case. Rung 1 is `BASE_DPS`; the rest climb far enough
#: that a residue's decay is unmistakable beside an analytic gap's stability.
GAP_RUNGS = (BASE_DPS, 120, 250)

#: Residual target for the exists-witness fit. Deeper than the deepest rung, so a fitted
#: `<C_R>` is never the thing the decay test is measuring.
_WIT_RESID = mpf(10) ** (-(250 + 20))


def _kind(c):
    """A class tuple's kind as the table names it: 'nan', '+inf', '-inf' or 'fin'."""
    if c[0] == 'inf':
        return '+inf' if c[1] > 0 else '-inf'
    return c[0]


def _num(c):
    """A class tuple's float."""
    if c[0] == 'nan':
        return math.nan
    if c[0] == 'inf':
        return math.inf if c[1] > 0 else -math.inf
    return float(c[1])


def compare_classes(cl, cr):
    """The class half of a contract comparison -- everything nan/inf settles by itself
    (`_core.table_compare_classes`, THE TABLE's comparison).

    -> 'eq' | 'EXT' (nan on the left: an extension) | 'SHRINK' (nan on the right: a loss) |
    'INF-CHANGE', or None when BOTH sides are finite, where the gap ladder decides instead.
    """
    return _table.table_compare_classes(_kind(cl), _kind(cr))


def gap_reading(cl, cr):
    """One rung's FINITE reading -> `(|l - r|, scale)`, both ABSOLUTE.

    THIS USED TO RETURN THE QUOTIENT, AND AGAINST AN EXACT ZERO THE
    QUOTIENT IS 1.0 AT EVERY PRECISION. The decay test compares this reading at two
    rungs, so any normaliser that is the SAME at both cancels out of the ratio and
    cannot change a verdict. `max(|l|, |r|)` is not the same at both: when one side is
    exactly 0 and the other is pure precision residue, the scale IS the residue, the
    quotient is 1.0 by construction, and a gap that cannot move reads as an analytic
    one. Measured over 85 true zero-side identities, that convicted 25.

    So the separation is reported RAW and the scale beside it, leaving the ladder to
    fix ONE scale across both rungs -- where, being rung-invariant, it can only set the
    zero-floor and never manufacture a ratio of its own.
    """
    a, b = mpf(cl[1]), mpf(cr[1])
    return abs(a - b), max(abs(a), abs(b))


# THE DECAY TEST: THE FINITE CASE HAS NO MAGNITUDE BAR AT ALL. It asks how the gap
# RESPONDS TO PRECISION, which is the only question that separates the two populations.
#
# Every fixed tolerance was the wrong instrument, and the artifact proves it by ordering.
# On acj-4-3 the EXACT identity `cos asin tanh _0 -> inv cosh _0` shows a dps-50 gap of
# 1.8e-26, while the FALSE `tanh pow np.pi 3 -> 1` shows 2.3e-27 -- the true rule's gap is
# the LARGER one. Any bar between them convicts the identity and spares the falsehood.
# Nor is the false family clustered: `tanh(x) -> 1` is false at every finite x by exactly
# 2/(e^2x+1), a smooth continuum measured from 1.8e-26 (x=30) through 2.5e-47 (x=54) and
# below. There is no valley to put a threshold in, because there is no threshold there.
#
# What separates them is decay. Residue is a fact about the ARITHMETIC and falls with the
# working precision; an analytic gap is a fact about the FUNCTIONS and does not move.
# Measured over dps 50 -> 400: the tanh rows above are bit-identical at all four rungs,
# while every true identity's gap falls ~10^350. The bar is half the ADDED precision, and
# the two populations clear it by >=30 decades on either side -- a separator, not a knob.
#
# Crucially, the cancellation depth cancels out of a RATIO. `log(cosh y + sinh y) -> y` at
# y = -50 -- exactly true, and an identity a magnitude bar wrongly KILLs -- carries a
# dps-50 residue of 8.5e-21 that ANY magnitude bar convicts; its gap still falls 10^69 by
# dps 120, so the ratio spares it. That is the failure the old comment called NOT YET
# FIXED, and it is what a size test structurally cannot see.
#
# This supersedes both earlier attempts. An ABSOLUTE 1e-25 floor is gone because it
# read `e**sinh(-5) -> 0` and `asin(1e-8) -> 1e-8` as equal; the RELATIVE 1e-25 that
# replaced it still spared the whole tanh saturation family. Both are gone. `asin(1e-8) ->
# 1e-8` and `sin(1e-3) -> 1e-3` now convict on decay, not on size.
#
# Known limit, stated rather than hidden: a gap below the deepest rung's resolution is
# invisible, so `tanh(400) -> 1` (gap 1e-348) still reads eq. That is the "saturated at P
# is extendable, not wrong" case `hiprec.rs` already documents; it ships today too.


#: Bounded functions, and the values they NEVER attain at a FINITE argument. Every
#: bound here is exactly representable, which is the whole point: the test below must
#: not need a precision to reach its answer.
SATURATING = {
    'tanh': (-1.0, 1.0),   # |tanh a| < 1 strictly, for every finite a
    'exp': (0.0,),         # exp a > 0 strictly, for every finite a
    'inv': (0.0,),         # 1/a reaches 0 only in the limit
    'erf': (-1.0, 1.0),    # |erf a| < 1 strictly, for every finite a
    'erfc': (0.0, 2.0),    # 0 < erfc a < 2 strictly, for every finite a
}


def saturation_verdict(tl, tr, env_mp):
    """A BOUNDED FUNCTION NEVER ATTAINS ITS LIMIT AT A FINITE ARGUMENT, so a
    rewrite claiming it does is false -- by a fact about the FUNCTION, at no precision
    at all. -> 'REAL-CHANGE' when the claim is refuted, else None (no opinion).

    This is the family the gap ladder cannot reach, and depth is not the answer.
    `tanh(cosh(10))` differs from 1 by 2e-9566, inside the boundary band at every
    rung anyone can afford, so the honest numeric verdict is Unresolved forever;
    `tanh(exp(10))` differs by 1e-19132. Measured, one more rung bought ten rows for
    ~3x the cost of EVERY comparison. A symbolic fact costs nothing and settles all of
    them.

    Consulted only where the ladder has already refused, so it can add a verdict but
    never change one.

    TWO CONDITIONS, both required, both exact. The argument must be FINITE -- at an
    infinite one the limit IS attained (`tanh(inf) = 1`, `exp(-inf) = 0`) and the claim
    is true. And the bound must be WRITTEN, as a literal or a slot's bound value, never
    computed: `1 - 2*exp(-2*cosh(10))` IS `tanh(cosh(10))`, and it rounds to exactly 1.0
    at any affordable precision, so a computed side would convict an identity. That is
    the same literal-provenance doctrine `c_eval` states for `atanh`/`acosh`.
    """
    for src, tgt in ((tl, tr), (tr, tl)):
        bounds = SATURATING.get(src[0]) if len(src) == 2 else None
        if not bounds:
            continue
        snap0 = _LOCAL.snaps
        try:
            arg = c_eval(src[1], env_mp())
            if tgt[0] == 'lit':
                lim = c_eval(tgt, env_mp())
            elif tgt[0] == 'slot' and tgt[1].startswith('<C_R'):
                # a FITTED witness is no written bound: `erf(30) -> c_t` has the real witness
                # 1 - 2.6e-393, which no float64 fit can carry, so the fit reads 1.0 and this
                # test convicted a rule true by construction
                continue
            elif tgt[0] == 'slot':
                lim = env_mp()[tgt[1]]
                # a battery atom is a `TV`: its value at the working precision
                lim = lim.mpf() if hasattr(lim, 'mpf') else lim
            else:
                continue                     # computed: provenance is not a written bound
        except (Unresolved, KeyError):
            continue
        if _LOCAL.snaps != snap0:
            continue                         # a snapped value is a DIFFERENT point
        if misnan(arg) or misinf(arg) or misnan(lim) or misinf(lim):
            continue                         # the limit is attained at an infinite arg
        if any(lim == mpf(b) for b in bounds):
            return 'REAL-CHANGE'
    return None


#: The deployed-realisation bound, in ULP (`table::REALISED_ULP`): a rewrite has two sides, each a
#: composition of up to about four library calls of at most one ULP of error, which can oppose:
#: 2 x 4 x 1 = 8.
REALISED_ULP = int(_table.TABLE_REALISED_ULP) if _TABLE_OK else 8

def _ulp_gap(a, b):
    """ULP distance between two finite doubles of the same sign (the two zeros as one); inf
    across a sign change (`_core.table_ulp_gap`)."""
    g = _table.table_ulp_gap(float(a), float(b))
    return float('inf') if g is None else g


def compare_deployed_realised(cl, cr):
    """The REALISATION comparison, THE TABLE's f64 agreement (`_core.table_f64_agree`):
    both undefined, the same infinity, or both finite and at most `REALISED_ULP` units in the
    last place apart, the two zeros counting as one value. It decides `realised`, and so the
    `f64` tier. Why 8: over the 390 acj-4-3 rules bit-exactness moves, the gap distribution is
    4 at 0 ULP, 310 at 1, then 5/2/4/0/2/2 at 2..7 and nothing until 57, so every bound in
    [8, 56] gives the same partition."""
    return _table.table_f64_agree(_num(cl), _num(cr))


def _f64_kind(dv, a, b):
    """The kind of a float64 disagreement (`compare_deployed_realised`'s `dv` between the doubles
    `a` and `b`), as the reading of a whole answer classes it: a class change as it is, else SIGN
    where a zero meets a nonzero or the signs differ, else ROUNDING."""
    if dv != 'REAL-CHANGE':
        return dv
    a, b = float(a), float(b)
    if (a == 0) != (b == 0) or math.copysign(1.0, a) != math.copysign(1.0, b):
        return 'SIGN'
    return 'ROUNDING'


def opposite_zeros(a, b):
    """Are the doubles `a` and `b` zeros of opposite sign (one value to float64's agreement, two to
    a head that reads a zero's sign)?"""
    a, b = float(a), float(b)
    return a == 0 and b == 0 and math.copysign(1.0, a) != math.copysign(1.0, b)


def compare_deployed_structural(cl, cr):
    """The STRUCTURAL deployed comparison, for ENGINE-MISALIGN only (`_core.table_f64_structural`):
    has the deployed algebra DIVERGED -- an infinity where a finite value belongs, a nan where a
    number belongs, or a gap beyond 1e-9 of the larger magnitude? A few ULP is no divergence."""
    return _table.table_f64_structural(_num(cl), _num(cr))


# ---------------------------------------------------------------- batteries
#: THE TABLE's sort tags, as the judge names them: a real binding where clause (a) applies; a
#: non-finite binding in the sort's domain, judged with no excuse; one its certificate puts on a
#: set of measure zero, where a value is read and an extension and a zero's sign are excused.
_TAGS = {'real': 'real', 'atom': 'atom', 'isolated': 'isolated'}


def battery_for(sort, permissive=False):
    """-> list of (builder() -> TV, tag) over THE TABLE's quantifier of `sort`
    (`_core.table_sort_atoms`): `?` binds real data only; `!` adds +-inf, `$` drops 0 from the
    reals and adds 0 and +-inf, both 'isolated': the certificate puts them on a null set, so an
    extension and a zero's sign there are excused, while a value the left side has there is read
    as any other (an isolated pole's infinity is a value: `!0*(_1 + _2) -> !0*_1 + !0*_2` is inf
    against inf + NaN at !0 = +inf, _1 = 1, _2 = 0); `_` adds +-inf and undefined, judged with no
    excuse, since a subexpression can be infinite or undefined on a whole interval. `permissive`
    keeps the real-valued bindings only (its guarantee)."""
    return [((lambda s=spec: TV(s)), _TAGS[tag])
            for spec, tag in _table.table_sort_atoms(sort, permissive)]


#: The battery slot-product cap: the size of the FULL two-slot product, derived from
#: the batteries themselves rather than written down, so that adding a battery point
#: cannot silently turn an exhaustive two-slot sweep back into a sample.
BATTERY_CAP = max(len(battery_for(s)) for s in '?_!$') ** 2


CONSTS = [2.5, -1.5, 3.0, 0.5, -0.7]      # witness-fitting battery (generic values)


#: The f64 SATURATION magnitudes: where the deployed evaluator ATTAINS a bound that
#: mathematics only approaches. `tanh(19)` is exactly 1.0 in f64; `cosh(exp(-20))` and
#: `cosh(inv(1e17))` round to exactly 1.0; `exp(-750)` underflows to 0.0 and `cosh(750)`
#: overflows to inf. A rule that RELIES on non-attainment -- `acosh(neg(tanh(c)))` is nan
#: only because |tanh| < 1 -- is true mathematics and false in f64 at exactly these
#: magnitudes, and the ordinary battery (|c| <= 5, pi, e) cannot see it. Both signs: the
#: quantifier ranges over R and a one-sided probe is not a probe of R.
SATURATION_CONSTS = [c * s for c in (19., 20., 50., 750., 1e17) for s in (1., -1.)]


#: The GENERIC magnitude span, decade-spaced, both signs.
#: `CONSTS` above reaches |c| <= 5, and the MINER does not: the Rust side
#: sweeps `POLE_GRID` to 500 and draws its fitted constants log-uniform over [1e-3, 1e3],
#: so the quantifier explored a span the gate never checked. A `forall c over R` that
#: only ever looks inside one decade is not a check of R; it is a check of [-5, 5].
#:
#: Deliberately NOT the saturation set (that is `SATURATION_CONSTS`, which probes where
#: f64 ATTAINS a bound) and not a denser re-run of |c| <= 5 -- more points inside a span
#: already covered buy nothing. This is SPAN, not resolution.
#:
#: Measured against the shipped acj-4-3 file with
#: the old ladder it convicted 97 rows and failed to witness 2 more, and every one was an
#: instrument artifact -- six distinct defects. After
#: those fixes: 0 convictions, 0 unresolved.
WIDE_CONSTS = [c * s for c in (10., 30., 100., 300., 1e3, 3e3, 1e4, 0.1, 0.01, 0.001)
               for s in (1., -1.)]


#: The constants' magnitude samples, span and saturation: the constant battery reads a rule there
#: as the slots' magnitude ladder reads it, sampled, where the battery's own values (`CONSTS` and
#: the special points) are the ones a mode owes a reading at (one left unread refuses: fail closed).
MAGNITUDE_CONSTS = frozenset(WIDE_CONSTS) | frozenset(SATURATION_CONSTS)


def judge_cl_battery(saturation=True):
    """judging battery for a SOURCE-side constant (forall c_s over R). Includes the
    special rationals (pow(1,nan)=1 class) AND the SYMBOLIC transcendental atoms,
    built at the CURRENT dps: a fitted constant reaches pi/2, and pow(sin(c),inf)
    at c = pi/2 is the powsin class in constant space -- an f64 pi/2 misses the
    coincidence by 5e-33 (a false rescue can otherwise slip through; the symbolic
    constant atoms kill it correctly). A cl whose witness is unfittable (degenerate
    LHS there) is skipped with a tally; only core-CONSTS failures mean NO-WITNESS.

    The `saturation` arm carries BOTH the f64-attainment magnitudes and the generic
    span out to |c| = 1e4 (`WIDE_CONSTS`), because they share a failure mode and
    therefore share the caller's withholding rule: where a TARGET constant has to be
    re-fitted at the probe, the exists-witness machinery cannot resolve it, and the fit
    returns the edge of an interval instead of a point. At `pow(abs ?0, 10000)` with
    `?0 = -0.8` the deployed LHS underflows to exactly 0.0, so `0.8^c - 0.0` vanishes for
    every c past ~3339 and the fit answered 3339.25 against a true 10000 -- an IDENTITY
    convicted. `judge_rule` withholds this arm exactly where that can happen and records
    that it did (`saturation_probed`)."""
    base = ([(lambda c=c: mpf(c)) for c in CONSTS] +
            [(lambda: mpf(1)), (lambda: mpf(-1)), (lambda: mpf(0)),
             (lambda: mpf(2)), (lambda: mpf(-2)), (lambda: mpf(4)),
             (lambda: mpf(-4)), (lambda: mpf(5)), (lambda: mpf(-5)),
             (lambda: mp.pi / 2), (lambda: -mp.pi / 2), (lambda: mp.pi),
             (lambda: mp.e)])
    base = base + [(lambda c=c: mpf(c)) for c in WIDE_CONSTS]
    if not saturation:
        return base
    return base + [(lambda c=c: mpf(c)) for c in SATURATION_CONSTS]
#: The generic grid: more points of clause (a), past the battery's magnitudes, and the deployed
#: lane's reach to where float64 parts from the reals. Never a measure (clause (b) is decided by
#: certified cells).
GRID = np.concatenate([np.linspace(-3, 3, 121), np.linspace(-20, 20, 41),
                       np.array([-1e4, -1e3, -300., -100., -50., -30.,
                                 30., 50., 100., 300., 1e3, 1e4])]) + 0.0137421
# dense center (0.05 spacing: sub-unit undefined intervals like (0.2, 0.8) are visible),
# unit-spaced mid-range, and a magnitude tail (half-line violations opening at |x|>20,
# e.g. exp-shift constructions)
# DEDUPED: `linspace(-3,3,121)` and `linspace(-20,20,41)` overlap, so seven core
# values (-2.9862579, -1.9862579, -0.9862579, 0.0137421, 1.0137421, 2.0137421, 3.0137421)
# were double-weighted -- 174 entries for 167 distinct points, silently giving those seven
# twice the say in `meas`. Order preserved; the point SET is unchanged.
GRID = list(dict.fromkeys(GRID))

#: The grid's widest point: past it, the reals read the slots' magnitude ladder (`magnitudes`).
GRID_REACH = max(abs(float(g)) for g in GRID)

#: The slot magnitude at and below which the reals read a sampled point at float resolution alone
#: (`_float_reading`), never by the precision ladder's decay test, which is measured unreliable there
#: for true identities (`acos(cos(sin(x0))) -> abs(sin(x0))` read apart at 1e-200): the
#: magnitude ladder's rungs from 1e-8 down, and the approach and plateau probes that land there.
TINY_REALS = 1e-8

#: THE SLOTS' MAGNITUDE LADDER (`table::F64_MAGNITUDES`, one ladder, which the mint reads too, in
#: float64 for strict and in the reals for permissive): the judge reads each slot here, from the
#: smallest normal double to the largest, both signs, where the grid (to 1e4) and the mine's rows
#: (to 1e3) do not reach, in float64's lane, and past the grid's reach in the reals too
#: (`magnitudes`): a slot's span is the real line. `sinh(asinh(x))` is 66 units in the last place
#: off at 1e100 in float64; `min(10, log(x)) -> log(x)` is false in the reals past e^10 = 22,026.
F64_MAGNITUDES = tuple(_table.TABLE_F64_MAGNITUDES) if _TABLE_OK else ()

# ---------------------------------------------------------------- witness fitting
def _powers_of_ten(exponents):
    """`10 ** exponents`, element-wise, by the core's `pow` kernel (`simplipy.operators.pow`).
    Every value the mine and the judge read is a draw, an exact operation or the core's
    arithmetic, never numpy's vectorized transcendentals, which on a machine with AVX-512 are
    numpy's own code, not the platform's math library, and give other bits."""
    return _operators.pow(10.0, exponents)


def _log10(v):
    """The base-10 logarithm of a positive double, from the core's elementary-function source
    (`_core.elementary_log10`), as the evaluator's transcendentals are: the decades a value
    spans set a working precision."""
    return _table.elementary_log10(v)


GEN = [1.7, -1.3, 0.6, 2.3, -0.8]


def _gen_env(names, k):
    return {n: F(GEN[(k + i) % len(GEN)]) for i, n in enumerate(sorted(names))}


#: The COARSE TAIL of the exists-witness search grid, out to the f64 ceiling. A witness
#: only has to be BRACKETED on this grid -- 300 bisection steps do the rest -- and the
#: dense body below stops at 1e12, which cannot bracket the perfectly ordinary
#: constant-folds `pow(exp(9), 5) = 3.5e19` or `pow(cosh(7), 5) = 5.0e13`. 15 rules of
#: a shipped rule file were reported witness-less for that reason alone, and
#: `skipped_cl` swallowed the report. Density is not delicate: measured over the whole
#: 296-rule constant population, every tail from 1 point per 12 decades to 1 per decade
#: recovers the SAME 27 fits and moves NO witness that already fitted.
#: ...AND IT RUNS TO THE f64 CEILING, not to a round 1e300. A search that stops eight
#: decades short has no bracket for `cosh(-3)^300 = 7.6e300`, and a rule whose witness
#: cannot be bracketed is reported NO-WITNESS -- a conviction, for a row true by
#: construction.
_XS_TAIL = _powers_of_ten(np.linspace(12, 308, 49))[1:]

#: The dense body is the shipped grid, unchanged -- the tail only adds reach.
_XS = np.concatenate([-_XS_TAIL[::-1], -_powers_of_ten(np.linspace(12, -3, 120)),
                      np.linspace(-3, 3, 81), _powers_of_ten(np.linspace(-3, 12, 120)), _XS_TAIL])


def _cl_env(cl_val, cl_name='<C_L>'):
    """The left side's constants as a float environment: a dict of them as it is, a single value
    as `cl_name`'s."""
    if cl_val is None:
        return {}
    if isinstance(cl_val, dict):
        return {n: F(v) for n, v in cl_val.items()}
    return {cl_name: F(cl_val)}


# ---------------------------------------------------------------- the mint's rows
def mine_rows(n_rows, n_vars, rng):
    """THE MINE'S ROWS: the evaluation matrix its mint reads, `(n_rows, n_vars)`, drawn from
    `rng`. One sampler, read by the mine (`RuleMiner._mining_sample_x`) and by the judge's
    f64 lane (`judge_rows`, the shipped artifacts' mine's), so a counterexample the mint of such
    a mine finds on its rows is one the judge reads too.

    Heavy-tailed MIXTURE instead of the historical pure N(0, 5): a mined pattern's
    wildcards bind arbitrary SUBTREE values at application time, so equivalence
    certification must exercise magnitudes far outside a Gaussian's bulk (tanh/exp
    saturation plateaus, huge/tiny magnitudes) and the exact algebraic corner points
    (0, +-1, ...) where false identities like ``asin(cosh(_0)) -> nan`` are refuted.
    Mixture per ELEMENT (so a row can pair a huge x0 with a corner-point x1):

    - 40% N(0, 5) (the historical distribution; dense near typical values)
    - 25% U(-50, 50)
    - 25% signed log-uniform magnitudes 1e-4..1e3 (exposes saturation false-equalities)
    - 10% exact special values {+-0.0, +-0.1, +-0.5, +-1, +-2, +-e, +-pi, +-10}

    Under GENERIC-EQUIVALENCE semantics the corner points
    refute wrong-VALUE identities (``asin(cosh(_0)) -> nan`` is false AT 0, where the
    source is pi/2) while domain EXTENSION remains allowed: where the source is
    NaN/inf the replacement may complete it (``div(_0, _0) -> 1``, the 0/0 limit).

    The log-uniform tier's upper magnitude is 1e3, deliberately not wider: 1e3
    still exercises every saturation (tanh/exp plateau by |x|~40) and f64 overflow
    (exp overflows past |x|~710) that the tier is FOR, while a 1e6 design column
    pushes the constant-fit conditioning to cond(A) ~ 1e6 and the fit cannot
    recover an intercept to rtol at an exact-zero-crossing row -- silently
    rejecting the entire ``C0*f(x)+C1`` affine family.

    Every value is a draw of numpy's bit generator, an exact operation on draws, or the core's
    ``pow`` kernel (the log-uniform tier's ``10 ** u``): a seed draws the rows the core's
    arithmetic gives, whichever vectorized code numpy dispatches on the machine.
    """
    shape = (n_rows, n_vars)
    choice = rng.choice(4, size=shape, p=(0.40, 0.25, 0.25, 0.10))
    normal = rng.normal(0.0, 5.0, size=shape)
    uniform = rng.uniform(-50.0, 50.0, size=shape)
    magnitudes = (_powers_of_ten(rng.uniform(-4.0, 3.0, size=shape))
                  * rng.choice((-1.0, 1.0), size=shape))
    specials = np.array([0.0, -0.0, 0.1, -0.1, 0.5, -0.5, 1.0, -1.0,
                         2.0, -2.0, np.e, -np.e, np.pi, -np.pi, 10.0, -10.0])
    special = rng.choice(specials, size=shape)
    return np.where(choice == 0, normal,
                    np.where(choice == 1, uniform,
                             np.where(choice == 2, magnitudes, special)))


def mine_matrix(seed, n_rows, n_vars, confirm=True):
    """The rows a mine of `seed` reads: its sample (`n_rows`) and, with `confirm`, its
    confirmation rows (twice as many), drawn in the mine's order from `seed`."""
    rng = np.random.default_rng(seed)
    data = mine_rows(n_rows, n_vars, rng)
    return np.vstack([data, mine_rows(2 * n_rows, n_vars, rng)]) if confirm else data


#: The rows the judge's f64 lane reads (`judge_rows`): the shipped artifacts' mine's (seed 42,
#: 1,024 rows over two variables, confirmed), in every process. They are part of the judge's
#: battery, so they are a function of nothing else: a verdict is the rule's, whichever mine, test
#: or caller asks (a mine of other rows refutes on its own rows only as a prefilter, in recall).
DEFAULT_ROWS = (42, 1024, 2)


@functools.lru_cache(maxsize=1)
def judge_rows():
    """The rows the judge's f64 lane reads (`DEFAULT_ROWS`), an `(n, k)` array, slot `k` reading
    column `k`; read-only."""
    rows = mine_matrix(*DEFAULT_ROWS)
    rows.setflags(write=False)
    return rows


#: The rows of the mint's matrix the judge reads at a point, where the float64 sides disagree.
ROWS_JUDGED = 8


def _fit_target_env(tl, tr, shared, cl_val=None, rname='<C_R>'):
    """The generic env at which a witness can be DETERMINED, with its residual scanned.

    Returns `(env0, L0, g, vals, ok)`, or None if no env determines anything.

    TWO CONDITIONS, where there used to be one. The deployed LHS must be FINITE there --
    as before -- AND the residual `rhs(c) - L0` must vanish at no more than one grid
    point. The second is what makes the widened constant battery safe: where the deployed
    LHS has SATURATED, the equation holds on an INTERVAL, and an interval names no
    constant. `pow(abs ?0, 10000)` is inf at `?0 = 1.7` and at `-1.3`, and underflows to
    exactly 0.0 at `-0.8` -- the only finite env -- so `0.8^c - 0.0` is zero for every c
    past ~3339. The old code took the first finite env, fitted the edge of that interval
    at 3339.25 against a true 10000, and the judge convicted an IDENTITY.

    EVERY candidate env is tried, not just the first finite one: indeterminacy is a
    property of the env, and another env may still pin the witness. When none does, the
    cl is degenerate for fitting -- which is exactly what `skipped_cl` records, and why
    `judge_rule` asks THIS function rather than re-deriving "is the LHS defined" from
    finiteness alone (a saturated LHS is finite and determines nothing).

    A RIGHT SIDE THAT DOES NOT READ ITS CONSTANT. Where, at every env where the left side is
    finite, the residual is zero at every point of the grid, the right side's value there does not
    depend on the constant, and every value is a witness: `C*(x0 - x0)` against itself is 0 for
    every C. That is no saturation, which leaves a residual somewhere on the grid. Returned as
    `(env0, L0, None, None, None)`, and `fit_witness` takes the left constant's own value.
    """
    cl_env = _cl_env(cl_val)

    def lhs_at(env):
        return d_eval(tl, {**env, **cl_env})

    def rhs_at(env, c):
        return d_eval(tr, {**env, **cl_env, rname: F(c)})

    free, saturated = None, False
    for k in (0, 1, 4):
        try:
            env0 = _gen_env(shared, k)
            L0 = lhs_at(env0)
        except Exception:
            continue
        if not source_defined(L0):
            continue

        def g(c, _env0=env0, _L0=L0):
            try:
                v = rhs_at(_env0, c)
                return v - _L0 if np.isfinite(v) else np.nan
            except Exception:
                return np.nan

        vals = np.array([g(x) for x in _XS])
        ok = np.isfinite(vals)
        if bool(ok.all()) and not np.any(vals):
            # the right side does not read its constant at this env
            free = free or (env0, L0)
            continue
        if int(np.count_nonzero(ok & (vals == 0))) > 1:
            saturated = True
            continue          # the residual vanishes on an interval: nothing to pin
        return env0, L0, g, vals, ok
    if free is not None and not saturated:
        return free[0], free[1], None, None, None
    return None


def _own_value(cl_val, rname):
    """The left constant a right constant `rname` pairs with, by position (`<C_R1>` with
    `<C_L1>`, else the first), as its own value: the witness where every value is one
    (`_fit_target_env`). None where the left side has no constant."""
    cl_env = _cl_env(cl_val)
    if not cl_env:
        return None
    paired = rname.replace('<C_R', '<C_L')
    return float(cl_env.get(paired, next(iter(cl_env.values()))))


def _owes_at(lhs, spelling, key, f64):
    """Does the left side `lhs`, its constants at `key`, owe a witness there, being finite on a
    set of bindings of positive measure, in the reals' values or with `f64` float64's? The one
    evidence function decides it at the tuple (`_core.table_owes_at`); where it cannot, a
    witness is owed."""
    return _table.table_owes_at(_spelled(lhs, spelling), [float(c) for c in key], dict(ARITY),
                                f64)


def _eligible(tl, lhs, spelling, nvars, builders, key):
    """THE ELIGIBILITY OF A RULE WITH CONSTANTS, decided apart from the witness search and per mode:
    is the left side, its constants at `key` (`builders`, their exact values), finite on a set
    of bindings of positive measure, so that a witness is owed there? Each mode asks it of its
    own values: f64 of float64's (`'f64'`), permissive of the reals' (`'reals'`). The one
    evidence function decides it at the tuple (`_owes_at`), and where it cannot, a witness is
    owed: finite at a point is no positive measure (`log(C^x)` at C < 0 is finite at the even
    integers alone, and owes nothing there). A left side without variables has one point, and
    its reading there decides (a point that cannot be read owes: unread is not nowhere finite).
    -> `{'f64': bool, 'reals': bool}`."""
    if nvars:
        return {mode: _owes_at(lhs, spelling, key, f64)
                for mode, f64 in (('f64', True), ('reals', False))}
    envs = [_gen_env(set(nvars), k) for k in range(len(GEN))]
    cl_f = {n: F(c) for n, c in zip(builders, key)}
    owes = {'f64': False, 'reals': False}
    for env in envs:
        try:
            with np.errstate(all='ignore'):
                if np.isfinite(d_eval(tl, {**env, **cl_f})):
                    owes['f64'] = True
                    break
        except Exception:
            owes['f64'] = True
            break
    old = mp.dps
    try:
        mp.dps = BASE_DPS
        for env in envs:
            e = {n: mpf(float(v)) for n, v in env.items()}
            e.update({n: b() for n, b in builders.items()})
            try:
                if cls_mp(c_eval(tl, e))[0] == 'fin':
                    owes['reals'] = True
                    break
            except Unresolved:
                owes['reals'] = True
                break
    finally:
        mp.dps = old
    return owes


def fit_witness(tl, tr, shared, cl_val=None, env_out=None, rname='<C_R>'):
    """fit the exists-witness for a RHS <constant> on generic reals (deployed algebra);
    validated on two further generic envs; None if no witness exists/found. With `env_out` (a
    list), the generic env the witness was determined at is appended to it, for `mp_polish`.
    `cl_val` binds the left side's constants (a dict by name, or one value for `<C_L>`), and
    `rname` names the right side's constant. Where the right side does not read its constant at
    any env that determines one (`_fit_target_env`), every value is a witness, and the paired left
    constant's own value is taken (`_own_value`), so a zero's sign agrees too:
    `C*(x0 - x0) -> C*(x0 - x0)` has the witness c."""
    cl_env = _cl_env(cl_val)

    def lhs_at(env):
        return d_eval(tl, {**env, **cl_env})

    def rhs_at(env, c):
        return d_eval(tr, {**env, **cl_env, rname: F(c)})

    found = _fit_target_env(tl, tr, shared, cl_val, rname)
    if found is None:
        return None
    env0, L0, g, vals, ok = found
    if env_out is not None:
        env_out.append(env0)
    best = None
    if g is None:
        best = _own_value(cl_val, rname)
        if best is None:
            return None
    elif tr == ('slot', rname):
        # BARE-<C_R> SHORTCUT: the whole target IS the
        # constant, so the residual is g(c) = c - L0 exactly -- linear, monotone,
        # witness c_t = L0, nothing to search. 272 of the 343 constant-carrying
        # shipped rules have this shape, and each was paying the 500-point bracket
        # scan and up to 300 bisections per (rule, cl) to approximate the number the
        # identity hands over. Beyond the cost, the scan machinery is where the
        # first-bracket and sign-of-zero misfires live -- this shape cannot reach
        # them any more. Every downstream check still applies: the snap candidates,
        # the two-env validation, and the caller's mp polish.
        best = float(L0)
    for i in range(len(_XS) - 1) if best is None else ():
        if ok[i] and vals[i] == 0:
            best = _XS[i]
            break
        if ok[i] and ok[i + 1] and np.sign(vals[i]) != np.sign(vals[i + 1]):
            lo, hi, vlo = _XS[i], _XS[i + 1], vals[i]
            for _ in range(300):
                mid = 0.5 * (lo + hi)
                vm = g(mid)
                if not np.isfinite(vm):
                    break
                if np.sign(vm) == np.sign(vlo):
                    lo, vlo = mid, vm
                else:
                    hi = mid
            best = 0.5 * (lo + hi)
            break
    if best is None:
        # THE SEARCH MUST INCLUDE THE CONSTANT THE QUANTIFIER IS ASKING ABOUT. `_XS` is a
        # fixed global grid, and its density collapses exactly where the deployed algebra
        # saturates: `pow(abs ?0, c)` at `?0 = -0.8` overflows below c ~ -3178, so every
        # finite grid point near the true witness -3000 lies on ONE side of it and the
        # bracketing finds no sign change at all. For a rule whose source carries a
        # constant, `c_R = c_L` is the first candidate worth trying -- it is the answer
        # for every identity -- and it costs one residual evaluation. It weakens nothing:
        # the candidate still has to satisfy the same residual bound and the same
        # two-env validation as any other. (A lane that cannot
        # evaluate where the question is asked answers a different question.)
        seeds = [float(v) for v in cl_env.values()]
        for c in seeds + [1., -1., 2., -2., 0.5, -0.5, math.e, -math.e,
                          math.pi, -math.pi]:
            v = g(c)
            if np.isfinite(v) and abs(v) <= 1e-9 * max(1.0, abs(L0)):
                best = c
                break
    # A NON-FINITE FIT IS NOT A WITNESS. `<constant>` stands for a value a FIT will
    # supply, i.e. an f64 -- that scoping is the whole basis of `c_free`'s derivation --
    # and no fit produces an infinity. The bisection can land on one when both ends
    # overflow, and `round(inf)` then raises OverflowError out of the middle of the
    # judge. Found by widening the constant battery to |c| = 1e4: at
    # `pow(exp(9), c)` the deployed LHS is inf there, so the fit had nothing finite to
    # aim at. Returning None routes it to the ordinary no-witness tally, which is what a
    # cl with no fittable witness has always meant.
    if best is None or not np.isfinite(best):
        return None
    # ...and the SNAP CANDIDATES have to survive the same scoping. `round(best)` is fine
    # for a finite `best`, but `best * 2` overflows at the top of the f64 range and
    # `round(inf)` raises out of the judge -- so the half-integer candidate is only
    # offered when the doubling stays finite.
    # (a left constant's own value, where the right side does not read its constant, is exact)
    snaps = [round(best)] if abs(best) < 2.0 ** 1023 else []
    if np.isfinite(best * 2):
        snaps.append(round(best * 2) / 2)
    for c in [1., -1., 2., -2., 3., -3., 0.5, -0.5, math.e, -math.e, math.pi, -math.pi,
              *snaps] if g is not None else ():
        # RELATIVE snap only (1e-15 floor = f64 fit noise around an exact zero): the old
        # absolute 1e-6 tolerance flattened every tiny TRUE witness to round(best) = 0
        # (pow(exp(-5), pi) = 1.5e-7 snapped to 0), fabricating clause-(a) kills of
        # sound constant-space rules
        #
        # AND ONLY WHERE THE SNAPPED VALUE IS AT LEAST AS GOOD A WITNESS. A snap exists to
        # remove the fit's own noise (a bisection's 2.9999999999999996 for an exact 3); it
        # must never replace a witness the fit found exactly. `asinh(exp(-100)) -> c_t` fits
        # c_t = 3.7e-44, its own value, with residual 0, and the 1e-15 floor snapped it to 0;
        # `erf(5) -> c_t` fits 0.9999999999984626 and the relative band snapped it to 1. The
        # deployed lane then compared 0 and 1 against the source and found the true rule
        # unrealised. So a candidate is taken only where its residual is no larger.
        #
        # A SNAP NEVER MOVES A ZERO'S SIGN. In f64 a fitted constant is a double, -0.0 included:
        # `max(C, -0.0) -> C` at C = -1.5 has the witness -0.0, its source's own value, and
        # rounding it to 0 would read +0 against the source's -0.
        if abs(c - best) < max(1e-9 * max(abs(best), abs(c)), 1e-15):
            rc, rb = g(float(c)), g(best)
            if c != best and np.isfinite(rc) and (not np.isfinite(rb) or abs(rc) <= abs(rb)):
                best = float(c)
            break
    for k in (2, 3):
        env = _gen_env(shared, k)
        try:
            Lv, Rv = lhs_at(env), rhs_at(env, best)
        except Exception:
            return None
        if np.isfinite(Lv) != np.isfinite(Rv):
            return None
        if np.isfinite(Lv) and abs(Lv - Rv) > 1e-4 * max(1.0, abs(Lv)):
            return None
    return float(best)


def _norm(v):
    """The 2-norm of `v` with an exactly rounded sum: the same bits on every machine. A BLAS dot
    product sums in the order of the kernel the CPU dispatches, so `np.linalg.norm`, `@` and
    `np.linalg.solve` give different last bits on different runners, and a verdict that
    reads them depends on the machine (the CI saw it as a Python-version split)."""
    return math.sqrt(math.fsum(float(x) * float(x) for x in v))


def _solve(A, b):
    """`A x = b` for the fit's small dense system: Gaussian elimination with partial pivoting
    in plain float arithmetic (the same bits on every machine); None where `A` is singular."""
    n = len(b)
    M = [[float(A[i][j]) for j in range(n)] + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda i: abs(M[i][col]))
        if not math.isfinite(M[piv][col]) or M[piv][col] == 0.0:
            return None
        M[col], M[piv] = M[piv], M[col]
        for i in range(col + 1, n):
            f = M[i][col] / M[col][col]
            for j in range(col, n + 1):
                M[i][j] -= f * M[col][j]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (M[i][n] - math.fsum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return np.array(x)


def fit_witness_multi(tl, tr, shared, cl_val, rnames, env_out=None):
    """The exists-witness for SEVERAL right-side constants (`rnames`), each its own symbol:
    values d with `R(x; d) = L(x; c)` at the generic environments where the deployed left side
    is finite, found by damped Gauss-Newton from a few seeds (the left side's own constants
    first), snapped to a nearby simple value where that is no worse, and validated on two
    further environments as `fit_witness` validates. `None` if no witness is found; with
    `env_out`, the environments the fit used are appended to it, for `mp_polish_multi`.

    THE FIT STAYS IN MODERATE ENVIRONMENTS. Float64's fit reads the generic environments only
    where the left side's values there are moderate (`_moderate`), first at the generic values
    themselves and then with every variable shrunk toward 0 (`FIT_SCALES`):
    `exp(c1 x + c2) -> d1 exp(d2 x)` at c1 = -300 is 1e-220 to 1e170 across the generic values,
    where the Jacobian overflows and the small values are fitted by a zero coefficient, and
    between 0.02 and 1000 at a hundredth of them. Where no scale is moderate, or float64 finds
    no witness, Newton in the contract's values fits (`_fit_multi_mp`): at c2 = 300 the left
    side is 1e130 at every scale. A witness is a candidate only: the sweep reads it everywhere.

    The arithmetic is the same on every machine (`_norm`, `_solve`, exactly rounded sums for
    the normal equations): a fit that reads a BLAS kernel's summation order lands a few ulps
    apart on different CPUs, and a verdict must not depend on the machine."""
    cl_env = _cl_env(cl_val)
    generic = [_gen_env(shared, k) for k in range(len(GEN))]
    scaled = [[{n: F(float(v) * scale) for n, v in env.items()} for env in generic]
              for scale in FIT_SCALES]
    # float64's fit where the left side is moderate; where it is not, or float64 finds no
    # witness, the polish's arithmetic (`_fit_multi_mp`), which neither overflows nor underflows,
    # at the scales in order of their extremes (the witness is polished at the same environments)
    for fit, order in ((lambda envs: _fit_multi_at(tl, tr, envs, cl_env, rnames)
                        if _moderate(tl, envs, cl_env) else None, scaled),
                       (lambda envs: _fit_multi_mp(tl, tr, envs, cl_env, rnames),
                        sorted(scaled, key=lambda envs: _extremity(tl, envs, cl_env)))):
        for envs in order:
            d = fit(envs)
            if d is not None:
                if env_out is not None:
                    env_out.extend(d[1])
                return d[0]
    return None


def _extremity(tl, envs, cl_env):
    """How far from 1 the left side's float64 values at `envs` reach, in decades (an overflow
    or an underflow to 0 as far as any)."""
    out = 0.0
    for env in envs:
        try:
            with np.errstate(all='ignore'):
                v = abs(float(d_eval(tl, {**env, **cl_env})))
        except Exception:
            continue
        out = max(out, abs(_log10(v)) if 0 < v < math.inf else 400.0)
    return out


def _fit_seeds(cl_env, m):
    """The fit's starting points: the left side's own constants first, each assignment of
    distinct ones to the `m` right-side constants (a respelling may move them:
    `exp(c1 x + c2) -> d1 exp(d2 x)` has d2 = c1; with fewer, the rest start at 1), then generic
    values.

    The assignments are generated directly, in the order of their first appearance as a prefix of
    the permutations of the left side's constants, a value repeated among them tried once per
    position: n!/(n-m)! assignments of n distinct constants, each built in O(n m), never the n!
    permutations they are prefixes of (40,320 at n = 8, where m = 2 keeps 56)."""
    lv = [float(v) for v in cl_env.values()]
    k = min(len(lv), m)
    own = []

    def extend(prefix, rest):
        if len(prefix) == k:
            own.append(prefix + [1.0] * (m - k))
            return
        tried = []
        for i, v in enumerate(rest):
            if v in tried:
                continue
            tried.append(v)
            extend(prefix + [v], rest[:i] + rest[i + 1:])

    extend([], lv)
    return own + [[1.0] * m, [0.5] * m, [-1.0] * m, [2.0] * m,
                  [float(i + 1) for i in range(m)], [0.0] * m]


#: The precision of the fit in the contract's values, and the step of its Jacobian's
#: differences: a step's error carries a coefficient's whole travel (e^100 from 100) into its
#: partner, so the differences are read to 70 digits.
MP_FIT_DPS = 120
MP_FIT_STEP = mpf(10) ** -50
#: The agreement the fit asks of a root, relative: Newton stops at `MP_FIT_TOL ** 2` and a root
#: is a witness where it reproduces the left side to `MP_FIT_TOL` at every environment.
MP_FIT_TOL = mpf(10) ** -30
#: With `strict`, the one-constant search where float64's fit saturated: Newton stops
#: `MP_FIT_STOP` decades short of the working precision, and a root is a witness where it
#: reproduces the left side within `MP_FIT_AGREE` decades of it at every environment. A
#: witness converges quadratically and agrees everywhere to the precision; a saturation
#: near-witness (`tanh(x + d)` near -1, d pushed toward -inf) crawls half a unit of d per step,
#: and its residual differs between environments by e^(2 * their distance), far more than the
#: ten decades between the two.
MP_FIT_STOP = 20
MP_FIT_AGREE = 30
#: The most digits the fit reads a left side at, past the ladder's `MAX_DPS`: a witness of
#: e^10000 (`exp(x + c) -> d*exp(x)` at c = 1e4) needs 4,343.
FIT_MAX_DPS = 10000


def _real_decades(tree, env):
    """The decimal exponent of `tree`'s value at `env` (floats) in the contract's values, where
    float64 overflows: read at a precision that climbs until the table can read it (it reads a
    value up to 10^(dps - 10)); None where it cannot within `FIT_MAX_DPS` or the value is not
    finite."""
    old = mp.dps
    try:
        for dps in (BASE_DPS, 250, 500, 1000, MAX_DPS, 5000, FIT_MAX_DPS):
            mp.dps = dps
            try:
                v = c_eval(tree, {n: mpf(float(x)) for n, x in env.items()})
            except Unresolved:
                continue
            return float(mp.log10(abs(v))) if cls_mp(v)[0] == 'fin' and v != 0 else None
        return None
    finally:
        mp.dps = old


def _fit_multi_mp(tl, tr, generic, cl_env, rnames, strict=False):
    """THE POLISH'S ARITHMETIC AS THE FIT, where float64's cannot fit: Newton in the contract's
    values (`MP_FIT_DPS` digits: no overflow, and no witness lost to a coefficient 43 orders
    above its partner, as float64 loses `exp(c1 x + c2) -> d1 exp(d2 x)` at c2 = 100, d1 = e^100,
    whose Gauss-Newton step for d2 carries an error of 1e27) from each seed (`_fit_seeds`), on
    the first `len(rnames)` generic environments where the left side is finite. A root is a
    witness where it reproduces the left side at EVERY such environment to `MP_FIT_TOL`, or with
    `strict` within `MP_FIT_AGREE` decades of the working precision, and each of its constants
    moves the right side at an environment it was not solved at.

    ONE ENVIRONMENT DOES NOT PIN A WITNESS. Where the right side does not move with its constant
    at an environment, Newton has nothing to solve there: `max(x0, log(C)) -> max(D, x0)` at
    C = 0.001 is x0 at every environment the strict search reads but the two below
    log(0.001) = -6.9 (x0 = -8 and -13), where it is -6.9. So a root that reproduces the
    environments it was solved at and misses another is solved again from the one it misses,
    until it reproduces every environment or the search returns to one it has solved at: from
    x0 = 1.7, D = 0.001 misses x0 = -1.3; from there D = -1.3 misses x0 = -13; from there
    D = log(0.001) reproduces all ten.
    NOR DOES AN ENVIRONMENT THAT DOES NOT READ IT. At C = 0 the left side is x0 everywhere, and
    the same walk ends at D = -13, which every other environment reproduces without reading it
    (max(-13, x0) is x0 there whatever D is): a boundary of the sample, not a witness, and no
    witness exists (max(D, x0) is D below D).
    `(d, envs)`, the environments it was solved at first, or None."""
    m = len(rnames)
    # the table reads a value up to 10^(dps - 10): the precision grows with the left side's
    # magnitude (`exp(-1.5 x + 300)` is 1e130), read in the contract's values where float64
    # overflows (`exp(x + 1000)` is 1e435)
    decades = []
    for env in generic:
        try:
            with np.errstate(all='ignore'):
                v = abs(float(d_eval(tl, {**env, **cl_env})))
        except Exception:
            continue
        if math.isinf(v):
            decades.append(_real_decades(tl, {**env, **cl_env}))
        elif v > 1:
            decades.append(_log10(v))
    decades = [k for k in decades if k is not None]
    old = mp.dps
    try:
        mp.dps = MP_FIT_DPS + min(FIT_MAX_DPS, math.ceil(max(decades)) if decades else 0)
        stop = mpf(10) ** -(mp.dps - MP_FIT_STOP) if strict else mpf(MP_FIT_TOL) ** 2
        agree = mpf(10) ** -(mp.dps - MP_FIT_AGREE) if strict else mpf(MP_FIT_TOL)
        cl = {n: mpf(float(v)) for n, v in cl_env.items()}
        envs, targets = [], []
        for env in generic:
            e = {n: mpf(float(v)) for n, v in env.items()}
            try:
                v = c_eval(tl, {**e, **cl})
            except Unresolved:
                continue
            if cls_mp(v)[0] == 'fin':
                envs.append(env)
                targets.append(v)
        if len(envs) <= m:
            return None
        exact = [{**{n: mpf(float(v)) for n, v in env.items()}, **cl} for env in envs]

        def right(e, d):
            return c_eval(tr, {**e, **dict(zip(rnames, d))})

        def newton(d, at):
            """Newton on the relative equations `R(x_k; d)/L_k = 1` (absolute where L_k is 0) at
            the environments `at`, the Jacobian read off differences of R itself (a difference of
            the relative residual loses a coefficient's influence below the working precision)."""
            es, ts = [exact[k] for k in at], [targets[k] for k in at]
            for _ in range(60):
                r = [right(e, d) for e in es]
                res = [x / t - 1 if t else x for x, t in zip(r, ts)]
                if max(abs(x) for x in res) <= stop:
                    return d
                jac = mp.matrix(m, m)
                for j in range(m):
                    h = max(abs(d[j]), 1) * mpf(MP_FIT_STEP)
                    dj = list(d)
                    dj[j] += h
                    for k, (e, t, x) in enumerate(zip(es, ts, r)):
                        jac[k, j] = (right(e, dj) - x) / (h * (t if t else 1))
                step = mp.lu_solve(jac, mp.matrix([-x for x in res]))
                d = [x + step[j] for j, x in enumerate(d)]
            return d

        def read_elsewhere(d, at):
            """Does each constant of `d` move the right side at an environment outside `at`?"""
            rest = [exact[k] for k in range(len(exact)) if k not in at]
            base = [right(e, d) for e in rest]
            for j in range(m):
                dj = list(d)
                dj[j] += max(abs(d[j]), 1) * mpf(MP_FIT_STEP)
                if all(right(e, dj) == b for e, b in zip(rest, base)):
                    return False
            return True

        def window(first):
            return [(first + j) % len(exact) for j in range(m)]

        def miss(d):
            """The first environment where `d` does not reproduce the left side, or None."""
            for k, (e, t) in enumerate(zip(exact, targets)):
                rv = right(e, d)
                if not (cls_mp(rv)[0] == 'fin' and abs(rv - t) <= agree * max(1, abs(t))):
                    return k
            return None

        def solve(d, at):
            """Newton from `d` at the window `at`: `(root, its first miss)`, the root None where
            it is not finite."""
            d = newton([mpf(x) for x in d], at)
            if not all(cls_mp(x)[0] == 'fin' for x in d):
                return None, None
            return d, miss(d)

        def found(d, at):
            # constants range over the finite reals: a witness past the doubles' range
            # (e^1000 for `exp(x + c) -> d*exp(x)` at c = 1000) is kept as it is, and float64
            # reads it as its infinity, where it owes nothing (its left side is not finite there
            # either)
            return ([float(x) if abs(x) < mpf(2) ** 1023 else +x for x in d],
                    [envs[k] for k in at] + [env for k, env in enumerate(envs) if k not in at])

        failures = (Unresolved, ZeroDivisionError, ValueError, TypeError, OverflowError)
        # the first environments, from every seed; then each root that reproduced the
        # environments it was solved at and missed another is solved again from the
        # environment it missed, until a root reproduces every environment or the search
        # returns to an environment it has solved at
        missed = []
        for seed in _fit_seeds(cl_env, m):
            try:
                d, k = solve(seed, window(0))
            except failures:
                continue
            if d is None:
                continue
            if k is None:
                if read_elsewhere(d, window(0)):
                    return found(d, window(0))
            elif k not in window(0):
                missed.append((d, k))
        for d, k in missed:
            solved = set(window(0))
            while k is not None and k not in solved:
                at = window(k)
                solved.update(at)
                try:
                    d, k = solve(d, at)
                except failures:
                    break
                if d is None or k in at:
                    break
                if k is None and read_elsewhere(d, at):
                    return found(d, at)
        return None
    finally:
        mp.dps = old


#: The scales the multi-constant fit reads the generic environments at, in order (see
#: `fit_witness_multi`).
FIT_SCALES = (1.0, 0.1, 0.01, 0.001)

#: Moderate values for the f64 fit: every left-side value finite, and zero or within
#: [1/FIT_MODERATE, FIT_MODERATE] in magnitude. The fit's tolerance is absolute, a fraction of
#: 1 + the largest value, so it binds every environment only there: a value 1e-220 beside one of
#: 1e170 is fitted by a zero coefficient, and so is e^-30 alone.
FIT_MODERATE = 1e6


def _moderate(tl, envs, cl_env):
    """Are the left side's values at `envs` moderate (`FIT_MODERATE`)?"""
    for env in envs:
        try:
            with np.errstate(all='ignore'):
                v = float(d_eval(tl, {**env, **cl_env}))
        except Exception:
            return False
        if not math.isfinite(v) or (v != 0 and not 1 / FIT_MODERATE <= abs(v) <= FIT_MODERATE):
            return False
    return True


def _fit_multi_at(tl, tr, generic, cl_env, rnames):
    """`fit_witness_multi` at one set of generic environments, of which the fit reads those
    where the left side is defined, and the third and fourth validate it. `(d, envs)`, the
    witness and the environments it was fitted at, or None."""
    envs, targets = [], []
    for env in generic:
        try:
            v = d_eval(tl, {**env, **cl_env})
        except Exception:
            continue
        if source_defined(v) and all(env != e for e in envs):
            envs.append(env)
            targets.append(float(v))
    if not envs:
        return None
    m = len(rnames)
    scale = 1.0 + max(abs(t) for t in targets)

    def resid(d):
        out = []
        for env, t in zip(envs, targets):
            try:
                with np.errstate(all='ignore'):
                    v = d_eval(tr, {**env, **cl_env, **{n: F(x) for n, x in zip(rnames, d)}})
            except Exception:
                return None
            if not np.isfinite(v):
                return None
            out.append(float(v) - t)
        return np.array(out)

    lv = [float(v) for v in cl_env.values()]
    seeds = _fit_seeds(cl_env, m)
    best, best_n = None, None
    for seed in seeds:
        d = np.array(seed, dtype=float)
        r = resid(d)
        if r is None:
            continue
        lam = 1e-3
        for _ in range(200):
            n0 = _norm(r)
            if n0 <= 1e-13 * scale:
                break
            J = np.empty((len(r), m))
            ok = True
            for j in range(m):
                h = 1e-7 * max(1.0, abs(d[j]))
                dp = d.copy()
                dp[j] += h
                rp = resid(dp)
                if rp is None:
                    ok = False
                    break
                J[:, j] = (rp - r) / h
            if not ok:
                break
            A = [[math.fsum(J[:, i] * J[:, j]) for j in range(m)] for i in range(m)]
            g = [math.fsum(J[:, i] * r) for i in range(m)]
            moved = False
            for _ in range(12):
                step = _solve([[A[i][j] + (lam * (A[i][i] + 1e-12) if i == j else 0.0)
                                for j in range(m)] for i in range(m)], [-x for x in g])
                if step is None:
                    lam *= 10
                    continue
                rn = resid(d + step)
                if rn is not None and _norm(rn) < n0:
                    d, r, lam, moved = d + step, rn, max(lam / 10, 1e-12), True
                    break
                lam *= 10
            if not moved:
                break
        n = _norm(r)
        if best_n is None or n < best_n:
            best, best_n = d, n
        if n <= 1e-9 * scale:
            break
    if best is None or best_n > 1e-6 * scale or not np.all(np.isfinite(best)):
        return None
    d = best.copy()

    def snapped(x):
        """The simple value (an integer, a half, or one of the left side's own constants,
        the answer for every respelling) within fit noise of `x`, or `x`."""
        for c in (*lv, round(x), round(x * 2) / 2):
            if abs(c - x) < max(1e-9 * max(abs(x), abs(c)), 1e-15):
                return float(c)
        return float(x)

    # all coordinates together first (the fit's noise is shared between them), then each, every
    # trial from the CURRENT fit: a coordinate trial built from the unsnapped fit undid the joint
    # snap on a tie (`<C_L0> = 0` in `(x + c)^2 -> x^2 + c x + c`: the fit's -2.5e-17 came back)
    for j in range(-1, m):
        trial = np.array([snapped(x) for x in d]) if j < 0 else \
            np.where(np.arange(m) == j, snapped(d[j]), d)
        rt, rd = resid(trial), resid(d)
        if rt is not None and rd is not None and _norm(rt) <= _norm(rd):
            d = trial
    for env in (generic[2], generic[3]):
        try:
            Lv = d_eval(tl, {**env, **cl_env})
            Rv = d_eval(tr, {**env, **cl_env, **{n: F(x) for n, x in zip(rnames, d)}})
        except Exception:
            return None
        if np.isfinite(Lv) != np.isfinite(Rv):
            return None
        if np.isfinite(Lv) and abs(Lv - Rv) > 1e-4 * max(1.0, abs(Lv)):
            return None
    return [float(x) for x in d], envs


def mp_polish_multi(tl, tr, nvars, cl_builders, d0, envs):
    """`mp_polish` for several right-side constants: Newton in the contract's values at the
    fit's environments, at a precision past the ladder's deepest rung; the f64 fit where the
    landscape defeats it. Returns `{name: mpf}`."""
    names = list(d0)
    old = mp.dps
    _LOCAL.polish_dps = None
    try:
        mp.dps = 2 * GAP_RUNGS[-1] + 50

        def env_at(env):
            e = {n: mpf(float(v)) for n, v in env.items()}
            e.update({n: b() for n, b in cl_builders.items()})
            return e

        try:
            targets = [c_eval(tl, env_at(env)) for env in envs]
        except Unresolved:
            return {n: mpf(d0[n]) for n in names}
        if any(misnan(t) or misinf(t) for t in targets):
            return {n: mpf(d0[n]) for n in names}

        def f(*d):
            out = []
            for env, t in zip(envs, targets):
                e = env_at(env)
                e.update(dict(zip(names, d)))
                out.append(c_eval(tr, e) - t)
            return out[:len(names)] if len(out) >= len(names) else out + [mpf(0)] * (len(names) - len(out))

        try:
            sol = mp.findroot(f, [mpf(d0[n]) for n in names], tol=mpf(10) ** (-(mp.dps - 30)),
                              maxsteps=100)
            sol = [mpf(x) for x in ([sol] if len(names) == 1 else list(sol))]
            # an exact-zero witness stays exact, as `mp_polish` keeps it, where zero fits as well
            # at every environment: Newton's residue of ~1e-557 for a true 0 is a nonzero value
            # where both sides are exactly zero (x = 0 in `(x + 0)^2 = x^2 + d0 x + d1`)
            zeroed = [mpf(0) if abs(x) < mpf(10) ** (-(mp.dps - 25)) else x for x in sol]
            if zeroed != sol:
                tol = mpf(10) ** (-(mp.dps - 30))
                try:
                    res = []
                    for env, t in zip(envs, targets):
                        e = env_at(env)
                        e.update(dict(zip(names, zeroed)))
                        res.append(abs(c_eval(tr, e) - t) <= tol * max(1, abs(t)))
                    if all(res):
                        sol = zeroed
                except Unresolved:
                    pass
            _LOCAL.polish_dps = mp.dps - 30
            return dict(zip(names, sol))
        except (Unresolved, ZeroDivisionError, ValueError, TypeError):
            return {n: mpf(d0[n]) for n in names}
    finally:
        mp.dps = old


def mp_polish(tl, tr, nvars, clb, c0, env0=None, rname='<C_R>'):
    """Refine an f64-fitted exists-witness to mp precision against the CONTRACT
    evaluator (the quantifier ranges over R; the f64 fit is only a starting point --
    left at f64 it manufactures 1e-17 'real changes' against exact transcendental
    literals like np.e, producing false clause-(a) kills). mp secant at a generic
    point; falls back to the f64 value if the landscape defeats it (any residual kill
    then surfaces in the sweep for investigation, never silently).

    THE GENERIC POINT IS THE ONE THE FIT WAS DETERMINED AT (`env0`, from `fit_witness`). A
    lattice head can make the target flat in the witness at the first generic point:
    `max(x, acos(c)) -> max(c_t, x)` at x = 1.7 reads 1.7 for every c_t below it, so the secant
    found no slope there, kept the float64 seed, and the frozen 1e-17 gap convicted the
    identity at x = 0. The fit already moved on to a point that pins the witness."""
    old = mp.dps
    gen = None if env0 is None else {n: float(v) for n, v in env0.items()}
    _LOCAL.polish_dps = None

    def done(v, ok):
        _LOCAL.polish_dps = (mp.dps - 30) if ok else None
        return v

    try:
        # THE WITNESS MUST OUT-RESOLVE THE LADDER. `<C_L>` is rebuilt exactly at each
        # rung while `<C_R>` is this fitted value merely re-rounded, so a witness good to
        # only 45 digits puts a FROZEN ~1e-45 gap between the two sides -- one that does
        # not decay, and that the decay test therefore reads as analytic. That
        # convicted the identity `pow abs ?0 <constant> -> pow abs ?0 <constant>`, whose
        # two sides are the same tokens. Fitting deeper than the deepest rung keeps the
        # comparison a statement about the FUNCTIONS rather than about this fit.
        def build_env():
            e = {}
            for i, n in enumerate(sorted(nvars)):
                e[n] = mpf(GEN[i % len(GEN)] if gen is None else gen[n])
            # the EXACT battery value (symbolic builder), NOT its f64 rendering: a
            # witness polished against f64-pi differs from the judge's exact mp.pi by
            # ~4e-17, producing false clause-(a) kills of the witness family. Rebuilt
            # after the depth is settled, since a symbolic atom is only as good as
            # the dps it was rendered at.
            if isinstance(clb, dict):
                e.update({n: b() for n, b in clb.items()})
            elif clb is not None:
                e['<C_L>'] = clb()
            return e

        # ...AND THE LADDER'S DEPTH IS OPERAND-SCALED, so `GAP_RUNGS[-1]` stopped
        # naming its deepest rung. Size the rule's own intermediates first and match the
        # depth the ladder will actually climb to. Measured on `log(cosh(C)) -> c_t` at
        # C = 710: cosh(710) ~ 1.1e308 puts rung 2 at dps 668 and rung 3 at dps 1336,
        # against a witness frozen at 300 -- so the SAME ~1e-300 residue sat at both
        # rungs, did not decay, and the decay test read it as an analytic gap. A
        # clause-(a) KILL of a rule that is true by construction. Costs nothing for an
        # ordinary rule: small intermediates give back exactly the old 300.
        mp.dps = GAP_RUNGS[-1] + 50
        _LOCAL.mag_sink.append([mpf(0), mpf(0), mpf(0)])
        try:
            c_eval(tl, build_env())
        except Unresolved:
            # NOT a fallback -- this probe exists to MEASURE, and a refusal is one of
            # its readings. `acosh(exp(exp(-1000)))` is 1.0e-217, but at dps 300 the
            # inner `exp` rounds to exactly 1.0 and `acosh` refuses at its boundary
            # band; returning the f64 seed here froze the witness at 0.0 and clause (a)
            # convicted the identity. The intermediates it DID see (exp(-1000) =
            # 5.1e-435) are enough to size the depth, and the target evaluation below
            # already falls back for real if the deeper rung refuses too.
            pass
        finally:
            _mag, _small, _ = _LOCAL.mag_sink.pop()
        mp.dps = max(mp.dps,
                     max(GAP_RUNGS[2],
                         2 * max(GAP_RUNGS[1], _required_dps(_mag, _small))) + 50)
        # `_WIT_RESID` was 10^-270 = "deeper than the deepest rung" when the deepest rung
        # was a fixed 250. It has to follow the ladder for the same reason the depth does.
        # A TARGET THE TABLE CANNOT READ AT THIS DEPTH is read at a shallower one: the witness
        # is then good to fewer digits, and `_LOCAL.polish_dps` says so, so the rungs finer than it
        # skip the point instead of convicting a frozen gap (`erf` reads to 8,192 bits, and
        # `erf(1)^10000 -> c_t` asks for 3,122 digits).
        while True:
            env = build_env()
            try:
                target = c_eval(tl, env)
                break
            except Unresolved:
                if mp.dps <= GAP_RUNGS[-1] + 50:
                    return done(mpf(c0), False)
                mp.dps = max(GAP_RUNGS[-1] + 50, mp.dps // 2)
        _wit_resid = mpf(10) ** (-(mp.dps - 30))
        if misnan(target) or misinf(target):
            return done(mpf(c0), False)

        _residue: list = []

        def target_is_residue():
            """Is `target` the RESIDUE of a cancellation, or a value in its own right?

            The decay question, asked of the target itself: a residue SHRINKS when the
            working precision rises (`sin(pi)` reads ~1e-300 at dps 300 and ~1e-600 at
            dps 600), a value STANDS STILL. Only for a residue is an absolute noise
            floor the right instrument -- `pow(acos(0), -3000)` is 4.37e-589 at every
            precision, out of one power and no subtraction at all, and the floor
            accepted 0 as its witness. The contract then judges by pure relative decay,
            sees a 100% frozen gap, and KILLs a rule true by construction. Measured
            over the widened constant quantifier: 75 of 97 such kills.

            Asked ONCE, lazily, and only where the answer can change the verdict, so an
            ordinary witness never pays for the extra depth.
            """
            if not _residue:
                lo = mp.dps
                try:
                    mp.dps = 2 * lo
                    t2 = c_eval(tl, build_env())
                except (Unresolved, ValueError):
                    t2 = None          # cannot tell: keep the floor (the old answer)
                finally:
                    mp.dps = lo
                _residue.append(
                    t2 is None or target == 0 or t2 == 0
                    or abs(t2) < abs(target) * mpf(10) ** (-(lo // 2)))
            return _residue[0]

        def accepts(residual):
            """Is this residual inside the noise of THIS computation?

            The test used to be `|r| <= _WIT_RESID * max(1, |target|)`, which for every
            target below 1 is a pure ABSOLUTE floor -- the shape removed from the
            contract's own comparison, left behind in the test that accepts a witness.
            It accepted 0 as the witness for `asin(inv(cosh(710))) = 8.9e-309`, since
            8.9e-309 is under 1e-270 absolutely though it is 100% wrong relatively; the
            contract then judged by pure relative decay, saw a frozen 8.9e-309 gap and
            KILLed a rule true by construction.

            Two scales, taken as a MAXIMUM rather than multiplied. The target's own size
            carries the relative claim. The noise floor -- the largest intermediate
            scaled by the working precision, the same quantity `_required_dps` reasons
            about -- carries the other half: below it a value is not distinguishable
            from zero, which is what keeps a CANCELLATION zero (`sin(pi)` reads ~1e-300
            at dps 300, not 0) from being chased as though it were a real witness.

            AND THE NOISE FLOOR IS ASKED ONLY WHERE IT MEANS SOMETHING. It is an
            ABSOLUTE band, so applied unconditionally it swallows every honestly tiny
            target as well; `target_is_residue` is what tells the two apart.
            """
            if abs(residual) <= _wit_resid * abs(target):
                return True
            noise = max(_mag, mpf(1)) * mpf(10) ** (-(mp.dps - 25))
            return abs(residual) <= noise and target_is_residue()

        def h(c):
            e = dict(env)
            e[rname] = c
            v = c_eval(tr, e)
            if misnan(v) or misinf(v):
                raise Unresolved()
            return v - target

        if c0 == 0:
            # an exact-zero witness stays exact (the secant otherwise drifts to ~1e-62
            # and crosses pow's discontinuity at (0,0), fabricating phantom events on
            # identities) -- but only VERIFIED: f64 saturation flattens tiny TRUE
            # witnesses to 0.0 (acos(tanh(cosh(4))) = 2.2e-12 reads exactly 0 in f64;
            # tanh saturates at ~19), and freezing that zero fabricated clause-(a)
            # kills. If the contract rejects 0, fall through to the secant (the
            # +-1e-12 bracket recovers a tiny witness; h is linear for a
            # bare-<constant> RHS).
            try:
                if accepts(h(mpf(0))):
                    return done(mpf(0), True)
            except Unresolved:
                return done(mpf(0), True)
        try:
            a, b = mpf(c0) * (1 - mpf('1e-8')) - mpf('1e-12'), mpf(c0) * (1 + mpf('1e-8')) + mpf('1e-12')
            fa, fb = h(a), h(b)
            # Track the best iterate. Tightening the target must never turn a GOOD
            # witness into the f64 seed: falling back to `c0` would put a ~1e-17 frozen
            # gap between the sides, which is the same defect two orders worse.
            best, best_r = None, None
            for _ in range(200):
                if fb == fa:
                    break
                c = b - fb * (b - a) / (fb - fa)
                fc = h(c)
                a, fa, b, fb = b, fb, c, fc
                if best_r is None or abs(fc) < best_r:
                    best, best_r = c, abs(fc)
                if accepts(fc):
                    if abs(c) < mpf(10) ** (-(mp.dps - 25)):
                        try:
                            if accepts(h(mpf(0))):
                                return done(mpf(0), True)   # snap near-zero polish results to exact 0
                        except Unresolved:
                            pass
                    return done(c, True)
            if best is not None and best_r is not None:
                try:
                    if best_r < abs(h(mpf(c0))):
                        return done(best, False)        # short of target, but better than the seed
                except Unresolved:
                    return done(best, False)
        except (Unresolved, ZeroDivisionError):
            pass
        return done(mpf(c0), False)
    finally:
        mp.dps = old


# ---------------------------------------------------------------- jump preimages
#: The heads whose value jumps where an argument crosses a level: `floor` and `ceil` at the
#: integers, `mod` by a literal divisor c at the multiples of c, `harmonic` at its poles (the
#: negative integers), `atan2` where y crosses 0. A rule false only where an argument sits
#: exactly at such a level (`ceil(sinh(x) + 1/2) - floor(sinh(x) + 1/2) -> 1` at
#: sinh(x) = k - 1/2) is false at points no battery or grid holds: the preimage is
#: transcendental, so no double is one and no reading near one decides the head.
_JUMP_HEADS = frozenset({'floor', 'ceil', 'mod', 'harmonic', 'atan2'})
#: The heads with a kink or a switch, `abs` at 0 and `max`/`min` where the arguments are equal.
#: A jump head above one can touch its level there without crossing it (`ceil(abs(cos(x)))`
#: reaches 0 only at cos(x) = 0), so a kink under a jump head is probed too.
_KINK_HEADS = frozenset({'abs', 'max', 'min'})
#: At most this many preimages per rule.
MAX_PREIMAGES = 16
#: The precision a preimage is solved at; a rung finer than `_PREIMAGE_DPS - 30` reads it as
#: Unresolved (as a polished witness, `_LOCAL.polish_dps`). Within the polish's precision, so a
#: fitted constant on the probed side stays readable.
_PREIMAGE_DPS = 2 * GAP_RUNGS[-1]


def _has_slot(tree):
    if tree[0] == 'slot':
        return not tree[1].startswith('<C')
    return tree[0] != 'lit' and any(_has_slot(c) for c in tree[1:])


def _subtree_set(tree, out=None):
    """Every subtree of `tree` (none for None)."""
    out = set() if out is None else out
    if tree is not None:
        out.add(tree)
        if tree[0] not in ('slot', 'lit'):
            for c in tree[1:]:
                _subtree_set(c, out)
    return out


def _ulps(x, k):
    """The double `k` steps from `x`."""
    for _ in range(abs(k)):
        x = math.nextafter(x, math.inf if k > 0 else -math.inf)
    return x


def _jump_probes(tree, under_jump=False, out=None):
    """The level sets of `tree`'s jumps, `(kind, chain, other)`: `chain` (a subtree holding a
    slot) crosses a level of `kind` -- 'int' (the integers), 'neg' (the negative integers),
    ('mult', c) (the multiples of the literal c), 'zero' -- or, for kind 'switch', crosses
    `other`."""
    out = [] if out is None else out
    head = tree[0]
    if head in ('slot', 'lit'):
        return out
    args = tree[1:]
    if head in ('floor', 'ceil') and _has_slot(args[0]):
        out.append(('int', args[0], None))
    elif head == 'harmonic' and _has_slot(args[0]):
        out.append(('neg', args[0], None))
    elif head == 'mod' and _has_slot(args[0]) and args[1][0] == 'lit':
        c = args[1][1]
        if isinstance(c, (int, float, Fraction)) and not isinstance(c, bool) \
                and math.isfinite(c) and c != 0:
            out.append((('mult', Fraction(c)), args[0], None))
    elif head == 'atan2' and _has_slot(args[0]):
        out.append(('zero', args[0], None))
    elif under_jump and head == 'abs' and _has_slot(args[0]):
        out.append(('zero', args[0], None))
    elif under_jump and head in ('max', 'min') and (_has_slot(args[0]) or _has_slot(args[1])):
        out.append(('switch', args[0], args[1]))
    for a in args:
        _jump_probes(a, under_jump or head in _JUMP_HEADS, out)
    return out


def _pole_probes(tree, out=None):
    """The poles of `tree`: each subtree holding a slot whose zero is a zero of a divisor -- a
    quotient's divisor, the operand of `inv`, the base of a power or a root at a negative literal
    exponent -- and so a pole of the expression: the divisor itself and, where it is a product, a
    negation, or a positive power or root, the parts whose zero is its zero (a double root never
    changes sign). A bare slot is left out: zero is a point of every battery."""
    out = [] if out is None else out
    head = tree[0]
    if head in ('slot', 'lit'):
        return out
    args = tree[1:]

    def carriers(d):
        yield d
        if d[0] == '*':
            for f in d[1:]:
                yield from carriers(f)
        elif d[0] == 'neg':
            yield from carriers(d[1])
        elif d[0] in ('pow', 'rootn') and d[2][0] == 'lit' and _negative_literal(d[2][1]) is False:
            yield from carriers(d[1])

    divisor = None
    if head == '/':
        divisor = args[1]
    elif head == 'inv':
        divisor = args[0]
    elif head in ('pow', 'rootn') and args[1][0] == 'lit' and _negative_literal(args[1][1]):
        divisor = args[0]
    if divisor is not None:
        for c in carriers(divisor):
            if c[0] != 'slot' and _has_slot(c) and c not in out:
                out.append(c)
    for a in args:
        _pole_probes(a, out)
    return out


def _negative_literal(v):
    """Is the literal value `v` below zero (True), at or above it (False), or no number (None)?"""
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return None if math.isnan(f) else f < 0


#: THE HEADS WITH A FINITE SINGULAR POINT, each with the kind of point an argument approaches:
#: `atanh`, `asin` and `acos` at +-1 from inside, `acosh` at 1 from above, `log` at 0 from above,
#: `tan` at +-pi/2 from both sides, and a divisor (`/`'s second argument, `inv`'s operand, the base
#: of `pow` or `rootn` at a negative literal exponent, `_approach_probes`) at 0 from both sides.
#: Beside such a point the head's value or its derivative leaves every bound, and a rule true at
#: the battery's moderate magnitudes can fail on a band there that no battery point, grid point,
#: row or rung holds: `acos(cos(atanh(x0))) -> abs(atanh(x0))` is false on tanh(pi) < |x0| < 1,
#: where atanh passes pi (2.48 against 3.80 at 0.999), and `acos(cos(atanh(x0)/2)) ->
#: abs(atanh(x0)/2)` on tanh(2 pi) < |x0| < 1, 7e-6 wide.
_APPROACH_HEADS = {'atanh': 'unit', 'asin': 'unit', 'acos': 'unit', 'acosh': 'one',
                   'log': 'zero+', 'tan': 'tan'}

#: Each kind's singular points and the side the argument approaches from (+1 from above, -1 from
#: below).
_APPROACH_SIDES = {
    'unit': ((1, -1), (-1, 1)),
    'one': ((1, 1),),
    'zero+': ((0, 1),),
    'zero': ((0, -1), (0, 1)),
    'tan': (('pi/2', -1), ('pi/2', 1), ('-pi/2', -1), ('-pi/2', 1)),
}

#: The approach's distances from a singular point, relative to max(1, |point|), down to the double
#: beside it (0).
APPROACH_OFFSETS = (1e-1, 1e-2, 1e-3, 1e-5, 1e-8, 1e-12, 0)

#: At most this many approach points per rule.
MAX_APPROACHES = 48


def _approach_probes(tree, out=None):
    """The singular points of `tree`'s heads an argument holding a slot can approach,
    `(kind, chain)`: `chain` the argument, `kind` one of `_APPROACH_SIDES`'s (`_APPROACH_HEADS`;
    'zero' for a divisor)."""
    out = [] if out is None else out
    head = tree[0]
    if head in ('slot', 'lit'):
        return out
    args = tree[1:]
    found = []
    if head in _APPROACH_HEADS:
        found.append((_APPROACH_HEADS[head], args[0]))
    if head == '/':
        found.append(('zero', args[1]))
    elif head == 'inv':
        found.append(('zero', args[0]))
    elif head in ('pow', 'rootn') and args[1][0] == 'lit' and _negative_literal(args[1][1]):
        found.append(('zero', args[0]))
    for item in found:
        if _has_slot(item[1]) and item not in out:
            out.append(item)
    for a in args:
        _approach_probes(a, out)
    return out


def _approach_level(point, side, offset):
    """The double an argument takes at `offset` (relative to max(1, |point|)) from the singular
    `point` on `side`, or, at offset 0, the double beside it there."""
    s = {'pi/2': math.pi / 2, '-pi/2': -math.pi / 2}.get(point, point)
    if offset:
        return float(s) + side * offset * max(1.0, abs(float(s)))
    with mp.workdps(BASE_DPS):
        exact = mp.pi / 2 if point == 'pi/2' else -mp.pi / 2 if point == '-pi/2' else mpf(point)
        d = float(s)
        if side < 0 and mpf(d) >= exact:
            d = math.nextafter(d, -math.inf)
        if side > 0 and mpf(d) <= exact:
            d = math.nextafter(d, math.inf)
    return d


#: THE HEADS FLOAT64 ROUNDS TO A CONSTANT ON A RUN OF DOUBLES around a finite argument, a
#: rounding plateau (a region, since the reals have no zero there): `exp` and `erfc` to 1
#: around 0, `cos` and `cosh` to 1 around 0 and `cos` to -1 around +-pi, `sin` to +-1 around
#: +-pi/2, `erfc` to 2 and `erf` and `tanh` to +-1 past their saturation. A change of kind on a part
#: of one side's plateau lies between the plateaus' edges, which no battery point, grid point or
#: rung holds: `pow(erfc(x0), inf) -> pow(exp(x0), -inf)` is 1.0 against +inf on -9.84e-17 < x0 <
#: -5.55e-17, where erfc rounds to 1.0 and exp to 1 - 2^-53 (both +inf in the reals).
_PLATEAU_HEADS = frozenset({'exp', 'erfc', 'erf', 'cos', 'cosh', 'tanh', 'sin'})

#: At most this many plateau edges per rule.
MAX_PLATEAU_EDGES = 24

#: The relative offsets of the doubles read about a plateau's edge, each way (0: the edge's
#: nearest double).
PLATEAU_OFFSETS = (0.0, 2.0 ** -3, 2.0 ** -10, 2.0 ** -30, 2.0 ** -52)


def _plateau_probes(tree, out=None):
    """The rounding plateaus of `tree`'s heads an argument holding a slot can reach,
    `(head, chain)` (`_PLATEAU_HEADS`)."""
    out = [] if out is None else out
    head = tree[0]
    if head in ('slot', 'lit'):
        return out
    args = tree[1:]
    if head in _PLATEAU_HEADS and _has_slot(args[0]) and (head, args[0]) not in out:
        out.append((head, args[0]))
    for a in args:
        _plateau_probes(a, out)
    return out


@functools.lru_cache(maxsize=None)
def _plateau_edges(head):
    """The arguments, as doubles, where `head`'s real value crosses the halfway points beside a
    value float64 rounds a run to: 1 - 2^-54 and 1 + 2^-53 beside 1 (ties to even keep both on the
    plateau), 2 - 2^-53 beside 2, -1 + 2^-54 beside -1."""
    with mp.workdps(60):
        below, above = 1 - mpf(2) ** -54, 1 + mpf(2) ** -53
        if head == 'exp':
            edges = [mp.log(below), mp.log(above)]
        elif head == 'erfc':
            edges = [mp.erfinv(1 - above), mp.erfinv(1 - below),
                     mp.erfinv(1 - (2 - mpf(2) ** -53))]
        elif head in ('erf', 'tanh'):
            u = mp.erfinv(below) if head == 'erf' else mp.atanh(below)
            edges = [u, -u]
        elif head == 'cosh':
            u = mp.acosh(above)
            edges = [u, -u]
        elif head == 'cos':
            u = mp.acos(below)
            edges = [u, -u, mp.pi - u, mp.pi + u, -mp.pi - u, -mp.pi + u]
        elif head == 'sin':
            u, h = mp.acos(below), mp.pi / 2
            edges = [h - u, h + u, -h - u, -h + u]
        else:
            edges = []
        return tuple(float(e) for e in edges)


def _float_preimage(f, lo, hi, level):
    """A double where the float64 function `f` crosses `level` between the doubles `lo` and `hi`
    (`f(lo) - level` and `f(hi) - level` of opposite signs), by bisection down to adjacent doubles
    (a level near 1e-16 is found to its own last place), or None: a probe's place, read exactly at
    that double afterwards."""
    def g(x):
        try:
            return float(f(x)) - level
        except Exception:  # noqa: BLE001  (a point float64 cannot read stops the search)
            return math.nan
    glo, ghi = g(lo), g(hi)
    if not glo * ghi < 0:
        return None
    for _ in range(256):
        mid = lo / 2 + hi / 2
        if not lo < mid < hi:
            break
        gm = g(mid)
        if gm != gm:
            return None
        if gm == 0:
            return mid
        if (gm < 0) == (glo < 0):
            lo, glo = mid, gm
        else:
            hi, ghi = mid, gm
    return lo if abs(glo) <= abs(ghi) else hi


def _levels(kind, u, w):
    """The levels of `kind` strictly between the sampled values `u` and `w`: at most the two
    nearest each end, and 0 where it lies between."""
    lo, hi = min(u, w), max(u, w)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo == hi:
        return []
    if kind in ('zero', 'switch'):
        return [Fraction(0)] if lo < 0 < hi else []
    step = kind[1] if isinstance(kind, tuple) else Fraction(1)
    a, b = math.floor(lo / step) + 1, math.ceil(hi / step) - 1
    ks = sorted({k for k in (a, a + 1, b - 1, b, 0) if a <= k <= b})
    if kind == 'neg':
        ks = [k for k in ks if k < 0]
    # within the doubles' exact integers: past them the table reads a level at the working
    # precision, and a reading that rounds onto an integer is no exact one
    return [k * step for k in ks if abs(k * step) <= 2 ** 53]


def _substituted(tree, chain, value):
    """`tree` with every subtree equal to `chain` replaced by `value` (a tree)."""
    if tree == chain:
        return value
    if tree[0] in ('slot', 'lit'):
        return tree
    return (tree[0],) + tuple(_substituted(c, chain, value) for c in tree[1:])


def _illinois(f, lo, hi, rel):
    """The Illinois method on the bracket `(lo, hi)` until it is `rel` wide (relative), or None
    where `f` does not change sign across it."""
    flo, fhi = f(lo), f(hi)
    if not (flo * fhi < 0):
        return None
    side, x = 0, lo
    for _ in range(300):
        x = (lo * fhi - hi * flo) / (fhi - flo)
        if not lo < x < hi:
            x = (lo + hi) / 2
        fx = f(x)
        if fx == 0 or hi - lo <= rel * max(1, abs(x)):
            break
        if (fx < 0) == (flo < 0):
            lo, flo = x, fx
            if side == -1:
                fhi /= 2
            side = -1
        else:
            hi, fhi = x, fx
            if side == 1:
                flo /= 2
            side = 1
    return x


def _solve_preimage(f, lo, hi):
    """A root of the continuous `f` in the bracket `(lo, hi)` (mpf, f changing sign across it)
    at the current precision, by the Illinois method (first at 30 digits, then refined);
    `(x, d)` with `x - d` and `x + d` on the two sides of the root, or None where `f` does not
    cross zero there (a jump of its own)."""
    target = mp.dps
    try:
        mp.dps = 30
        x = _illinois(f, lo, hi, mpf(10) ** -25)
    finally:
        mp.dps = target
    if x is None:
        return None
    d0 = mpf(10) ** -20 * max(1, abs(x))
    x = _illinois(f, x - d0, x + d0, mpf(2) ** (-mp.prec + 8))
    if x is None:
        return None
    d = mpf(10) ** (-(mp.dps // 2)) * max(1, abs(x))
    try:
        fl, fh = f(x - d), f(x + d)
    except Unresolved:
        return None
    if not (fl * fh < 0) or max(abs(fl), abs(fh)) > mpf(10) ** (-(mp.dps // 4)):
        return None
    return x, d


# ---------------------------------------------------------------- the judge
def _point_verdict(tl, tr, env_mp, owed=False):
    """confirmed contract verdict at one point -> (verdict|None, snapped)

    At a point the judge `owed` a reading (one it may not leave unread), rung 2 is sized to resolve
    a bounded function left inside its band at rung 1 too, from its distance to the bound
    (`floor(erf(exp(3)))` is 0, read at about 400 digits; `erf(exp(3))` is 1 - 1.7e-177). A sampled
    point keeps the rung its intermediates size, and where it stays unread it counts neither way.

    Rung agreement alone is necessary and NOT sufficient, and this is where that used to
    bite. Confirming the CLASS of a verdict ('REAL-CHANGE' at both rungs) says nothing
    about whether the disagreement is real, because catastrophic cancellation swamps both
    rungs alike: mpmath at dps 50 and at dps 120 can agree perfectly that two equal
    numbers differ. Measured, the identity `log(cosh(25t) + sinh(25t)) = 25t` -- exactly
    true on all of R -- was KILLed at bc-positive-measure with 56 of 167 grid points
    "disagreeing" at dps 50, collapsing to 22, 17, 8, 4, 3 as the precision doubled.

    That monotone collapse IS the answer, and it is now what the finite half asks: a
    residue decays with the working precision and an analytic gap does not (the decay test, above
    `compare_classes`). The identity above is spared on decay -- its dps-50 residue of
    8.5e-21 would fail any magnitude bar, and still falls 10^69 by dps 120.

    The class half is unchanged and keeps the two/three-rung rule, because a class has no
    gap to watch. It is also the remaining hole: where cancellation drives a sum to a
    computed EXACT ZERO the left side reads `log(0) = -inf`, so the disagreement is a
    CLASS change and no decay test can fire on it. Rung 2's OPERAND SCALING is what
    addresses that -- at t = -20 the cancellation is ~217 digits deep, and the rung sized
    from the operands actually seen reaches past it where a fixed 120 never could.

    A SECOND hole, which the decay test opened wider before the boundary band closed it. The three EXACT
    identities that were three grid points from conviction -- `cos asin tanh _0 ->
    inv cosh _0` and two siblings -- moved TOWARD the bar rather than away from it: the bc
    measure rose from under 0.0167 to 0.03593 against a kill bar of 0.05. The decay test
    was never the cause at the point level; at the convicting grid point
    (_0 = -19.9862579) both the contract evaluator and bare mpmath put the gap at 10^-34.5
    (dps 50) and 10^-106.2 (dps 120), a drop of 71.6 that reads as residue and returns
    'eq'. The cause was SATURATION at `tanh`'s asymptote, where a rounded +-1 makes a
    relative gap of 1.0 that is identical at every affordable rung -- stability the decay
    test reads as analytic. It is refused at the asymptote now (the table's boundary band) and the
    rows that refuse at rung 1 are settled by the CLIMB below. Measured after both: those
    identities sit at 0 of 167 grid points, better than the 2 of 167 they scored before
    the decay test existed.
    """
    def once(dps, track=False):
        """One reading at `dps` -> (class_verdict|None, gap|None), or None if Unresolved.

        `class_verdict` is set whenever nan/inf is involved -- there the classes are the
        whole finding. Otherwise both sides are finite and `gap` carries it. With `track`,
        also report the largest finite intermediate either side produced, which is what
        sizes a cancellation."""
        mp.dps = dps
        if track:
            _LOCAL.mag_sink.append([mpf(0), mpf(0), mpf(0)])
        try:
            cl = cls_mp(c_eval(tl, env_mp()))
            cr = cls_mp(c_eval(tr, env_mp()))
        except Unresolved:
            return None
        finally:
            if track:
                once.mag, once.small, once.band = _LOCAL.mag_sink.pop()
        _LOCAL.lhs_kind = _kind(cl)
        v = compare_classes(cl, cr)
        return (v, None) if v is not None else (None, gap_reading(cl, cr))

    old = mp.dps
    snap0 = _LOCAL.snaps
    _LOCAL.lhs_kind = None
    try:
        once.mag = once.small = once.band = None
        r1 = once(BASE_DPS, track=True)
        snapped1 = _LOCAL.snaps > snap0
        small = getattr(once, 'small', None)
        band = getattr(once, 'band', None)
        if owed and band:
            small = band if not small else min(small, band)
        # RUNG 2 IS OPERAND-SCALED. A fixed 120 confirms nothing when the intermediates
        # are 10^217: both rungs are swamped alike, agree on a manufactured verdict, and
        # the class comparison reads that agreement as evidence. The precision now comes
        # from the operands that were actually seen, so rung 2 is a second opinion rather
        # than a second copy of the first.
        dps2 = max(GAP_RUNGS[1], _required_dps(getattr(once, 'mag', None), small))
        dps3 = max(GAP_RUNGS[2], 2 * dps2)

        # CLIMB PAST AN UNRESOLVED RUNG. A rung refuses when an intermediate lands inside
        # its boundary-honesty band, and that band NARROWS as the precision rises:
        # tanh(60) is inside it at dps 50 (band 1e-40) and well outside at dps 120
        # (1e-110). Bailing out at rung 1 therefore abstained on rows a higher rung can
        # settle -- measured, when the band went on tanh, that short-circuit sent 275
        # rules of a shipped rule file to UNRESOLVED-COVERAGE and dropped the kills from 65
        # to 27. An Unresolved is a statement about the RUNG, not about the rule.
        rungs = (BASE_DPS, dps2, dps3)
        r_lo = lo_dps = hi_dps = None
        for i in range(len(rungs) - 1):
            # A climbed rung measures the intermediates afresh: the refusing rung stopped at
            # the node it could not read, so it never saw the operands beyond it
            # (`tanh(100)*cosh(100) - sinh(100)` stops at `tanh` at dps 50 and never meets
            # the 10^43 the cancellation is scaled by).
            r = r1 if i == 0 else once(rungs[i], track=True)
            if r is not None:
                r_lo, lo_dps, hi_dps = r, rungs[i], rungs[i + 1]
                break
        if r_lo is None:
            # Refused at every rung we can afford -- so ask the one question that needs
            # no rung at all (the saturation rule). Reached only here, so it cannot move a verdict the
            # ladder was able to reach.
            return saturation_verdict(tl, tr, env_mp), snapped1
        cls1, gap1 = r_lo

        if cls1 is not None:
            # nan/inf: a CLASS is confirmed by agreement at a second rung -- there is no
            # gap to watch decay, so this half keeps the two/three-rung rule unchanged.
            # PAST THE CEILING, a class is no reading either: where the large intermediates
            # alone demand more digits than any rung carries, a sum of them reads an exact
            # zero at every affordable rung, and `log` of it a manufactured -inf
            # (`log(cosh(x) + sinh(x)) - x -> 0` at x = -1e4 cancels two numbers near
            # 10^4342). Skip, never convict.
            if _demanded_dps(getattr(once, 'mag', None), None) > MAX_DPS:
                return saturation_verdict(tl, tr, env_mp), snapped1
            r2 = once(hi_dps)
            if r2 is None:
                return None, snapped1
            if r2[0] == cls1 and not snapped1:
                return cls1, snapped1
            # a snapped agreement can be fabricated, and a disagreement is unsettled:
            # both take one rung higher.
            r3 = once(max(GAP_RUNGS[2], 2 * hi_dps))
            cls3 = r3[0] if r3 is not None else None
            return (r2[0] if r2[0] == cls3 else None), snapped1

        # BOTH FINITE -- decided by DECAY, never by size (see the decay test above).
        hi = once(hi_dps)
        if hi is None or hi[0] is not None or hi[1] is None:
            return None, snapped1            # class flipped / Unresolved: never convict
        d_lo, s_lo = gap1
        d_hi, s_hi = hi[1]
        # A RUNG THAT LOST A SIDE ENTIRELY CANNOT DATE A DECAY. `d == scale` (with a
        # nonzero scale) says exactly one side read 0 while the other did not: the rung
        # saw no agreement at all, and a rate measured from a reading pinned at the
        # instrument's rail is not a rate. `acos(cos(exp(-100)))` is 3.7e-44, but at dps
        # 50 `cos` of it rounds to exactly 1.0 and `acos` gives 0 -- so rung 1 read a
        # 100% gap, rung 2 read 1.1e-78, and the drop came to 34.5 against a bar of 35.
        # A true identity convicted by three tenths of a decade.
        #
        # Climb, and measure the rate between the two rungs that BOTH saw something.
        # This can only ever DELAY a conviction to a stricter pair, never prevent one:
        # where the vanished side is genuinely zero -- a written 0, as in
        # `exp(sinh(-10)) -> 0` -- it is still zero at the higher rung, the rail reading
        # repeats, and the KILL stands.
        if d_lo == s_lo != 0 and d_hi != s_hi:
            lo_dps, gap1 = hi_dps, hi[1]
            hi_dps = max(GAP_RUNGS[2], 2 * hi_dps)
            hi = once(hi_dps)
            if hi is None or hi[0] is not None or hi[1] is None:
                return None, snapped1
            d_lo, s_lo = gap1
            d_hi, s_hi = hi[1]
        # THE FINER RUNG FOUND NO SEPARATION AT ALL. That is the deepest evidence of
        # agreement the ladder can produce, and it is not something the floor below
        # should be allowed to argue with: at dps 918 the two sides of
        # `asin(inv(cosh(1000))) -> c_t` are bit-identical, yet flooring that exact zero
        # by the computation's own magnitude (cosh(1000) ~ 1e434) put a 9.9e-485 gap
        # where the rung had measured none, larger than the 2.2e-485 the COARSER rung
        # reported -- a negative drop, and a clause-(a) KILL of an identity.
        #
        # A false rule does not reach here: a fixed gap stays visible at the finer rung,
        # which is why `pow np.e sinh -10 -> 0` still reads 1.03e-4783 at every rung and
        # is still convicted below. This also subsumes the exactly-zero-on-both-sides
        # case, which is why the scale below can no longer be zero.
        #
        # PRECISION RUN OUT IS NO EQUALITY. Where the point asks for more digits than the
        # ceiling allows (`_demanded_dps` past `MAX_DPS`), the finer rung is clamped, and a
        # separation below its resolution reads as none: `x^2 + 1 + 1e-3000 -> x^2 + 1` is
        # false by 1e-3000 at every x, and both clamped rungs read the two sides equal. The
        # same clamped rung can show a gap the coarse rung read as zero (1e-1500 at dps 2000,
        # 0 at dps 50); measured from the coarse rung's floor that is no decay but a gap
        # appearing. Neither is a reading of equality: the point is Unresolved (refused with
        # uncertainty, never certified). A decay between two readings that both saw a gap
        # stays evidence of agreement.
        exhausted = _demanded_dps(getattr(once, 'mag', None),
                                  getattr(once, 'small', None)) > MAX_DPS
        if d_hi == 0:
            return (None if exhausted else 'eq'), snapped1
        # ONE SCALE FOR BOTH RUNGS, AND IT IS THE VALUE'S, NEVER THE
        # COMPUTATION'S. The separations are absolute; the scale is
        # fixed here, so it divides out of the ratio and touches nothing but the floor.
        # This used to take the largest INTERMEDIATE into the max (`_LOCAL.mag_sink`'s
        # `once.mag`), on the argument that an exactly-cancelling source offers no
        # scale from its own value -- and that scaled the floor by everything the
        # computation passed through: `acos(inv(exp(exp 5))) -> div2 np.pi` has a
        # FIXED gap of -3.5e-65, the intermediate `exp(exp 5)` = 2.85e64 put the
        # rung-1 floor at 2.85e14, and the drop read 78.9 decades against a bar of 65
        # -- a false rule CERTIFIED core, in both authorities, for the whole
        # `acos inv cosh c` family. The value scale (pi/2 here) puts the floor at
        # 1.57e-50 and the fixed gap stands still beside it, as a fixed gap must.
        # The exactly-cancelling source keeps its intermediate scale, and ONLY it:
        # when the coarse rung's whole reading vanished (`s_lo == 0` -- total
        # cancellation, `log(exp x * exp -x)` at x = 1e4 rounds through 1.0 to an
        # exact 0), the sides offer no value to scale by, the residue that appears
        # at the finer rung is residue OF the intermediate, and flooring by the
        # value scale (the residue itself) convicts the true identity at 19.8% of
        # the grid. The distinguisher is s_lo itself: the families the gap exists for arrive with
        # `s_lo ~ pi/2` -- the coarse rung SAW the value, so the value sets the
        # floor and the fixed 3.5e-65 gap stands. `_LOCAL.mag_sink` keeps its other
        # consumer, the precision-demand estimator, either way.
        #
        # THE COARSE RUNG SAW THE VALUE only where its value did not fall away as residue does.
        # Where both sides cancel (`atan2(y, |x|) - atan(y/|x|)`, zero for every x > 0, its two
        # spellings `y/|x|` and `y*|1/x|` alike), each rung reads the sides as residue of the
        # cancelled intermediates: identical at dps 50 (7.97e-59 both, no separation), and at the
        # finer rung exactly 0 against 6.9e-136. A value that falls by more than half the added
        # precision between the rungs, the decay test's own bar, was residue at the coarse rung,
        # as one that vanished there is, and the intermediates set the scale.
        mag = getattr(once, 'mag', None) or mpf(0)
        vanished = s_lo == 0 or mp.log10(s_lo / s_hi) > (hi_dps - lo_dps) / 2
        scale = max(s_hi, abs(mag)) if vanished else max(s_lo, s_hi)
        # A separation of exactly zero is still not a special VERDICT -- it enters as
        # the rung's own resolution, "closer than this rung can see", which is what
        # keeps `log np.e -> 1` and 31 other exact identities resolvable when their
        # sides agree to full precision at one rung and differ by a rounding at the
        # next. What changed is that the resolution is now taken AT THIS SCALE.
        #
        # AND NOTHING NONZERO IS FLOORED, which is the half that does the work. An
        # absolute 10^-dps floor acquits `pow np.e sinh -10 -> 0`: the true value is
        # 1.03e-4783 at every precision -- tiny, but FIXED, and false -- so a floor
        # that swamps it manufactures a decay it does not have. Left unfloored it
        # stands still beside its own scale and clause (a) convicts it.
        g_lo = d_lo if d_lo != 0 else scale * mpf(10) ** (-lo_dps)
        g_hi = d_hi
        # Residue falls with the added precision; an analytic gap does not move, and a
        # gap that only BECOMES visible higher up (deep saturation) drops by less than
        # nothing. Half the added precision separates them with >=30 decades to spare.
        drop = mp.log10(g_lo / g_hi)
        if drop > (hi_dps - lo_dps) / 2:
            return (None if exhausted and d_lo == 0 else 'eq'), snapped1
        # A RUNG THAT SAW NO SEPARATION CANNOT DATE A DECAY EITHER. Its exact zero is "closer
        # than this rung can see", and the floor above reads that at the value's scale; where
        # the value comes out of a cancellation, the rung saw only as far as the cancelled
        # operands' scale, coarser by the cancellation's depth. `log(erf(15.01))` is
        # -4.77e-100, `log` of a value within 1e-99 of 1: at dps 120 both sides of
        # `log(atanh(tanh(erf(x)))) -> log(erf(x))` read the same digits, the floor put their
        # separation at 4.8e-220, and the residue of 1.9e-270 at dps 250 fell 50 decades
        # against a bar of 65. Climb, as for a lost side, and measure between the two rungs
        # that both saw a separation. A fixed gap the coarse rung could not see stays where it
        # is at the finer pair and is convicted below.
        if d_lo == 0 and hi_dps < MAX_DPS:
            top = min(MAX_DPS, max(GAP_RUNGS[2], 2 * hi_dps))
            r3 = once(top)
            if r3 is not None and r3[0] is None and r3[1] is not None:
                d_top = r3[1][0]
                if d_top == 0 or mp.log10(d_hi / d_top) > (top - hi_dps) / 2:
                    return (None if exhausted else 'eq'), snapped1
        # PAST THE CEILING, UNRESOLVED -- NEVER CONVICTED. That is what `MAX_DPS`
        # documents, and the ladder did not do it: it read a rung clamped to 2000 as
        # though it were the rung the point asked for. At c = -3000, `exp(c) = 1e-1303`
        # needs dps 2656 before `cos` of it is anything but exactly 1.0, so every
        # affordable rung reads `acos(1) = 0`, the gap never moves, and clause (a)
        # convicts `acos(cos(exp(c))) -> c_t` -- true for every c by construction.
        #
        # Only the CONVICTION is withheld. A decay the clamped rungs could still see is
        # evidence of agreement and keeps its 'eq'; running out of precision is a
        # statement about the judge, and the house rule for that is skip, never convict.
        #
        # AND NOT WHERE A SIDE IS WRITTEN. The same LITERAL PROVENANCE that governs the
        # boundary bands governs this: a side the rule SPELLS is exact at every rung, so
        # a gap against it is not one more precision could ever close. `10^sinh(-10)` is
        # 5.8e-11014 -- far below any affordable rung, and no closer to the 0 the rule
        # writes than it was at dps 50. Withholding there would abstain on 26 shipped
        # rows the judge convicts correctly, which is the exact-zero family exactly.
        if (_demanded_dps(getattr(once, 'mag', None),
                          getattr(once, 'small', None)) > MAX_DPS
                and tl[0] != 'lit' and tr[0] != 'lit'):
            return saturation_verdict(tl, tr, env_mp), snapped1
        # ...BUT A WRITTEN SIDE DOES NOT MAKE A CANCELLATION READABLE. Where the LARGE
        # intermediates alone demand more than the ceiling and both sides read inside the
        # noise those intermediates leave at the rung, the computed side is that noise:
        # `cosh(x)^2 - sinh(x)^2 -> 1` at x = 1e4 cancels two numbers near 10^8686, which
        # no affordable rung resolves, and the written 1 beside it says nothing about the
        # difference. A large value standing above the noise (`exp(exp(10)) -> 0`) is read.
        big = abs(mag)
        if (_demanded_dps(big, None) > MAX_DPS
                and max(s_lo, s_hi) <= big * mpf(10) ** (-(lo_dps - 10))):
            return saturation_verdict(tl, tr, env_mp), snapped1
        return 'REAL-CHANGE', snapped1
    finally:
        mp.dps = old


#: The modes, in the order every table lists them, are `_modes.MODES`: strict and permissive.

#: THE TIERS, the one registry: each tier is the set of modes a judged rule holds in, and so the
#: modes whose files may hold it (`verify.MODE_TIERS` is read off it, and the documentation's
#: tier table is checked against it). PERMISSIVE INCLUDES FLOAT64 AS IT READS NUMBERS: a rule holds
#: in permissive where float64, read with one zero and with a division by an exact zero as no value
#: (`division_refused`), holds it, or where permissive's own criterion holds (the
#: reals' values at float resolution, with its extensions). So a rule strict holds is `core`,
#: whatever permissive's own reading says (`floor(tanh(40)) -> 1` is float64's own value, off the
#: reals), unless its float64 truth rests on a division by an exact zero and permissive's own
#: criterion refuses it: `strict` (`exp(-inf/x0) -> 0^(1/x0)`, +inf against 0^(-1) = +inf at
#: x0 = -1, where a division by zero has no value in permissive); a rule only permissive's own
#: criterion holds is `permissive` (`atanh(tanh t) -> t`, exact over the reals, `inf` in f64).
TIERS = {
    'core': ('strict', 'permissive'),
    'permissive': ('permissive',),
    'strict': ('strict',),
    'reject': (),
}

#: What each tier of `TIERS` means, as the documentation's tier table states it.
TIER_MEANINGS = {
    'core': ('holds in strict (the deployed evaluator reproduces it, or it is true in the reals '
             'and float64 keeps every value\'s kind: `sin(x0 + pi) -> -sin(x0)`), and so in '
             'permissive, which includes the float64 strict reads, a division by an exact zero '
             'read as no value'),
    'permissive': ("holds in permissive alone: true in the reals at float resolution and refused "
                   "by strict (`atanh(tanh(x0)) -> x0`, where float64 gives +inf against x0), an "
                   "extension (`exp(log(x0)) -> x0`), held by strict's readings with the two zeros "
                   "one value and refused by strict for a zero's sign "
                   "(`0*asin(x0) -> 0*acos(x0)`), or an instance of permissive's named steps "
                   "(`asin(sin(x0)) -> x0`)"),
    'strict': ("holds in strict alone: its float64 truth rests on a division by an exact zero "
               "(`exp(-inf/x0) -> 0^(1/x0)`, +inf against 0^(-1) = +inf at x0 = -1), which has no "
               "value in permissive, and permissive's own criterion refuses it"),
    'reject': 'holds in no mode; recorded in the drop census',
}

#: The verdicts under which a rule holds in the reals' values (the reference permissive is
#: defined against, and the reals in which the engine's own algebra is exact). A diagnostic: it
#: decides no mode.
HOLDS_IN_THE_REALS = frozenset({'CERTIFIED', 'TOLERATED', 'ENGINE-MISALIGN'})


#: The float64 disagreements that keep the kind (strict's second reading, `strict_reading`): both
#: sides finite, apart by more than the 8 units in the last place of float64's agreement.
KIND_AGREEMENTS = frozenset({'REAL-CHANGE'})


#: The reals' disagreements at a point where they give both sides a value (two finite values
#: apart, or an infinity against another value): the counterexamples strict's second reading
#: reads (`strict_reading`). An extension (`EXT`) or a loss (`SHRINK`) leaves one side without a
#: value, and float64 decides there.
VALUED_DISAGREEMENTS = frozenset({'REAL-CHANGE', 'INF-CHANGE'})


def reals_hold(verdict):
    """The reals' reading of a rule as strict's second reading asks it, from the reals' verdict
    alone (a fully numeric rule's one point): True where it holds, False where it is refuted,
    None where no answer was reached."""
    if verdict in HOLDS_IN_THE_REALS:
        return True
    return False if verdict == 'KILL' else None


def _no_real_value(tree, env):
    """Do the reals give `tree` no value at float64's point `env` (its doubles, read exactly), at the
    precision its operands' magnitudes demand and at twice that? A pole of the reals has none at
    every precision, while `1/log(exp(x0))` at x0 = 1e-300 has one (1e300) that 50 digits miss.
    -> True only where both readings find none."""
    old = mp.dps
    mags = [abs(_log10(abs(float(v)))) for v in env.values()
            if math.isfinite(float(v)) and float(v) != 0]
    demanded = min(MAX_DPS, BASE_DPS + 30 + int(max(mags, default=0)))
    e = {k: Fraction(float(v)) if math.isfinite(float(v)) else mpf(float(v))
         for k, v in env.items()}
    try:
        for dps in (demanded, min(MAX_DPS, 2 * demanded)):
            mp.dps = dps
            try:
                if cls_mp(c_eval(tree, e))[0] != 'nan':
                    return False
            except Unresolved:
                return False
        return True
    finally:
        mp.dps = old


def reals_valued_at(tl, tr, env, valued=(False, False)):
    """Do the reals give both sides a value at float64's point `env` (its doubles, read exactly)?
    A side `valued` shows to have one everywhere (`_always_valued`: `sin(x0 + pi)`,
    `floor(tanh(abs(x0)))`) has one without a reading; another is read at the gap ladder's rungs
    and at the precision its operands' magnitudes demand, which alone decides that a side has none.
    True, False, or None where a side reads no answer. Read at the doubles float64 reads, each the exact rational it is (so `floor` at an
    integer double reads it), not at the battery's exact atoms: at pi/2's double the reals' `sin`
    is below 1, so `pow(sin(x), inf)` has the value 0 there. A side left inside the band of a
    bounded function's bound at every rung is read once more at the precision its distance to the
    bound demands, where affordable: `erfc(-25.63)` is 2 - 1.1e-287, read at 624 digits."""
    old = mp.dps
    mags = [abs(_log10(abs(float(v)))) for v in env.values()
            if math.isfinite(float(v)) and float(v) != 0]
    demanded = min(MAX_DPS, BASE_DPS + 30 + int(max(mags, default=0)))
    e = {k: Fraction(float(v)) if math.isfinite(float(v)) else mpf(float(v))
         for k, v in env.items()}
    try:
        sides = [True if valued[0] else None, True if valued[1] else None]
        if None not in sides:
            return True
        band = [mpf(0)]
        rungs = sorted({*GAP_RUNGS, demanded, min(MAX_DPS, 2 * demanded)})
        for dps in rungs + [None]:
            if dps is None:
                # a side left inside the band of a bound: the precision its distance demands
                need = _demanded_dps(None, band[0]) if band[0] else MAX_DPS + 1
                if need > MAX_DPS or need <= rungs[-1]:
                    break
                dps = need
            mp.dps = dps
            for i, t in enumerate((tl, tr)):
                if sides[i] is None:
                    _LOCAL.mag_sink.append([mpf(0), mpf(0), mpf(0)])
                    try:
                        has = cls_mp(c_eval(t, e))[0] != 'nan'
                    except Unresolved:
                        bd = _LOCAL.mag_sink[-1][2]
                        if bd and (not band[0] or bd < band[0]):
                            band[0] = bd
                        continue
                    finally:
                        _LOCAL.mag_sink.pop()
                    # below the digits the operands demand, no value may be a rounding's:
                    # `sin(x0 + 2*pi)` at x0 = 1e-300 reads zero at 50 digits, 1e-300 at 380
                    if has or dps >= demanded:
                        sides[i] = has
            if False in sides:
                return False
            if None not in sides:
                return True
        return None
    finally:
        mp.dps = old


def kind_holds(dv, valued, agrees=None):
    """STRICT'S SECOND READING AT ONE POINT, its one definition: float64's two sides that disagree
    there (`dv`, `compare_deployed_realised`) agree in kind -- both finite, `KIND_AGREEMENTS` -- at
    a point where the reals give both sides a value (`valued()`, `reals_valued_at`) and agree
    (`agrees()`), where their difference is rounding; at any other point they agree only as
    float64's agreement asks. -> True, False, or None where the reals' reading of the point reached
    no answer.

    `agrees()` is the reals' reading of the two values at the point: the precision ladder's where
    it read the point, else the reading at float resolution (`_float_reading`), True, False, or
    None where neither read it. So a real difference is no rounding at a point float64 reads alone
    (the slots' magnitude rungs at and below 1e-8, the mint's rows past `ROWS_JUDGED`, the
    approach and plateau probes, the f64 bar's probes: `battery::kind_holds`): `- tanh min * abs ?0
    1e16 1 tanh min * abs ?0 100000 1 -> 0` is 0.7606 against 0 at x0 = 1e-8 in float64 and in the
    reals, and refused. Without `agrees`, the agreement is read elsewhere (the reals' reading of
    the rule, `reals_valued_holds`)."""
    if dv not in KIND_AGREEMENTS:
        return False
    held = valued()
    if held is not True or agrees is None:
        return held
    return agrees()


def answer_left_range(left, right, left_in, right_in):
    """AN ANSWER'S OWN RANGE EVENT, which excuses nothing in strict, at float64's point: did only
    the answer `right` leave float64's range (`left_in`, `right_in`: no operation of the side
    overflowed or underflowed, `numeric::RangeKind`), to +-inf, to 0 or to NaN? The core's range
    events do not tell an overflow from an underflow, so a NaN counts whichever made it. Whether
    that refuses is `answer_misread`'s (the core's `battery::answer_left_range`)."""
    right = float(right)
    return left_in and not right_in and (math.isinf(right) or right == 0 or math.isnan(right))


def answer_misread(tr, right, env):
    """An answer's own range event: does the answer's double `right` differ from the answer's true
    value at float64's point `env` (each name bound to its double), read at float resolution
    (`_float_reading`)? False where they agree, where the reals give the answer no value there, and
    where nothing was read (the range standard then reads the point as before). The core's
    `battery::answer_misread`."""
    def exact():
        return {k: mpf(float(x)) for k, x in env.items()}

    return _float_reading(tr, _double_leaf(right), exact) == 'differ'


def _tv_of_double(x):
    """A double as the exact value the table carries for it (`TV`): the rational it is, an
    infinity, or undefined."""
    x = float(x)
    if math.isnan(x):
        return TV(('nan', '', ''))
    if math.isinf(x):
        return TV(('inf', '+' if x > 0 else '-', ''))
    f = Fraction(x)
    return TV(('q', str(f.numerator), str(f.denominator)))


def _double_leaf(x):
    """A double as a literal leaf of the exact value it is (an infinity or NaN as itself)."""
    x = float(x)
    return ('lit', Fraction(x) if math.isfinite(x) else x)


def range_reading(tl, tr, env, first=_UNASKED, enclosure_only=False):
    """THE RANGE STANDARD AT A POINT THE PRECISION LADDER LEFT UNREAD: float64's two sides differ at
    float64's point `env` (each name bound to its double), an operation of a side overflowed or
    underflowed there, and the reals' ladder reached no answer for the true values. The true values
    are read at the resolution float64's agreement asks for, as permissive reads a point
    (`_float_resolution`: a rigorous enclosure, else the precision the point demands, twice): they
    agree or they differ. Where that reads nothing and one side alone left the range, the letter of
    float64's agreement decides: that side's value is its double or its true value, the other side's
    its double alone ("at a range event, when one is the true value"), so the true value of the side
    that left the range is read against the other side's double.
    `- besselk 1 x besselk -1 x -> besselj exp 10 x` at x = 1e5: the left side is 0 and its two
    Bessel functions underflow; the right side, read by no rung, stays in range at -0.0022, which is
    neither 0 nor the left side's true value 0. -> True (an agreement), False (a disagreement), or
    None (unread: counts neither way at a sampled point). `first`: the reading at float resolution
    at these doubles, where the caller took it already (`_float_reading`); with `enclosure_only`,
    every reading is the enclosure's alone."""
    def exact():
        return {k: mpf(float(x)) for k, x in env.items()}

    def reads(sl, sr):
        reading = _float_reading(sl, sr, exact, enclosure_only)
        return None if reading is None else reading == 'agree'

    if first is _UNASKED:
        held = reads(tl, tr)
    else:
        held = None if first is None else first == 'agree'
    if held is not None:
        return held
    sides = []
    for tree in (tl, tr):
        flag = [True]
        with np.errstate(all='ignore'):
            sides.append((float(d_eval(tree, env, flag)), flag[0]))
    (dl, l_in), (dr, r_in) = sides
    if l_in == r_in:
        return None
    return reads(tl, _double_leaf(dr)) if r_in else reads(_double_leaf(dl), tr)


_PAIRS: dict = {}


def _pair_compiled(tl, tr):
    """Both sides compiled against the table over ONE name list (`_compiled` gives each side its
    own): `(lhs, rhs, names, extra)`. Cached per pair."""
    hit = _PAIRS.get((tl, tr))
    if hit is None:
        names, extra = {}, {}
        lt = _tree_tokens(tl, names, extra)
        rt = _tree_tokens(tr, names, extra)
        hit = (_table.TableExpr(lt, list(names), dict(ARITY)),
               _table.TableExpr(rt, list(names), dict(ARITY)), tuple(names), extra)
        if len(_PAIRS) > 50_000:
            _PAIRS.clear()
        _PAIRS[(tl, tr)] = hit
    return hit


def zero_sign_refusal(tl, tr, env, guards, answer=False):
    """STRICT'S READING OF A ZERO'S SIGN AT float64's POINT `env`, the core's one definition
    (`_core.table_zero_sign_refusal`): the two sides are zeros of opposite sign
    (`'opposite-zeros'`: `0*asin(x)` is -0 and `0*acos(x)` +0 for x < 0), or finite values that
    disagree where exactly one side's value turns on a zero's sign (`'turns-on-a-zero-sign'`:
    `atan2(0*x, -1)` is -pi against pi for x < 0), and the event is not isolated along a name of
    `guards` (the data slots and the left side's constants: a slot matching any subexpression
    guards no point). Where an operation of either side overflowed or underflowed, the range
    standard reads the true value, and there is no event. With `answer`, a whole answer's reading
    in its context (`answer_zero_sign`): the second event wherever the two sides differ, an
    infinity included. -> the event's name, or None."""
    lexpr, rexpr, names, extra = _pair_compiled(tl, tr)
    vals = [float(extra[n] if n in extra else env[n]) for n in names]
    along = [i for i, n in enumerate(names) if n in guards]
    return _table.table_zero_sign_refusal(lexpr, rexpr, vals, along, answer)


#: The heads that can divide by an exact zero (the divisions by zero, which have no value however
#: they are written, as float64 meets them: `/`'s divisor, `inv`, the base of `pow` and `rootn` at a
#: negative exponent; the core's `pole_operand`): a rule without one reads no division
#: (`division_refuses`).
DIVIDING_HEADS = frozenset({'/', 'inv', 'pow', 'rootn'})


def division_refuses(tl, tr, env):
    """THE DIVISION READING AT float64's POINT `env`, the core's one definition
    (`_core.table_division_refuses`): float64's two sides agree there, a side divides by an exact
    zero, and read with that division as no value the left side has a value the right side does not
    agree with, so the float64 that permissive includes refuses the rule: `exp(-inf/x0) -> 0^(1/x0)`
    at x0 = -1 (+inf against no value), `-0.1*log(x0) -> log(rootn(x0, -10))` at x0 = 0. Where only
    the left side divides, it has no value so read and nothing is owed (`1/(0*x0) -> inf/x0`)."""
    lexpr, rexpr, names, extra = _pair_compiled(tl, tr)
    vals = [float(extra[n] if n in extra else env[n]) for n in names]
    return _table.table_division_refuses(lexpr, rexpr, vals) is True


def pole_sign(tl, tr, env, guards):
    """STRICT'S READING OF A POLE'S SIGN AT float64's POINT `env`, the core's one definition
    (`_core.table_pole_sign`): None where the two sides do not differ there by the sign of an
    infinity at a pole alone -- float64's values disagree, no operation overflowed or
    underflowed, and they agree once the zeros one side's operations read as poles (a divisor,
    `inv`, the base of `pow` and `rootn` at a negative exponent) are read with the other sign --
    else whether its pole is isolated along a name of `guards` (the data slots and the left side's
    constants: at the neighbouring doubles no operation reads a zero as a pole), where the two
    sides agree. `-1/(x - 3)` and `1/(3 - x)` are -inf and +inf at x = 3 alone: True. `1/(0*x)`
    and `-inf/x` are +inf and -inf for every x > 0: False."""
    lexpr, rexpr, names, extra = _pair_compiled(tl, tr)
    vals = [float(extra[n] if n in extra else env[n]) for n in names]
    along = [i for i, n in enumerate(names) if n in guards]
    return _table.table_pole_sign(lexpr, rexpr, vals, along)


#: The longest run of doubles, on either side of a point, the judge walks to find where float64's
#: exact zero of a part ends: every double (a run of any width, `sin(1e-10*x0) - 1e-10*x0` is
#: exactly 0 for |x0| up to 214), found by doubling the step and halving it back; a run that
#: reaches an infinity is no zero's point.
_RUN_REACH = 1 << 64

#: Heads whose value jumps (`zero_run`): across a jump the reals' sign may change with no zero
_JUMP_HEADS = frozenset({'floor', 'ceil', 'mod', 'atan2'})


def _ulp_step(x, k):
    """The double `k` doubles above `x` (below for k < 0), across zero, in the order of the reals."""
    bits = struct.unpack('<q', struct.pack('<d', x))[0]
    order = bits if bits >= 0 else -(bits & 0x7FFFFFFFFFFFFFFF)
    order += k
    if abs(order) > 0x7FF0000000000000:
        return math.copysign(math.inf, order)
    bits = order if order >= 0 else (-order) | (-0x8000000000000000)
    return struct.unpack('<d', struct.pack('<q', bits))[0]


def _real_sign(tree, env):
    """The sign of the reals' value of `tree` at `env` (each double read as the exact rational it
    is), read at the gap ladder's rungs: -1, 0, 1, or None where no rung resolves it."""
    old = mp.dps
    e = {k: Fraction(float(v)) if math.isfinite(float(v)) else mpf(float(v)) for k, v in env.items()}
    try:
        for dps in GAP_RUNGS:
            mp.dps = dps
            try:
                v = c_eval(tree, e)
            except Unresolved:
                continue
            if misnan(v):
                return None
            return int(mp.sign(v))
        return None
    finally:
        mp.dps = old


def _real_minimum(tree, env, name, lo, hi, dps, steps):
    """The reals' least |value| of `tree` over [lo, hi] along `name`, by golden-section search at
    `dps` digits (`steps` steps): the least |value| found, or None where a point reads no value."""
    old = mp.dps
    mp.dps = dps
    try:
        e = {k: Fraction(float(v)) for k, v in env.items()}

        def at(x):
            e[name] = x
            v = c_eval(tree, e)
            return None if misnan(v) else abs(v)
        a, b = mpf(lo), mpf(hi)
        g = (mp.sqrt(5) - 1) / 2
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = at(c), at(d)
        for _ in range(steps):
            if fc is None or fd is None:
                return None
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - g * (b - a)
                fc = at(c)
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a)
                fd = at(d)
        return None if fc is None or fd is None else min(fc, fd)
    except Unresolved:
        return None
    finally:
        mp.dps = old


def _widened(x0, ends):
    """The bracket of a run (its first doubles off the run, `ends` doubles above and below `x0`),
    widened by four times its length on each side, in value (a run across zero holds every tiny
    double)."""
    b, a = _ulp_step(x0, ends[0]), _ulp_step(x0, -ends[1])
    width = b - a
    return b + 4 * width, a - 4 * width


def zero_run(tree, env, name):
    """THE RUN OF DOUBLES ON WHICH FLOAT64 ROUNDS A PART TO AN EXACT ZERO, along `name` around the
    point `env`, and whether the reals place an isolated zero of the part in it: a run
    around an isolated zero of the reals is that zero's point, and a run where the reals have none
    is a region (a saturation plateau, a part zero on a real region). The run is walked by
    doubling the step and halving it back (`_RUN_REACH`) to its first doubles where float64's part
    is not zero, and widened by four times its length on each side to [a, b] (float64's run sits
    around the reals' zero up to its own rounding of the part); the reals then decide:
      - a sign change of the part across [a, b] (the reals' values at a and b): a zero of odd
        order inside, `'odd'`: `87.07695650950396*atan(u) + 46.8` over 3 doubles;
      - no sign change: the reals' least |value| over [a, b] by golden-section search, at 50 and
        at 100 digits: falling by 20 orders or more, as at a zero, places a zero of even order,
        `'even'` (`-sin(x0) - 1` over about 10^8 doubles around -pi/2); holding within three
        orders, as at a positive minimum, places none, `False`.
    -> `'single'` (the part is zero at this double alone along `name`, a point by its neighbours), `'odd'`
    or `'even'` (a zero placed), `False` (no zero: a region, or a run past the reach), or None
    (the part is no zero here, or the reals cannot place one): a run it cannot place is no
    point."""
    x0 = float(env[name])
    if not math.isfinite(x0):
        return None

    def zero_at(x):
        e = dict(env)
        e[name] = x
        with np.errstate(all='ignore'):
            v = float(d_eval(tree, e))
        return v == 0.0

    if not zero_at(x0):
        return None
    if not zero_at(_ulp_step(x0, 1)) and not zero_at(_ulp_step(x0, -1)):
        return 'single'
    if any(t[0] in _JUMP_HEADS for t in _subtrees(tree)):
        return None      # a part that jumps: no sign change or minimum places a zero of it
    ends = []
    for way in (1, -1):
        k, last = 1, 0
        while True:
            x = _ulp_step(x0, way * k)
            if not math.isfinite(x) or k > _RUN_REACH:
                return False
            if not zero_at(x):
                break
            last, k = k, 2 * k
        while k - last > 1:
            mid = (last + k) // 2
            if zero_at(_ulp_step(x0, way * mid)):
                last = mid
            else:
                k = mid
        ends.append(k)
    # float64's run sits around the reals' zero up to its own rounding of the part: the reals are
    # read over the run widened by four times its length on each side
    hi, lo = _widened(x0, ends)
    if not (math.isfinite(hi) and math.isfinite(lo)):
        return False
    signs = []
    for x in (lo, hi):
        e = dict(env)
        e[name] = x
        signs.append(_real_sign(tree, e))
    if None in signs:
        return None
    if 0 in signs or signs[0] != signs[1]:
        return 'odd'
    coarse = _real_minimum(tree, env, name, lo, hi, BASE_DPS, 60)
    fine = _real_minimum(tree, env, name, lo, hi, 2 * BASE_DPS, 140)
    if coarse is None or fine is None:
        return None
    if fine == 0 or fine < coarse * mpf(10) ** -20:
        return 'even'
    if fine > coarse * mpf(10) ** -3:
        return False
    return None


def _zero_parts(tree):
    """The parts of a parsed side an operation reads as a pole at zero (a divisor, `inv`'s operand,
    the base of `pow` or `rootn` at a negative literal exponent), and the side itself."""
    out = [tree]
    stack = [tree]
    while stack:
        t = stack.pop()
        if t[0] in ('lit', 'slot'):
            continue
        head, kids = t[0], t[1:]
        if head == '/' and len(kids) == 2:
            out.append(kids[1])
        elif head == 'inv' and len(kids) == 1:
            out.append(kids[0])
        elif head in ('pow', 'rootn') and len(kids) == 2 and kids[1][0] == 'lit':
            try:
                if float(kids[1][1]) < 0:
                    out.append(kids[0])
            except (TypeError, ValueError):
                pass
        stack.extend(kids)
    return out


def _zero_bracket(tree, env, name):
    """`zero_run`'s reading with the bracket the reals read: `(kind, lo, hi)`, the bracket the run
    widened by four times its length on each side; a part zero at this double alone is bracketed
    by four doubles on each side, and placed as a run of one. `kind` is `'odd'`, `'even'`, False or
    None as `zero_run`'s."""
    x0 = float(env[name])
    kind = zero_run(tree, env, name)
    if kind != 'single':
        if kind not in ('odd', 'even'):
            return kind, None, None
        # the run's bracket, walked again (the run is short or its reading was cached by now)
    e = dict(env)

    def zero_at(x):
        e[name] = x
        with np.errstate(all='ignore'):
            return float(d_eval(tree, e)) == 0.0

    ends = []
    for way in (1, -1):
        k, last = 1, 0
        while zero_at(_ulp_step(x0, way * k)) and k <= _RUN_REACH:
            last, k = k, 2 * k
        while k - last > 1:
            mid = (last + k) // 2
            if zero_at(_ulp_step(x0, way * mid)):
                last = mid
            else:
                k = mid
        ends.append(k)
    hi, lo = _widened(x0, ends)
    if not (math.isfinite(hi) and math.isfinite(lo)):
        return False, None, None
    if kind == 'single':
        if any(t[0] in _JUMP_HEADS for t in _subtrees(tree)):
            return None, None, None
        signs = []
        for x in (lo, hi):
            f = dict(env)
            f[name] = x
            signs.append(_real_sign(tree, f))
        if None in signs:
            return None, None, None
        kind = 'odd' if (0 in signs or signs[0] != signs[1]) else 'even'
    return kind, lo, hi


def _locate_zero(tree, env, name, lo, hi, kind):
    """The reals' zero of `tree` in [lo, hi] along `name`, at 120 digits: by bisection of its sign
    (a zero of odd order) or by golden-section search of its least |value| (even order). -> an mpf,
    or None where a point reads no value."""
    old = mp.dps
    mp.dps = 2 * BASE_DPS + 20
    try:
        e = {k: Fraction(float(v)) for k, v in env.items()}

        def at(x):
            e[name] = x
            return c_eval(tree, e)
        a, b = mpf(lo), mpf(hi)
        if kind == 'odd':
            sa = mp.sign(at(a))
            for _ in range(240):
                m = (a + b) / 2
                sm = mp.sign(at(m))
                if sm == 0:
                    return m
                if sm == sa:
                    a = m
                else:
                    b = m
            return (a + b) / 2
        g = (mp.sqrt(5) - 1) / 2
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = abs(at(c)), abs(at(d))
        for _ in range(240):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - g * (b - a)
                fc = abs(at(c))
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a)
                fd = abs(at(d))
        return c if fc < fd else d
    except Unresolved:
        return None
    finally:
        mp.dps = old


def _side_limit(values):
    """One side's approach to a point, the reals' values at offsets shrinking 10^8-fold each, the
    last three read:
    `('inf', sign)` where the values grow 10^4-fold each step with one sign, `('fin', v)` where they
    settle (each step at least ten times smaller than the one before, the values bounded), `'none'`
    where the side has no value at all, or None where the values do neither (`log(x)` at 0 and
    `x^-0.25` at 0 alike). A reading at offsets is evidence, not a proof."""
    if all(v is None for v in values):
        return 'none'
    values = values[-3:]
    if any(v is None or misnan(v) for v in values):
        return None
    v1, v2, v3 = values
    signs = {mp.sign(v) for v in values}
    if len(signs) == 1 and 0 not in signs and abs(v2) >= abs(v1) * 10 ** 4 \
            and abs(v3) >= abs(v2) * 10 ** 4:
        return ('inf', int(mp.sign(v3)))
    # a value settles where each step is at least ten times smaller than the one before: a slow
    # divergence (`log(x)` at 0, -55, -74, -92) takes steps of one size and is read as neither
    if abs(v3 - v2) <= abs(v2 - v1) / 10 and abs(v3) <= max(1, abs(v1)) * 10 ** 6:
        return ('fin', v3)
    return None


def input_limit(tl, point, names, scale):
    """THE REALS' LIMIT OF THE INPUT at `point` (a binding, one name possibly an mpf off the
    doubles), along every name of `names` from both sides, the others fixed: the reals' values at
    offsets `scale*10^-8` to `scale*10^-40` (`_side_limit`), at 120 digits, a side where the
    input has no value left out (so a boundary point's one-sided limit counts).
    -> `('inf', sign)` where every side with a value grows to one infinity of one sign,
    `('fin', value)` where every side settles to one value (to 12 digits), `'none'` where the
    sides differ (a two-signed pole, two values, a value and an infinity), None where a side reads
    neither or no side has a value: a point it cannot classify."""
    old = mp.dps
    mp.dps = 2 * BASE_DPS + 20
    try:
        base = {k: (v if isinstance(v, (Fraction, int)) or not isinstance(v, float) else Fraction(v))
                for k, v in point.items()}
        sides = []
        for n in names:
            c = base[n]
            center = mpf(c.numerator) / mpf(c.denominator) if isinstance(c, Fraction) else mpf(c)
            sc = scale[n]
            sc = mpf(sc.numerator) / mpf(sc.denominator) if isinstance(sc, Fraction) else mpf(sc)
            for way in (1, -1):
                vals = []
                for k in (8, 16, 24, 32, 40):
                    e = dict(base)
                    e[n] = center + way * sc * mpf(10) ** -k
                    try:
                        v = c_eval(tl, e)
                        vals.append(None if misnan(v) else v)
                    except Unresolved:
                        vals.append(mpf('nan'))
                sides.append(_side_limit(vals))
        valued = [s for s in sides if s != 'none']
        if not valued or None in valued:
            return None
        if all(s[0] == 'inf' for s in valued):
            return valued[0] if len({s[1] for s in valued}) == 1 else 'none'
        if all(s[0] == 'fin' for s in valued):
            v0 = valued[0][1]
            if all(abs(s[1] - v0) <= mpf(10) ** -12 * max(1, abs(v0)) for s in valued):
                return valued[0]
        return 'none'
    finally:
        mp.dps = old


def _subtrees(tree):
    """Every subexpression of a parsed side, the side included."""
    out, stack = [], [tree]
    while stack:
        t = stack.pop()
        out.append(t)
        if t[0] not in ('lit', 'slot'):
            stack.extend(t[1:])
    return out


def _zero_of_the_reals(part, env):
    """Is the reals' value of `part` at float64's point `env` (its doubles, read exactly) zero: exact
    zero, or 10^30-fold smaller at 60 more digits than at the digits its operands' magnitudes
    demand (a zero at an irrational constant, `sin(x0 + 2*pi)` at x0 = 0, reads ever smaller as the
    digits grow; a value, however small, holds)?"""
    old = mp.dps
    mags = [abs(_log10(abs(float(v)))) for v in env.values()
            if math.isfinite(float(v)) and float(v) != 0]
    demanded = min(MAX_DPS - 60, BASE_DPS + 30 + int(max(mags, default=0)))
    e = {k: Fraction(float(v)) for k, v in env.items()}
    try:
        reads = []
        for dps in (demanded, demanded + 60):
            mp.dps = dps
            try:
                reads.append(abs(c_eval(part, e)))
            except Unresolved:
                return False
        if any(misnan(r) for r in reads):
            return False
        return reads[1] == 0 or reads[1] < reads[0] * mpf(10) ** -30
    finally:
        mp.dps = old


def _float64_agree(a, b):
    """Float64's agreement between two doubles, without the range clause
    (`compare_deployed_realised`)."""
    return compare_deployed_realised(cls_np(a), cls_np(b)) == 'eq'


def _limit_place(tl, tr, env, names, right):
    """WHERE THE INPUT'S LIMIT IS READ (`limit_point`) at float64's point `env`, `right` float64's
    value of the answer `tr`: None where the point is no such point, else `(where, point,
    leaving, scale)`: 'exact' or 'run', the point of the reals (a binding), the variables that
    leave the set where the left side has no value, and the scale the limit reads at."""
    names = [n for n in sorted(names) if n in env and math.isfinite(float(env[n]))]
    if not names:
        return None
    readers = _zero_parts(tl)[1:]
    with np.errstate(all='ignore'):
        def f64(t, e=env):
            try:
                return float(d_eval(t, e))
            except Exception:  # noqa: BLE001  (a part it cannot read is read as no value)
                return math.nan
        # a cheap gate: a non-finite value of L, R or a part of L, or a divisor float64 rounds to
        # zero or near it
        if all(math.isfinite(f64(t)) for t in _subtrees(tl)) and math.isfinite(right) \
                and not any(f64(r) == 0 for r in _zero_parts(tr)[1:]) \
                and not any(abs(f64(r)) < 2.0 ** -40 for r in readers):
            return None
    point = None
    zero = None
    if _no_real_value(tl, env):
        leaving = []
        for n in names:
            for k in (-1, 1):
                e = dict(env)
                e[n] = _ulp_step(float(env[n]), k)
                if not _no_real_value(tl, e):
                    leaving.append(n)
                    break
        if not leaving:
            return None          # a region where the reals give L no value: unchanged
        point, where = {k: Fraction(float(v)) for k, v in env.items()}, 'exact'
    else:
        zero = next((r for r in readers if _zero_of_the_reals(r, env)), None)
        if zero is not None:
            leaving = []
            for n in names:
                for k in (-1, 1):
                    e = dict(env)
                    e[n] = _ulp_step(float(env[n]), k)
                    if not _zero_of_the_reals(zero, e):
                        leaving.append(n)
                        break
            if not leaving:
                return None
            point, where = {k: Fraction(float(v)) for k, v in env.items()}, 'exact'
    if point is not None:
        scale = {m: max(abs(Fraction(float(env[m]))), Fraction(1)) / 10 ** 12 for m in names}
    else:
        for tree in (tl, tr):
            for part in _zero_parts(tree)[1:]:
                with np.errstate(all='ignore'):
                    try:
                        if float(d_eval(part, env)) != 0.0:
                            continue
                    except Exception:  # noqa: BLE001  (a part it cannot read is no zero)
                        continue
                for n in names:
                    kind, lo, hi = _zero_bracket(part, env, n)
                    if kind not in ('odd', 'even'):
                        continue
                    x = _locate_zero(part, env, n, lo, hi, kind)
                    if x is None:
                        continue
                    at = {k: Fraction(float(v)) for k, v in env.items()}
                    at[n] = x
                    old = mp.dps
                    mp.dps = 2 * BASE_DPS + 20
                    try:
                        zero = next((r for r in readers if abs(c_eval(r, at)) < mpf(10) ** -40),
                                    None)
                        if zero is None:
                            continue
                        width = mpf(hi) - mpf(lo)
                        scale = {m: width * 10 ** 8 if m == n else
                                 max(abs(Fraction(float(env[m]))), Fraction(1)) / 10 ** 12
                                 for m in names}
                        leaving = [n]
                        for m in names:
                            if m == n:
                                continue
                            sc = scale[m]
                            for way in (1, -1):
                                e = dict(at)
                                e[m] = mpf(at[m].numerator) / at[m].denominator \
                                    + way * mpf(sc.numerator) / sc.denominator * mpf(10) ** -8
                                if abs(c_eval(zero, e)) >= mpf(10) ** -40:
                                    leaving.append(m)
                                    break
                    except Unresolved:
                        continue
                    finally:
                        mp.dps = old
                    point, where = at, 'run'
                    break
                if point is not None:
                    break
            if point is not None:
                break
    if point is None:
        return None
    return where, point, leaving, scale


def limit_point(tl, tr, env, names, left, right):
    """THE INPUT'S REAL LIMIT DECIDES AT FLOAT64'S POINT `env`, where float64 gives the input `tl`
    (L) the value `left` and the answer `tr` (R) the value `right`, for a rule that holds in the
    reals. THE POINT: a double where the reals give L no value (an operation undefined there, or a
    divisor whose real zero is that double), the set left along some data variable of `names` at
    the neighbouring doubles (the exact double), or a double of a run around such a zero of the
    reals (float64 rounds a part of either side to an exact zero there, around a real zero of a
    divisor of L). THE LIMIT: L's (`input_limit`), along each variable of `names` that leaves the
    set, the others fixed. AT THE EXACT DOUBLE, the first case that applies decides:
      0. L is NaN: R may take any value (`x/x -> 1` at 0);
      1. an infinity of one sign: R is an infinity (its sign open) or agrees with L;
      2. finite: R agrees with L or with the limit; where L is an infinity, R may be NaN;
      3. none (a two-signed pole, sides that differ): R may take any value.
    AT THE RUN'S OTHER DOUBLES, where the reals give L a value: L NaN, any R; else R agrees with L
    (an infinity's sign open) or with the reals' value of L there, and beside a finite limit an
    infinity of L may become NaN. Agreement is float64's agreement without its range clause.
    -> None (no such point: read as before), or `(where, verdict)`: `where` 'exact' or 'run',
    `verdict` 'admit', 'refuse' or 'unplaced' (a point whose case the judge cannot certify: it
    fails closed, R agreeing with L)."""
    placed = _limit_place(tl, tr, env, names, right)
    if placed is None:
        return None
    where, point, leaving, scale = placed
    if math.isnan(left):
        return where, 'admit'          # float64 gives L no value: clause (b) decides
    if where == 'exact':
        limit = input_limit(tl, point, leaving, scale)
        if limit is None:
            return where, 'unplaced'   # fail closed: R agrees with float64's L, which it does not
        if limit == 'none':
            return where, 'admit'                                              # case 3
        if limit[0] == 'inf':                                                  # case 1
            return where, ('admit' if math.isinf(right) or _float64_agree(left, right) else 'refuse')
        return where, ('admit' if _float64_agree(left, right) or _float64_agree(float(limit[1]), right)
                       or (math.isinf(left) and math.isnan(right)) else 'refuse')  # case 2
    # the run's other doubles, where the reals give L a value: R agrees with float64's L (an
    # infinity's sign open) or with the reals' value of L there; beside a finite limit, an
    # infinity of L may become NaN
    if _float64_agree(left, right) or (math.isinf(left) and math.isinf(right)):
        return where, 'admit'
    old = mp.dps
    mags = [abs(_log10(abs(float(v)))) for v in env.values()
            if math.isfinite(float(v)) and float(v) != 0]
    mp.dps = max(2 * BASE_DPS + 20, min(MAX_DPS, BASE_DPS + 30 + int(max(mags, default=0))))
    try:
        real = c_eval(tl, {k: Fraction(float(v)) for k, v in env.items()})
        real = None if misnan(real) else float(real)
    except Unresolved:
        real = None
    finally:
        mp.dps = old
    if real is not None and _float64_agree(real, right):
        return where, 'admit'
    if math.isinf(left) and math.isnan(right):
        limit = input_limit(tl, point, leaving, scale)
        if limit is None:
            return where, 'unplaced'
        if limit != 'none' and limit[0] == 'fin':
            return where, 'admit'
        return where, 'refuse'
    return where, ('unplaced' if real is None else 'refuse')

def run_point(tl, tr, env, guards):
    """IS FLOAT64'S POINT `env` A ZERO'S POINT BY RULING 33: every part of either side that float64
    rounds to an exact zero there (`_zero_parts`) lies in a run around an isolated zero of the reals
    (`zero_run`) along some name of `guards`, or is zero at this double alone? -> None where some
    part's run is no point (a region, or a run the reals cannot place) or no part is zero; else
    `'odd'` where a part of the left side an operation reads as a pole changes sign across its
    run (a two-signed pole of the reals), `'even'` otherwise."""
    names = [n for n in sorted(guards) if n in env and math.isfinite(float(env[n]))]
    found, reading = False, 'even'
    for side, tree in (('l', tl), ('r', tr)):
        for k, part in enumerate(_zero_parts(tree)):
            with np.errstate(all='ignore'):
                try:
                    v = float(d_eval(part, env))
                except Exception:  # noqa: BLE001  (a part it cannot read is no zero)
                    continue
            if v != 0.0:
                continue
            found = True
            placed = None
            for name in names:
                placed = zero_run(part, env, name)
                if placed in ('single', 'odd', 'even'):
                    break
            if placed not in ('single', 'odd', 'even'):
                return None
            if side == 'l' and k > 0 and placed == 'odd':
                reading = 'odd'
    return reading if found else None


class limits_off:
    """A context where the input's limit is not read (`limit_point`): the monitor judges a whole
    answer as a rule, and the input is a rule's left side or the part one step rewrites, never the
    enclosing expression."""

    def __enter__(self):
        self.old = getattr(_LOCAL, 'no_limits', False)
        _LOCAL.no_limits = True
        return self

    def __exit__(self, *exc):
        _LOCAL.no_limits = self.old
        return False


def strict_at_the_root(detail):
    """STRICT'S READING OF A STEP NO OPERATION READS ABOVE, the root of an answer: a zero's sign is
    a value where an operation reads it, and nothing reads the root's, so two zeros of opposite
    sign are one value there, while a value that turns on a zero's sign an operation inside the
    step reads is still a change (`zero_sign_refusal`'s second event). `0*sinh(x0) -> 0` holds
    there (+0 against -0 for x0 < 0), `atan2(0*x0, -1) -> pi` does not (-pi against pi), and
    under a reader `1/(0*sinh(x0)) -> 1/0` is a step of its own, with -inf against +inf. A rule
    can be applied under a reader, so a rule is held to `realised`; an answer, to this. -> True,
    False, or None where float64's reading with the two zeros one value reached no answer."""
    one_zero = detail.get('realised_one_zero', detail.get('realised'))
    if one_zero is not True:
        return one_zero
    return 'turns-on-a-zero-sign' not in (detail.get('zero_sign_kinds') or ())


def answer_zero_sign(detail):
    """A WHOLE ANSWER'S READING OF A ZERO'S SIGN, IN ITS CONTEXT: an engine step is held at its
    own points, and in its context only to a zero's sign, which the engine keeps under an
    operation that reads it. The answer is refused where, on a region, its value differs
    from the input's and exactly one side's value turns on a zero's sign, an infinity included
    (`zero_sign_refusal` with `answer`): `1/(0*sinh(x0)) -> 1/0` is -inf against +inf for
    x0 < 0. Any other difference is float64's rounding of a step's input, magnified by an
    operation around the step, which no step promises: `1/log(exp(x0)) -> 1/x0` is +inf against
    1e17 at x0 = 1e-17. Two zeros of opposite sign are one value at the root, which no operation
    reads. -> True (no such event) or False."""
    return not detail.get('zero_sign_answer') and \
        'turns-on-a-zero-sign' not in (detail.get('zero_sign_kinds') or ())


def answer_keeps_poles(detail):
    """A WHOLE ANSWER'S READING OF A POLE'S INFINITY: where the left side has an infinity at a pole
    of the reals (no real value there, the pole not two-signed and isolated), the answer keeps it
    (a one-signed pole keeps its infinity); a change of kind elsewhere is float64's
    rounding of a step's input, magnified by an operation around the step, which no step promises.
    `1/sin(x0 + 2*pi)^2 -> 1/sin(x0)^2` keeps it (the answer gains the reals' infinity at x0 = 0),
    `1/sin(x0)^2 -> 1/sin(x0 + 2*pi)^2` loses it. -> True (no infinity lost) or False."""
    return not detail.get('pole_lost')


def strict_reading(float64_agrees, kinds, reals):
    """THE STRICT READING, the one place the judge decides `f64` (strict): a rule holds there where
    (a) float64's two sides agree (within 8 units in the last place, the two zeros one value, with
    the range standard at an overflow) at every point read, or (b) the reals hold the rule at every
    point where they give both sides a value, and float64's two sides agree in kind at every point
    read: both finite, the same infinity or both undefined, an extension only on a null set, the
    range standard at an overflow. (b) has no error bound, and reads kind only at a point where the
    reals give both sides a value (`kind_holds`): there the two sides have one real value, and their
    float64 difference is rounding. At every other point float64's two sides agree as float64's
    agreement asks, and a counterexample of the reals there (an extension, a loss, a cell of clause
    (b)) is float64's to decide: `1/3^t -> (1/3)^t` holds at `_`, where at t = -inf the reals give
    the left side no value (1/0) and float64 gives +inf on both sides. The reals' counterexamples
    (b) reads are those of `VALUED_DISAGREEMENTS`, from the precision ladder and from the reading at
    float resolution alike: `ceil(atan(atan(x0))) -> ceil(erf(x0))` is refused, 2 against 1 for x0 >
    74.7 in the reals and in float64, though no affordable rung reads erf(x0) beside 1 there. In
    both, a zero's sign is read (`zero_sign_refusal`): float64 may give the two sides zeros of
    opposite sign, and (b) may admit a difference at which one side's value turns on a zero's sign
    and the other's does not, only on a null set. `0*asin(x0) -> 0*acos(x0)` (-0 against +0 for x0 <
    0) and `atan2(0*x0, -1) -> pi` (-pi against pi for x0 < 0) are refused; `log(exp(x0)) -> x0`
    holds (+0 against -0 at x0 = -0 alone). `sin(x0 + pi) -> -sin(x0)` holds by (b) (1.2e-16 against
    -0 at x0 = 0), and so do `floor(x0 + 1) -> floor(x0) + 1` (1 against 0 at x0 = -1e-17) and
    `floor(tanh(abs(x0))) -> 0`; `atanh(tanh(x0)) -> x0` does not (+inf against x0 from x0 = 19.06),
    nor `exp(log(x0)) -> x0` (NaN against x0 for x0 < 0), nor
    `tanh(1/(abs(x0) - x0)) -> tanh(-1/(x0 - abs(x0)))` (1 against -1 on x0 > 0, where the reals
    give neither side a value), nor any rule the reals refute at a point they read.

    (b) is no proof that the rule is true in the reals: `reals` is their reading at the points
    they read. At a point float64 reads alone where its two sides differ (the slots' magnitude
    rungs at and below 1e-8, the mint's rows past the first `ROWS_JUDGED`, the approach and plateau
    probes, the f64 bar's probes) `kind_holds` asks the reals' agreement there too, at float
    resolution: a real difference refuses (b), and a point they leave unread leaves it without an
    answer. `- tanh min * abs ?0 1e16 1 tanh min * abs ?0 100000 1 -> 0`, 0.7606 against 0 at
    x0 = 1e-8 in both readings, is refused (`tests/test_judge_adversarial_pins.py`).

    `float64_agrees` and `kinds` are float64's two readings, and `reals` the reals' at the points
    where they give both sides a value (`reals_valued_holds`), each True, False or None (no answer
    reached).
    -> True; False where (a) is refused and so is (b), by a change of kind or a counterexample in
    the reals; None otherwise (refused with uncertainty)."""
    if float64_agrees is True or (kinds is True and reals is True):
        return True
    if float64_agrees is False and (kinds is False or reals is False):
        return False
    return None


def _settle(r):
    """The modes' readings of the judged rule `r` from its parts, in place: float64's, the two zeros
    one value (`strict_reading` of `realised_float64`, `realised_kinds` and the reals' reading at the
    points where they give both sides a value, `reals_valued_holds`, or, where the judgment has
    none, the reals' `verdict`, kept as `realised_one_zero`); strict's, which is that reading
    refused where a zero's sign changes on a region (`zero_sign_refused`, `zero_sign_refusal`) and
    where only the answer leaves float64's range and is not its true value (an answer's own range
    event excuses nothing, `answer_range_refused`), kept as `realised`; permissive's, which includes
    f64 as permissive reads it, with one zero and with a division by an exact zero as no value (that
    reading refused where `division_refused`; `mode_reading` of it and permissive's own criterion's
    reading `permissive_own`, kept as `permissive`): a zero's sign is strict's alone, so
    `0*asin(x0) -> 0*acos(x0)` holds in permissive, through f64, as before strict read it, while
    `exp(-inf/x0) -> 0^(1/x0)` does not (+inf against no value at x0 = -1); and the tier they give.
    -> `r`."""
    reals = r['reals_valued_holds'] if 'reals_valued_holds' in r else reals_hold(r.get('verdict'))
    one_zero = strict_reading(r.get('realised_float64'), r.get('realised_kinds'), reals)
    r['realised_one_zero'] = one_zero
    r['realised'] = False if r.get('zero_sign_refused') or r.get('answer_range_refused') else one_zero
    included = False if r.get('division_refused') else one_zero
    r['permissive'] = mode_reading(included, r.get('permissive_own'), 'permissive')
    r['tier'] = _tier(r['realised'], r['permissive'])
    return r


def mode_reading(realised, permissive, mode):
    """A mode's reading of a judged rule: True (holds), False (refused on a counterexample) or
    None (no answer reached). `realised` is the float64 reading the mode reads (strict's, or for
    permissive the float64 it includes, `_settle`), `permissive` permissive's own criterion's (the
    reals' values at float resolution). Permissive includes that float64: it holds where either
    holds, is refused where both are, and reaches no answer otherwise. `mode` is a mode name
    (`_modes.judge_mode`)."""
    if judge_mode(mode) == 'strict':
        return realised
    if realised is True or permissive is True:
        return True
    if realised is False and permissive is False:
        return False
    return None


def judged_reading(detail, mode):
    """A mode's reading of a judgment `detail`: strict's `realised`, permissive's `permissive`
    (which includes the float64 permissive reads, `_settle`); a judgment that carries no
    permissive reading reads permissive as including strict (`mode_reading`). A fully numeric
    rule's modes each read their own ground value (`_ground_settled`)."""
    if judge_mode(mode) == 'strict':
        return detail.get('realised')
    if detail.get('ground') or 'permissive' in detail:
        return detail.get('permissive')
    return mode_reading(detail.get('realised'), None, mode)


def _tier(realised, permissive):
    """The tier of a judged rule (`TIERS`): the modes it holds in, each read on its own values,
    `realised` strict's reading and `permissive` permissive's, which includes the float64 it
    reads (`_settle`). Each reading is True (holds), False (refused) or None (no answer reached:
    refused with uncertainty). The reals' verdict (`CERTIFIED`, `KILL`, ...) is a diagnostic and
    no input: `sin(np.pi) -> 0` is exactly true while float64 computes 1.2246467991473532e-16,
    and `floor(tanh(40)) -> 1` holds in f64, and so in permissive, though the reals' value is
    below 1."""
    held = {'strict': realised, 'permissive': permissive}
    modes = tuple(m for m in MODES if held[judge_mode(m)] is True)
    return next(tier for tier, tier_modes in TIERS.items() if tier_modes == modes)


def judge_rule(lhs, rhs, deployed_check=True):
    """-> dict: the verdict per mode -- f64's (strict's) reading (`realised`, `strict_reading`
    of float64's two readings `realised_float64` and `realised_kinds` and the reals' outcome),
    permissive's (`permissive`, which includes strict's; its own criterion's reading is
    `permissive_own`), the tier they give (`_tier`) and what each rests on (`basis`) -- with the
    reals' outcome beside them as a diagnostic (`verdict`: CERTIFIED | TOLERATED | KILL |
    ENGINE-MISALIGN | NO-WITNESS | UNRESOLVED-COVERAGE | UNDECIDED-MEASURE | UNSUPPORTED-SHAPE,
    with clause/class, points and the certified measure, `_judge_contract`). The reals' outcome
    decides no mode by itself; strict reads it for its (b).

    What a variable is called decides nothing: every variable is read as a dummy `x<k>`
    (`variables_as_dummies`), a data slot.

    A rule spelled with a 0.15 head (`NEW_HEADS`) answers to the core's f64 bar too
    (`_core.f64_bar_sorted`, at the jumps and the poles float64 parts from the reals at, which
    the battery and the grid do not reach, a zero's sign told apart where a head of the rule
    reads it, and an isolated NaN of the left side excused: `ceil(atan(x)/x) -> 1` holds, though
    the left side has no value at x = +-0), read both ways strict reads float64: by float64's
    agreement for `realised_float64` and in kind for `realised_kinds`. So `floor(x + 1) -> floor(x) + 1`
    fails float64's agreement
    (float64 breaks it at x = -1e-17, 1 against 0) and holds in strict by (b): it is true in the
    reals and both sides are finite. The bar probes each slot over its sort's values (a `?` slot
    over finite doubles only: +-inf is no data), and a probe where an operation overflowed or
    underflowed agrees where the rewrite gives the true value (the range standard), judged here
    by the contract.

    Where a rule lies in a fragment the judge decides exactly (`_exact`: one variable and
    piecewise-affine sides, a ground point read exactly, a constant's own value, or a left side
    enclosed by one literal over its whole domain), the exact route's proof or refutation stands
    beside the battery's reading (`_with_exact_routes`).

    Every verdict says how it was reached, per mode (`basis`):
    'proved' where an exact route proves the rule in the mode, 'evidence' where the mode holds it
    on the battery's points alone, 'refused' where it does not hold in the mode.

    A rule that is an instance of one of permissive's named steps holds in permissive with the
    steps' names as its reason (`permissive_by`, `_with_named_steps`): `asin(sin(x0)) -> x0` is
    false in the reals at x0 = 2 and holds in permissive by `inverse pairs cancel`.

    A judgment's precision and scratch state are its own (`_own_precision`): the caller's
    `mpmath.mp` is never touched, and judgments on other threads give the verdicts they give
    alone."""
    lhs, rhs = variables_as_dummies(lhs, rhs)
    with _own_precision():
        r = _judge_contract(lhs, rhs, deployed_check)
        if 'tier' in r and deployed_check and NEW_HEADS & (set(lhs) | set(rhs)):
            r = _with_f64_bar(lhs, rhs, r)
        if 'tier' in r and deployed_check:
            r = _with_zero_sign_bar(lhs, rhs, r)
        if 'tier' in r and deployed_check and NEW_HEADS & (set(lhs) | set(rhs)):
            r = _with_answer_range_bar(lhs, rhs, r)
        if 'tier' in r and deployed_check and DIVIDING_HEADS & (set(lhs) | set(rhs)):
            r = _with_division_bar(lhs, rhs, r)
        if r.get('verdict') != 'UNSUPPORTED-SHAPE':
            r = _with_exact_routes(lhs, rhs, r, deployed_check)
    r = _with_named_steps(lhs, rhs, r, deployed_check)
    return dict(r, basis=ModeKeyed({mode: _basis(r, mode) for mode in MODES}))


#: What a verdict rests on in a mode.
BASES = ('proved', 'evidence', 'refused')


def _basis(r, mode):
    """The basis of the judged rule `r` in `mode` (`BASES`): refused where the mode does not
    hold it, proved where an exact route proves it there and the proof stands (`exact_conflict`
    names the modes where it does not), else evidence. Permissive includes f64, so a proof that
    holds the rule in f64 proves it in permissive too. A fully numeric rule is read exactly in
    each mode, on the mode's own value (`_ground_settled`): proved where the mode holds it. A rule
    permissive holds by its named steps rests on the rewritten rule's basis there, proved where
    the rewrite makes its two sides one (`_with_named_steps`)."""
    if r.get('ground'):
        return 'proved' if judged_reading(r, mode) is True else 'refused'
    if mode not in TIERS[r.get('tier') or 'reject']:
        return 'refused'
    if mode == 'permissive' and r.get('permissive_by'):
        return r['permissive_by_basis']
    ex = r.get('exact') or {}
    conflict = r.get('exact_conflict') or ()

    def proved(m):
        return ex.get(m) == 'proved' and m not in conflict

    # a point the input's limit decided is read at offsets: evidence, not a proof
    by_limit = 'LIMIT' in (r.get('f64_kinds') or ())
    if (proved(mode) and not (mode == 'strict' and by_limit)) \
            or (mode == 'permissive' and r.get('realised') is True and proved('strict')
                and not by_limit):
        return 'proved'
    return 'evidence'


# ---------------------------------------------------------------- permissive's named steps
#: THE SCHEMAS OF PERMISSIVE'S NAMED STEPS, the core's (`_core.permissive_schemas`, built from
#: the tables the constructors read), as `_term` trees: `((name, ((lhs, rhs), ...)), ...)` in the
#: core's order. Read once.
_NAMED_STEPS = None


def named_steps():
    """-> the schemas of permissive's named steps (`_NAMED_STEPS`), read from the core once."""
    global _NAMED_STEPS
    if _NAMED_STEPS is None:
        from simplipy._core import permissive_schemas  # type: ignore[attr-defined]
        _NAMED_STEPS = tuple((name, tuple((_term(lhs), _term(rhs)) for lhs, rhs in schemas))
                             for name, schemas in permissive_schemas())
    return _NAMED_STEPS


def _holds_a_name(node):
    """Does the `_term` node hold a variable, a `<constant>` or a slot?"""
    t, kids = node
    return (t == '<constant>' or slot_key(t) is not None
            or any(_holds_a_name(k) for k in kids))


def _ordered(node):
    """The `_term` node with the operands of every `+` and `*` in one order, so that two
    spellings of one sum or product compare equal."""
    t, kids = node
    kids = tuple(_ordered(k) for k in kids)
    return (t, tuple(sorted(kids, key=repr)) if t in ('+', '*') else kids)


def _schema_match(pattern, node, binding):
    """Does `node` match the schema side `pattern`, extending `binding` in place? A slot `_i`
    matches a part that holds a name (a fully numeric part is read for its value first, and no
    named step reaches it), `#i` a fully numeric part, the same part each time it recurs; any other
    token matches itself, and `+` and `*` match their operands in either order."""
    t, kids = pattern
    if not kids and (t.startswith('#') or (SLOT_RE.match(t) and t[0] == '_')):
        if _holds_a_name(node) != (t[0] == '_'):
            return False
        if t in binding:
            return _ordered(binding[t]) == _ordered(node)
        binding[t] = node
        return True
    if t != node[0] or len(kids) != len(node[1]):
        return False
    orders = [node[1]] + ([node[1][::-1]] if t in ('+', '*') else [])
    for operands in orders:
        trial = dict(binding)
        if all(_schema_match(p, k, trial) for p, k in zip(kids, operands)):
            binding.update(trial)
            return True
    return False


def _instantiated(pattern, binding):
    """The schema side `pattern` with its slots replaced by their bound parts."""
    t, kids = pattern
    if t in binding:
        return binding[t]
    return (t, tuple(_instantiated(k, binding) for k in kids))


def _by_named_steps(node, used, budget):
    """`node` rewritten by the named steps' schemas, outermost first, to a part none matches;
    the names of the steps taken are added to `used`. Every step shortens the part or lowers a
    power's nesting, and `budget` (a one-element list) bounds them anyway."""
    def step(node):
        for name, schemas in named_steps():
            for lhs, rhs in schemas:
                binding = {}
                if _schema_match(lhs, node, binding):
                    used.add(name)
                    return _instantiated(rhs, binding)
        return None

    while budget[0] > 0:
        hit = step(node)
        if hit is not None:
            budget[0] -= 1
            node = hit
            continue
        t, kids = node
        new = (t, tuple(_by_named_steps(k, used, budget) for k in kids))
        if new == node:
            return node
        node = new
    return node


def _with_named_steps(lhs, rhs, r, deployed_check=True):
    """PERMISSIVE'S NAMED STEPS: the judged rule `r`, held in permissive
    where it is an instance of the steps permissive takes inside its constructors and the sound
    modes refuse. Both sides are rewritten by the steps' schemas (`named_steps`, the core's), and
    where a step was taken the rewritten rule is read by permissive's own criterion: two sides
    the rewrite makes one hold, and otherwise the rewritten rule is judged. Where it holds,
    permissive holds the rule, the steps' names are the reason (`permissive_by`, in the
    core's order) and the rewritten rule is kept (`permissive_by_rule`).
    `asin(sin(x0)) -> x0` (pi - 2 against 2 at x0 = 2), `acosh(cosh(x0)) -> x0` and
    `(x0^2)^(1/4) -> x0^(1/2)` hold so; `asin(sin(x0)) -> x0 + 1` does not. A rule permissive
    already holds, and a fully numeric one, which no named step reaches, are left as they are."""
    if r.get('ground') or 'tier' not in r or judged_reading(r, 'permissive') is True:
        return r
    try:
        tl, tr = _term(lhs), _term(rhs)
    except (ValueError, IndexError):
        return r
    used, budget = set(), [1000]
    nl, nr = _by_named_steps(tl, used, budget), _by_named_steps(tr, used, budget)
    if not used:
        return r
    sides = [_tokens_of(nl), _tokens_of(nr)]
    if _ordered(nl) == _ordered(nr):
        own, basis = True, 'proved'
    else:
        d = judge_rule(*sides, deployed_check=deployed_check)
        own, basis = d.get('permissive_own'), (d.get('basis') or {}).get('permissive')
        basis = 'proved' if basis == 'proved' else 'evidence'
    if own is not True:
        return r
    r = dict(r, permissive=True, permissive_by=[n for n, _ in named_steps() if n in used],
             permissive_by_rule=sides, permissive_by_basis=basis)
    r['tier'] = _tier(r.get('realised'), True)
    return r


def _with_exact_routes(lhs, rhs, r, deployed_check):
    """The judged rule `r` with the exact routes' answers (`_exact`), mode by mode: a refutation
    in a mode refuses the rule there (`max(0, 0.001 - abs(x0 - 0.123456789)) -> 0`, false on an
    interval of width 0.002 that no battery point reaches); a proof in a mode stands where the
    battery's reading there reached no answer (no witness found, too few points read) and is
    recorded beside a reading that holds (`exact`). Where a proof meets a refusal in its mode,
    the refusal stands (fail closed), and `exact_conflict` names the mode. A proof the reals'
    battery reading contradicts at a real binding is doubted in every mode: it upgrades no
    reading and labels nothing proved. The reals' verdict name follows the route's reals answer,
    as a diagnostic."""
    try:
        tl = parse(lhs, '<C_L>', number=True)
        tr = parse(rhs, '<C_R>', number=True)
    except (UnsupportedToken, ValueError):
        return r
    agree = _table.table_f64_agree
    ex = _exact.ground(tl, tr, lambda: _table.ground_rule_verdict(list(lhs), list(rhs),
                                                                   dict(ARITY)))
    if ex is not None and ex['readings'] is not None:
        return _ground_settled(r, ex, deployed_check)
    ex = (ex
          or _exact.piecewise_affine(tl, tr, d_eval, agree)
          or _exact.own_value(tl, tr))
    sorts = dict(slots_of(rhs, '<C_R>', number=True), **slots_of(lhs, '<C_L>', number=True))
    variables = sorted(n for n in sorts if not n.startswith('<C'))
    open_slots = [n for n in variables if sorts[n] == '_']
    # the whole domain of a `_` slot holds its non-finite atoms, which the battery reads
    # exhaustively only for a rule of that one slot
    if ex is None and variables and (not open_slots or len(variables) == 1):
        spelling = {n: f'x{i}' for i, n in enumerate(variables)}
        ex = _exact.whole_domain_literal(
            _spelled(lhs, spelling), tr,
            lambda tokens, f64: _table.table_value_set(tokens, dict(ARITY), f64),
            _table.table_literal_f64)
    if ex is None:
        return r
    r = dict(r, exact=ex)
    verdict = r.get('verdict')
    witness = ex.get('witness')
    refuted_at = [{variables[0]: _exact.as_double(witness)} if witness is not None else {}]
    # the reals' name, a diagnostic: the route's answer where the battery reached none, a
    # refutation beside a reading that held
    doubted = False
    if verdict in ('NO-WITNESS', 'UNRESOLVED-COVERAGE') and ex['reals'] in ('proved', 'refuted'):
        r.update(verdict='CERTIFIED' if ex['reals'] == 'proved' else 'KILL')
        if ex['reals'] == 'refuted':
            r.update(clause='a-exact', kinds=['REAL-CHANGE'], points=refuted_at)
    elif ex['reals'] == 'refuted' and verdict in HOLDS_IN_THE_REALS:
        r.update(verdict='KILL', clause='a-exact', kinds=['REAL-CHANGE'], points=refuted_at)
    elif ex['reals'] == 'proved' and (verdict == 'UNDECIDED-MEASURE' or (
            verdict == 'KILL' and r.get('clause') != 'a-nonfinite-binding')):
        # the route covers every finite binding, and the battery read the reals apart at one
        # (a `_` slot's non-finite atoms are the battery's alone): the proof is doubted
        doubted = True
    # the reals' reading strict's second reading asks for, at the points where they give both
    # sides a value: a refutation is one there (two finite values apart at the route's witness),
    # and a proof that stands covers every point the battery left without an answer
    if ex['reals'] == 'refuted':
        r['reals_valued_holds'] = False
    elif ex['reals'] == 'proved' and not doubted and r.get('reals_valued_holds') is None:
        r['reals_valued_holds'] = True
    readings = {'strict': r.get('realised_float64') if deployed_check else None,
                'permissive': r.get('permissive_own')}
    conflict = []
    for mode in MODES:
        if mode == 'strict' and not deployed_check:
            continue
        if ex[mode] == 'refuted':
            readings[mode] = False
        elif ex[mode] == 'proved':
            if doubted or readings[mode] is False:
                conflict.append(mode)
            elif readings[mode] is None:
                readings[mode] = True
    r.update(realised_float64=readings['strict'], permissive_own=readings['permissive'])
    if not variables and '<constant>' not in list(lhs) + list(rhs):
        # a fully numeric rule the ground evaluator cannot read: its one point is read by the
        # battery alone, bit for bit
        r['realised_kinds'] = r['realised_float64']
    if conflict:
        r['exact_conflict'] = conflict
    return _settle(r)


def _ground_settled(r, ex, deployed_check=True):
    """THE READINGS OF A FULLY NUMERIC RULE, from the ground evaluator (`_exact.ground`): its one
    point is read exactly, mode by mode, and the battery adds nothing. Strict's (a) is
    `realised_float64`, its (b) `realised_kinds` (the reals give both sides one value and float64's
    kinds agree), permissive's reading of the table is `permissive_own`, and the reals' name
    follows the reals' comparison.

    Each mode reads its own ground value, so here permissive does not include strict: the
    inclusion holds for rules with variables, where the reals' reading contains float64's,
    while a fully numeric part keeps each mode's value (`0 * tan(asin(1))` is 0 in strict and has
    no value in permissive; `floor(tanh(100))` is 1 in float64 and 0 in the table). The per-mode
    readings say so truthfully, and the TIER, which decides the files, is `core` where both modes
    hold the rule, `permissive` where only the table does, and `reject` where only strict does: a
    ground value is the engine's fold's to write, and strict's fold writes every ground part as the
    cheapest value it admits, so no file needs a rule only strict holds."""
    rd = ex['readings']
    float64_agrees = rd['same_double'] if deployed_check else None
    kinds = rd['same_real_in_kind'] if deployed_check else None
    r = dict(r, exact=ex, realised_float64=float64_agrees, realised_kinds=kinds,
             permissive_own=ex['permissive'] == 'proved')
    # the reals' name, a diagnostic: the evaluator's comparison, the battery's own conviction
    # (its clause and points) kept where both refute
    if ex['reals'] == 'proved':
        if r.get('verdict') not in HOLDS_IN_THE_REALS:
            r.update(verdict='CERTIFIED', clause=None, kinds=None, points=None)
    elif ex['reals'] == 'refuted' and r.get('verdict') != 'KILL':
        r.update(verdict='KILL', clause='a-exact', kinds=['REAL-CHANGE'], points=[{}])
    # one point: the reals' reading there is the reals' verdict
    r['reals_valued_holds'] = reals_hold(r.get('verdict'))
    r['realised'] = strict_reading(float64_agrees, kinds, r['reals_valued_holds'])
    r['realised_one_zero'] = r['realised']
    r['permissive'] = r['permissive_own']
    holds = tuple(m for m, h in (('strict', r['realised'] is True and r['permissive']),
                                 ('permissive', r['permissive'])) if h)
    r['tier'] = next(tier for tier, modes in TIERS.items() if modes == holds)
    r['ground'] = True
    return r


def _with_f64_bar(lhs, rhs, r):
    """The judged rule `r` with the core's f64 bar for a rule spelled with a 0.15 head ANDed into
    strict's two readings (`judge_rule`), each read its way: float64's agreement into `realised_float64`,
    the agreement in kind into `realised_kinds` (`strict_reading`). Read in kind, the bar asks the
    reals' agreement at a probe where float64's two finite sides differ (`battery::kind_holds`); a
    probe whose reading at float resolution reads nothing is read here by the precision ladder (a
    kind row): an agreement holds, a disagreement refuses, and a probe neither reads leaves the
    reading without an answer (fail closed)."""
    from simplipy._core import f64_bar_sorted  # type: ignore[attr-defined]
    slot = {}
    for t in list(lhs) + list(rhs):
        key = slot_key(t) or t
        if SLOT_RE.match(key) and key not in slot:
            slot[key] = None
    keys = sorted(slot)
    names = {key: f'x{i}' for i, key in enumerate(keys)}
    spell = lambda ts: [names.get(slot_key(t) or t, t) for t in ts]  # noqa: E731
    readings = {}
    for kinds in (False, True):
        if kinds and (r.get('realised_kinds') is False or r.get('reals_valued_holds') is False):
            # strict's second reading is refused already (a change of kind, or the reals refute
            # the rule where they give both sides a value): the bar's reading in kind, which can
            # only refuse it too, is not taken (`kinds_ok` None: not read)
            readings[True] = (None, 0, None, 0)
            continue
        bar = f64_bar_sorted(spell(lhs), spell(rhs), list(names.values()),
                             ''.join(k[0] for k in keys), ARITY, kinds=kinds)
        if bar is None:
            return r
        ok, probes, first, range_rows, kind_rows = bar
        range_ok = True
        if ok and range_rows:
            # the range standard: the rewrite gives the true value where an operation overflowed
            # or underflowed -- the contract's agreement there, at each such probe
            tl = parse(lhs, '<C_L>', number=True)
            tr = parse(rhs, '<C_R>', number=True)
            lnames = _constant_names(lhs, '<C_L>', True)
            for row in range_rows[:RANGE_ROWS_CAP]:
                env = {k: mpf(v) for k, v in zip(keys + lnames, row)}
                v, _ = _point_verdict(tl, tr, lambda env=env: {k: +x for k, x in env.items()})
                if v is None:
                    # where the ladder resolves no true value, the deployed lane's reading of
                    # the range standard (`range_reading`): a disagreement there fails the bar
                    try:
                        held = range_reading(tl, tr, {k: F(float(x)) for k, x in env.items()})
                    except Exception:  # noqa: BLE001  (a probe it cannot read says nothing)
                        held = None
                    v = 'REAL-CHANGE' if held is False else None
                # a probe the contract cannot resolve says nothing about the true value, and is
                # skipped as the deployed lane skips an unread point (`cosh(1e17)` is beyond
                # every rung); one it resolves to a disagreement fails the bar
                if v is not None and v != 'eq':
                    range_ok, first = False, list(row)
                    break
            if len(range_rows) > RANGE_ROWS_CAP:
                range_ok = False          # more than the judge reads: undecided, fail closed
        held = ok and range_ok
        if held and kind_rows:
            # the kind rows: strict's second reading by the precision ladder where the reading at
            # float resolution read nothing (never at a slot at or below `TINY_REALS`, where its
            # decay test is unreliable)
            tl = parse(lhs, '<C_L>', number=True)
            tr = parse(rhs, '<C_R>', number=True)
            lnames = _constant_names(lhs, '<C_L>', True)
            for row in kind_rows[:RANGE_ROWS_CAP]:
                v = None
                if not any(0 < abs(x) <= TINY_REALS for x in row[:len(keys)]):
                    env = {k: mpf(x) for k, x in zip(keys + lnames, row)}
                    v, snapped = _point_verdict(
                        tl, tr, lambda env=env: {k: +x for k, x in env.items()})
                    if snapped and v == 'eq':
                        v = None
                if v in VALUED_DISAGREEMENTS:
                    held, first = False, list(row)
                    break
                if v != 'eq':
                    held = None
            if held and len(kind_rows) > RANGE_ROWS_CAP:
                held = None               # more than the judge reads: no answer, fail closed
        readings[kinds] = (held, probes, first, len(range_rows))
    (float64_ok, probes, first, n_range), (kinds_ok, _, kind_first, _) = readings[False], readings[True]
    # the readings ANDed: the bar refuses where it fails, and a reading that reached no answer
    # stays without one (fail closed)
    kinds_now = r.get('realised_kinds')
    if kinds_ok is False:
        kinds_now = False
    elif kinds_ok is None and kinds_now is True and r.get('reals_valued_holds') is not False:
        kinds_now = None
    r = dict(r, realised_float64=False if not float64_ok else r.get('realised_float64'),
             realised_kinds=kinds_now,
             f64_bar={'ok': float64_ok, 'kinds_ok': kinds_ok, 'probes': probes,
                      'range_probes': n_range,
                      'first': None if first is None else dict(zip(keys, first)),
                      'kind_first': None if kind_first is None else dict(zip(keys, kind_first))})
    return _settle(r)


def _with_zero_sign_bar(lhs, rhs, r):
    """The judged rule `r` with the core's zero-sign bar ANDed into strict's reading
    (`_core.zero_sign_bar_sorted`: strict's reading of a zero's sign, `zero_sign_refusal`, at the
    deployed bar's probes, each slot over its sort's values, -0 included, and each left-side
    `<constant>` over the finite ones). Every rule with a slot or a left-side constant answers to
    it; a fully numeric rule is read by the ground evaluator, and a right side with a
    `<constant>` at the judge's fitted witness."""
    from simplipy._core import zero_sign_bar_sorted  # type: ignore[attr-defined]
    slot = {}
    for t in list(lhs) + list(rhs):
        key = slot_key(t) or t
        if SLOT_RE.match(key) and key not in slot:
            slot[key] = None
    keys = sorted(slot)
    names = {key: f'x{i}' for i, key in enumerate(keys)}
    spell = lambda ts: [names.get(slot_key(t) or t, t) for t in ts]  # noqa: E731
    bar = zero_sign_bar_sorted(spell(lhs), spell(rhs), list(names.values()),
                               ''.join(k[0] for k in keys), ARITY)
    if bar is None or bar[0]:
        return r
    _, probes, first, event, turns = bar
    # the bar's refusal refuses strict, whose reading of a zero's sign it is
    at = None if first is None else dict(zip(keys + [f'<C_L{k}>' for k in range(len(first))],
                                             first))
    kinds = set(r.get('zero_sign_kinds') or ()) | {event} | (
        {'turns-on-a-zero-sign'} if turns is not None else set())
    r = dict(r, zero_sign_refused=True, zero_sign_kinds=sorted(kinds),
             zero_sign_bar={'ok': False, 'probes': probes, 'event': event, 'first': at,
                            'turns': turns is not None})
    return _settle(r)


def _with_answer_range_bar(lhs, rhs, r):
    """The judged rule `r` with an answer's own range event, which excuses nothing in strict, read
    at the core's f64 bar's probes (`_core.answer_range_bar`, each slot over its sort's values),
    strict's alone: where only the answer left float64's range, to +-inf, 0 or NaN, and its double
    is not its true value, strict refuses (`answer_range_refused`), and float64's readings with the
    two zeros one value, which permissive includes, are untouched. The judge's lanes read the rest
    of its points themselves (`answer_left_range`)."""
    from simplipy._core import answer_range_bar  # type: ignore[attr-defined]
    slot = {}
    for t in list(lhs) + list(rhs):
        key = slot_key(t) or t
        if SLOT_RE.match(key) and key not in slot:
            slot[key] = None
    keys = sorted(slot)
    names = {key: f'x{i}' for i, key in enumerate(keys)}
    spell = lambda ts: [names.get(slot_key(t) or t, t) for t in ts]  # noqa: E731
    first = answer_range_bar(spell(lhs), spell(rhs), list(names.values()),
                             ''.join(k[0] for k in keys), ARITY)
    if first is None:
        return r
    used = [k for k in keys if names[k] in set(spell(lhs)) | set(spell(rhs))]
    kinds = sorted(set(r.get('f64_kinds') or ()) | {'ANSWER-RANGE'})
    r = dict(r, answer_range_refused=True, f64_kinds=kinds,
             answer_range_bar={'first': dict(zip(used, first))})
    return _settle(r)


def _with_division_bar(lhs, rhs, r):
    """The judged rule `r` with the division reading at the core's bar probes and magnitude ladder
    (`_core.division_bar`, each slot over its sort's values), the probes permissive's float64 route
    in the mint reads too (`worker::f64_refusal`), so the mint refuses only where the judge does:
    where float64's sides agree through a division by an exact zero and, that division read as no
    value, the left side has a value the right side does not agree with, the float64 permissive
    includes refuses the rule (`division_refused`); strict's readings are untouched. The judge's
    lanes read the rest of its points themselves (`division_refuses`)."""
    from simplipy._core import division_bar  # type: ignore[attr-defined]
    slot = {}
    for t in list(lhs) + list(rhs):
        key = slot_key(t) or t
        if SLOT_RE.match(key) and key not in slot:
            slot[key] = None
    keys = sorted(slot)
    names = {key: f'x{i}' for i, key in enumerate(keys)}
    spell = lambda ts: [names.get(slot_key(t) or t, t) for t in ts]  # noqa: E731
    first = division_bar(spell(lhs), spell(rhs), list(names.values()),
                         ''.join(k[0] for k in keys), ARITY, ladder=True)
    if first is None:
        return r
    used = [k for k in keys if names[k] in set(spell(lhs)) | set(spell(rhs))]
    r = dict(r, division_refused=True, division_bar={'first': dict(zip(used, first))})
    return _settle(r)


#: The most range-event probes of the f64 bar the judge reads by the contract (each is a
#: ladder evaluation); a bar with more is undecided, and fails closed.
RANGE_ROWS_CAP = 256


#: Each `<constant>` is its own symbol: with two or more on the left, the battery is the
#: product of the generic constants plus each constant over the full battery with the others at
#: distinct generic values (the full product of the full battery is out of reach).
def _cl_combos(lnames, saturation):
    """The left side's constant bindings the judge quantifies over: `[(builders, key)]`, the
    builders by name (exact values, rebuilt per rung), the key their float tuple."""
    if not lnames:
        return [({}, ())]
    single = judge_cl_battery(saturation=saturation)
    if len(lnames) == 1:
        return [({lnames[0]: b}, (float(b()),)) for b in single]
    gen = [(lambda c=c: mpf(c)) for c in CONSTS]
    out, seen = [], set()

    def add(bs):
        key = tuple(float(b()) for b in bs)
        if key not in seen:
            seen.add(key)
            out.append((dict(zip(lnames, bs)), key))

    for combo in itertools.product(gen, repeat=len(lnames)):
        add(combo)
    for i in range(len(lnames)):
        for b in single:
            bs = [gen[(j + 1) % len(gen)] for j in range(len(lnames))]
            bs[i] = b
            add(bs)
    return out


def _generic_key(lnames):
    """The generic binding of the left side's constants (distinct values for distinct
    constants), where the grid and the measure are read."""
    if len(lnames) == 1:
        return (float(CONSTS[0]),)
    return tuple(float(CONSTS[(j + 1) % len(CONSTS)]) for j in range(len(lnames)))


def _spelled(tokens, names):
    """`tokens` with each slot spelled as the interval layer's dummy (`names`)."""
    return [names.get(slot_key(t) or t, t) for t in tokens]


def _set_partitions(items):
    """Every partition of `items` into blocks, the order of `items` kept within a block."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in _set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]


def _renamed(tokens, rename):
    """`tokens` with each slot (a dummy `x<k>` read as `?<k>`) renamed by `rename`."""
    out = []
    for t in tokens:
        out.append(rename.get(slot_key(t) or t, t))
    return out


#: The most `?` slots whose coincidences the judge enumerates (Bell(4) = 15 partitions); a rule
#: with more is undecided there and refused (fail closed).
MAX_COINCIDENT_SLOTS = 4


#: Heads that give a value wherever their operand has one, an infinity included, in the reals and
#: in float64: never the first undefined node of an expression (`_origin`).
_TOTAL_HEADS = frozenset({'neg', 'abs', 'exp', 'sinh', 'cosh', 'tanh', 'atan', 'asinh', 'erf',
                          'erfc', 'floor', 'ceil', 'max', 'min'})
#: Heads whose value is finite wherever it is defined, whatever the operand.
_BOUNDED_HEADS = frozenset({'sin', 'cos', 'tanh', 'atan', 'erf', 'erfc', 'asin', 'acos'})
#: The float64 kernels that keep an undefined (NaN) operand undefined. `pow(NaN, 0)` is 1 and
#: `max` drops a NaN: such heads are left out.
_F64_PROPAGATING = frozenset({'+', '-', '*', '/', 'neg', 'abs', 'inv', 'exp', 'log', 'sin', 'cos',
                              'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'asinh',
                              'acosh', 'atanh', 'erf', 'erfc', 'floor', 'ceil'})


def _term(tokens):
    """`tokens` (prefix) as a tree of `(token, children)`; ValueError or IndexError where they are
    no one expression."""
    tokens = list(tokens)
    pos = [0]

    def build():
        t = tokens[pos[0]]
        pos[0] += 1
        return (t, tuple(build() for _ in range(ARITY.get(t, 0))))
    tree = build()
    if pos[0] != len(tokens):
        raise ValueError('trailing tokens')
    return tree


def _leaf(t):
    """A leaf's key (None for a `<constant>`, whose two sides bind different constants, or a token
    the judge cannot read) and whether it is finite wherever defined (a variable ranges over the
    reals)."""
    if t == '<constant>':
        return None, False
    if slot_key(t) is not None or (t not in ARITY and _NAME_RE.match(t)):
        return ('var', slot_key(t) or t), True
    try:
        v = literal_value(t)
    except Exception:
        return None, False
    if isinstance(v, float) and math.isnan(v):
        return ('nan',), False
    return ('lit', type(v).__name__, v), not (isinstance(v, float) and math.isinf(v))


def _node_key(node):
    """A node's structural key, literals read as their values; None where it holds a
    `<constant>`."""
    head, kids = node
    if not kids:
        return _leaf(head)[0]
    ks = tuple(_node_key(k) for k in kids)
    return None if any(k is None for k in ks) else (head, ks)


def _finite(node, f64):
    """Is `node` finite wherever it is defined (in float64 with `f64`, where sums and products
    overflow and a quotient by 0 is infinite)?"""
    head, kids = node
    if not kids:
        return _leaf(head)[1]
    if head in _BOUNDED_HEADS:
        return True
    if head in ('neg', 'abs', 'floor', 'ceil', 'max', 'min'):
        return all(_finite(k, f64) for k in kids)
    # in the reals a power of finite operands is finite wherever it is defined: a negative power
    # of zero has no value (division by zero), and a negative base admits integer exponents only
    if not f64 and head in ('+', '-', '*', '/', 'exp', 'sinh', 'cosh', 'pow'):
        return all(_finite(k, f64) for k in kids)
    return False


def _unit_range(node):
    """Does `node` lie in [-1, 1] wherever it is defined (`sin`, `cos`, `tanh`, `erf`, their
    negations and absolute values), in the reals and in float64?"""
    head, kids = node
    if head in ('sin', 'cos', 'tanh', 'erf'):
        return True
    return head in ('neg', 'abs') and _unit_range(kids[0])


def _origin(node, f64):
    """Can `node` be the first undefined node of an expression -- undefined where its operands
    have values? Not a head total on the extended reals (`_TOTAL_HEADS`), not a sum with an
    operand finite wherever defined (no inf - inf), not a product of such operands (no 0 * inf),
    nor a product of one operand with itself (`t*t` is never 0 * inf), not `sin` or `cos` of one,
    not `asin` or `acos` of one within [-1, 1] (`_unit_range`); a NaN literal is."""
    head, kids = node
    if not kids:
        return _leaf(head)[0] == ('nan',)
    if head in _TOTAL_HEADS:
        return False
    if head in ('+', '-'):
        return not any(_finite(k, f64) for k in kids)
    if head == '*':
        keys = {_node_key(k) for k in kids}
        if len(keys) == 1 and None not in keys:
            return False
        return not all(_finite(k, f64) for k in kids)
    if head in ('sin', 'cos'):
        return not _finite(kids[0], f64)
    if head in ('asin', 'acos'):
        return not _unit_range(kids[0])
    return True


#: The operations whose two operands commute, bit for bit in float64 (IEEE's sum and product; the
#: core's `max` and `min`, which order -0 below +0) and in the reals. The core's collapse alignment
#: (`collapse_parts`) reads its operands in either order at the same four.
_COMMUTATIVE_HEADS = frozenset({'+', '*', 'max', 'min'})


def _order_of(key):
    """A string that orders structural keys (`_commuted_key`) without spelling a number in full:
    a rational is read by its components' sizes and residues (a literal's exact value can run to
    millions of digits, `2.827881176741212e-244756`). Two keys with one string may still differ;
    the keys themselves decide equality."""
    if isinstance(key, tuple):
        return '(' + ','.join(_order_of(k) for k in key) + ')'
    if isinstance(key, (Fraction, int)) and not isinstance(key, bool):
        q = Fraction(key)
        return (f'q{q.numerator.bit_length()}:{q.numerator % 1000003}'
                f'/{q.denominator.bit_length()}:{q.denominator % 1000003}')
    return repr(key)


def _commuted_key(node):
    """`_node_key` with each commutative operation's operands (`_COMMUTATIVE_HEADS`) in one
    order: two parts with one such key are one function in every mode. None where it holds a
    `<constant>`."""
    head, kids = node
    if not kids:
        return _leaf(head)[0]
    ks = [_commuted_key(k) for k in kids]
    if any(k is None for k in ks):
        return None
    return (head, tuple(sorted(ks, key=_order_of) if head in _COMMUTATIVE_HEADS else ks))


def _nodes(node):
    yield node
    for k in node[1]:
        yield from _nodes(k)


def _always_valued(tokens):
    """Does the expression have a value in the reals wherever its variables have real values (no
    node of it can be the first undefined one, `_origin`)? False where that is not shown."""
    try:
        tree = _term(tokens)
    except (IndexError, ValueError):
        return False
    return not any(_origin(n, False) for n in _nodes(tree))


def _rational_part(node):
    """`node` as `q * core`: the rational factor its literal factors and divisors and negations
    give it, and the key of what remains (`2*(3*x1)` is (6, x1), `-x1/2` is (-1/2, x1)); the
    key is None where the core holds a `<constant>`."""
    head, kids = node
    lit = [_leaf(k[0])[0] if not k[1] else None for k in kids]
    rational = [k is not None and k[0] == 'lit' and isinstance(k[2], (Fraction, int))
                and not isinstance(k[2], bool) for k in lit]
    if head == 'neg':
        q, core = _rational_part(kids[0])
        return -q, core
    if head == '*' and any(rational):
        i = 0 if rational[0] else 1
        q, core = _rational_part(kids[1 - i])
        return q * Fraction(lit[i][2]), core
    if head == '/' and rational[1] and lit[1][2] != 0:
        q, core = _rational_part(kids[0])
        return q / Fraction(lit[1][2]), core
    return Fraction(1), _node_key(node)


def _tokens_of(node):
    """A `_term` node back as prefix tokens."""
    out = [node[0]]
    for k in node[1]:
        out += _tokens_of(k)
    return out


#: The heads analytic on the interior of their domain and nonconstant on every interval of it, of
#: one operand: composed with an operand analytic and nonconstant on every component of its domain,
#: such a head is too (`_RationalReading.analytic`). `rootn` at an integer literal index and `pow`
#: at a non-integer rational literal exponent are such heads of their base.
_ANALYTIC_HEADS = frozenset({'exp', 'log', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'asin',
                             'acos', 'atan', 'asinh', 'acosh', 'atanh', 'erf', 'erfc'})
#: The size past which the exact polynomial arithmetic gives up: monomials of one polynomial, and
#: the bits of one literal's numerator or denominator.
_POLY_CAP, _LITERAL_BITS_CAP = 4000, 4096


class _NotRational(Exception):
    """The rational reading gives up (`_RationalReading`)."""


def _poly_add(p, q, sign=1):
    out = dict(p)
    for m, c in q.items():
        v = out.get(m, 0) + sign * c
        if v:
            out[m] = v
        else:
            out.pop(m, None)
    return out


def _poly_mul(p, q):
    out = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            e = dict(m1)
            for a, k in m2:
                e[a] = e.get(a, 0) + k
            m = tuple(sorted(e.items()))
            v = out.get(m, 0) + c1 * c2
            if v:
                out[m] = v
            else:
                out.pop(m, None)
        if len(out) > _POLY_CAP:
            raise _NotRational('too large')
    return out


def _poly_pow(p, n):
    out = {(): Fraction(1)}
    for _ in range(n):
        out = _poly_mul(out, p)
    return out


def _poly_atoms(p):
    return {a for m in p for a, _ in m}


def _proportional(p, q):
    """Is the polynomial `p` a rational multiple of the nonzero polynomial `q`?"""
    m, c = next(iter(q.items()))
    ratio = p.get(m, 0) / c
    return not _poly_add(p, {k: ratio * v for k, v in q.items()}, -1)


class _RationalReading:
    """A side read as a RATIONAL FUNCTION OF ITS ATOMS, by exact polynomial arithmetic over the
    rationals: `+`, `-`, `*`, `/`, `neg`, `inv` and a power at an integer literal exponent are
    read; every other maximal part is an atom (a variable, `np.pi` or `np.e`, `log(x0)`,
    `sqrt(x0 + x1)`), one per commuted structural key (`_commuted_key`). Each operand a quotient,
    `inv` or a power at an exponent <= 0 divides by is recorded as a divisor, a rational function
    `(numerator, denominator)`. Gives up (`_NotRational`) on a `<constant>`, a `_`, `!` or `$`
    slot, an infinity or NaN, a literal past `_LITERAL_BITS_CAP` bits and a polynomial past
    `_POLY_CAP` monomials."""

    def __init__(self):
        self.atoms, self.index, self.divisors = [], {}, []

    def atom(self, node):
        key = _commuted_key(node)
        if key is None:
            raise _NotRational('a <constant>')
        if key not in self.index:
            self.index[key] = len(self.atoms)
            self.atoms.append(node)
        return ({((self.index[key], 1),): Fraction(1)}, {(): Fraction(1)})

    def read(self, node):
        head, kids = node
        one = {(): Fraction(1)}
        if not kids:
            key = _leaf(head)[0]
            if key is None:
                raise _NotRational(f'the leaf {head}')
            if key[0] == 'var':
                if not (key[1].startswith('?') or slot_key(key[1]) is None):
                    raise _NotRational(f'the slot {head}')
                return self.atom(node)
            v = key[2]
            if isinstance(v, (Fraction, int)) and not isinstance(v, bool):
                v = Fraction(v)
                if max(v.numerator.bit_length(), v.denominator.bit_length()) > _LITERAL_BITS_CAP:
                    raise _NotRational('a long literal')
                return ({(): v} if v else {}), one
            if v in (math.pi, math.e):
                return self.atom(node)
            raise _NotRational(f'the literal {head}')
        if head in ('+', '-') and len(kids) == 2:
            (n1, d1), (n2, d2) = self.read(kids[0]), self.read(kids[1])
            return (_poly_add(_poly_mul(n1, d2), _poly_mul(n2, d1), 1 if head == '+' else -1),
                    _poly_mul(d1, d2))
        if head == '*' and len(kids) == 2:
            (n1, d1), (n2, d2) = self.read(kids[0]), self.read(kids[1])
            return _poly_mul(n1, n2), _poly_mul(d1, d2)
        if head == '/' and len(kids) == 2:
            (n1, d1), (n2, d2) = self.read(kids[0]), self.read(kids[1])
            self.divisors.append((n2, d2))
            return _poly_mul(n1, d2), _poly_mul(d1, n2)
        if head == 'neg' and len(kids) == 1:
            n, d = self.read(kids[0])
            return {m: -c for m, c in n.items()}, d
        if head == 'inv' and len(kids) == 1:
            n, d = self.read(kids[0])
            self.divisors.append((n, d))
            return d, n
        if head == 'pow' and len(kids) == 2 and not kids[1][1]:
            try:
                e = literal_value(kids[1][0])
            except Exception:  # noqa: BLE001
                e = None
            if isinstance(e, Fraction) and e.denominator == 1 and abs(e) <= 64:
                n, d = self.read(kids[0])
                k = int(e)
                if k <= 0:
                    self.divisors.append((n, d))
                    n, d = d, n
                return _poly_pow(n, abs(k)), _poly_pow(d, abs(k))
        return self.atom(node)

    def variables(self, node):
        """The variables an atom reads."""
        return {_leaf(n[0])[0][1] for n in _nodes(node)
                if not n[1] and (_leaf(n[0])[0] or ('',))[0] == 'var'}

    def independent(self, atoms):
        """Are `atoms` (indices) such that a nonzero polynomial of them vanishes only on a null
        set: each a variable or `analytic`, any two reading disjoint variables, and at most one of
        the transcendental constants `np.pi` and `np.e` among them (a nonzero polynomial with
        coefficients in Q[pi], or in Q[e], has a nonzero real coefficient)? Then on each component
        of their domain the atoms' values fill a box of positive volume, where no nonzero
        polynomial vanishes, so the polynomial of them is analytic and not identically zero
        there."""
        seen, constants = set(), set()
        for i in atoms:
            node = self.atoms[i]
            if not node[1] and _leaf(node[0])[0][0] == 'lit':
                constants.add(node[0])
                continue
            if not self.analytic(node):
                return False
            names = self.variables(node)
            if names & seen:
                return False
            seen |= names
        return len(constants) <= 1

    def analytic(self, node):
        """Is the atom `node` ANALYTIC AND NONCONSTANT ON EVERY COMPONENT OF ITS DOMAIN: a
        variable, or an analytic head (`_ANALYTIC_HEADS`, `rootn` at an integer literal index,
        `pow` at a non-integer rational literal exponent) of an operand that is a rational
        function of independent atoms, no transcendental constant among them, and no constant
        (its numerator no multiple of its denominator)? The operand then takes a nondegenerate
        interval of values on each component, where the head is nonconstant."""
        head, kids = node
        if not kids:
            key = _leaf(head)[0]
            return key is not None and key[0] == 'var' and \
                (key[1].startswith('?') or slot_key(key[1]) is None)
        if head in _ANALYTIC_HEADS and len(kids) == 1:
            operand = kids[0]
        elif head in ('rootn', 'pow') and len(kids) == 2 and not kids[1][1]:
            try:
                e = literal_value(kids[1][0])
            except Exception:  # noqa: BLE001
                return False
            if not isinstance(e, Fraction) or (head == 'rootn') != (e.denominator == 1) or \
                    (head == 'rootn' and e < 2):
                return False
            operand = kids[0]
        else:
            return False
        inner = _RationalReading()
        try:
            n, d = inner.read(operand)
        except _NotRational:
            return False
        if not n or not d:
            return False
        atoms = _poly_atoms(n) | _poly_atoms(d)
        if any(not inner.atoms[i][1] and _leaf(inner.atoms[i][0])[0][0] == 'lit' for i in atoms):
            return False
        return bool(atoms) and inner.independent(atoms) and not _proportional(n, d)


#: Heads that have a value wherever their operands have finite ones, in the reals: the cover reads
#: through them to their operands (`_cover_by_atoms`). `rootn` at a positive odd index joins them.
_COVER_TOTAL = _TOTAL_HEADS | {'sin', 'cos'}


def _odd_root(node):
    """Is `node` `rootn(u, n)` at a positive odd integer literal index, real for every real u?"""
    head, kids = node
    if head != 'rootn' or len(kids) != 2 or kids[1][1]:
        return False
    try:
        n = literal_value(kids[1][0])
    except Exception:  # noqa: BLE001
        return False
    return isinstance(n, Fraction) and n.denominator == 1 and n > 0 and n % 2 == 1


def _poly_tokens(poly, reading, names):
    """The polynomial `poly` of `reading`'s atoms as prefix tokens, scaled to integer coefficients
    (its zero set unchanged), its slots spelled as the interval layer's dummies (`names`), a power
    as a product, a negative coefficient as a negation."""
    scale = 1
    for c in poly.values():
        scale = scale * c.denominator // math.gcd(scale, c.denominator)
    terms = []
    for mono, c in sorted(poly.items(), key=lambda kv: _order_of(kv[0])):
        c = c * scale
        factors = [[str(abs(c.numerator))]] if abs(c) != 1 or not mono else []
        for i, k in mono:
            factors += [_spelled(_tokens_of(reading.atoms[i]), names)] * k
        term = factors[0]
        for f in factors[1:]:
            term = ['*'] + term + f
        terms.append(['neg'] + term if c < 0 else term)
    out = terms[0]
    for t in terms[1:]:
        out = ['+'] + out + t
    return out


def _cover_by_atoms(tl, tr):
    """THE LEFT SIDE'S UNDEFINED SET, READ AS A RATIONAL FUNCTION OF ITS ATOMS
    (`_RationalReading`), in the reals. A rational function of finite atoms is undefined only
    where an atom is or a divisor is zero, so the extension lies within
    - each atom's undefined set: none where the right side holds the same atom (an undefined
      operand makes every operation undefined in the reals); for a head with a value wherever its
      operands have finite ones (`_COVER_TOTAL`, an odd root), its operands' undefined sets, read
      the same way; for any other head of one operand (`log`, `asin`, an even root), its
      operand's, and where the operand is outside the head's domain, none where the right side
      holds the same head of an operand equal to it as a rational function of the same atoms;
    - each atom's infinite set (`log(x0)` at x0 = 0), unless it is finite wherever defined
      (`_finite`): a level set of an analytic nonconstant operand, null, where the atom is
      `analytic`;
    - each divisor's zero set: within the zero set of its numerator, a nonzero polynomial of
      independent atoms (`independent`), or of atoms built from the entire heads alone and
      nonconstant (`_core.nonconstant_entire`): null either way.
    So `(x1*log(x3)/sin(x2) - x1)*sin(x2) -> x1*(log(x3) - sin(x2))` is shown (log(x3) on the right
    side, the divisor sin(x2) a nonzero polynomial of one analytic atom), while `log(x0) - log(x0)
    -> 0` is not (log(x0) has no value for x0 <= 0, and the right side holds no log), nor is
    `0/(sqrt(x0)^2 - x0) + 1 -> 1` (the divisor's atoms x0 and sqrt(x0) read one variable and are
    not entire: a nonzero polynomial of them can vanish, and this one does everywhere). Whether
    the two sides agree is clause (a)'s; this reads where the left side has no value.
    -> True where it shows that set null outside the right side's, else False."""
    right = {_commuted_key(n) for n in _nodes(tr)}
    right_nodes = [n for n in _nodes(tr) if n[1]]
    names = {}
    for n in list(_nodes(tl)) + list(_nodes(tr)):
        key = None if n[1] else _leaf(n[0])[0]
        if key is not None and key[0] == 'var':
            names.setdefault(slot_key(n[0]) or n[0], f'x{len(names)}')

    def equal(u, v):
        reading = _RationalReading()
        try:
            (nu, du), (nv, dv) = reading.read(u), reading.read(v)
        except _NotRational:
            return False
        return bool(du) and bool(dv) and not _poly_add(_poly_mul(nu, dv), _poly_mul(nv, du), -1)

    def matched(atom):
        head, kids = atom
        rest = [_node_key(k) for k in kids[1:]]
        return any(o[0] == head and len(o[1]) == len(kids)
                   and [_node_key(k) for k in o[1][1:]] == rest and equal(kids[0], o[1][0])
                   for o in right_nodes)

    def null_zeros(numerator, reading):
        atoms = _poly_atoms(numerator)
        if not numerator:
            return False
        if reading.independent(atoms):
            return True
        tokens = _poly_tokens(numerator, reading, names)
        return bool(_table.nonconstant_entire(tokens, dict(ARITY), False))

    def covered(node, depth):
        if depth > 8:
            return False
        reading = _RationalReading()
        try:
            reading.read(node)
        except _NotRational:
            return False
        for atom in reading.atoms:
            head, kids = atom
            if not kids:
                continue
            if _commuted_key(atom) in right:
                pass
            elif head in _COVER_TOTAL or _odd_root(atom):
                if not all(covered(k, depth + 1) for k in kids):
                    return False
            elif not (kids and all(not k[1] for k in kids[1:]) and covered(kids[0], depth + 1)
                      and matched(atom)):
                return False
            if not _finite(atom, False) and not reading.analytic(atom):
                return False
        return all(null_zeros(numerator, reading) for numerator, _ in reading.divisors)

    try:
        return covered(tl, 0)
    except _NotRational:
        return False


def _no_extension(lhs, rhs, f64=False):
    """A STRUCTURAL CERTIFICATE THAT CLAUSE (b) HAS ONLY A NULL SET TO MEASURE. An undefined
    operand makes an operation undefined in the reals (THE TABLE), and in float64 at the heads
    that keep a NaN (`_F64_PROPAGATING`). So where the left side has no value at a point, some
    node of it is the first undefined one there (`_origin`), and the extension lies where that
    node has none and the right side has a value. The whole left side is covered where it occurs
    on the right side under heads that keep it undefined, up to the order of a commutative
    operation's operands (`_commuted_key`: in float64, a side that respells the other's literals,
    `max(erf(ceil(besseli(x0, 1))), 2.0*x0)` against `2*x0`, or orders them otherwise,
    `max(sinh(x1), harmonic(x0))` against `max(harmonic(x0), sinh(x1))`, though `max` drops a NaN
    inside it); otherwise each such node is covered:
      - where it occurs on the right side (the same slots, literals read as their values, no
        `<constant>`) under heads that keep it undefined: the right side has no value there
        either. `x0/299792458` and `cos(x0) + log(cos(x1))` against themselves, and
        `log(cos(x2)) + cos(x1) -> cos(x1) + log(cos(x2))`, measure 0, where the cells run past
        the interval layer's horizon or budget;
      - where it is a power `b^e` and the right side holds `b^(q*e)` so, for a rational q > 0:
        `b^e` has no value where b < 0 and e is no integer, and `b^(q*e)` none there unless
        q*e is one, so the extension lies in the level sets {e in Z/q}, null where `e` is
        nonconstant entire, the engine's certificate (`_core.nonconstant_entire`, in the mode's
        reading; the reals' zero of a negative power is the right side's too). `x0^x1 * x0^x1 ->
        x0^(2*x1)` is so shown, while `x0^(floor(x1)/2)` merged to `x0^floor(x1)`, false on
        whole intervals of x1 at x0 < 0, is left to the cells.
    Linear in the sides' sizes, besides the certificates. -> True where it shows that, else False
    (the cells decide)."""
    try:
        tl, tr = _term(lhs), _term(rhs)
    except (IndexError, ValueError):
        return False
    kept = set()        # the right side's nodes reached through heads that keep them undefined
    kept_commuted = set()   # the same, each commutative operation's operands in one order
    powers = []         # the right side's powers so reached: (base key, the exponent's part)

    def walk(node, keeps):
        k = _node_key(node)
        if k is not None and keeps:
            kept.add(k)
            kept_commuted.add(_commuted_key(node))
            if node[0] == 'pow':
                powers.append((_node_key(node[1][0]), _rational_part(node[1][1])))
        for c in node[1]:
            walk(c, keeps and (not f64 or node[0] in _F64_PROPAGATING))

    walk(tr, True)
    if _commuted_key(tl) in kept_commuted:
        # the whole left side occurs on the right under heads that keep it undefined, up to the
        # order of a commutative operation's operands: wherever it has no value, neither does the
        # right side. A rule that respells a side (`max(erf(x), 2.0*x) -> max(erf(x), 2*x)`,
        # literals read as their values) or orders its operands otherwise (`max(sinh(x1),
        # harmonic(x0)) -> max(harmonic(x0), sinh(x1))`) is so shown, whatever heads inside it drop
        # an undefined operand
        return True
    slots = sorted({key for t in list(lhs) + list(rhs) if (key := slot_key(t))})
    spelling = {s: f'x{i}' for i, s in enumerate(slots)}

    def level_sets_null(node):
        if node[0] != 'pow':
            return False
        base, exponent = _node_key(node[1][0]), node[1][1]
        q, core = _rational_part(exponent)
        if base is None or core is None or q == 0:
            return False
        if not any(b == base and c == core and r / q > 0 for b, (r, c) in powers):
            return False
        return bool(_table.nonconstant_entire(_spelled(_tokens_of(exponent), spelling),
                                              dict(ARITY), f64))

    if all(not _origin(n, f64) or _node_key(n) in kept or level_sets_null(n) for n in _nodes(tl)):
        return True
    # in the reals, a left side that is a rational function of its atoms is undefined only where
    # an atom is, an atom is infinite, or a divisor is zero (`_cover_by_atoms`); float64 rounds
    # and overflows a rational function on whole regions, so it is left to the cells there
    return not f64 and _cover_by_atoms(tl, tr)


def _ground_parts_as_doubles(tokens):
    """`tokens` with each fully numeric part that is an operation (`1 + 2`, `6/2`) spelled as
    float64's value of it, where that is finite: float64 computes such a part to one double first,
    and the operation that reads it (an exponent, a root's index) reads that double. A part with a
    variable, a `<constant>` or a slot, a literal, and a part float64 gives no finite value
    stay as they are."""
    try:
        tree = _term(tokens)
    except (ValueError, IndexError):
        return list(tokens)

    def folded(node):
        t, kids = node
        if kids and not _holds_a_name(node):
            try:
                with np.errstate(all='ignore'):
                    v = float(d_eval(parse(_tokens_of(node), number=True), {}))
            except Exception:  # noqa: BLE001  (a part the evaluator cannot read stays)
                v = None
            if v is not None and math.isfinite(v):
                return (repr(v), ())
        return (t, tuple(folded(k) for k in kids))
    return _tokens_of(folded(tree))


def _extension_width(lhs, lp, rhs, rp, names, f64=False):
    """Clause (b)'s measure: the volume of the largest certified cell where the left side is
    undefined and the right side has a value (`None`: undecided). The cells partition the real
    input space; each is read in the table's real values, or with `f64` in float64's, where a
    saturation plateau (`tanh(x)` is 1.0 past 19.06) is a cell like any other: full-dimensional,
    never of measure zero. A rule whose right side has a value where its left side has none on a
    null set at most measures 0 by structure (`_no_extension`), whatever the cells could read.
    float64 reads a fully numeric operation by its double (`_ground_parts_as_doubles`): `x^(1 + 2)`
    has a value at every x, as `x^3` has, where an enclosure of `1 + 2` wider than the double 3
    would read the power at a non-integer exponent and leave the negative half-line undefined."""
    if f64:
        lhs, rhs = _ground_parts_as_doubles(lhs), _ground_parts_as_doubles(rhs)
    if _no_extension(lhs, rhs, f64):
        return 0.0
    return _table.table_extension_width(_spelled(lhs, names), [float(c) for c in lp],
                                        _spelled(rhs, names), [float(c) for c in rp],
                                        dict(ARITY), f64)


def collapse_parts(lhs, rhs):
    """THE COLLAPSE, the core's alignment (`_core.collapse_spans`, the one the mint's fit reads):
    where the right side is the left side with variable-free parts that hold a `<constant>` each
    replaced by a `<constant>`, and is otherwise the left side token for token up to the order of
    a commutative head's two operands (`_COMMUTATIVE_HEADS`), `{right constant's name: the left
    part, as a tree over the left constants' names}`; else None. Each part's own value at the
    left constants is a witness, and where it is one the two sides are one function of the
    variables: `tanh(x0 + log(C)) -> tanh(x0 + C)` with D = log(c), and `max(x0, log(C)) ->
    max(C, x0)` with D = log(c), as `max(log(C), x0) -> max(C, x0)`, since float64 evaluates
    commuted operands bit for bit alike; `atan2(x0, acosh(C)) -> atan2(C, x0)` is no collapse."""
    lhs, rhs = list(lhs), list(rhs)
    variables = sorted({t for t in lhs + rhs if slot_key(t) is not None})
    spans = _table.collapse_spans(lhs, rhs, variables, dict(ARITY))
    if spans is None:
        return None
    names = iter(_constant_names(lhs, '<C_L>', True))
    named = [next(names) if t == '<constant>' else t for t in lhs]
    return {f'<C_R{i}>': parse(named[a:b]) for i, (a, b, _first) in enumerate(spans)}


def _with_parts(tree, parts):
    """`tree` (a parsed side) with each constant named in `parts` replaced by its part."""
    if tree[0] == 'slot':
        return parts.get(tree[1], tree)
    if tree[0] == 'lit':
        return tree
    return (tree[0],) + tuple(_with_parts(c, parts) for c in tree[1:])



def _judge_contract(lhs, rhs, deployed_check=True, coincide=True):
    """-> dict: the reals' verdict, with clause/class, points and the certified measure, f64's
    `realised` and permissive's `permissive`; `judge_rule` adds the tier.

    the reals' verdict (the criterion of the module docstring):
      KILL               a disagreement at a point where the left side has a value, finite or
                         infinite (clause (a): a real binding, a `_` slot's +-inf or NaN, any
                         constant owed), read by the precision ladder or, where it ran out, at
                         float resolution; any disagreement at a `_` slot's non-finite binding;
                         or a certified cell of positive measure where the left side is
                         undefined and the right side has a value (clause (b)); a ground
                         rule's one point, no tolerance;
      UNDECIDED-MEASURE  clause (b) could not be decided (the interval layer's horizon or budget
                         ran out): refused, fail closed;
      ENGINE-MISALIGN    the contract holds, the deployed algebra diverges structurally;
      TOLERATED          the contract holds with extensions on a null set only;
      CERTIFIED          the contract holds with no event at all.
    permissive's own criterion (`permissive_own`): clause (a) alone at the real-valued
    bindings, every slot judged as the `_` the permissive matcher binds it as (any
    subexpression), so with no measure-zero allowance: a disagreement at an isolated point is one
    on positive measure in some instance; up to float resolution.
    f64: the deployed lane, each side's own fitted constant, the range standard, read by float64's
    agreement (`realised_float64`) and in kind (`realised_kinds`), which `strict_reading` joins with the
    reals' outcome; `_settle` gives each mode's reading and the tier.

    The one measure-zero allowance, an extension on a null set (clause (b)), holds only where a
    slot guards it: a `?` slot, which binds a variable,
    after every way the `?` slots can coincide is judged too (`coincide`); `!` and `$` slots
    guard their certificates' null events (`!` at +-inf, `$` at 0 and +-inf) against an
    extension and a zero's sign, while a value the left side has there is read. An extension
    that depends on any other slot is one on positive measure in some instance (a `_` bound to a
    constant subexpression) and refuses the rule. Where the left side has a value, an infinity
    included, nothing is excused: in the reals `abs(log(cos(x))) -> log(1/cos(x))` fails at
    pi/2, where the left side is +inf and the right side meets 1/0."""
    try:
        tl = parse(lhs, '<C_L>', number=True)
        tr = parse(rhs, '<C_R>', number=True)
    except (ValueError, IndexError) as ex:
        # a token outside the numeric grammar, or a side that is no expression: refuse the
        # SHAPE, do not evaluate it
        return {'verdict': 'UNSUPPORTED-SHAPE', 'detail': str(ex) or type(ex).__name__}
    sl = slots_of(lhs, '<C_L>', number=True)
    sr = slots_of(rhs, '<C_R>', number=True)
    slots = dict(sl)
    slots.update({k: v for k, v in sr.items() if k not in slots})
    nvars = {n: s for n, s in slots.items() if not n.startswith('<C')}
    lnames = _constant_names(lhs, '<C_L>', True)
    rnames = _constant_names(rhs, '<C_R>', True)
    has_cl, has_cr = bool(lnames), bool(rnames)
    names = sorted(nvars)
    spelling = {n: f'x{i}' for i, n in enumerate(names)}
    ground = not nvars

    # THE SATURATION PROBES ARE WITHHELD WHERE A WITNESS MUST BE RE-FITTED AT THEM.
    # Measured over the shipped rules.json: on the 71 rows whose constant appears only on
    # the SOURCE side, the probes move exactly 16 rows and every one moves cleanly from
    # `core` to `permissive` -- they are the rules found unrealised in f64. On
    # the 272 rows that also fit a TARGET constant they produce 88 clause-(a) KILLs, and
    # every one diagnosed is an artifact of the exists-witness machinery at magnitudes it
    # cannot resolve, not a false rule. So the probe is put where its answer can be read
    # and withheld where it cannot; `saturation_probed` says which happened.
    # A COLLAPSE (`collapse_parts`) TAKES ITS PARTS' OWN VALUES AS ITS WITNESS, which hold at
    # every magnitude, so the saturation probes are read there.
    collapse = collapse_parts(lhs, rhs) if has_cr else None
    collapse_read = {}
    saturation_probed = not has_cr or collapse is not None
    cl_battery = _cl_combos(lnames, saturation_probed)
    core = {float(c) for c in CONSTS}
    gkey = _generic_key(lnames) if has_cl else ()

    # TWO witness maps, one per algebra: the contract compares against the mp-polished
    # witness, the deployed check against the raw f64 fit -- deployment fits its OWN
    # constant, so judging the f64 algebra with the mp witness manufactures false
    # ENGINE-MISALIGNs across f64 saturation cliffs (asin(tanh(exp(3))): f64 sees exactly
    # pi/2, the contract pi/2 - 2.3e-9).
    witness, witness_f64, witness_dps = {}, {}, {}
    skipped_cl = []
    # the constants each mode owes a witness at and none was found: f64 owes where float64's left
    # side is finite, the reals (permissive's reference) where theirs is
    unwitnessed = {'f64': [], 'reals': []}

    def no_witness(detail, **extra):
        # no witness where both modes owe one: neither holds, with uncertainty
        return _settle({'verdict': 'NO-WITNESS', 'realised_float64': None, 'realised_kinds': None,
                        'permissive_own': None, 'detail': detail, **extra})

    def fitted(key):
        """The polished witness at `key`, re-rounded at the current rung -- Unresolved at a
        rung finer than the witness itself (`_LOCAL.polish_dps`)."""
        if not has_cr:
            return {}
        limit = witness_dps.get(key)
        if limit is not None and mp.dps > limit:
            raise Unresolved()
        return {n: +w for n, w in witness.get(key, {}).items()}

    if collapse is not None:
        # THE COLLAPSE WITNESS: each right constant takes its left part's own value at the left
        # constants. The part stands in the right side for its constant, so float64 reads the
        # part's double and the table its exact value, and the two sides are one function of
        # the variables. A fitted constant is finite, so a tuple at which a part has no finite
        # value in a lane is not read in that lane (`log(c)` at c = 0, `1/c` at c = +-0,
        # `atanh(c)` at c = +-1), and an overflow in float64 (`exp(c)` at c = 750) leaves the
        # tuple to the reals.
        kept = []
        for builders, key in cl_battery:
            cl_f = {n: F(c) for n, c in zip(lnames, key)}
            try:
                with np.errstate(all='ignore'):
                    f64_read = all(math.isfinite(float(d_eval(t, cl_f)))
                                   for t in collapse.values())
            except Exception:
                f64_read = False
            reals_read, unread = False, True
            old = mp.dps
            try:
                # the constants as the battery builds them, at the ladder's rungs, then as the
                # exact doubles they are (the table reads `atanh(1)` there: +inf)
                exact = {n: tv_of_float(c) for n, c in zip(lnames, key)}
                for dps, env_of in ((BASE_DPS, None), (GAP_RUNGS[-1], None), (MAX_DPS, None),
                                    (BASE_DPS, exact)):
                    mp.dps = dps
                    try:
                        env = env_of or {n: b() for n, b in builders.items()}
                        parts = [c_eval(t, env) for t in collapse.values()]
                    except Unresolved:
                        continue
                    reals_read = all(cls_mp(v)[0] == 'fin' for v in parts)
                    unread = False
                    break
            finally:
                mp.dps = old
            if unread and not MAGNITUDE_CONSTS.intersection(key):
                # a part the table cannot read at one of the battery's own constants: the
                # reals reach no answer there (fail closed)
                unwitnessed['reals'].append(key)
            if not (f64_read or reals_read):
                skipped_cl.append(key)
                continue
            collapse_read[key] = {'f64': f64_read, 'reals': reals_read}
            kept.append((builders, key))
        if not kept:
            return no_witness('no constant at which the collapsed part has a finite value')
        cl_battery = kept
        if not all(collapse_read.get(gkey, {'f64': False}).values()):
            # the grid reads a generic tuple both lanes read
            gkey = next((k for _, k in kept if all(collapse_read[k].values())
                         and all(c in core for c in k)), gkey)
        tr = _with_parts(tr, collapse)
        rnames, has_cr = [], False
    elif has_cr:
        kept = []
        for builders, key in cl_battery:
            cl_env = dict(zip(lnames, key))
            fit_env = []
            if len(rnames) == 1:
                w = fit_witness(tl, tr, set(nvars), cl_env, fit_env, rnames[0])
                ws = None if w is None else [w]
                if ws is None:
                    # float64's fit saturates or overflows where the contract's values do not
                    # (`|x|^c` at c = 1e4, `exp(x + c)` at c = 1000): the search goes on in
                    # them, and a witness must hold at the generic points ten times farther
                    # out too, where a saturated left side is no longer matched by a shift
                    # (`tanh(x + d)` near -1 at d = -45 is no `tanh(x + log(0))`)
                    generic = [_gen_env(set(nvars), k) for k in range(len(GEN))]
                    farther = [{n: F(float(v) * 10) for n, v in env.items()} for env in generic]
                    found = _fit_multi_mp(tl, tr, generic + farther, _cl_env(cl_env), rnames,
                                          strict=True)
                    if found is not None:
                        ws, fit_env = found[0], list(found[1])
            else:
                ws = fit_witness_multi(tl, tr, set(nvars), cl_env, rnames, fit_env)
            if ws is None:
                # ELIGIBILITY IS DECIDED APART FROM THE SEARCH, PER MODE: a constant at
                # which the left side is finite on a set of positive measure, in the mode's
                # values, is owed a witness there, and a search that found none refuses the rule
                # in that mode with uncertainty -- never "owes nothing" (`tanh(x + log(C))` at
                # C = 0 is -1 everywhere, a value no `tanh(x + D)` gives), never a proved
                # impossibility.
                owes = _eligible(tl, lhs, spelling, nvars, builders, key)
                if not (owes['f64'] or owes['reals']):
                    skipped_cl.append(key)
                    continue
                for mode in unwitnessed:
                    if owes[mode]:
                        unwitnessed[mode].append(key)
                if owes['f64'] and owes['reals'] and all(c in core for c in key):
                    return no_witness(f'cl={key} (LHS finite there, no witness found)')
                continue
            if len(rnames) == 1:
                witness[key] = {rnames[0]: mp_polish(tl, tr, nvars, builders, ws[0],
                                                     fit_env[0] if fit_env else None,
                                                     rnames[0])}
            else:
                witness[key] = mp_polish_multi(tl, tr, nvars, builders,
                                               dict(zip(rnames, ws)), fit_env)
            witness_dps[key] = _LOCAL.polish_dps
            witness_f64[key] = dict(zip(rnames, ws))
            kept.append((builders, key))
        if not kept:
            return no_witness('no cl with a finite LHS/witness')
        if unwitnessed['f64'] and unwitnessed['reals']:
            # forall-c exists-d is not shown, in either mode, at a constant where the LHS is
            # finite. Reported for ALL such constants: one is a corner, a spread is a false rule.
            return no_witness(f'cl={sorted(set(unwitnessed["f64"] + unwitnessed["reals"]))} '
                              f'(LHS finite there, no witness found)', skipped_cl=skipped_cl)
        cl_battery = kept

    # battery sweep (cap the slot-product deterministically)
    combos = [{}]
    for n in names:
        nxt = []
        for c in combos:
            for builder, tag in battery_for(nvars[n]):
                e = dict(c)
                e[n] = (builder, tag)
                nxt.append(e)
        combos = nxt
        if len(combos) > BATTERY_CAP:
            # the cap is the FULL two-slot product, so every <=2-slot rule is judged
            # exhaustively and a >=3-slot sample is drawn from the COMPLETE two-slot base
            rng = np.random.default_rng(11)
            combos = [combos[i]
                      for i in rng.choice(len(combos), BATTERY_CAP, replace=False)]

    a_kills, atom_kills, ext_events, perm_kills = [], [], [], []
    ext_keys = set()
    # The REALISATION axis, recorded with no gate (`dep_bad`), and ENGINE-MISALIGN's
    # structural divergence where the contract agrees (`dep_div`).
    dep_bad, dep_div, dep_seen, dep_out_of_range = [], [], [False], [0]
    # strict's second reading's refusals and the points it could not read (`kind_holds`), and
    # the sides that have a value wherever their variables do (`_always_valued`)
    dep_kind_bad, dep_kind_unread = [], []
    always_valued = (_always_valued(lhs), _always_valued(rhs))
    dep_kinds = set()
    resolved_pts = attempted_pts = 0
    float_read = [0]       # battery points only permissive's float-resolution reading decided
    q_names = [n for n in names if nvars[n] == '?']

    def isolated_f64(env):
        """Does float64's extension at `env` (the left side NaN, the right side a value) lie on a
        lower-dimensional cell, a null set (measure in float64 is taken on the interval layer's real
        cells)? It does where, along some `?` slot, the neighbouring doubles on both sides are no
        extension: `x/x -> 1` at 0, where 5e-324/5e-324 is 1. A neighbour where an operation
        overflowed or underflowed is no float64 extension: there the true value stands (the range
        standard; `x^5/x^5` at 5e-324). Only a `?` slot guards a null set; a saturation plateau, a
        whole cell of doubles, is no null set."""
        for n in q_names:
            x = float(env[n])
            if not math.isfinite(x):
                continue
            for y in (math.nextafter(x, math.inf), math.nextafter(x, -math.inf)):
                e = dict(env)
                e[n] = F(y)
                in_range = [True]
                with np.errstate(all='ignore'):
                    dl, dr = d_eval(tl, e, in_range), d_eval(tr, e, in_range)
                if in_range[0] and np.isnan(dl) and not np.isnan(dr):
                    break
            else:
                return True
        return False

    # a zero's sign is guarded by a data slot or a left-side constant (`zero_sign_refusal`)
    zero_sign_guards = frozenset(q_names) | (frozenset() if has_cr else frozenset(lnames))
    # the division reading reads a point only where a side can divide by an exact zero
    # (`division_refuses`)
    divides = bool(DIVIDING_HEADS & (set(lhs) | set(rhs)))

    def isolated_by_a_refit(env, shown):
        """With a fitted target constant, does a left-side constant isolate an event at float64's
        point `env`: at each neighbouring double of it, the witness fitted there shows none
        (`shown(env)` False)?"""
        for n in lnames:
            x = float(env[n])
            if not math.isfinite(x):
                continue
            for y in (math.nextafter(x, math.inf), math.nextafter(x, -math.inf)):
                cl = {k: float(env[k]) for k in lnames}
                cl[n] = y
                try:
                    if len(rnames) == 1:
                        w = fit_witness(tl, tr, set(nvars), cl, None, rnames[0])
                        ws = None if w is None else {rnames[0]: w}
                    else:
                        found = fit_witness_multi(tl, tr, set(nvars), cl, rnames)
                        ws = None if found is None else dict(zip(rnames, found))
                except (ValueError, ArithmeticError):
                    ws = None
                if ws is None:
                    break                 # no witness read there: the point is not shown null
                e = dict(env)
                e.update({k: F(c) for k, c in cl.items()})
                e.update({k: F(w) for k, w in ws.items()})
                if shown(e):
                    break
            else:
                return True
        return False

    def zero_sign_at(env, answer=False):
        """Strict's reading of a zero's sign at float64's point `env` (`zero_sign_refusal`; with
        `answer`, a whole answer's in its context). With a fitted target constant, a left-side
        constant guards its point where, at each neighbouring double of it, the witness fitted
        there shows no such event: `log(C^x) -> D*x` at C = 1 has the witness 0, where `0*x` is
        -0 for x < 0 against the left side's +0, and at 1 +- 1 unit in the last place the
        witness is no zero."""
        event = zero_sign_refusal(tl, tr, env, zero_sign_guards, answer)
        if event is None or not has_cr:
            return event
        shown = lambda e: zero_sign_refusal(tl, tr, e, frozenset(), answer) == event  # noqa: E731
        return None if isolated_by_a_refit(env, shown) else event

    def pole_sign_at(env, at_null=False):
        """STRICT'S READING OF A POLE'S SIGN at float64's point `env` (`pole_sign`): do the two
        sides differ there only by the sign of an infinity at a pole that is isolated along a data
        slot or a left-side constant without a fitted target constant (`zero_sign_guards`), or at a
        slot's isolated value (`at_null`, its sort's null set)? There they agree: strict does not
        promise an infinity's sign at an isolated pole, as it does not promise a zero's
        (`-1/(x0 - 3) -> 1/(3 - x0)` is -inf against +inf at x0 = 3 alone), while on a region the
        sign stays (`1/(0*x0) -> -inf/x0`, +inf against -inf for x0 > 0)."""
        reading = pole_sign(tl, tr, env, zero_sign_guards)
        return reading is not None and (reading or at_null)

    def witness_band(env):
        """With a fitted target constant, do the reals' two values at the point `env()` builds agree
        within the witness's own precision (`witness_dps`, the polish's): the witness is known to
        that many digits, so a residue below them is no disagreement, and neither the precision
        ladder nor the reading at float resolution, which compare to the last place, can tell it
        from one (`sin(x + C) -> cos(D + x)` at x = -C: 0 against cos(D - C), a residue of D's
        last digits). Read at the witness's precision; a difference within its band (absolute
        below 1, relative above) agrees."""
        # the narrowest band of the witnesses (the point's own key is not known here): a band
        # never wider than its witness's precision
        digits = max((d for d in witness_dps.values() if d), default=None)
        if not digits:
            return False
        old = mp.dps
        try:
            mp.dps = max(BASE_DPS, digits - 10)
            try:
                a, b = c_eval(tl, env()), c_eval(tr, env())
            except Unresolved:
                return False
            if cls_mp(a)[0] != 'fin' or cls_mp(b)[0] != 'fin':
                return False
            return abs(a - b) <= mpf(10) ** (-(mp.dps - 20)) * max(1, abs(a), abs(b))
        except Exception:  # noqa: BLE001  (a point it cannot read is no agreement)
            return False
        finally:
            mp.dps = old

    limit_cache = {}
    # a slot that matches any subexpression guards no point: a rule with one gets no latitude
    limit_names = None if any(nvars[n] in ('_', '!') for n in names) else frozenset(q_names)

    def limit_at(env, left, right):
        """The input's limit at float64's point `env` (`limit_point`), in the data variables;
        none for a rule with a `_` or `!` slot, or within a whole answer the monitor reads
        (`limits_off`: the input is a rule's left side or the part one step rewrites). Cached."""
        if limit_names is None or getattr(_LOCAL, 'no_limits', False):
            return None
        key = tuple(sorted((k, float(v)) for k, v in env.items()))
        if key not in limit_cache:
            try:
                limit_cache[key] = limit_point(tl, tr, env, limit_names, left, right)
            except Exception:  # noqa: BLE001  (a point it cannot read is read as it stands)
                limit_cache[key] = None
        return limit_cache[key]

    run_cache = {}

    def run_at(env):
        """RULING 33 at float64's point `env` (`run_point`): is it a zero's point, every part float64
        rounds to an exact zero there in a run around an isolated zero of the reals? Cached."""
        key = tuple(sorted((k, float(v)) for k, v in env.items()))
        if key not in run_cache:
            try:
                run_cache[key] = run_point(tl, tr, env, zero_sign_guards)
            except Exception:  # noqa: BLE001  (a point it cannot place is no zero's point)
                run_cache[key] = None
        return run_cache[key]

    def deployed(tl_env, v, point, all_real, snapped, out, owed=False, isolated=False,
                 env_mp=None, fr=_UNASKED, at_doubles=True, enclosure_only=False, sampled=False):
        """The f64 lane at one point, on float64's own values: append `(kind, point)` to
        `out['bad']` / `out['div']`; an extension on a lower-dimensional cell is clause (b)'s, and
        is counted apart. The reals' reading `v` (and whether a snap read it) is asked at a range
        event, where the true value is accepted: where an operation of either side overflowed or
        underflowed and float64's sides differ, a true value the reals resolved decides; where their
        ladder resolved none, the true values read at the resolution of float64's agreement, or by
        its letter where one side alone left the range, decide (`range_reading`), and a point none
        of them reads stays unread (`out['unread']`; an `owed` point so left is recorded,
        `out['owed_unread']`). At a slot's `isolated` value (`battery_for`) a value is read as
        anywhere, while an extension is the sort's null set's and a zero's sign there is no event (a
        difference at an isolated point).

        Strict's second reading at a point where float64's sides differ in range asks the reals
        whether they agree at the doubles float64 reads (`kind_holds`): `v` where the precision
        ladder read the point there, else the reading at float resolution, `fr` where the caller
        read it there already (`_float_reading`), else read here at `env_mp()`, else, where that
        reads nothing, the precision ladder there. A battery point's own readings are at the atoms
        the doubles round (`at_doubles` False), and its `env_mp()` builds the doubles: at pi/2's
        double the reals give `pow(sin(x), inf)` the value 0, at pi/2 none. With `enclosure_only`
        the readings at float resolution are the enclosure's alone (a mint row past the judged ones
        at a range event, `mint_rows`)."""
        if not deployed_check:
            return

        def agrees():
            # the reals' reading of the two values at this point (`kind_holds`), at the doubles
            # float64 reads: `v` and `fr` where the caller read them there, else read here
            reading = _UNASKED
            if at_doubles:
                if v == 'eq' and not snapped:
                    return True
                if v in VALUED_DISAGREEMENTS:
                    return False
                reading = fr
            if reading is _UNASKED or (reading is None and enclosure_only):
                # a range-event row's enclosure, which read nothing: the full reading, asked only
                # where the range standard did not excuse the point
                if env_mp is None:
                    return None
                try:
                    reading = _float_reading(tl, tr, env_mp)
                except Exception:  # noqa: BLE001  (a point it cannot read stays unread)
                    reading = None
            if reading is None and (v is None or not at_doubles) and env_mp is not None and not any(
                    0 < abs(float(tl_env[n])) <= TINY_REALS for n in names if n in tl_env):
                # unread at float resolution (a residue no affordable reading pins, a value
                # cancelled to an exact zero): the precision ladder reads it where it never read
                # the point, never at a slot at or below `TINY_REALS`, where its decay test is
                # unreliable
                try:
                    v2, sn2 = _point_verdict(tl, tr, env_mp)
                except Exception:  # noqa: BLE001  (a point it cannot read stays unread)
                    v2, sn2 = None, False
                if v2 == 'eq' and not sn2:
                    return True
                if v2 in VALUED_DISAGREEMENTS:
                    return False
            if reading != 'agree' and has_cr and env_mp is not None and witness_band(env_mp):
                return True
            return None if reading is None else reading == 'agree'
        try:
            l_in, r_in = [True], [True]
            with np.errstate(all='ignore'):
                _dl, _dr = d_eval(tl, tl_env, l_in), d_eval(tr, tl_env, r_in)
            in_range = [l_in[0] and r_in[0]]
            out['seen'] = True
            out['finite_f64'] = out['finite_f64'] or bool(np.isfinite(_dl))
            _dcl, _dcr = cls_np(_dl), cls_np(_dr)
            dv = compare_deployed_realised(_dcl, _dcr)
            # A FULLY NUMERIC REWRITE IS BIT-EXACT: a ground rule's one point agrees
            # only where the two sides are the same double, a zero's sign included, and no range
            # standard applies there
            exact_point = ground and not has_cl
            if exact_point and dv == 'eq' and not _table.table_f64_same(float(_dl), float(_dr)):
                dv = 'REAL-CHANGE'
            if dv == 'eq' and not exact_point and divides and division_refuses(tl, tr, tl_env):
                # THE FLOAT64 PERMISSIVE INCLUDES READS A DIVISION BY AN EXACT ZERO AS NO VALUE, as
                # a division by zero has none however it is written. Float64's sides agree here
                # through such a division, and so read the left side has a value the right side does
                # not agree with: `exp(-inf/x0) -> 0^(1/x0)` at x0 = -1, +inf against 0^(-1), which
                # float64 reads as +inf and permissive as no value. Permissive's inclusion of
                # float64 refuses the rule (`division_refused`); strict's readings are untouched
                out['division'].append(point)
            if dv != 'eq' and not exact_point and any(
                    x == 0 and math.copysign(1.0, float(x)) < 0 for x in tl_env.values()):
                # A DIFFERENCE THAT TURNS ON AN INPUT ZERO'S SIGN ALONE: with every -0 of the point
                # read as +0 the two sides agree. Float64's readings with the two zeros one
                # value (its agreement and strict's second reading, which permissive includes)
                # agree here; strict reads the sign where it changes a value on a region
                # (`zero_sign_at`): `tanh(-log(x0)) -> tanh(log(1/x0))` is 1 against NaN
                # at the row x0 = -0 (1/-0 is -inf) and 1 against 1 at +0, refused in strict where a
                # `!` slot can bind a -0 on a region, held in permissive
                pos = {k: (F(0.0) if x == 0 else x) for k, x in tl_env.items()}
                with np.errstate(all='ignore'):
                    _pl, _pr = d_eval(tl, pos), d_eval(tr, pos)
                if compare_deployed_realised(cls_np(_pl), cls_np(_pr)) == 'eq':
                    out['read'] += 1
                    out['kinds'].add('ZERO-SIGN')
                    if not isolated and run_at(tl_env) is None:
                        event = zero_sign_at(tl_env)
                        if event is not None:
                            out['zero_sign'].append((event, point))
                        if zero_sign_at(tl_env, answer=True) is not None:
                            out['zero_sign_answer'].append(point)
                    return
            if dv != 'eq' and not exact_point and in_range[0]:
                limit = None if isolated else limit_at(tl_env, float(_dl), float(_dr))
                if limit is not None:
                    # THE INPUT'S REAL LIMIT DECIDES where the reals give it no value
                    # (`limit_point`): `1/(x0 - 3) + 1/(3 - x0) -> 0` holds at x0 = 3,
                    # `atan(-1/(x0 - 3)^2) -> atan(1/((x0 - 3)*(3 - x0)))` does not (-pi/2 against
                    # pi/2, the limit -pi/2). Float64's agreement alone keeps the latitude at a
                    # double where the reals give the input no value, not on the rest of a run.
                    where, verdict = limit
                    out['read'] += 1
                    if verdict == 'admit':
                        out['kinds'].add('LIMIT')
                        if where == 'run':
                            out['bad'].append((dv, point))
                        return
                    # a refusal, or a point whose case the judge cannot certify (fail closed:
                    # R agrees with float64's L there, which it does not)
                    out['bad'].append((dv, point))
                    out['kinds'].add('LIMIT-REFUSED' if verdict == 'refuse' else 'LIMIT-UNPLACED')
                    out['kind_bad'].append((dv, point))
                    return
                try:
                    pole = pole_sign_at(tl_env, isolated)
                except Exception:  # noqa: BLE001  (a point it cannot read is read as it stands)
                    pole = False
                if pole:
                    # AN INFINITY'S SIGN AT AN ISOLATED POLE IS NOT PROMISED: the two sides differ
                    # there only by the sign of a zero an operation reads as a pole, and agree, as
                    # two zeros of opposite sign do (by float64's agreement and by the reading where
                    # the reals give a side no value alike)
                    out['kinds'].add('POLE-SIGN')
                    out['read'] += 1
                    return
                run = None if isolated else run_at(tl_env)
                if run is not None and pole_sign_at(tl_env, True):
                    # A RUN OF DOUBLES AROUND AN ISOLATED ZERO OF THE REALS IS THAT ZERO'S POINT
                    # float64 rounds the part to an exact zero on every double of it,
                    # and an infinity's sign is open on the whole run, `1/(-sin(x0) - 1) ->
                    # -1/(sin(x0) + 1)` on about 10^8 doubles around -pi/2
                    out['kinds'].add('POLE-SIGN')
                    out['read'] += 1
                    return
            if not exact_point and dv != 'eq' and answer_left_range(_dl, _dr, l_in[0], r_in[0]) \
                    and answer_misread(tr, _dr, tl_env):
                # AN ANSWER'S OWN RANGE EVENT EXCUSES NOTHING. Where only
                # the answer over- or underflows (to +-inf, to 0, or to NaN) and its double then
                # differs from its true value here, strict refuses: `exp(-0.1*x0)
                # -> rootn(exp(x0), -10)` is +inf at x0 = -800 (the true value 5.5e34),
                # `2*sin(x0)*cos(x0) -> sin(2*x0)` NaN at the largest double. The input's range
                # events keep their excuse (the range standard below), and so does an answer whose
                # 0 is its true value (`floor(erfc(cosh(x0)))` at 6, where only the input's
                # float64 is wrong). Strict's alone (`answer_range_refused`), as a zero's sign is:
                # float64's readings with the two zeros one value, which permissive includes, keep
                # the range standard's reading here
                out['read'] += 1
                out['kinds'].add('ANSWER-RANGE')
                out['answer_range'].append(point)
                return
            if not exact_point and not in_range[0] and not snapped and v == 'eq':
                # THE f64 STANDARD: an operation of either side overflowed or underflowed,
                # and the rewrite gives the true value -- an agreeing observation
                out['oor'] += 1
                out['read'] += 1
                return
            if not exact_point and not in_range[0] and dv != 'eq' and (v is None or snapped):
                # the ladder left the true values unread: read them at the resolution of
                # float64's agreement, or by its letter where one side alone left the range
                # (`range_reading`)
                try:
                    # a constant-free rule's point reads the same doubles in both lanes, so a
                    # reading at float resolution already taken there serves
                    held = range_reading(tl, tr, tl_env, first=fr if at_doubles and not (
                        has_cl or has_cr) else _UNASKED, enclosure_only=enclosure_only)
                except Exception:  # noqa: BLE001  (a point it cannot read stays unread)
                    held = None
                if held:
                    out['oor'] += 1
                    out['read'] += 1
                    return
                if held is None:
                    out['unread'] += 1
                    if owed:
                        out['owed_unread'].append(point)
                    return
            out['read'] += 1
            if dv != 'eq':
                out['kinds'].add(_f64_kind(dv, _dl, _dr))
                if dv == 'EXT' and (isolated or isolated_f64(tl_env)):
                    out['null'] += 1
                    return
                out['bad'].append((dv, point))
                # strict's second reading at this point (`kind_holds`)
                held = kind_holds(dv, lambda: reals_valued_at(tl, tr, tl_env, always_valued),
                                  agrees)
                if held and not exact_point and not isolated:
                    # a difference (b) admits as rounding, unless a side's value turns on a
                    # zero's sign there and the other's does not: strict's reading of a zero's
                    # sign, which refuses strict alone
                    event = zero_sign_at(tl_env)
                    if event is not None and run_at(tl_env) is None:
                        out['zero_sign'].append((event, point))
                elif not held and not exact_point and not isolated \
                        and zero_sign_at(tl_env, answer=True) is not None and run_at(tl_env) is None:
                    # a whole answer's reading of a zero's sign in its context, where float64's
                    # kinds differ too (`answer_zero_sign`)
                    out['zero_sign_answer'].append(point)
                if held is None and not sampled:
                    # a probe point (`sampled`, `read_probe`) the reals leave unread counts
                    # neither way: `log(exp(x0)*exp(-x0)) -> 0` at exp's rounding plateau
                    # edge x0 = -5.55e-17, where float64 gives -1.1e-16 and no affordable reading
                    # places the left side's exact 0 (the decay test is off at so small a slot)
                    out['kind_unread'].append(point)
                elif held is False:
                    out['kind_bad'].append((dv, point))
                if dv == 'INF-CHANGE' and math.isinf(float(_dl)) and math.isfinite(float(_dr)) \
                        and not exact_point and not isolated:
                    # AN INFINITY THE ANSWER LOSES AT A POLE OF THE REALS: the left side has no
                    # real value here and its limit is an infinity of one sign (or one the judge
                    # cannot certify), so float64's infinity is no rounding a further operation
                    # magnified: `1/sin(x0)^2 -> 1/sin(x0 + 2*pi)^2` at x0 = 0. A point with no
                    # limit keeps none (`1/sin(x0)` at 0)
                    try:
                        no_value = not always_valued[0] and _no_real_value(tl, tl_env)
                    except Exception:  # noqa: BLE001  (a point it cannot read is no such point)
                        no_value = False
                    if no_value:
                        try:
                            placed = _limit_place(tl, tr, tl_env, frozenset(q_names), float(_dr))
                            limit = None if placed is None else input_limit(tl, *placed[1:])
                        except Exception:  # noqa: BLE001  (a limit it cannot read is uncertified)
                            limit = None
                        if limit is None or (limit != 'none' and limit[0] == 'inf'):
                            out['pole_lost'].append(point)
            elif _dl == 0 and _dr == 0 and math.copysign(1.0, _dl) != math.copysign(1.0, _dr):
                out['kinds'].add('ZERO-SIGN')
                # float64's agreement reads the two zeros as one; strict reads their signs where they
                # differ on a region
                event = None if (exact_point or isolated) else zero_sign_at(tl_env)
                if event is not None and run_at(tl_env) is None:
                    out['zero_sign'].append((event, point))
            # ENGINE-MISALIGN keeps its gate: the contract agrees, every binding real, and
            # a few-ULP rounding is no divergence
            if compare_deployed_structural(_dcl, _dcr) != 'eq' and v in (None, 'eq') \
                    and all_real:
                out['div'].append((dv, point))
        except Exception:
            pass

    def lane():
        return {'a': [], 'atom': [], 'ext': [], 'perm': [], 'finite': False, 'known': 0,
                'resolved': 0, 'attempted': 0, 'fr': 0,
                'bad': [], 'div': [], 'seen': False, 'oor': 0, 'finite_f64': False,
                'kind_bad': [], 'kind_unread': [],
                'kinds': set(), 'null': 0, 'read': 0, 'unread': 0,
                'perm_unread': [], 'owed_unread': [], 'zero_sign': [], 'zero_sign_answer': [], 'pole_lost': [],
                'float_kills': [], 'answer_range': [], 'division': []}

    def valued_at(env):
        """Do the reals give both sides a value at the point `env()` builds? A side that has one
        wherever its variables do (`always_valued`) has one without a reading. True, False, or
        None where a side reads no answer."""
        out = []
        old = mp.dps
        try:
            mp.dps = BASE_DPS
            for tree, always in zip((tl, tr), always_valued):
                if always:
                    out.append(True)
                    continue
                try:
                    out.append(cls_mp(c_eval(tree, env()))[0] != 'nan')
                except Unresolved:
                    out.append(None)
        finally:
            mp.dps = old
        if False in out:
            return False
        return None if None in out else True

    def unread_at_float_resolution(acc, v, point, where, env, count, enclosure_only=False):
        """A point the reals' ladder left unread (`v` None, precision run out): permissive's
        float-resolution reading needs no exact equality, and a rigorous bound or the precision the
        point demands may decide it (`_float_resolution`). A disagreement is permissive's
        counterexample, and, where the reals give both sides a value there (or that reads no
        answer), one of the reals that strict's second reading reads
        (`ceil(atan(atan(x))) -> ceil(erf(x))` at x = 100, 2 against 1, where no affordable rung
        reads erf(100) beside 1); an agreement, with `count`, a point permissive read. A ground
        rule's one point owes its value (no tolerance): no extension there. Returns the reading at
        float resolution (`_float_reading`, None where it read nothing; with `enclosure_only` the
        enclosure's alone), or `_UNASKED` where the precision ladder read the point (`v`)."""
        if v is not None:
            return _UNASKED
        reading = _float_reading(tl, tr, env, enclosure_only)
        agreed = None if reading is None else (
            reading == 'agree' or (reading == 'extends' and not (ground and not has_cl)))
        if agreed is False:
            acc['perm'].append(('REAL-CHANGE', point, where))
            if valued_at(env) is not False:
                acc['float_kills'].append(point)
        elif agreed and count:
            acc['fr'] += 1
        return reading

    def judge_point(acc, v, point, kind, real_valued, where):
        """File one resolved comparison: `kind` is 'real' (every binding a real number), 'atom'
        (a `_` slot at +-inf or NaN) or 'isolated' (a `!` or `$` slot at its isolated value,
        where an extension is the null set's and any other disagreement is read); `real_valued`
        says permissive's guarantee reaches the point; `where` is `(constant key, slot values)`,
        to move a slot from."""
        lhs_kind = _LOCAL.lhs_kind
        if kind == 'real' and lhs_kind is not None:
            acc['known'] += 1
            acc['finite'] = acc['finite'] or lhs_kind == 'fin'
        if v is None or v == 'eq':
            return
        if kind == 'isolated':
            if v == 'EXT':
                return
            kind = 'real' if real_valued else 'atom'
        if kind == 'atom':
            acc['atom'].append((v, point))
        elif v == 'EXT':
            acc['ext'].append((point, where))
        else:
            acc['a'].append((v, point))
            if real_valued:
                acc['perm'].append((v, point, where))

    owes_cache = {}

    def owes_at(key, builders):
        """Eligibility, per mode (`_eligible`): is a witness owed at this constant tuple? Without
        constants, always. Where nothing is owed, nothing is checked (a fitted constant never
        lands there: the f64 fit may still have found one at the constant's float,
        `log(|cos(c)|)` at fl(pi/2), but the exact pi/2 gives -inf)."""
        if not has_cl:
            return {'f64': True, 'reals': True}
        if key not in owes_cache:
            owes_cache[key] = _eligible(tl, lhs, spelling, nvars, builders, key)
            if collapse is not None:
                # a collapse's tuple is read in the lanes where its parts have finite values
                read = collapse_read.get(key, {'f64': False, 'reals': False})
                owes_cache[key] = {m: owes_cache[key][m] and read[m] for m in ('f64', 'reals')}
        return owes_cache[key]

    vacuous, owed_keys = [], set()
    zero_sign_events, zero_sign_answer, pole_lost, answer_range = [], [], [], []
    division = []           # the division reading's refusals of the float64 permissive includes
    # the float-resolution reading's counterexamples where the reals give both sides a value
    float_kills = []
    ext_where = []
    f64_owed, f64_null_keys = set(), set()
    f64_read = [0, 0]           # f64's battery points read, and left unread at a range event
    # THE OWED POINTS. The battery takes each slot's atoms because they are exceptional
    # (`battery_for`: zero, the units, the infinities and the rest of each sort's exact values),
    # and a ground rule has its one point: at every constant tuple of the battery's own values
    # (the generic and the special constants) where the mode owes a witness, the mode owes a
    # reading at each such point. One that its reading leaves unread refuses the rule in that
    # mode, with uncertainty, and is named in the verdict (`unread_owed`). The constants' span
    # and saturation magnitudes (`MAGNITUDE_CONSTS`), the grid, the diagonal, the mine's rows,
    # the jump preimages, the approaches to the singular points, the plateaus' edges and the slots'
    # magnitude ladder are sampled, and a constant-only rule's points keep the quota.
    owed_point = bool(names) or not has_cl
    unread_owed = {'strict': [], 'permissive': []}

    def merge(acc, key, builders):
        nonlocal resolved_pts, attempted_pts
        resolved_pts += acc['resolved']
        attempted_pts += acc['attempted']
        float_read[0] += acc['fr']
        owes = owes_at(key, builders)
        # f64 owes at a constant by ITS values (`pow(sin(c), inf)` at fl(pi/2) is pow(1.0, inf)
        # = 1 in float64, though undefined at the exact pi/2), whatever real owes there
        if owes['f64']:
            zero_sign_events.extend(acc['zero_sign'])
            zero_sign_answer.extend(acc['zero_sign_answer'])
            pole_lost.extend(acc['pole_lost'])
            answer_range.extend(acc['answer_range'])
            division.extend(acc['division'])
            dep_bad.extend(acc['bad'])
            dep_kind_bad.extend(acc['kind_bad'])
            dep_kind_unread.extend(acc['kind_unread'])
            dep_div.extend(acc['div'])
            dep_kinds.update(acc['kinds'])
            f64_owed.add(key)
            f64_read[0] += acc['read']
            f64_read[1] += acc['unread']
            unread_owed['strict'].extend(acc['owed_unread'])
            if acc['null']:
                f64_null_keys.add(key)
        dep_seen[0] = dep_seen[0] or acc['seen']
        dep_out_of_range[0] += acc['oor']
        if not owes['reals']:
            # nothing owed here: the resolved points count as coverage
            skipped_cl.append(key)
            vacuous.append(key)
            return
        owed_keys.add(key)
        unread_owed['permissive'].extend(acc['perm_unread'])
        a_kills.extend(acc['a'])
        atom_kills.extend(acc['atom'])
        perm_kills.extend(acc['perm'])
        float_kills.extend(acc['float_kills'])
        if acc['ext']:
            ext_events.extend(p for p, _ in acc['ext'])
            ext_where.extend(acc['ext'])
            ext_keys.add(key)

    for builders, key in cl_battery:
        cr_mp = witness.get(key, {}) if has_cr else {}
        cr_f64 = witness_f64.get(key, {}) if has_cr else {}
        acc = lane()
        owed_here = owed_point and not MAGNITUDE_CONSTS.intersection(key)
        for combo in combos:
            tags = {n: t for n, (b, t) in combo.items()}
            values = {n: b() for n, (b, t) in combo.items()}
            finite = {n: math.isfinite(float(x)) for n, x in values.items()}
            real_valued = all(finite.values())

            def env_mp(combo=combo, key=key, builders=builders):
                e = {n: b() for n, (b, t) in combo.items()}
                e.update({n: b() for n, b in builders.items()})  # exact at the CURRENT dps
                e.update(fitted(key))                             # re-rounded per rung
                return e

            v, snapped = _point_verdict(tl, tr, env_mp, owed=owed_here)
            point = {n: float(x) for n, x in values.items()}
            point.update(dict(zip(lnames, key)))
            point.update({n: float(w) for n, w in cr_mp.items()})
            fr = (unread_at_float_resolution(acc, v, point, (key, values), env_mp, count=True)
                  if real_valued else _UNASKED)
            if fr is None and owed_here:
                acc['perm_unread'].append(point)
            # a `!` or `$` slot at its isolated value (`battery_for`): its value is read, its
            # extension and its zero's sign are the sort's null set's
            kind = ('atom' if any(t == 'atom' for t in tags.values()) else
                    'isolated' if any(t == 'isolated' for t in tags.values()) else 'real')
            acc['attempted'] += 1
            if v is not None:
                acc['resolved'] += 1
            if ground and not has_cl and v == 'EXT':
                # a GROUND rule has one point, its whole domain: an extension there is no
                # null event, in permissive too (no tolerance: a fully numeric
                # expression takes its table value)
                acc['a'].append((v, point))
                acc['perm'].append((v, point, (key, values)))
            else:
                judge_point(acc, v, point, kind, real_valued, (key, values))
            ed = {n: F(float(x)) for n, x in values.items()}
            ed.update({n: F(c) for n, c in zip(lnames, key)})
            ed.update({n: F(w) for n, w in cr_f64.items()})   # each algebra its OWN constant
            def is_double(x):
                # an atom that is the double float64 reads: a dyadic rational, an infinity, NaN
                k, a, b = x.spec if isinstance(x, TV) else ('', '', '')
                return k in ('inf', 'nan') or (
                    k == 'q' and Fraction(int(a), int(b)) == Fraction(float(x)))

            if all(is_double(x) for x in values.values()):
                # the atoms are float64's doubles: the point's own readings are at them
                deployed(ed, v, point, kind == 'real', snapped, acc, owed=owed_here,
                         isolated=kind == 'isolated', env_mp=env_mp, fr=fr)
            else:
                def env_doubles(values=values, key=key, builders=builders):
                    # the slots at the doubles float64 reads, the constants as the battery's
                    e = {n: mpf(float(x)) if math.isfinite(float(x)) else x
                         for n, x in values.items()}
                    e.update({n: b() for n, b in builders.items()})
                    e.update(fitted(key))
                    return e
                deployed(ed, v, point, kind == 'real', snapped, acc, owed=owed_here,
                         isolated=kind == 'isolated', env_mp=env_doubles, at_doubles=False)
        merge(acc, key, builders)

    def magnitudes(acc, lanes, cr_f64):
        """THE SLOTS' MAGNITUDE LADDER (`F64_MAGNITUDES`), at the generic constants: along each
        lane, and on the diagonal where the rule has two slots or more, the slot at every
        magnitude of the ladder, from the smallest normal double to the largest, both signs. The
        reals read every rung: a slot's span is the real line, and a counterexample of the reals
        there refutes their reading, strict's second reading and permissive's own criterion alike.
        `min(10, log(x0)) -> log(x0)` is false past e^10 = 22,026, 10 against 11.5 at 1e5.

        - Past the grid's widest point (`GRID_REACH`, 1e4) they read a rung as they read the
          grid's points, by the precision ladder and, where it runs out, at float resolution.
        - At the rungs at and below `TINY_REALS` (1e-8), which probe the rounding near zero where
          the battery reads the exact zero and the grid and the rows read the reals down to
          1e-4, they read at float resolution alone (`_float_reading`: the rigorous point
          enclosure, else the table at the precision the point demands, twice), as the
          permissive mint reads them (`battery::permissive_magnitudes_mint`). The precision
          ladder's decay test is measured unreliable there for true identities: it reads
          `acos(cos(sin(x0))) -> abs(sin(x0))` apart at 1e-200 (105 decades of decay from 452
          to 904 digits, against a bar of 226). `tanh(1e10*abs(x0)) -> ceil(tanh(abs(x0)))` is
          false on 0 < |x0| < 1.9e-9, tanh(1e-6) against 1 at 1e-16.

        float64's sides are compared at every rung on the lanes: where they agree there is
        nothing more to read; where they disagree and no operation left the range, float64's
        agreement fails there, and strict's second reading asks the reals' agreement at the rung
        (`kind_holds`); where an operation overflowed or underflowed, the true value stands
        (`deployed`, `range_reading`), and a point nothing reads counts neither way."""
        for cfg, n in lanes + ([(None, None)] if len(names) >= 2 else []):
            for m in F64_MAGNITUDES:
                reals = m > GRID_REACH
                for x in (m, -m):
                    if n is None:
                        # THE DIAGONAL, as the grid's: every slot at the one magnitude
                        vals = {k: x for k in names}
                    else:
                        vals = {k: cfg for k in names}
                        vals[n] = x

                    def env_mp(vals=vals):
                        e = {k: mpf(y) for k, y in vals.items()}
                        e.update({k: b() for k, b in gbuilders.items()})
                        e.update(fitted(grid_key))
                        return e

                    point = dict(vals)
                    point.update(dict(zip(lnames, grid_key)))
                    where = (grid_key, {k: mpf(y) for k, y in vals.items()})
                    v, snapped = None, False
                    if reals:
                        v, snapped = _point_verdict(tl, tr, env_mp)
                        judge_point(acc, v, point, 'real', True, where)
                    fr = unread_at_float_resolution(acc, v, point, where, env_mp, count=False)
                    if n is None or not deployed_check:
                        continue
                    ed = {k: F(y) for k, y in vals.items()}
                    ed.update({k: F(c) for k, c in zip(lnames, grid_key)})
                    ed.update({k: F(w) for k, w in cr_f64.items()})
                    with np.errstate(all='ignore'):
                        dl, dr = d_eval(tl, ed), d_eval(tr, ed)
                    acc['seen'] = True
                    acc['finite_f64'] = acc['finite_f64'] or bool(np.isfinite(dl))
                    if compare_deployed_realised(cls_np(dl), cls_np(dr)) == 'eq' and \
                            not opposite_zeros(dl, dr):
                        continue
                    deployed(ed, v, point, True, snapped, acc, env_mp=env_mp, fr=fr)

    def mint_rows(acc, cr_f64):
        """THE MINT'S ROWS (`judge_rows`, the shipped artifacts' mine's), at the generic
        constants: the deployed sides at every row such a mine's mint reads, slot k reading column
        k (a slot past the columns the grid's 1.7). Every row where float64's sides disagree
        is read, each point once; a `$` slot's 0, its sort's isolated value, is read by the
        battery (`battery_for`).

        - The first `ROWS_JUDGED` such points are judged as grid points: in the reals by the
          precision ladder and, where it runs out, at float resolution, and in float64.
        - Every other such point where float64 stays in range is read in the reals at float
          resolution (`_float_reading`: the rigorous point enclosure, else the table at the
          precision the point demands, twice) and in float64, where strict's second reading asks
          the same reading's agreement (`kind_holds`). `acos(cos(atanh(x0))) ->
          abs(atanh(x0))` differs in float64 at 454 rows, nearly all by acos's rounding near 1,
          and is refuted at row 2611 (x0 = -0.9997006899413192, 1.88 against 4.40, in float64
          and in the reals), its 390th.
        - Past the first, a point where float64's two values are zeros of opposite sign (one
          value to float64's agreement) is read by float64's lane alone, which reads their signs.
        - Past the first, a point where an operation of either side overflowed or underflowed is
          read by the enclosure alone (`_float_reading`'s first step), in both lanes: there the
          true value stands, the range standard's reading, which the judged points, the
          magnitude ladder and the f64 bar's range probes read at full precision; at the rows the
          table's reading costs about 46 ms a point (measured on the strict length-4 file: 732 s
          for 15,760 points, against 129 s for the 115,516 in range) and found no counterexample
          there."""
        X = judge_rows()
        cols = {}
        for m in names:
            k = int(m[1:]) if m[1:].isdigit() else X.shape[1]
            cols[m] = X[:, k] if k < X.shape[1] else np.full(X.shape[0], 1.7)
        keep = np.ones(X.shape[0], dtype=bool)
        for m in names:
            if nvars[m] == '$':
                keep &= cols[m] != 0
        env = {m: cols[m] for m in names}
        env.update({k: np.full(X.shape[0], c) for k, c in zip(lnames, grid_key)})
        env.update({k: np.full(X.shape[0], float(w)) for k, w in cr_f64.items()})
        sides, ranges = [], []
        for tree in (tl, tr):
            expr, enames, extra = _compiled(tree)
            try:
                if not enames:
                    y, ok = expr.eval_f64([])
                    sides.append(np.full(X.shape[0], y))
                    ranges.append(np.full(X.shape[0], bool(ok)))
                    continue
                y, ok = expr.eval_f64_rows(
                    [np.full(X.shape[0], float(extra[n])).tolist() if n in extra
                     else np.asarray(env[n], dtype=float).tolist() for n in enames])
                sides.append(np.array(y))
                ranges.append(np.array(ok, dtype=bool))
            except (ValueError, KeyError):
                return
        dl, dr = sides
        in_range = ranges[0] & ranges[1]
        # zeros of opposite sign are equal to numpy and one value to float64's agreement: strict
        # reads their signs
        opposite = (dl == 0) & (dr == 0) & (np.signbit(dl) != np.signbit(dr))
        differ = keep & (~((dl == dr) | (np.isnan(dl) & np.isnan(dr))) | opposite)
        judged, seen = 0, set()
        for r in np.flatnonzero(differ):
            if _table.table_f64_agree(float(dl[r]), float(dr[r])) == 'eq' and not opposite[r]:
                continue
            vals = {m: float(cols[m][r]) for m in names}
            key = tuple(vals.values())
            if key in seen:
                continue
            seen.add(key)

            def env_mp(vals=vals):
                # each double read exactly, as the grid reads its points (an mpf, which the
                # saturation rule reads too)
                e = {m: mpf(x) for m, x in vals.items()}
                e.update({k: b() for k, b in gbuilders.items()})
                e.update(fitted(grid_key))
                return e

            point = dict(vals)
            point.update(dict(zip(lnames, grid_key)))
            where = (grid_key, {m: mpf(x) for m, x in vals.items()})
            ed = {m: F(x) for m, x in vals.items()}
            ed.update({k: F(c) for k, c in zip(lnames, grid_key)})
            ed.update({k: F(w) for k, w in cr_f64.items()})
            if judged < ROWS_JUDGED:
                judged += 1
                v, snapped = _point_verdict(tl, tr, env_mp)
                judge_point(acc, v, point, 'real', True, where)
                fr = unread_at_float_resolution(acc, v, point, where, env_mp, count=False)
                deployed(ed, v, point, True, snapped, acc, env_mp=env_mp, fr=fr)
                continue
            if _table.table_f64_agree(float(dl[r]), float(dr[r])) == 'eq':
                # zeros of opposite sign, one value to float64's agreement: float64's lane reads
                # their signs
                deployed(ed, None, point, True, False, acc, env_mp=env_mp)
                continue
            enclosed = not in_range[r]
            fr = unread_at_float_resolution(acc, None, point, where, env_mp, count=False,
                                            enclosure_only=enclosed)
            deployed(ed, None, point, True, False, acc, env_mp=env_mp, fr=fr,
                     enclosure_only=enclosed)

    def preimages(acc, lanes, cr_f64):
        """THE JUMP PREIMAGES (`_jump_probes`), at the generic constants: along each lane, where
        a jump head's argument crosses a level between two grid points, the preimage is solved
        at `_PREIMAGE_DPS` and judged with every subtree equal to the solved argument replaced
        by its exact value there (the level; for a switch, the other argument), so each head
        over it reads its value at the level. A point where a side, so substituted, is not
        continuous across the preimage (a jump the substitution does not decide) is skipped.
        f64 reads the doubles nearest the preimage."""
        probes = list(dict.fromkeys(_jump_probes(tl) + _jump_probes(tr)))
        if not probes:
            return
        count = 0
        xs = sorted(GRID)
        old_dps = mp.dps
        try:
            for cfg, n in lanes:
                for kind, chain, other in probes:
                    if count >= MAX_PREIMAGES:
                        return
                    if ('slot', n) not in _subtree_set(chain) | _subtree_set(other):
                        continue

                    def ed_at(x, cfg=cfg, n=n):
                        e = {m: F(cfg) for m in names}
                        e[n] = F(x)
                        e.update({k: F(c) for k, c in zip(lnames, grid_key)})
                        e.update({k: F(w) for k, w in cr_f64.items()})
                        return e

                    def sampled(x, chain=chain, other=other):
                        try:
                            with np.errstate(all='ignore'):
                                u = float(d_eval(chain, ed_at(x)))
                                return u - float(d_eval(other, ed_at(x))) if other else u
                        except Exception:
                            return math.nan

                    us = [sampled(x) for x in xs]
                    tried = 0
                    # nearest the origin first, where the battery's magnitudes are; a bounded
                    # number of tries per lane and level set, judged or skipped
                    for i in sorted(range(len(xs) - 1),
                                    key=lambda i: min(abs(xs[i]), abs(xs[i + 1]))):
                        for q in _levels(kind, us[i], us[i + 1]):
                            if count >= MAX_PREIMAGES or tried >= MAX_PREIMAGES // 4:
                                break
                            tried += 1
                            if judge_preimage(acc, cfg, n, kind, chain, other, q,
                                              xs[i], xs[i + 1], ed_at):
                                count += 1
        finally:
            mp.dps = old_dps

    def judge_preimage(acc, cfg, n, kind, chain, other, q, a, b, ed_at):
        mp.dps = _PREIMAGE_DPS
        builders = {k: bb() for k, bb in gbuilders.items()}

        def env_at(x):
            e = {m: mpf(cfg) for m in names}
            e[n] = x
            e.update(builders)
            e.update(fitted(grid_key))
            return e

        def f(x):
            e = env_at(x)
            u = c_eval(chain, e)
            return u - (c_eval(other, e) if other else mpf(q))

        try:
            found = _solve_preimage(f, mpf(a), mpf(b))
            if found is None:
                return False
            x, d = found
            value = other_tree = None
            if kind == 'switch':
                value, other_tree = chain, other
            else:
                value, other_tree = ('lit', Fraction(q)), chain
            sides = (_substituted(tl, other_tree, value), _substituted(tr, other_tree, value))
            for side in sides:
                r1, r2 = cls_mp(c_eval(side, env_at(x - d))), cls_mp(c_eval(side, env_at(x + d)))
                if r1[0] != r2[0] or (r1[0] == 'inf' and r1[1] != r2[1]):
                    return False
                if r1[0] == 'fin' and abs(r1[1] - r2[1]) > \
                        mpf(10) ** (-(mp.dps // 4)) * max(1, abs(r1[1])):
                    return False
        except (Unresolved, ZeroDivisionError, ValueError):
            return False
        finally:
            mp.dps = BASE_DPS

        def env_mp(x=x):
            if mp.dps > _PREIMAGE_DPS - 30:
                raise Unresolved()
            e = {m: mpf(cfg) for m in names}
            e[n] = +x
            e.update({k: bb() for k, bb in gbuilders.items()})
            e.update(fitted(grid_key))
            return e

        v, snapped = _point_verdict(sides[0], sides[1], env_mp)
        point = {m: cfg for m in names}
        point[n] = float(x)
        point.update(dict(zip(lnames, grid_key)))
        values = {m: mpf(cfg) for m in names}
        values[n] = x
        judge_point(acc, v, point, 'real', True, (grid_key, values, sides))
        # f64: the doubles nearest the preimage, where float64 may land on the level itself
        xf = float(x)
        for dv in [xf] + [y for k in range(1, 9)
                          for y in (_ulps(xf, k), _ulps(xf, -k))]:
            ed = ed_at(dv)
            try:
                with np.errstate(all='ignore'):
                    dl, dr = d_eval(tl, ed), d_eval(tr, ed)
            except Exception:
                continue
            if compare_deployed_realised(cls_np(dl), cls_np(dr)) == 'eq' and \
                    not opposite_zeros(dl, dr):
                continue
            exact = dict(values)
            exact[n] = mpf(dv)

            def env_dv(exact=exact):
                return {**{m: +y for m, y in exact.items()},
                        **{k: bb() for k, bb in gbuilders.items()}, **fitted(grid_key)}
            # never the precision ladder's decay test at a slot at or below `TINY_REALS`, where
            # it is unreliable
            v2, sn2 = (None, False) if any(0 < abs(float(y)) <= TINY_REALS
                                          for y in exact.values()) else \
                _point_verdict(tl, tr, env_dv)
            unread = acc['unread']
            deployed(ed, v2, dict(point, **{n: dv}), True, sn2, acc, env_mp=env_dv)
            if acc['unread'] == unread:
                break
        return True

    def poles(acc, lanes, cr_f64):
        """THE POLES (`_pole_probes`), at the generic constants: along each lane, where a
        divisor crosses zero between two grid points, the zero is solved at `_PREIMAGE_DPS` and
        float64 is read at the doubles nearest it. Float64 gives an isolated pole an infinity,
        and that infinity is a value at x0 = 3.5 in `1/(x0 - 3.5)`, which no battery point or grid
        point holds: a change of kind there is read, while its sign is not promised
        (`pole_sign_at`: `-1/(x0 - 3.5) -> 1/(3.5 - x0)`, -inf against +inf there alone, holds).
        Where float64 never lands on the zero, there is no pole in its values, and nothing to
        read. The reals give a division by zero no value, so the pole is float64's alone."""
        probes = list(dict.fromkeys(_pole_probes(tl) + _pole_probes(tr)))
        if not probes:
            return
        count = 0
        xs = sorted(GRID)
        old_dps = mp.dps
        try:
            for cfg, n in lanes:
                for chain in probes:
                    if count >= MAX_PREIMAGES:
                        return
                    if ('slot', n) not in _subtree_set(chain):
                        continue

                    def ed_at(x, cfg=cfg, n=n):
                        e = {m: F(cfg) for m in names}
                        e[n] = F(x)
                        e.update({k: F(c) for k, c in zip(lnames, grid_key)})
                        e.update({k: F(w) for k, w in cr_f64.items()})
                        return e

                    def sampled(x, chain=chain):
                        try:
                            with np.errstate(all='ignore'):
                                return float(d_eval(chain, ed_at(x)))
                        except Exception:
                            return math.nan

                    us = [sampled(x) for x in xs]
                    tried = 0
                    for i in sorted(range(len(xs) - 1),
                                    key=lambda i: min(abs(xs[i]), abs(xs[i + 1]))):
                        if count >= MAX_PREIMAGES or tried >= MAX_PREIMAGES // 4:
                            break
                        if not _levels('zero', us[i], us[i + 1]):
                            continue
                        tried += 1
                        mp.dps = _PREIMAGE_DPS
                        try:
                            builders = {k: bb() for k, bb in gbuilders.items()}

                            def f(x, cfg=cfg, n=n, builders=builders, chain=chain):
                                e = {m: mpf(cfg) for m in names}
                                e[n] = x
                                e.update(builders)
                                e.update(fitted(grid_key))
                                return c_eval(chain, e)
                            found = _solve_preimage(f, mpf(xs[i]), mpf(xs[i + 1]))
                        except (Unresolved, ZeroDivisionError, ValueError):
                            found = None
                        finally:
                            mp.dps = BASE_DPS
                        if found is None:
                            continue
                        count += 1
                        xf = float(found[0])
                        for dv in [xf] + [y for k in range(1, 9)
                                          for y in (_ulps(xf, k), _ulps(xf, -k))]:
                            ed = ed_at(dv)
                            try:
                                with np.errstate(all='ignore'):
                                    dl, dr = d_eval(tl, ed), d_eval(tr, ed)
                            except Exception:
                                continue
                            if compare_deployed_realised(cls_np(dl), cls_np(dr)) == 'eq' and \
                                    not opposite_zeros(dl, dr):
                                continue
                            exact = {m: mpf(cfg) for m in names}
                            exact[n] = mpf(dv)

                            def env_dv(exact=exact):
                                return {**{m: +y for m, y in exact.items()},
                                        **{k: bb() for k, bb in gbuilders.items()},
                                        **fitted(grid_key)}
                            # never the precision ladder's decay test at a slot at or below
                            # `TINY_REALS`, where it is unreliable: the doubles beside a divisor's
                            # zero at 0 are subnormal (`(cosh(x) - 1)/sinh(x) -> tanh(x/2)` read
                            # apart at -1e-323 by it, -5e-324 in both readings)
                            v2, sn2 = (None, False) if any(0 < abs(float(y)) <= TINY_REALS
                                                          for y in exact.values()) else \
                                _point_verdict(tl, tr, env_dv)
                            point = {m: cfg for m in names}
                            point[n] = dv
                            point.update(dict(zip(lnames, grid_key)))
                            deployed(ed, v2, point, True, sn2, acc, env_mp=env_dv)
        finally:
            mp.dps = old_dps

    def read_probe(acc, vals, cr_f64, every):
        """One probe point `vals` (each slot bound to a double), at the generic constants: with
        `every`, or where float64's two sides disagree there (by float64's agreement, or zeros of
        opposite sign), judged as a grid point, in the reals (by the precision ladder and, where it
        runs out, at float resolution; at float resolution alone where a slot lies at or below
        `TINY_REALS` in magnitude) and in float64. A sampled point: unread, it counts neither
        way."""
        ed = {m: F(x) for m, x in vals.items()}
        ed.update({k: F(c) for k, c in zip(lnames, grid_key)})
        ed.update({k: F(w) for k, w in cr_f64.items()})
        if not every:
            try:
                with np.errstate(all='ignore'):
                    dl, dr = d_eval(tl, ed), d_eval(tr, ed)
            except Exception:  # noqa: BLE001  (a point float64 cannot read is no probe)
                return
            if compare_deployed_realised(cls_np(dl), cls_np(dr)) == 'eq' and \
                    not opposite_zeros(dl, dr):
                return

        def env_mp(vals=vals):
            # each probe double bound as the exact rational it is (`TV`), as the battery binds its
            # atoms: a probe can land where an argument's true value is a head's singular point
            # itself (the approach probes' crossing of acos's argument atanh(tanh(x0)) at x0 = 1,
            # exactly 1 in the reals), where a working-precision value of it straddles the
            # domain's edge and the ladder read acos(atanh(tanh(1))) as undefined
            e = {m: _tv_of_double(x) for m, x in vals.items()}
            e.update({k: b() for k, b in gbuilders.items()})
            e.update(fitted(grid_key))
            return e

        point = dict(vals)
        point.update(dict(zip(lnames, grid_key)))
        where = (grid_key, {m: mpf(x) for m, x in vals.items()})
        v, snapped = None, False
        if not any(0 < abs(x) <= TINY_REALS for x in vals.values()):
            v, snapped = _point_verdict(tl, tr, env_mp)
            judge_point(acc, v, point, 'real', True, where)
        fr = unread_at_float_resolution(acc, v, point, where, env_mp, count=False)
        deployed(ed, v, point, True, snapped, acc, env_mp=env_mp, fr=fr, sampled=True)

    def lane_function(chain, cfg, n, cr_f64):
        """`chain` in float64 along the lane of slot `n` (the others at `cfg`), at the generic
        constants."""
        def f(x):
            e = {m: F(cfg) for m in names}
            e[n] = F(x)
            e.update({k: F(c) for k, c in zip(lnames, grid_key)})
            e.update({k: F(w) for k, w in cr_f64.items()})
            with np.errstate(all='ignore'):
                return float(d_eval(chain, e))
        return f

    def crossings(f, level, xs, us):
        """The doubles where `f` (sampled `us` at the grid `xs`) crosses `level`, the crossing
        nearest the origin first: at most one, solved in float64 (`_float_preimage`)."""
        order = sorted(range(len(xs) - 1), key=lambda i: min(abs(xs[i]), abs(xs[i + 1])))
        for i in order:
            a, b = us[i] - level, us[i + 1] - level
            if a * b < 0:
                x = _float_preimage(f, float(xs[i]), float(xs[i + 1]), level)
                if x is not None:
                    return [x]
        return []

    def approaches(acc, lanes, cr_f64):
        """THE APPROACHES TO A HEAD'S SINGULAR POINT (`_approach_probes`), at the generic
        constants: along each lane, the argument at each of `APPROACH_OFFSETS` from each singular
        point it approaches (`_APPROACH_SIDES`), the slot at the double where it takes that value
        (the value itself for a bare slot, else the crossing of the grid nearest the origin,
        solved in float64, the double beside the point included), each judged as a grid point
        (`read_probe`), at most `MAX_APPROACHES`.
        `acos(cos(atanh(x0))) -> abs(atanh(x0))` is refuted at 1 - 1e-3, 2.48 against 3.80."""
        probes = list(dict.fromkeys(_approach_probes(tl) + _approach_probes(tr)))
        if not probes:
            return
        xs = sorted(float(g) for g in GRID)
        done = set()
        for cfg, n in lanes:
            for kind, chain in probes:
                if ('slot', n) not in _subtree_set(chain):
                    continue
                f = lane_function(chain, cfg, n, cr_f64)
                bare = chain == ('slot', n)
                us = None if bare else [f(x) for x in xs]
                for point, side in _APPROACH_SIDES[kind]:
                    for offset in APPROACH_OFFSETS:
                        if len(done) >= MAX_APPROACHES:
                            return
                        level = _approach_level(point, side, offset)
                        # a composite argument at the double beside the point too, where the
                        # crossing solves to it: `atanh(acosh(cosh(x0))) -> atanh(abs(x0))` is
                        # +inf against 18.71 at x0 = 1 - 2^-53, where abs(x0) is the double beside 1
                        found = [level] if bare else crossings(f, level, xs, us)
                        for x in found:
                            vals = {m: cfg for m in names}
                            vals[n] = x
                            key = tuple(vals.values())
                            if key in done or not math.isfinite(x):
                                continue
                            done.add(key)
                            read_probe(acc, vals, cr_f64, every=True)

    def plateaus(acc, lanes, cr_f64):
        """THE EDGES OF A HEAD'S ROUNDING PLATEAUS (`_plateau_probes`, `_plateau_edges`), at the
        generic constants: along each lane, the slot where the argument crosses each edge (the
        edge itself for a bare slot, else the crossing of the grid nearest the origin, solved in
        float64), and the doubles about it at `PLATEAU_OFFSETS`, each way; where float64's sides
        disagree there, the point is judged as a grid point (`read_probe`), at most
        `MAX_PLATEAU_EDGES` edges. `pow(erfc(x0), inf) -> pow(exp(x0), -inf)` is 1.0 against +inf
        at -8.6e-17, an eighth inside erfc's edge."""
        probes = list(dict.fromkeys(_plateau_probes(tl) + _plateau_probes(tr)))
        if not probes:
            return
        xs = sorted(float(g) for g in GRID)
        edges, done = 0, set()
        for cfg, n in lanes:
            for head, chain in probes:
                if ('slot', n) not in _subtree_set(chain):
                    continue
                f = lane_function(chain, cfg, n, cr_f64)
                bare = chain == ('slot', n)
                us = None if bare else [f(x) for x in xs]
                for edge in _plateau_edges(head):
                    if edges >= MAX_PLATEAU_EDGES:
                        return
                    found = [edge] if bare else crossings(f, edge, xs, us)
                    for x0 in found:
                        edges += 1
                        for offset in PLATEAU_OFFSETS:
                            for x in {x0 * (1 + offset), x0 * (1 - offset)}:
                                vals = {m: cfg for m in names}
                                vals[n] = x
                                key = tuple(vals.values())
                                if key in done or not math.isfinite(x):
                                    continue
                                done.add(key)
                                read_probe(acc, vals, cr_f64, every=False)

    # the GENERIC GRID: more points of clause (a) past the battery's magnitudes, and the
    # deployed lane where float64 parts from the reals (tanh saturates at 19.06, exp overflows
    # at 709.78 and underflows at -745.13); every slot real
    grid_key = gkey if has_cl else ()
    grid_ready = (not has_cl or any(k == grid_key for _, k in cl_battery)) and \
        (not has_cr or grid_key in witness)
    gbuilders = next((b for b, k in cl_battery if k == grid_key), {})
    grid_ext = False
    old = mp.dps
    mp.dps = BASE_DPS
    try:
        if names and grid_ready:
            cr_mp = witness.get(grid_key, {}) if has_cr else {}
            cr_f64 = witness_f64.get(grid_key, {}) if has_cr else {}
            acc = lane()
            lanes = [(cfg, n) for cfg in (1.7, -1.3) for n in names]
            for cfg, n in lanes + ([(None, None)] if len(names) >= 2 else []):
                for g in GRID:
                    if n is None:
                        # THE DIAGONAL: every slot bound to one value -- an instance family
                        # the engine reaches (`(a - b)/(b - a)` with a = b = log(x))
                        vals = {m: float(g) for m in names}
                    else:
                        vals = {m: cfg for m in names}
                        vals[n] = float(g)

                    def env_mp(vals=vals):
                        e = {m: mpf(x) for m, x in vals.items()}
                        e.update({k: b() for k, b in gbuilders.items()})
                        e.update(fitted(grid_key))
                        return e

                    v, snapped = _point_verdict(tl, tr, env_mp)
                    point = dict(vals)
                    point.update(dict(zip(lnames, grid_key)))
                    where = (grid_key, {m: mpf(x) for m, x in vals.items()})
                    judge_point(acc, v, point, 'real', True, where)
                    fr = unread_at_float_resolution(acc, v, point, where, env_mp, count=False)
                    if n is None:
                        # the diagonal is f64's in the coincidences, judged as their own rules
                        continue
                    ed = {m: F(x) for m, x in vals.items()}
                    ed.update({k: F(c) for k, c in zip(lnames, grid_key)})
                    ed.update({k: F(w) for k, w in cr_f64.items()})
                    deployed(ed, v, point, True, snapped, acc, env_mp=env_mp, fr=fr)
            grid_ext = bool(acc['ext'])
            if deployed_check:
                # -0, a value a slot matching any subexpression takes on a region (`ceil(x1)` on
                # (-1, 0)), where the battery's exact zero is +0: strict's reading of a zero's
                # sign there, the other slots at the lanes' values
                for cfg in (1.7, -1.3):
                    for n in names:
                        if nvars[n] not in '_!':
                            continue
                        vals = {m: cfg for m in names}
                        vals[n] = -0.0
                        ed = {m: F(x) for m, x in vals.items()}
                        ed.update({k: F(c) for k, c in zip(lnames, grid_key)})
                        ed.update({k: F(w) for k, w in cr_f64.items()})
                        try:
                            event = zero_sign_at(ed)
                        except (ValueError, KeyError):
                            event = None
                        if event is not None:
                            point = dict(vals)
                            point.update(dict(zip(lnames, grid_key)))
                            acc['zero_sign'].append((event, point))
            preimages(acc, lanes, cr_f64)
            if deployed_check:
                poles(acc, lanes, cr_f64)
            approaches(acc, lanes, cr_f64)
            if deployed_check:
                plateaus(acc, lanes, cr_f64)
            mint_rows(acc, cr_f64)
            magnitudes(acc, lanes, cr_f64)
            # the grid's points count toward nothing in coverage (that is the battery's)
            acc['resolved'] = acc['attempted'] = acc['read'] = acc['unread'] = acc['fr'] = 0
            merge(acc, grid_key, gbuilders)
    finally:
        mp.dps = old

    # CLAUSE (b): measure from certified cells, read in the table's values -- at the generic
    # constants (always, for a rule with variables) and at every owed constant where an
    # extension was seen. (Coincident `?` slots are judged as their own rules, below.)
    b_kill, undecided, width = None, [], 0.0
    if not ground:
        checks = []
        if (not has_cr or grid_key in witness) and (not has_cl or grid_key in owed_keys):
            checks.append(grid_key)
        checks += sorted(k for k in ext_keys if k != grid_key and (not has_cr or k in witness))
        for key in checks:
            rp = [witness[key][n] for n in rnames] if has_cr else []
            w = _extension_width(lhs, key, rhs, rp, spelling)
            if w is None:
                undecided.append(key)
            elif w > 0:
                width = max(width, w)
                b_kill = b_kill or {'cl': list(key), 'width': w}
            elif key == grid_key and grid_ext:
                # NO CERTIFIED CELL IS NO PROOF OF MEASURE ZERO: an enclosure too loose to
                # certify one (`(x - x)/(x - x)`, whose numerator encloses as [-w, w]) finds
                # none, while the grid, which a null event's isolated point does not land
                # on, reads the extension at its points. The check cannot decide: refused.
                undecided.append(('cells-vs-grid',) + tuple(key))

    # CLAUSE (b) IN f64: the same cells, each read in float64's values, where a
    # saturation plateau is a cell like any other (`0*atanh(tanh(x))` has no value past 19.06):
    # at the generic constants and wherever float64 extended on a null set. Undecided refuses
    # f64, which owes (b).
    f64_width, f64_undecided = 0.0, False
    if not ground and deployed_check:
        checks = [grid_key] if grid_key in f64_owed else []
        checks += sorted(k for k in f64_null_keys if k != grid_key)
        for key in checks:
            if has_cr and key not in witness_f64:
                continue
            rp = [witness_f64[key][n] for n in rnames] if has_cr else []
            w = _extension_width(lhs, key, rhs, rp, spelling, f64=True)
            if w is None:
                f64_undecided = True
            else:
                f64_width = max(f64_width, w)

    # THE GUARD: the measure-zero allowance of clause (b) holds only where
    # a slot guards it. An extension that depends on a slot other than `?` -- it disappears
    # when that slot moves to a generic value -- is an extension on positive measure in the
    # instance where the slot is bound to a subexpression constant at that value, and refuses
    # the rule.
    by_key = {k: b for b, k in cl_battery}
    open_slots = [n for n in names if nvars[n] != '?']

    def event_env(key, values):
        def env():
            e = {n: +x for n, x in values.items()}
            e.update({n: b() for n, b in by_key.get(key, gbuilders).items()})
            e.update(fitted(key))
            return e
        return env

    def depends_on_open_slot(key, values):
        for n in open_slots:
            for alt in (mpf(17) / 10, mpf(-13) / 10):
                moved = dict(values)
                moved[n] = alt
                v2, _ = _point_verdict(tl, tr, event_env(key, moved))
                if v2 != 'EXT':
                    return n
        return None

    b_unguarded, seen = [], set()
    for point, (key, values, *_) in ext_where:
        sig = repr(sorted(point.items()))
        if sig in seen or not open_slots:
            continue
        seen.add(sig)
        slot = depends_on_open_slot(key, values)
        if slot is not None:
            b_unguarded.append(dict(point, unguarded=slot))

    # permissive's reading: the reals' resolved points and the points its float-resolution
    # reading decided where the ladder ran out of precision (`_float_resolution`)
    read_pts = resolved_pts + float_read[0]
    perm_covered = read_pts > 0 and read_pts / max(1, attempted_pts) >= 0.25

    # PERMISSIVE IS JUDGED AT THE SORT ITS MATCHER BINDS: every
    # permissive slot matches any subexpression, so a disagreement at a real-valued binding is
    # one on positive measure in the instance where the slot is bound to a subexpression constant
    # at that value (`ceil(abs(cos(_0))) -> 1` at `_0 = asin(ceil(x0))`, 0 against 1 on (0, 1]),
    # and no measure-zero allowance holds without a match-time guard, which permissive has none
    # of. Float resolution excuses a disagreement only where the two real values round to doubles
    # at most REALISED_ULP apart: a pointwise reading, no measure, decided by a rigorous bound or
    # read at the precision the point demands (`_float_resolution`), never by readings that ran
    # out of precision.
    def float_close(env, trees=None):
        sl, sr = trees or (tl, tr)
        agreed = _float_resolution(sl, sr, env)
        if agreed is not None:
            return agreed
        # Past the table's reach (a value beyond the doubles' range, `exp(sinh(-50))` at
        # 10^(-1.1e21)): the range standard. Where an operation overflowed or underflowed,
        # the double nearest to the true value is float64's, 0 or an infinity.
        try:
            ed = {n: F(float(x.mpf() if hasattr(x, 'mpf') else x)) for n, x in env().items()}
            in_range = [True]
            with np.errstate(all='ignore'):
                sl, sr = trees or (tl, tr)
                dl, dr = d_eval(sl, ed, in_range), d_eval(sr, ed, in_range)
        except Exception:
            return False
        return not in_range[0] and compare_deployed_realised(cls_np(dl), cls_np(dr)) == 'eq'

    def excused(event):
        # a preimage's values are its substituted sides' (the heads at their level)
        _, _, (key, values, *trees) = event
        return float_close(event_env(key, values), trees[0] if trees else None)

    perm_left, seen_perm = [], set()
    for event in perm_kills:
        sig = repr(sorted(event[1].items()))
        if sig in seen_perm:
            continue
        seen_perm.add(sig)
        if not excused(event):
            perm_left.append(event)
            break
    # permissive's reading: a counterexample refuses it; a battery mostly unread at float
    # resolution, an owed point left unread, or a constant owed a witness in the reals
    # and none found, reaches no answer
    permissive = False if perm_left else (
        True if perm_covered and not unwitnessed['reals'] and not unread_owed['permissive']
        else None)

    # COINCIDENT `?` SLOTS: two `?` slots bound to one variable are an instance the engine
    # rewrites, on which a set that is null in the slots' joint space can have positive
    # measure (`(?0 - ?1)/(?1 - ?0) -> -1` is undefined everywhere at ?0 = ?1). Every way the
    # `?` slots can coincide is judged as its own rule; real and f64 owe it.
    # A RULE ALREADY REFUSED IN EVERY READING needs none of them: an instance the engine rewrites
    # can only refute a rule further, and this one is refused in the reals (a counterexample at
    # a point or a cell), in both of float64's readings and in permissive's own criterion. A
    # false rule falls at its counterexamples (`x*(y + z) -> y + z`, without its four
    # coincidences).
    refuted = (bool(a_kills or atom_kills or b_unguarded) or b_kill is not None) \
        and bool(dep_bad) and bool(dep_kind_bad) and bool(perm_left)
    correlated, correlated_f64 = None, None
    q_slots = [n for n in names if nvars[n] == '?']
    if coincide and len(q_slots) >= 2 and not refuted:
        if len(q_slots) > MAX_COINCIDENT_SLOTS:
            undecided.append(('coincidences',))
        else:
            for blocks in _set_partitions(q_slots):
                if all(len(b) == 1 for b in blocks):
                    continue
                rename = {n: b[0] for b in blocks for n in b}
                sub_r = _judge_contract(_renamed(lhs, rename), _renamed(rhs, rename),
                                        deployed_check, coincide=False)
                held = sub_r.get('verdict') in ('CERTIFIED', 'TOLERATED', 'ENGINE-MISALIGN')
                # the first coincidence not held, or a refuted one over one that reached no answer
                if not held and (correlated is None or (sub_r.get('verdict') == 'KILL'
                                                        and correlated['verdict'] != 'KILL')):
                    correlated = {'coincide': [b for b in blocks if len(b) > 1],
                                  'verdict': sub_r.get('verdict'),
                                  'clause': sub_r.get('clause'),
                                  'points': sub_r.get('points') or sub_r.get('cell')}
                # f64 owes the instance in its own values: held where float64 was read on it,
                # and strict reads the zero's sign there too
                if (deployed_check and sub_r.get('realised_one_zero') is not True
                        and correlated_f64 is None):
                    correlated_f64 = [b for b in blocks if len(b) > 1]
                if deployed_check and sub_r.get('zero_sign_refused'):
                    event = (sub_r.get('zero_sign') or [('opposite-zeros', {})])[0][0]
                    zero_sign_events.append(
                        (event, {'coincide': [b for b in blocks if len(b) > 1]}))
                if deployed_check and sub_r.get('zero_sign_answer'):
                    zero_sign_answer.append({'coincide': [b for b in blocks if len(b) > 1]})

    # f64 HOLDS by its own values, whatever the reals' verdict: no disagreement at a point read
    # (an extension on a lower-dimensional cell is clause (b)'s, `isolated_f64`, as the
    # constructors fill `x1/x1` with 1), and no cell of positive measure where float64 extends.
    # Like the reals' battery, float64's must have been read: a battery mostly left unread at
    # range events whose true value no rung resolved reaches no answer.
    f64_total = f64_read[0] + f64_read[1]
    f64_covered = f64_total == 0 or f64_read[0] >= 0.25 * f64_total

    def f64_reading(bad):
        """A float64 reading from the disagreements `bad` it counts: none, no cell of positive
        measure where float64 extends, and a battery read; every coincidence held in strict; the
        witnesses owed found and the owed points read."""
        held = (not bad and not f64_undecided and f64_width == 0) \
            if dep_seen[0] and f64_covered else None
        if bad or correlated_f64 is not None:
            held = False
        if unwitnessed['f64'] and held is not False:
            held = None        # owed a witness at a constant, and none found: no answer
        if unread_owed['strict'] and held is not False:
            held = None        # an owed point left unread: no answer (fail closed)
        return held

    # (a) float64's two sides agree within 8 units in the last place at every point read; (b)'s half
    # in float64: they agree in kind, both finite, at every point where the reals give both sides a
    # value, and as float64's agreement asks at every other (`kind_holds`). A fully numeric rule has
    # no (b): its one point is bit-exact (a ground rule has no tolerance).
    _float64_agrees = f64_reading(dep_bad)
    if ground and not has_cl:
        _kinds = _float64_agrees
    else:
        _kinds = f64_reading(dep_kind_bad)
        if dep_kind_unread and _kinds is True:
            _kinds = None      # a disagreement where the reals reached no answer

    # nothing owed at any constant (the left side finite nowhere the judge read it): the rule
    # holds vacuously (nothing is owed where the left side is not finite), which is no coverage
    # failure; the evidence policy refuses it
    vacuous_rule = has_cl and bool(vacuous) and not owed_keys
    covered = resolved_pts > 0 and resolved_pts / max(1, attempted_pts) >= 0.25

    # THE REALS' READING STRICT'S SECOND READING ASKS FOR (`strict_reading`): do they hold the
    # rule at every point where they give both sides a value? Their counterexamples there, from
    # the precision ladder or the reading at float resolution, refute it. An extension, a loss or
    # a cell of clause (b) leaves one side without a value, and float64 decides there by its
    # agreement and its own clause (b); each coincidence of `?` slots is judged as its own rule
    # (`correlated_f64`). No answer where a constant owed a witness in the reals has none, or
    # where the battery was mostly left unread.
    valued_kills = [k for k, _ in a_kills + atom_kills if k in VALUED_DISAGREEMENTS]
    reals_valued_holds = (False if valued_kills or float_kills else
                          None if unwitnessed['reals'] or not covered else True)

    base = {'measure': width, 'skipped_cl': skipped_cl, 'saturation_probed': saturation_probed,
            'realised_float64': _float64_agrees, 'realised_kinds': _kinds,
            'out_of_range': dep_out_of_range[0], 'permissive_own': permissive, 'resolved_points': resolved_pts,
            'f64_measure': None if f64_undecided else f64_width,
            'reals_valued_holds': reals_valued_holds}
    if collapse is not None:
        base['collapse'] = sorted(collapse)
    if unread_owed['strict'] or unread_owed['permissive']:
        base['unread_owed'] = ModeKeyed({m: pts[:3] for m, pts in unread_owed.items() if pts})
    if perm_left:
        base['permissive_points'] = [p for _, p, _ in perm_left[:3]]
    if correlated_f64 is not None:
        base['unrealised_coincidence'] = correlated_f64
    if dep_bad:
        base['unrealised'] = dep_bad[:3]
    if dep_kind_bad:
        # where strict's second reading refused (`kind_holds`): a change of kind, or a difference
        # the reals do not share
        base['kind_refused'] = dep_kind_bad[:3]
    if dep_kind_unread:
        # where float64's sides differ and the reals' reading of the point reached no answer
        base['kind_unread'] = dep_kind_unread[:3]
    if zero_sign_answer:
        # a whole answer's reading of a zero's sign in its context (`answer_zero_sign`), where
        # float64's kinds differ: the points
        base['zero_sign_answer'] = zero_sign_answer[:3]
    if pole_lost:
        # the points where the answer loses an infinity the left side has at a pole of the reals
        # (`answer_keeps_poles`)
        base['pole_lost'] = pole_lost[:3]
    if answer_range:
        # an answer's own range event, strict's alone: where only the answer left float64's range and
        # its double is not its true value (`answer_left_range`, `answer_misread`)
        base['answer_range'] = answer_range[:3]
        base['answer_range_refused'] = True
    if division:
        # the division reading: where float64 agrees through a division by an exact zero that
        # permissive reads as no value, and so read the left side has a value the right side does
        # not agree with: permissive's inclusion of float64 refuses the rule (`division_refuses`)
        base['division'] = division[:3]
        base['division_refused'] = True
    if zero_sign_events:
        # strict's reading of a zero's sign (`zero_sign_refusal`): where it refused, and why
        base['zero_sign'] = zero_sign_events[:3]
        base['zero_sign_refused'] = True
        base['zero_sign_kinds'] = sorted({event for event, _ in zero_sign_events})
    if dep_kinds:
        # what float64's disagreements are: ROUNDING (finite, one sign), SIGN (a zero against
        # a nonzero, or opposite signs), a class change (EXT, SHRINK, INF-CHANGE), and ZERO-SIGN
        # (the two zeros, which float64's agreement reads as one, of opposite signs)
        base['f64_kinds'] = sorted(dep_kinds)

    def verdict(name, **extra):
        return _settle(dict(base, verdict=name, **extra))

    # THE REALS' NAME FOR THE OUTCOME, a diagnostic beside the modes' readings above
    if unwitnessed['reals']:
        # forall-c exists-d is not shown in the reals at a constant where their left side is
        # finite: no answer in the reals, whatever the other constants showed
        return verdict('NO-WITNESS', detail=f'cl={sorted(unwitnessed["reals"])} (LHS finite '
                                            f'there, no witness found)')
    if a_kills:
        return verdict('KILL', clause='a-real-change', points=[p for _, p in a_kills[:3]],
                       kinds=sorted({k for k, _ in a_kills}))
    if atom_kills:
        return verdict('KILL', clause='a-nonfinite-binding',
                       points=[p for _, p in atom_kills[:3]],
                       kinds=sorted({k for k, _ in atom_kills}))
    if float_kills:
        # the two sides' real values apart beyond float resolution, where the ladder ran out of
        # precision: `ceil(atan(atan(x))) -> ceil(erf(x))` at x = 100, 2 against 1
        return verdict('KILL', clause='a-float-resolution', points=float_kills[:3],
                       kinds=['REAL-CHANGE'])
    if b_unguarded:
        return verdict('KILL', clause='b-unguarded', points=b_unguarded[:3], kinds=['EXT'])
    if b_kill is not None:
        return verdict('KILL', clause='b-positive-measure', cell=b_kill,
                       tolerated_events=len(ext_events))
    if correlated is not None and correlated['verdict'] == 'KILL':
        return verdict('KILL', clause='coincident-slots', coincidence=correlated)
    if correlated is not None and correlated['verdict'] != 'UNDECIDED-MEASURE':
        # a coincidence that reached no answer (its literals past the table's reach) is no
        # counterexample: the rule is unresolved there, never convicted
        return verdict('UNRESOLVED-COVERAGE', coincidence=correlated)
    if not covered:
        # "skip, never convict" must not become "skip everything, acquit": a rule whose
        # battery is almost entirely Unresolved has no evidence either way in the reals (e.g.
        # a 1e15-argument trig rule certifying from one resolved point), and permissive, which
        # reads the reals, reaches no answer. The bar is a FRACTION of attempted points: a
        # ground rule with its single point resolved has full coverage. f64 reads its own
        # values, whatever the reals resolved.
        return verdict('UNRESOLVED-COVERAGE', attempted_points=attempted_pts)
    if correlated is not None:
        undecided.append(('coincidence', str(correlated['coincide'])))
    if undecided:
        # clause (b) could not be decided: fail closed, counted
        return verdict('UNDECIDED-MEASURE', undecided=[list(k) for k in undecided[:3]])
    if dep_div:
        # contract certifies; deployed diverges: a genuine realisation split
        return verdict('ENGINE-MISALIGN', points=[p for _, p in dep_div[:3]],
                       kinds=sorted({k for k, _ in dep_div}))
    if ext_events:
        return verdict('TOLERATED', classes=['EXT'], events=[('EXT', p) for p in ext_events[:3]])
    if vacuous_rule:
        return verdict('CERTIFIED', vacuous=True)
    return verdict('CERTIFIED')


# ---------------------------------------------------------------- self-test
TOUCHSTONES = [
    # (lhs, rhs, expected verdict, why -- the mathematical reason)
    ('+ ?0 pow sin ?0 float("inf")', '?0', 'ENGINE-MISALIGN',
     'powsin under the limit rule: pow(1, inf) is undefined (its limits disagree), so at '
     'x = pi/2 the left side has no value in the reals, a null set; elsewhere |sin x| < 1 and '
     'the power is 0. Float64 rounds sin to 1.0 at the double nearest pi/2 and on the run of '
     'doubles within 1e-8 of it (the plateau probes), where pow(1, inf) is 1: a realisation '
     'split, held in strict by its second reading (the reals give both sides x there)'),
    ('rootn pow ?0 2 2', '?0', 'KILL',
     'sqrt(x^2)->x: real values differ on x<0 (clause a)'),
    ('atan tan asin _0', 'asin _0', 'KILL',
     'tan(pi/2) is undefined at _0 = +-1, and a `_` slot guards no null set: bound to '
     'floor(x) + 1 it is 1 on all of [0, 1), where the right side invents pi/2 (the guard)'),
    ('atan tan asin ?0', 'asin ?0', 'TOLERATED',
     'the same extension over data: a `?` slot binds a variable, so +-1 is a null set'),
    ('abs log cos ?0', 'log inv cos ?0', 'KILL',
     'at x = pi/2 the left side is +inf, a value, and the right side meets 1/0 and has none: '
     'an enclosing atan would show the difference, so no isolated infinity is excused'),
    ('/ - ?0 ?1 - ?1 ?0', '-1', 'UNDECIDED-MEASURE',
     'with ?0 = ?1 the left side is undefined everywhere and -1 is not: the coincidence is '
     'an instance, judged as its own rule, whose cells cannot see through x - x (refused)'),
    ('/ !0 !0', '1', 'KILL',
     'a `!` slot guards only its infinities: bound to floor(x) it is 0 on [0, 1), where 0/0 '
     'has no value and 1 does'),
    ('/ ?0 ?0', '1', 'TOLERATED',
     'x/x->1: undefined->defined at 0 only (clause b, null set)'),
    ('neg inv neg !0', 'inv !0', 'CERTIFIED',
     'one zero and 1/0 undefined (its two sides disagree): both sides undefined at 0, equal '
     'elsewhere; the `!` slot owes nothing at +-inf'),
    ('* 0 !0', '0', 'CERTIFIED',
     'absorption: exact at every real value; the `!` slot owes nothing at +-inf'),
    ('inv sin np.pi', 'float("inf")', 'KILL',
     'sin(pi) is exactly 0 and 1/0 is undefined (its two sides disagree): a ground rule has no '
     'tolerance'),
    ('pow inv rootn ?0 4 4', 'pow ?0 <constant>', 'KILL',
     'even-root extension on the negative half-line (clause b, a certified cell)'),
    ('rootn pow float("-inf") ?0 2', 'pow float("inf") ?0', 'KILL',
     'pow(-inf, data): undefined a.e. (clause b, positive measure)'),
    ('rootn rootn atanh !0 2 2', 'rootn atanh !0 4', 'CERTIFIED',
     'rootn(-inf, 4) = nan = sqrt(sqrt(-inf)): both spellings agree with the contract'),
    ('/ 0 * 2 ?0', '0', 'TOLERATED',
     '0/0 at x=0 is an undefined->defined null-set extension (the x/x->1 class)'),
    ('neg + (-1) _0', '- 1 _0', 'CERTIFIED',
     'algebraic identity, exact everywhere incl the cancellation point and +-inf (one zero)'),
    ('pow sin <constant> float("inf")', '0', 'CERTIFIED',
     'powsin in CONSTANT space under the limit rule: at c = pi/2 the left side is undefined '
     '(pow(1, inf), whose limits disagree) and owes nothing (a constant owes nothing where the '
     'left side has no finite value); everywhere else it is 0'),
    ('rootn pow _0 3 3', '_0', 'CERTIFIED',
     'cbrt(t^3) = t exactly on all of R incl negatives and +-inf (odd-root exactness)'),
    ('* 3 log rootn _0 3', 'log _0', 'CERTIFIED',
     '3*log(cbrt t) = log t for t>0; both undefined for t<0; -inf vs -inf equal at 0; '
     '3*inf = inf at +inf: no disagreement event anywhere -- exactly certified'),
    ('atanh tanh !0', '!0', 'ENGINE-MISALIGN',
     'BOTH halves, and they are independent. CONTRACT half: exactly true on ALL of R. '
     'DEPLOYED half: f64 tanh attains exactly 1.0 from 19.061547465398498, so the shipped '
     'engine returns inf where the rule says the argument. The rule is TRUE and NOT REALISED, '
     'which is precisely what ENGINE-MISALIGN names. The f64 standard leaves overflows and '
     'underflows out, and none occurs here: tanh saturates INSIDE the range.'),
    ('rootn exp ?0 2', 'exp / ?0 2', 'CERTIFIED',
     'the f64 standard: true on R, and f64 computes it wherever exp stays in range; past '
     'exp\'s overflow (709.78) and underflow (-745.13) the rule gives the true value, which '
     'the deployed lane accepts'),
    # -- regression guards --
    ('+ ?0 sin exp -100', '?0', 'KILL',
     'sin(e^-100) = 3.720076e-44, so at ?0 = 0 the LHS is 3.7e-44 against an RHS of 0: a '
     'fixed gap, which the decay test convicts'),
    ('rootn * - ?0 0.2 - ?0 0.8 2', 'rootn abs * - ?0 0.2 - ?0 0.8 2', 'KILL',
     'undefined on (0.2, 0.8), measure 0.6: a certified cell'),
    ('+ ?0 * pow exp neg pow - <constant> 2 2 float("inf") ?0', '?0', 'CERTIFIED',
     'at c = 2 the power is pow(1, inf), undefined (its limits disagree): the left side is '
     'undefined for every x there and owes nothing (a constant owes nothing where the left '
     'side has no finite value); at every other c it is x'),
    ('pow abs ?0 <constant>', 'pow abs ?0 <constant>', 'CERTIFIED',
     'identity: the polisher must not de-snap the exact-zero witness into 1e-62 and '
     'fabricate a pow(0,0)-crossing phantom'),
    ('sin * ?0 * 1e15 + 1 1e-20', 'sin * ?0 1e15', 'KILL',
     'the table reads sin(5e14 * (1 + 1e-20)) exactly: the sides differ by about 5e-6 at '
     '?0 = 1/2, a decided point'),
    ('- <constant> <constant>', '0', 'KILL',
     'two constants are two symbols, each free to take its own value: at (2.5, -1.5) the left '
     'side is 4'),
    ('* exp + ?0 <constant> <constant>', '* <constant> exp ?0', 'CERTIFIED',
     'for all c1, c2: d = c2 * e^c1 (independent constants)'),
    ('- _0 _0', '0', 'KILL',
     '`_` quantifies +-inf and undefined with no excuse: inf - inf and NaN - NaN have no '
     'value, and 0 does'),
    ('* 0 tanh _0', '* 0 _0', 'KILL',
     'at _0 = +inf the left side is 0 * 1 = 0 and the right side 0 * inf is undefined: a `_` '
     'slot is owed its value at +-inf'),
    ('tan asin ceil ?0', 'atanh ceil ?0', 'KILL',
     'for x in (0, 1], ceil x = 1 and tan(pi/2) is undefined while atanh(1) = +inf: an '
     'extension on a certified cell of positive measure (clause b)'),
    ('+ ?0 * 0 rootn - pow ?0 2 0.01 2', '?0', 'KILL',
     'undefined on (-0.1, 0.1), where the right side has a value: a certified cell, however '
     'small a fraction of any grid'),
    ('log -1', '0', 'KILL',
     'a ground rule has one point and no tolerance: the left side is undefined'),
    ('/ 1 0', 'float("inf")', 'KILL',
     '1/0 is undefined, its two sides disagree: +inf from the right, -inf from the left'),
    ('besselj 3 neg _0', 'besselj -3 _0', 'CERTIFIED',
     'J_3(-x) = -J_3(x) = J_-3(x) at every value: an integer order reads its parity and its '
     'reflection, in the contract and bit for bit in float64'),
    ('besselj 0.5 neg _0', 'besselj 0.5 _0', 'KILL',
     'a non-integer order is NaN on the whole negative half-line, where the right side is '
     'defined (clause b, positive measure)'),
]


def selftest(verbose=True):
    ok = True
    for lhs, rhs, want, why in TOUCHSTONES:
        r = judge_rule(lhs.split(), rhs.split())
        got = r['verdict']
        mark = 'ok ' if got == want else 'FAIL'
        if got != want:
            ok = False
        if verbose:
            print(f'  [{mark}] {lhs}  ->  {rhs}: {got} (want {want})')
            if got != want:
                print(f'         {r}')
                print(f'         reason: {why}')
    return ok
