"""The fast paths of `simplipy.operators` against the general path they bypass.

Each realization tests its operands' exact types first (the module docstring). The exact operations
(`add`, `sub`, `mul`, `div`, `neg`) evaluate numpy's ufunc on a float64 array beside another or a
fast scalar, and so do `abs`, `floor` and `ceil`, whose ufunc gives the kernel's bits; every other
kernel function hands a float64 array straight to its kernel; a pair of fast scalars (and a float
scalar of a unary function) takes the kernel's scalar entry. Everything else takes the GENERAL
PATH, which is the realization as 0.16.0 wrote it, kept as the decorated function's
``__wrapped__``: that is the reference here. Each test runs on two routes: a direct call of the
public function, and a call inside a compiled call's state (numpy ignoring every floating-point
error, the caller recorded) of what a compiled expression calls there: the compiled-call variant
where the realization has one, the public function otherwise.

For every corner input, the fast path and the general path give the same type, dtype, shape,
layout, raw 64-bit patterns and warnings, or raise the same exception type, with one rule: where
both operands of a binary operation are NaN, the result is NaN with a payload and sign IEEE 754
leaves open (numpy's ufunc keeps the first operand's NaN, the kernel's array entry the second's
on arrays of more than one element).
And each input takes the path the module docstring names for it: a profiler hook records every
call that reaches a general path.
"""
import contextvars
import inspect
import pickle
import sys
import warnings

import numpy as np
import pytest

from simplipy import operators

EXACT_BINARY = ('add', 'sub', 'mul', 'div')
UFUNC_UNARY = ('neg', 'abs', 'floor', 'ceil')
KERNEL_UNARY = ('inv', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh',
                'asinh', 'acosh', 'atanh', 'exp', 'log', 'erf', 'erfc', 'harmonic')
KERNEL_BINARY = ('pow', 'rootn', 'max', 'min', 'mod', 'atan2', 'besselj', 'bessely', 'besseli',
                 'besselk')

_NAN_BITS = (0x7FF8000000000000, 0xFFF8000000000000,  # quiet NaN, negative quiet NaN
             0x7FF8000000000123,                       # a quiet NaN with a payload
             0x7FF0000000000001, 0xFFF4000000000ABC)   # signalling NaNs, positive and negative
_FINITE = (0.0, -0.0, 1.0, -1.0, 3.0, 1 / 3, -2.5, 0.5,
           5e-324, -5e-324,                                    # the smallest subnormals
           2.2250738585072014e-308, 2.225073858507201e-308,   # the smallest normal, the largest subnormal
           1e-300, 1e300, 1.7976931348623157e308, -1.7976931348623157e308,
           2.0 ** 53, 2.0 ** 53 - 1, 2.0 ** 53 + 2, -(2.0 ** 53))
VALUES = np.concatenate([np.array(_FINITE + (np.inf, -np.inf)),
                         np.array(_NAN_BITS, dtype=np.uint64).view(np.float64)])
N = len(VALUES)
A, B = np.repeat(VALUES, N), np.tile(VALUES, N)   # every ordered pair of corner values

# abs, floor and ceil besides: the negative signalling NaN without a payload, a negative quiet NaN
# with one, and the neighbours of 2^52 and 2^53 (above 2^52 every double is an integer) and of the
# halves, where floor and ceil decide
_ROUNDING = [2.0 ** k + d for k in (52, 53) for d in (-1.5, -1.0, -0.5, 1.0, 2.0)
             if (2.0 ** k + d) - 2.0 ** k == d]
_ROUNDING += [np.nextafter(2.0 ** k, 0.0) for k in (52, 53)] + [0.5, 1.5, 2.5, 0.49999999999999994]
ROUNDING_VALUES = np.concatenate([
    VALUES, np.array(_ROUNDING + [-v for v in _ROUNDING]),
    np.array([0xFFF0000000000001, 0xFFF80000DEADBEEF], dtype=np.uint64).view(np.float64)])

INTS = (0, 1, -1, 7, 2 ** 53, -(2 ** 53), 2 ** 53 + 1, -(2 ** 53) - 1, 2 ** 63, -(2 ** 63),
        2 ** 64, -(2 ** 64), 2 ** 1024, -(2 ** 1024))


def _read_only(a):
    a = a.copy()
    a.flags.writeable = False
    return a


def _unpickled(a):
    """`a` through pickle: an equal float64 dtype that is not numpy's float64 object."""
    out = pickle.loads(pickle.dumps(a))
    assert out.dtype == np.float64 and out.dtype is not np.dtype(np.float64)
    return out


def _with_metadata(a):
    return a.astype(np.dtype(np.float64, metadata={'unit': 'm'}))


def _binary_cases():
    """(label, x, y) operand pairs: every kind the module docstring names, on both sides."""
    s = VALUES
    m = np.outer(s[:6], s[6:12])
    cases = [
        ('arrays', A, B),
        ('strided', A[:-1:2], B[1::2]),
        ('strided-contiguous', A[:-1:2], B[: len(B[1::2])].copy()),
        ('broadcast 2-D', s.reshape(-1, 1), s.reshape(1, -1)),
        ('2-D with 1-D', np.outer(s, s[:5]), s[:5]),
        ('F-order', np.asfortranarray(m), np.asfortranarray(m.T.copy().T)),
        ('F-order with 1-D', np.asfortranarray(m), s[:6]),
        ('2-D strided', np.outer(s, s)[::2, ::3], np.outer(s, s)[1::2, ::3]),
        ('0-d', np.array(-0.0), np.array(np.nan)),
        ('0-d with array', np.array(2.5), B[:40]),
        ('array with 0-d', A[:40], np.array(-np.inf)),
        ('zero-size', np.empty(0), np.empty(0)),
        ('zero-size with 0-d', np.empty(0), np.array(1.0)),
        ('zero-size with one', np.empty((0, 3)), np.ones(3)),
        ('mismatched shapes', np.ones(3), np.ones(4)),
        ('read-only', _read_only(A), _read_only(B)),
        ('read-only with float', _read_only(A), 2.5),
        ('unpickled', _unpickled(A), _unpickled(B)),
        ('metadata dtype', _with_metadata(A), B),
        ('big-endian', A.astype('>f8'), B),
        ('big-endian with float', 1.5, B.astype('>f8')),
        ('float32 arrays', A.astype(np.float32), B.astype(np.float32)),
        ('float32 with float64', A.astype(np.float32), B),
        ('int arrays', np.arange(-3, 4), np.arange(1, 8)),
        ('complex', A[:60] + 1j * B[:60], B[:60]),
        ('complex scalar', 1 + 2j, B[:30]),
        ('lists', [1.0, -0.0, np.inf], [np.nan, 0.0, -np.inf]),
        ('list with array', [1.0, -0.0, np.inf], B[:3]),
        ('bool with array', True, A[:9]),
        ('array with bool', A[:9], False),
        ('masked arrays', np.ma.masked_array(A[:25], mask=np.arange(25) % 3 == 0), B[:25]),
        ('matrix', np.asmatrix(m), np.asmatrix(m)),
        ('np.int64 with array', np.int64(3), A[:30]),
        ('np.float32 with array', A[:30], np.float32(0.1)),
        ('np.float16 with array', np.float16(2), A[:30]),
        ('int pair', 6, 4),
        ('int pair, past 2^53', 2 ** 60, 3),
    ]
    for x in VALUES:
        for y in VALUES[[0, 1, 4, 5, 20, 21, 22, 25]]:
            cases.append(('float pair', float(x), float(y)))
            cases.append(('np.float64 pair', np.float64(x), np.float64(y)))
            cases.append(('float and np.float64', float(x), np.float64(y)))
        cases.append(('float with array', float(x), B[:N]))
        cases.append(('array with np.float64', A[:N], np.float64(x)))
        cases.append(('float with strided', float(x), B[::7]))
    for i in INTS:
        cases.append(('int with array', i, A[: 2 * N]))
        cases.append(('array with int', A[: 2 * N], i))
        cases.append(('int with strided', i, A[::5]))
        cases.append(('int with 0-d', i, np.array(-0.0)))
        cases.append(('int with float', i, -0.0))
        cases.append(('np.float64 with int', np.float64(0.5), i))
        cases.append(('int pair', i, 3))
    return cases


with np.errstate(all='ignore'):  # the corner values overflow float32 and make inf * 0
    BINARY_CASES = _binary_cases()
UNARY_CASES = [(label, x) for label, x, _ in BINARY_CASES] + [
    ('float', 2.5), ('np.float64', np.float64(-0.0)), ('int', 3), ('int, past 2^53', 2 ** 60),
    ('2^1024', 2 ** 1024), ('bool', True), ('complex scalar', 1 - 1j), ('list', [1.0, np.nan])]


# --------------------------------------------------------------------------- the routes

ROUTES = ('direct', 'compiled')


def _in_compiled_call(fn, *args):
    """`fn(*args)` in the state a compiled call gives the compiled expression's frame."""
    caller = contextvars.copy_context()
    return caller.copy().run(operators._compiled_frame, caller, fn, *args)


def realization(op, route):
    """What calls `op` on `route`: the public function called directly, or what a compiled
    expression calls (the compiled-call variant, else the public function) inside a compiled
    call."""
    if route == 'direct':
        return getattr(operators, op)
    inside = operators._COMPILED_VARIANTS.get(op, getattr(operators, op))
    return lambda *args: _in_compiled_call(inside, *args)


# --------------------------------------------------------------------------- the path rule

def _plain_dtype(v):
    dt = v.dtype
    return dt == np.float64 and dt.isnative and dt.metadata is None


def ufunc_array(v):
    """A float64 array the exact operations' ufunc takes: exactly np.ndarray, plain float64, at
    most one dimension or C-contiguous."""
    return (type(v) is np.ndarray and _plain_dtype(v)
            and (v.ndim <= 1 or v.flags.c_contiguous))


def kernel_array(v):
    """A float64 array the kernel functions hand straight to their kernel: exactly np.ndarray,
    plain float64, one or more dimensions, any layout."""
    return type(v) is np.ndarray and _plain_dtype(v) and v.ndim >= 1


def fast_scalar(v):
    return type(v) in (float, np.float64) or (type(v) is int and -2 ** 53 <= v <= 2 ** 53)


def scalar_pair(x, y):
    """Two fast scalars, not two Python ints: the kernel's scalar entry."""
    return fast_scalar(x) and fast_scalar(y) and not (type(x) is int and type(y) is int)


def float_scalar(x):
    return type(x) in (float, np.float64)


def exact_fast(x, y):
    return (ufunc_array(x) and (ufunc_array(y) or fast_scalar(y))) or \
        (ufunc_array(y) and fast_scalar(x)) or scalar_pair(x, y)


def kernel_fast(a, b):
    return (kernel_array(a) and ((kernel_array(b) and b.shape == a.shape) or fast_scalar(b))) or \
        (kernel_array(b) and fast_scalar(a)) or scalar_pair(a, b)


@pytest.fixture
def general_calls():
    """Every call that reaches a realization's general path (its ``__wrapped__``), recorded by a
    profiler hook on this thread while the test runs. Read it right after the call under test:
    calling a reference ``__wrapped__`` records too."""
    codes = {getattr(operators, name).__wrapped__.__code__ for name in operators.__all__}
    calls = []

    def hook(frame, event, arg):
        if event == 'call' and frame.f_code in codes:
            calls.append(frame.f_code.co_name)
    old = sys.getprofile()
    sys.setprofile(hook)
    try:
        yield calls
    finally:
        sys.setprofile(old)


# --------------------------------------------------------------------------- the comparison

def _outcome(fn, *args):
    """What a call gives: ('raise', exception type) or the value, with the warnings it raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            value = fn(*args)
        except Exception as error:  # noqa: BLE001 - the exception type is the outcome
            value = ('raise', type(error))
    return value, [(w.category, str(w.message)) for w in caught]


def _both_nan(args, shape):
    """Where every operand is NaN (broadcast to the result's shape): there IEEE 754 leaves the
    result's NaN payload and sign open."""
    if len(args) != 2:
        return np.zeros(shape, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nan = [np.isnan(np.asarray(a, dtype=np.complex128)) for a in args]
    return np.broadcast_to(nan[0] & nan[1], shape)


def assert_same(new, ref, args, where=''):
    """`new` is `ref`: type, dtype, shape, layout and raw bits, the NaN-payload rule aside."""
    if isinstance(ref, tuple) and ref[:1] == ('raise',):
        assert isinstance(new, tuple) and new[:1] == ('raise',), f'{where}: {ref} became {new!r}'
        assert new[1] is ref[1], f'{where}: {ref[1].__name__} became {new[1].__name__}'
        return
    assert type(new) is type(ref), f'{where}: type {type(ref).__name__} became {type(new).__name__}'
    if not isinstance(ref, (np.ndarray, np.generic)):
        assert new == ref or (new != new and ref != ref), where
        return
    assert new.dtype == ref.dtype and new.dtype.str == ref.dtype.str, where
    assert new.dtype.metadata == ref.dtype.metadata, where
    assert new.shape == ref.shape, where
    if isinstance(ref, np.ndarray):
        assert new.flags.c_contiguous == ref.flags.c_contiguous, f'{where}: layout'
        assert new.flags.writeable == ref.flags.writeable, f'{where}: writeable'
    if ref.dtype != np.float64:
        np.testing.assert_array_equal(np.asarray(new), np.asarray(ref), err_msg=where)
        return
    nb = np.asarray(new).view(np.uint64)
    rb = np.asarray(ref).view(np.uint64)
    differ = nb != rb
    open_ = _both_nan(args, rb.shape)
    assert not (differ & ~open_).any(), \
        f'{where}: {int((differ & ~open_).sum())} raw bit patterns differ outside the NaN-payload rule'
    assert np.isnan(np.asarray(new)[open_ & differ]).all(), where


# --------------------------------------------------------------------------- the exact operations

@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('op', EXACT_BINARY)
def test_exact_binary_corner_corpus(op, route, general_calls) -> None:
    fn, general = realization(op, route), getattr(operators, op).__wrapped__
    n_fast = 0
    for label, x, y in BINARY_CASES:
        where = f'{op}({label}: {type(x).__name__}, {type(y).__name__}), {route}'
        del general_calls[:]
        new, new_warnings = _outcome(fn, x, y)
        reached_general = bool(general_calls)
        ref, ref_warnings = _outcome(general, x, y)
        assert_same(new, ref, (x, y), where)
        assert new_warnings == ref_warnings, f'{where}: warnings {ref_warnings} became {new_warnings}'
        fast = exact_fast(x, y)
        assert reached_general is not fast, f'{where}: expected the {"fast" if fast else "general"} path'
        n_fast += fast
    assert n_fast > 100  # the corpus exercises the fast path, and not only the general one


@np.errstate(all='ignore')
def _rounding_inputs():
    """The corner values with the rounding ones, in every layout, and each one as a 0-d array."""
    s = ROUNDING_VALUES
    m = np.resize(s, 4 * len(s)).reshape(4, -1)
    return [('1-D', s), ('strided', np.repeat(s, 3)[::3]), ('reversed', s[::-1]), ('2-D', m),
            ('F-order', np.asfortranarray(m)), ('transposed', m.T), ('2-D strided', m[::2, ::3]),
            ('read-only', _read_only(s)), ('zero-size', np.empty(0)), ('zero-size 2-D', np.empty((0, 3))),
            ('unpickled', _unpickled(s))] + [('0-d', np.array(v)) for v in s]


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('op', UFUNC_UNARY)
def test_ufunc_unary_corner_corpus(op, route, general_calls) -> None:
    """neg, abs, floor and ceil: numpy's ufunc where it takes the operand (bit for bit the
    kernel's: NaN signs and payloads, signalling NaNs quieted alike, zeros, infinities,
    subnormals, the 2^52 and 2^53 neighbours). abs, floor and ceil hand a float64 array of
    another layout to the kernel on a C-order copy, and a 0-d array to the general path (the
    kernel's scalar entry returns a signalling NaN unquieted); neg takes the general path for an
    array of two or more dimensions that is not C-contiguous."""
    fn, general = realization(op, route), getattr(operators, op).__wrapped__
    for label, x in UNARY_CASES + _kernel_inputs() + _rounding_inputs():
        where = f'{op}({label}: {type(x).__name__}), {route}'
        del general_calls[:]
        new, new_warnings = _outcome(fn, x)
        reached_general = bool(general_calls)
        ref, ref_warnings = _outcome(general, x)
        assert_same(new, ref, (x,), where)
        assert new_warnings == ref_warnings, where
        fast = ((ufunc_array(x) if op == 'neg' else kernel_array(x))
                or (op != 'abs' and float_scalar(x)))
        assert reached_general is not fast, where


def test_the_nan_payload_rule_is_the_only_difference() -> None:
    """Two NaN operands: numpy's add and mul keep the first operand's NaN, the kernel's array
    entry the second's; everywhere else the bits are one (measured on this host, not pinned: IEEE
    754 leaves the payload open, and another platform may agree everywhere)."""
    nan = np.array(_NAN_BITS, dtype=np.uint64).view(np.float64)
    x, y = np.repeat(nan, len(nan)), np.tile(nan, len(nan))
    for op in EXACT_BINARY:
        fn = getattr(operators, op)
        new, ref = fn(x, y), fn.__wrapped__(x, y)
        assert np.isnan(new).all() and np.isnan(ref).all()
        # one NaN operand: the bits are the general path's, whichever side the NaN is on
        for a, b in ((x, np.full_like(x, 1.5)), (np.full_like(y, -0.0), y)):
            assert (fn(a, b).view(np.uint64) == fn.__wrapped__(a, b).view(np.uint64)).all()


class _Log:
    """An `np.seterrcall` log object, recording what numpy writes to it."""

    def __init__(self, seen):
        self.seen = seen

    def write(self, message):
        self.seen.append(message)


def test_the_fast_path_ignores_the_callers_error_state(capsys) -> None:
    """The kernel never warns or raises; neither does the fast path, under any error state the
    caller set (each of numpy's five actions), and the caller's state is intact afterwards.
    (numpy's floor and ceil flag a signalling NaN as an invalid operation.)"""
    big = np.array([1e308, np.inf, 0.0, 1.0])
    other = np.array([1e308, -np.inf, 0.0, 0.0])
    signalling = np.array(_NAN_BITS, dtype=np.uint64).view(np.float64)
    seen: list = []
    for state, callback in (('raise', None), ('warn', None), ('print', None),
                            ('call', lambda kind, flag: seen.append(kind)), ('log', _Log(seen))):
        old_call = np.seterrcall(callback) if callback is not None else np.geterrcall()
        try:
            with np.errstate(all=state):
                before = (np.geterr(), np.geterrcall())
                with warnings.catch_warnings():
                    warnings.simplefilter('error')
                    for op in EXACT_BINARY:
                        getattr(operators, op)(big, other)
                    operators.mul(big, 1e308)
                    operators.div(2, other)
                    operators.neg(big)
                    for op in UFUNC_UNARY:
                        getattr(operators, op)(signalling)
                        getattr(operators, op)(np.asfortranarray([signalling, signalling]))
                assert (np.geterr(), np.geterrcall()) == before
        finally:
            np.seterrcall(old_call)
    assert seen == []
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('route', ROUTES)
def test_an_unaligned_array_takes_the_fast_path(route) -> None:
    """A float64 array off float64's alignment (a view at an odd byte offset) is an ndarray of
    float64 like any other: the ufunc operations give numpy's values for it, those of an aligned
    copy. The kernel refuses such a buffer (``BufferError``), on the general path as in 0.16.0
    and on the kernel functions' fast path."""
    raw = np.zeros(8 * len(A) + 1, dtype=np.uint8)
    raw[1:] = A.view(np.uint8)
    unaligned = raw[1:].view(np.float64)
    assert not unaligned.flags.aligned
    aligned = unaligned.copy()
    for op in EXACT_BINARY:
        fn = realization(op, route)
        assert_same(fn(unaligned, B), fn(aligned, B), (aligned, B), op)
        with pytest.raises(BufferError):
            getattr(operators, op).__wrapped__(unaligned, B)
    for op in UFUNC_UNARY:
        fn = realization(op, route)
        assert_same(fn(unaligned), fn(aligned), (aligned,), op)
        with pytest.raises(BufferError):
            getattr(operators, op).__wrapped__(unaligned)
    with pytest.raises(BufferError):
        realization('sin', route)(unaligned)


# --------------------------------------------------------------------------- the kernel functions

@np.errstate(all='ignore')  # the corner values overflow float32 and make inf * 0
def _kernel_inputs():
    """Arrays of the corner values in every layout the kernel functions' fast path takes, and in
    some it does not."""
    s = VALUES
    return [('1-D', s), ('strided', np.repeat(s, 2)[::2]), ('2-D', np.outer(s, s[:4])),
            ('F-order', np.asfortranarray(np.outer(s, s[:4]))), ('read-only', _read_only(s)),
            ('zero-size', np.empty(0)), ('unpickled', _unpickled(s)), ('0-d', np.array(-0.0)),
            ('metadata dtype', _with_metadata(s)), ('big-endian', s.astype('>f8')),
            ('float32', s.astype(np.float32)), ('float', 0.5), ('np.float64', np.float64(-2.0)),
            ('int', 3), ('list', [0.5, -0.0])]


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('op', KERNEL_UNARY)
def test_kernel_unary_fast_path(op, route, general_calls) -> None:
    fn, general = realization(op, route), getattr(operators, op).__wrapped__
    for label, x in _kernel_inputs():
        where = f'{op}({label}), {route}'
        del general_calls[:]
        new, new_warnings = _outcome(fn, x)
        reached_general = bool(general_calls)
        ref, ref_warnings = _outcome(general, x)
        assert_same(new, ref, (x,), where)
        assert new_warnings == ref_warnings, where
        assert reached_general is not (kernel_array(x) or float_scalar(x)), where


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('op', KERNEL_BINARY)
def test_kernel_binary_fast_path(op, route, general_calls) -> None:
    fn, general = realization(op, route), getattr(operators, op).__wrapped__
    s = VALUES
    small = np.array([0.0, -0.0, 0.5, 1.0, 2.0, 3.0, -1.5, 10.0, np.inf, np.nan])
    with np.errstate(all='ignore'):  # the corner values overflow float32 and make inf * 0
        outer, low = np.outer(s, s[:3]), A.astype(np.float32)
    pairs = [('arrays', A, B), ('strided', A[:-1:2], B[1::2]), ('2-D', outer, outer.T.copy().T),
             ('F-order', np.asfortranarray(outer), outer),
             ('mismatched shapes', s.reshape(-1, 1), s.reshape(1, -1)), ('zero-size', np.empty(0), np.empty(0)),
             ('read-only', _read_only(A), B), ('unpickled', _unpickled(A), _unpickled(B)),
             ('0-d', np.array(2.0), s), ('big-endian', A.astype('>f8'), B), ('float32', low, B)]
    for v in (0.5, -3.0, np.nan):
        pairs += [('float, array', v, small), ('array, float', small, v),
                  ('np.float64, array', np.float64(v), small), ('array, np.float64', small, np.float64(v))]
    for i in (0, 2, -3, 2 ** 53, 2 ** 53 + 1, 2 ** 1024):
        pairs += [('int, array', i, small), ('array, int', small, i)]
    for a, b in ((2.0, 0.5), (np.float64(-8.0), 3), (3, np.float64(-0.0)), (np.nan, -np.inf),
                 (2.0, 2 ** 53 + 1), (2 ** 60, 0.5), (2, 3), (True, 0.5), (np.float32(2), 0.5)):
        pairs.append(('scalar pair', a, b))
    pairs += [('complex', small + 0j, small), ('bool', small, True),
              ('np.int64', small, np.int64(2)), ('list', [1.0, 2.0], small[:2])]
    for label, a, b in pairs:
        where = f'{op}({label}), {route}'
        del general_calls[:]
        new, new_warnings = _outcome(fn, a, b)
        reached_general = bool(general_calls)
        ref, ref_warnings = _outcome(general, a, b)
        assert_same(new, ref, (), where)  # one kernel: no NaN-payload rule
        assert new_warnings == ref_warnings, where
        assert reached_general is not kernel_fast(a, b), where


def test_the_decorated_realizations_keep_their_names_and_signatures() -> None:
    for name in operators.__all__:
        fn = getattr(operators, name)
        assert fn.__name__ == name and fn.__module__ == 'simplipy.operators'
        assert fn.__doc__ and fn.__doc__ == fn.__wrapped__.__doc__
        assert inspect.signature(fn) == inspect.signature(fn.__wrapped__)
        assert pickle.loads(pickle.dumps(fn)) is fn
    assert sorted(operators._COMPILED_VARIANTS) == sorted(EXACT_BINARY + UFUNC_UNARY)
    for name, variant in operators._COMPILED_VARIANTS.items():
        public = getattr(operators, name)
        assert variant is not public and variant.__name__ == name
        assert variant.__wrapped__ is public.__wrapped__
        assert inspect.signature(variant) == inspect.signature(public)
