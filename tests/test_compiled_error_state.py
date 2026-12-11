"""A compiled expression's error state (`SimpliPyEngine.code_to_lambda`, `as_callable`).

Where every realization of an engine is SimpliPy's own (`simplipy.operators.*`), the compiled
function is wrapped: a call whose first argument is a numpy array runs under
`np.errstate(all='ignore')`, entered once, and records its caller's context; it runs the compiled
code bound to the compiled-call variants of `add`, `sub`, `mul`, `div`, `neg`, `abs`, `floor` and
`ceil`, whose fast path calls the bare ufunc, and the general path of a realization (a complex
operand, a list) runs under the caller's error state. Both are restored on return and on an
exception. A call whose first argument is anything else (a tensor, a scalar) runs its operations
as direct calls do. Either way the values, warnings and exceptions are a direct call's. The wrapper
keeps the compiled function's name and signature, and an engine whose config names another
callable is not wrapped at all.

The reference for "as 0.16.0 computed it" is the same code evaluated against each realization's
general path (`__wrapped__`, the realization as 0.16.0 wrote it), with no wrapper.
"""
import builtins
import contextvars
import copy
import inspect
import os
import pickle
import sys
import threading
import types
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from simplipy import SimpliPyEngine, operators
from simplipy.io import load_config
from simplipy.utils import codify

from conftest import require_torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SHIPPED = os.path.join(_ROOT, 'assets', 'engines', 'acj-4-llm_0.16', 'config.yaml')


def _engine(**realizations) -> SimpliPyEngine:
    """An engine over the shipped config's operators (no rules: compiling needs none), with the
    given realizations replaced."""
    config = load_config(_SHIPPED)
    ops = copy.deepcopy(config['operators'])
    for op, realization in realizations.items():
        ops[op]['realization'] = realization
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # a rule-free engine may warn on construction
        return SimpliPyEngine(ops, [], defined_functions=config.get('defined_functions'))


@pytest.fixture(scope='module')
def engine() -> SimpliPyEngine:
    return _engine()


def _general_namespace() -> dict:
    """The evaluation namespace with `simplipy.operators.<name>` resolved to each realization's
    general path: the code evaluates as 0.16.0 evaluated it."""
    general = types.SimpleNamespace(**{name: getattr(operators, name).__wrapped__
                                       for name in operators.__all__})
    return {'__builtins__': builtins, 'np': np,
            'simplipy': types.SimpleNamespace(operators=general)}


def as_0160(engine, expression, variables=None):
    return types.FunctionType(engine.as_code(expression, variables), _general_namespace())()


def _bits(v):
    a = np.asarray(v)
    return a.view(np.uint64).tobytes() if a.dtype == np.float64 else repr(a.tolist())


EXPR = '(x1 - x2) * x1 / (x2 + 2) - sin(x1) + 3 * x2 / (x1 - x1) + abs(x2) * floor(x1) - ceil(x2)'
#: An expression of every operation that has a compiled-call variant, and of one that has none.
EVERY_VARIANT = 'abs(x1 - x2) + floor(x1) * ceil(x2) - neg(x1) / x2 + sin(x1)'
SIGNALLING = np.array([0x7FF0000000000001, 0xFFF4000000000ABC, 0x7FF8000000000123],
                      dtype=np.uint64).view(np.float64)


def _data():
    rng = np.random.default_rng(1)
    X = rng.uniform(-3, 3, (64, 2))
    X[:4] = [[np.inf, np.inf], [0.0, -0.0], [1e308, 1e308], [np.nan, 1.0]]
    return X


def _state():
    return np.geterr(), np.geterrcall(), operators._COMPILED_CALLER.get()


# --------------------------------------------------------------------------- wrapping

def test_the_compiled_function_is_wrapped_and_keeps_its_signature(engine) -> None:
    f = engine.as_callable('<constant_a>*x1 + <constant_a>*x2')
    inner = f.__wrapped__
    assert isinstance(inner, types.FunctionType) and inner.__name__ == f.__name__ == '<lambda>'
    assert list(inspect.signature(f).parameters) == ['x1', 'x2', 'constant_a']
    assert f.__code__.co_varnames[:f.__code__.co_argcount] == ('x1', 'x2', 'constant_a')
    assert f(np.array([1.0]), np.array([2.0]), 3.0)[0] == 9.0
    assert f(x1=np.array([1.0]), x2=2.0, constant_a=3.0)[0] == 9.0
    with pytest.raises(TypeError):
        f(1.0)


def test_code_with_another_signature_takes_the_generic_wrapper(engine) -> None:
    """Hand-compiled code may have defaults, *args or a parameter named like the wrapper's own
    names: the generic wrapper keeps its signature through ``__wrapped__``."""
    for code, call, want in (
            (codify('simplipy.operators.add(x, y)', ['x', 'y=1.0']), (np.array([2.0]),), [3.0]),
            (codify('simplipy.operators.mul(*a)', ['*a']), (np.array([2.0]), 4.0), [8.0]),
            (codify('simplipy.operators.sub(_simplipy_function, x)', ['_simplipy_function', 'x']),
             (np.array([2.0]), 0.5), [1.5])):
        f = engine.code_to_lambda(code)
        assert f.__wrapped__ is not None
        assert inspect.signature(f) == inspect.signature(f.__wrapped__)
        assert f(*call).tolist() == want
        assert _state()[2] is None


def test_the_wrapping_survives_pickling() -> None:
    """An engine decides once whether its compiled functions are wrapped; a pickled copy decides
    the same, whether or not the original compiled anything before."""
    for realizations, expr, wrapped in (({}, 'x1 + x2', True), (dict(sin='np.sin'), 'sin(x1)', False)):
        fresh, used = _engine(**realizations), _engine(**realizations)
        assert hasattr(used.as_callable(expr), '__wrapped__') is wrapped
        for e in (fresh, used):
            copy_ = pickle.loads(pickle.dumps(e))
            assert hasattr(copy_.as_callable(expr), '__wrapped__') is wrapped


def _realization_calls(f, *args) -> set:
    """Which realizations `f(*args)` calls, and whether as the public function or as its
    compiled-call variant: a profiler hook on the realization factories' code."""
    public = {getattr(operators, name).__code__ for name in operators.__all__}
    variant = {v.__code__ for v in operators._COMPILED_VARIANTS.values()}
    calls = set()

    def hook(frame, event, arg):
        if event == 'call' and (frame.f_code in public or frame.f_code in variant):
            kind = 'variant' if frame.f_code in variant else 'public'
            calls.add((kind, frame.f_locals['general'].__name__))
    old = sys.getprofile()
    sys.setprofile(hook)
    try:
        f(*args)
    finally:
        sys.setprofile(old)
    return calls


def test_a_compiled_call_binds_the_compiled_call_variants(engine) -> None:
    """With an array first, the compiled code calls the variants (and the public function of a
    realization that has none); with anything else, the public functions, as a direct call does.
    The compiled function itself (``__wrapped__``) is bound to the engine's own namespace."""
    f = engine.as_callable(EVERY_VARIANT)
    x1, x2 = np.linspace(-2, 2, 9), np.linspace(1, 3, 9)
    names = set(operators._COMPILED_VARIANTS)
    assert _realization_calls(f, x1, x2) == {('variant', n) for n in names} | {('public', 'sin')}
    assert _realization_calls(f, 0.5, x2) == {('public', n) for n in names | {'sin'}}
    assert _realization_calls(f.__wrapped__, x1, x2) == {('public', n) for n in names | {'sin'}}
    assert f.__wrapped__.__globals__['simplipy'] is sys.modules['simplipy']
    want = _bits(as_0160(engine, EVERY_VARIANT)(x1, x2))
    assert _bits(f(x1, x2)) == _bits(f.__wrapped__(x1, x2)) == want


def test_every_other_attribute_reads_as_outside(engine) -> None:
    """Inside a compiled call the code sees the package and the module as outside, but for the
    variants: hand-compiled code may read any of their attributes."""
    code = codify('simplipy.operators.add(x, len(simplipy.__name__) + len(simplipy.operators.__name__))'
                  ' + 0 * simplipy.operators._EXACT_INT', ['x'])
    f = engine.code_to_lambda(code)
    assert f(np.array([1.0])).tolist() == [27.0] and f(1.0) == 27.0


def test_code_that_is_no_function_is_returned_as_it_is(engine) -> None:
    assert engine.code_to_lambda(compile('1 + 2', '<x>', 'eval')) == 3


def test_an_engine_naming_another_callable_is_not_wrapped() -> None:
    """`np.sin` (or a bare `+`) is not SimpliPy's realization: its warnings and raising stay."""
    for realizations, expr, args in ((dict(sin='np.sin'), 'sin(x1) + x1', (np.array([np.inf]),)),
                                     ({'+': '+'}, 'x1 + x2', (np.array([np.inf]), np.array([-np.inf])))):
        f = _engine(**realizations).as_callable(expr)
        assert not hasattr(f, '__wrapped__')
        assert f.__globals__.get('simplipy') in (None, sys.modules['simplipy'])
        with np.errstate(all='ignore'):
            assert _realization_calls(f, *args) == ({('public', 'add')} if 'sin' in realizations else set())
        with pytest.warns(RuntimeWarning, match='invalid value'):
            assert np.isnan(f(*args)).all()
        with np.errstate(all='raise'), pytest.raises(FloatingPointError):
            f(*args)


def test_a_compiled_call_changes_numpy_error_state_and_nothing_else() -> None:
    """Inside a call whose first argument is an array: numpy ignores every floating-point error,
    and every other context variable holds the caller's value. Any other call runs as it is."""
    var = contextvars.ContextVar('a_variable_of_the_caller', default='unset')
    f = operators._compiled_call(lambda x: (np.geterr(), var.get()))
    token = var.set('set by the caller')
    try:
        with np.errstate(all='raise'):
            before = _state()
            assert f(np.ones(2)) == ({k: 'ignore' for k in np.geterr()}, 'set by the caller')
            assert f(1.0) == (np.geterr(), 'set by the caller')
            assert set(f(1.0)[0].values()) == {'raise'}
            assert _state() == before
    finally:
        var.reset(token)


# --------------------------------------------------------------------------- the error state

@pytest.mark.parametrize('state', ['raise', 'warn', 'call', 'print', 'ignore'])
def test_the_callers_error_state_is_ignored_and_intact(engine, state, capsys) -> None:
    f = engine.as_callable(EXPR)
    X = _data()
    want = _bits(as_0160(engine, EXPR)(*X.T))
    seen = []
    old_call = np.seterrcall(lambda kind, flag: seen.append(kind))
    try:
        with np.errstate(all=state):
            before = _state()
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                assert _bits(f(*X.T)) == want
            assert _state() == before
    finally:
        np.seterrcall(old_call)
    assert seen == [] and capsys.readouterr().out == ''
    assert _state()[2] is None


def test_an_exception_inside_a_compiled_call_restores_the_state(engine) -> None:
    f = engine.as_callable('x1 + x2 * x1')

    class Refuses:
        def __float__(self):
            raise ZeroDivisionError('refused')

    with np.errstate(all='raise'):
        before = _state()
        with pytest.raises(ValueError):  # the fast path's ufunc: shapes that do not broadcast
            f(np.ones(3), np.ones(4))
        assert _state() == before
        with pytest.raises(ZeroDivisionError, match='refused'):  # the general path's conversion
            f(np.ones(3), Refuses())
        assert _state() == before
        with pytest.raises(TypeError):  # a wrong call
            f(np.ones(3))
        assert _state() == before


def test_nested_compiled_calls(engine) -> None:
    """A compiled call inside another one's general path (here an operand's ``__float__``) runs
    under the outer caller's error state, is wrapped itself, and leaves the outer call's state as
    it found it."""
    f = engine.as_callable('x1 + x2')
    g = engine.as_callable('x1 * x2 - x1 / x2')
    seen = []

    class Probe:
        def __float__(self):
            seen.append(('inside general path', _state()))
            v = g(np.array([0.0, 1e308]), np.array([0.0, 1e308]))
            seen.append(('after inner call', _state()))
            return float(np.isnan(v[0]))

    for args in ((np.array([1.0, 2.0]), Probe()), (Probe(), np.array([1.0, 2.0]))):
        del seen[:]
        with np.errstate(all='raise'):
            outer = _state()
            out = f(*args)
            assert _state() == outer
        assert out.tolist() == [2.0, 3.0]
        assert seen == [('inside general path', outer), ('after inner call', outer)]
    # nested the other way round: a compiled call made from inside a compiled call's fast path
    # cannot happen (the fast path calls nothing of the caller's); one made during a direct call
    # of a realization is a plain compiled call
    with np.errstate(all='raise'):
        assert _bits(operators.add(np.ones(2), f(np.ones(2), np.ones(2)))) == _bits(np.full(2, 3.0))


def test_concurrent_calls_from_threads(engine) -> None:
    """numpy's error state and the compiled-call record are per thread (context variables): calls
    from many threads at once give the serial values, warn nowhere, and leave every thread's
    state as it was."""
    f = engine.as_callable(EXPR)
    rng = np.random.default_rng(7)
    data = [rng.uniform(-3, 3, (128, 2)) for _ in range(16)]
    want = [_bits(as_0160(engine, EXPR)(*X.T)) for X in data]
    barrier = threading.Barrier(8)

    def work(k):
        # each thread its own error state: half raise, half call a recorder (numpy's error
        # callback is per context too, where `warnings.catch_warnings` is process-wide)
        called = []
        barrier.wait()
        with np.errstate(all='raise' if k % 2 else 'call',
                         call=None if k % 2 else (lambda kind, flag: called.append(kind))):
            before = _state()
            got = [_bits(f(*data[(k + i) % 16].T)) for i in range(16) for _ in range(5)]
            ok = got == [want[(k + i) % 16] for i in range(16) for _ in range(5)]
            return ok, len(called), _state() == before, operators._COMPILED_CALLER.get() is None

    with np.errstate(all='raise'):
        main_before = _state()
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(work, range(8)))
        assert _state() == main_before
    assert results == [(True, 0, True, True)] * 8


@pytest.mark.parametrize('first', ['array', 'float', 'np.float64', 'int', '0-d', 'list', 'strided'])
def test_every_first_argument_gives_a_direct_calls_values_and_warnings(engine, first, capsys) -> None:
    """The wrapper enters the ignored error state only for a first argument that is a numpy array;
    any other runs the operations as direct calls. Either way: the values of 0.16.0, no warning,
    no exception and no callback under any error state, the caller's state intact."""
    expr = 'x1 * x2 - x2 / x1 + sin(x2) * x1 - (x1 - x1) / (x2 - x2)'
    f, ref = engine.as_callable(expr), as_0160(engine, expr)
    x2 = np.array([np.inf, -np.inf, 0.0, -0.0, 1e308, np.nan, 2.5])
    x1 = {'array': np.full(7, 1e308), 'float': 0.0, 'np.float64': np.float64(-0.0), 'int': 3,
          '0-d': np.array(1e-308), 'list': [0.0, -0.0, 1.0, 2.0, 1e308, np.inf, -1.0],
          'strided': np.repeat(x2, 2)[::2]}[first]
    want = _bits(ref(x1, x2))
    seen = []
    for state in ('raise', 'warn', 'call', 'print'):
        old_call = np.seterrcall(lambda kind, flag: seen.append(kind))
        try:
            with np.errstate(all=state):
                before = _state()
                with warnings.catch_warnings():
                    warnings.simplefilter('error')
                    assert _bits(f(x1, x2)) == want
                assert _state() == before
        finally:
            np.seterrcall(old_call)
    assert seen == [] and capsys.readouterr().out == ''


@pytest.mark.parametrize('expr', ['abs(x1)', 'floor(x1)', 'ceil(x1)', 'floor(x1) - ceil(x2) * abs(x1)'])
def test_signalling_nans_in_abs_floor_ceil_raise_nothing(engine, expr, capsys) -> None:
    """numpy's floor and ceil flag a signalling NaN as an invalid operation: inside a compiled
    call nothing warns, raises or calls back under any error state, the values are 0.16.0's, and
    the caller's state is intact."""
    f, ref = engine.as_callable(expr, ['x1', 'x2']), as_0160(engine, expr, ['x1', 'x2'])
    x1 = np.concatenate([SIGNALLING, [-0.0, 2.5, -2.5, np.inf]])
    x2 = np.array([1.5, -0.5, 2.0, 3.0, -1.0, 0.0, 7.0])
    for args in ((x1, x2), (np.asfortranarray(np.outer(x1, [1.0, 1.0])), np.outer(x2, [1.0, 1.0])),
                 (np.repeat(x1, 2)[::2], x2)):
        want = _bits(ref(*args))
        seen = []
        for state in ('raise', 'warn', 'call', 'print'):
            old_call = np.seterrcall(lambda kind, flag: seen.append(kind))
            try:
                with np.errstate(all=state):
                    before = _state()
                    with warnings.catch_warnings():
                        warnings.simplefilter('error')
                        assert _bits(f(*args)) == want
                    assert _state() == before
            finally:
                np.seterrcall(old_call)
        assert seen == []
    assert capsys.readouterr().out == ''


# --------------------------------------------------------------------------- the general path inside

def test_complex_operands_compute_and_warn_as_in_0_16_0(engine) -> None:
    """A complex operand takes the general path (numpy's complex functions), which warns and
    raises under the caller's error state, inside a compiled call as in a direct one."""
    expr = 'x1 + x2'
    f, ref = engine.as_callable(expr), as_0160(engine, expr)
    z = np.array([complex(np.inf, 0), 1 + 2j])
    w = np.array([complex(-np.inf, 0), 3 - 1j])
    with warnings.catch_warnings(record=True) as caught_ref:
        warnings.simplefilter('always')
        want = ref(z, w)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = f(z, w)
    np.testing.assert_array_equal(got, want)
    assert [str(c.message) for c in caught] == [str(c.message) for c in caught_ref] != []
    with np.errstate(all='raise'):
        with pytest.raises(FloatingPointError):
            ref(z, w)
        with pytest.raises(FloatingPointError):
            f(z, w)
        assert _state()[2] is None
    g, gref = engine.as_callable('sin(x1) * x1 - 2 / x1'), as_0160(engine, 'sin(x1) * x1 - 2 / x1')
    u = np.array([1 + 1j, -2j, 0.5 + 0j])
    np.testing.assert_array_equal(g(u), gref(u))


def test_torch_tensors_give_0_16_0s_values(engine) -> None:
    """A smoke check only: the fast paths are built for numpy arrays and floats, and a tensor
    takes the general path, so a compiled expression gives 0.16.0's values on tensors."""
    torch = require_torch()
    expr = '(x1 - x2) * x1 / (x2 + 2) - sin(x1) + 3 * x2 * exp(-x1) + pow(x1, 2) + abs(x2)'
    f, ref = engine.as_callable(expr), as_0160(engine, expr)
    xs = [torch.tensor(c, dtype=torch.float64)
          for c in np.random.default_rng(3).uniform(-2, 2, (32, 2)).T]
    assert _bits(f(*xs).numpy()) == _bits(ref(*xs).numpy())
