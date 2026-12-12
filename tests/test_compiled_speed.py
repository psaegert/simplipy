"""RELEASE CHECK: a compiled expression evaluates about as fast as the same expression in plain numpy.

SimpliPy's realizations add a dispatch to every operation; this check bounds what that dispatch
costs where it matters most, on float64 data. 300 random expressions over the shipped engine's
operators (a fixed seed; arithmetic most often, as in real expressions) are compiled with
`as_callable` and evaluated on 512 rows of 17 variables, passed as the strided columns `*X.T`. The
reference is the same expression written in plain numpy: Python's operators, numpy's functions
and scipy.special's for the functions numpy lacks. Each expression is timed on both, interleaved,
and the median over expressions of the per-expression ratio (compiled / plain numpy, lower is
better) must stay at or below 1.35.

Why 1.35: on an idle desktop processor, simplipy 0.16.1's compiled expressions measure about 1.30
on this corpus, where 0.16.0's measured about 2.05; simplipy 0.14.7's own compiled expressions,
measured the same way over its operators, about 1.13. The bound leaves room for the timing's
spread around 1.30 (a few percent from run to run) and fails on a return of 0.16.0's dispatch
cost. In a curve-fitting workload, where the compiled function is called many times per fit,
0.16.1's compiled expressions evaluate about as fast as 0.14.7's.

Timing needs a quiet machine, so the check runs only where ``SIMPLIPY_TEST_SPEED`` is set: the CI
job that tests the built wheel sets it, and runs it alone, outside pytest-xdist. That job also
switches off numpy's AVX-512 loops (``NPY_DISABLE_CPU_FEATURES``): on a processor that has
AVX-512, numpy computes most transcendental functions with vector code several times faster than
the platform's libm, whose functions SimpliPy's kernels call so that every host computes the same
bits, and the reference would then measure that choice rather than the dispatch. numpy reads that
variable once, when it is imported, so the check cannot switch the loops off itself: where they
are on, it fails and names the variable rather than bound a ratio against that other reference.
"""
import os
import time
import warnings

import numpy as np
import pytest
import scipy.special

from simplipy import SimpliPyEngine
from simplipy.io import load_config

pytestmark = pytest.mark.skipif(not os.environ.get('SIMPLIPY_TEST_SPEED'),
                                reason='a timing check: set SIMPLIPY_TEST_SPEED to run it')

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SHIPPED = os.path.join(_ROOT, 'assets', 'engines', 'acj-4-llm_0.16', 'config.yaml')

#: The bound on the median ratio (compiled / plain numpy, lower is better; the module docstring
#: says why 1.35).
LIMIT = 1.35
N_EXPRESSIONS, N_ROWS, N_VARIABLES, SEED = 300, 512, 17, 20261211

#: Each operator as plain numpy source: `{0}`, `{1}` are its operands.
PLAIN = {
    '+': '({0} + {1})', '-': '({0} - {1})', '*': '({0} * {1})', '/': '({0} / {1})',
    'neg': '(-{0})', 'inv': '(1 / {0})', 'abs': 'np.abs({0})', 'pow': 'np.power({0}, {1})',
    'rootn': 'np.power({0}, 1 / {1})',
    'sin': 'np.sin({0})', 'cos': 'np.cos({0})', 'tan': 'np.tan({0})', 'asin': 'np.arcsin({0})',
    'acos': 'np.arccos({0})', 'atan': 'np.arctan({0})', 'sinh': 'np.sinh({0})',
    'cosh': 'np.cosh({0})', 'tanh': 'np.tanh({0})', 'asinh': 'np.arcsinh({0})',
    'acosh': 'np.arccosh({0})', 'atanh': 'np.arctanh({0})', 'exp': 'np.exp({0})',
    'log': 'np.log({0})', 'floor': 'np.floor({0})', 'ceil': 'np.ceil({0})',
    'erf': 'special.erf({0})', 'erfc': 'special.erfc({0})',
    'harmonic': '(special.digamma({0} + 1) + np.euler_gamma)', 'max': 'np.maximum({0}, {1})',
    'min': 'np.minimum({0}, {1})', 'mod': 'np.mod({0}, {1})', 'atan2': 'np.arctan2({0}, {1})',
    'besselj': 'special.jv({0}, {1})', 'bessely': 'special.yv({0}, {1})',
    'besseli': 'special.iv({0}, {1})', 'besselk': 'special.kv({0}, {1})',
}
#: How often each group of operators is drawn: the arithmetic most, the rest by group.
GROUPS = ((0.50, ('+', '-', '*', '/')),
          (0.15, ('neg', 'inv', 'abs', 'pow', 'rootn')),
          (0.25, ('sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'asinh',
                  'acosh', 'atanh', 'exp', 'log')),
          (0.10, ('floor', 'ceil', 'erf', 'erfc', 'harmonic', 'max', 'min', 'mod', 'atan2',
                  'besselj', 'bessely', 'besseli', 'besselk')))
#: The integer exponents and indices of `pow` and `rootn`, as expressions write them.
INDICES = ('2', '3', '-1', '-2', '4')


def _engine() -> SimpliPyEngine:
    config = load_config(_SHIPPED)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # a rule-free engine may warn on construction
        return SimpliPyEngine(config['operators'], [], defined_functions=config.get('defined_functions'))


def _expression(rng, arity, n_operators):
    """A random prefix expression with `n_operators` operators, its leaves variables most often
    and numbers otherwise."""
    weights = np.array([w for w, _ in GROUPS])

    def leaf():
        if rng.random() < 0.8:
            return f'x{rng.integers(1, N_VARIABLES + 1)}'
        return str(rng.choice(['2', '3', '0.5', '1.5', '2.718']))

    def tree(budget):
        if budget == 0:
            return [leaf()]
        group = GROUPS[rng.choice(len(GROUPS), p=weights / weights.sum())][1]
        op = str(rng.choice(group))
        if arity[op] == 1:
            return [op] + tree(budget - 1)
        if op in ('pow', 'rootn'):
            return [op] + tree(budget - 1) + [str(rng.choice(INDICES))]
        left = int(rng.integers(0, budget))
        return [op] + tree(left) + tree(budget - 1 - left)
    return tree(n_operators)


def _plain_source(prefix, arity):
    def walk(i):
        token = prefix[i]
        if token in PLAIN:
            args, j = [], i + 1
            for _ in range(arity[token]):
                text, j = walk(j)
                args.append(text)
            return PLAIN[token].format(*args), j
        return (f'({token})' if token.startswith('-') else token), i + 1
    text, end = walk(0)
    assert end == len(prefix)
    return text


def _numpy_avx512() -> str:
    """Whether numpy dispatches its AVX-512 loops here: 'on', 'off' or 'unknown'."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        return 'unknown'
    return 'on' if features.get('X86_V4') or features.get('AVX512_SKX') else 'off'


def _per_call(f, args, loops):
    t0 = time.perf_counter()
    for _ in range(loops):
        f(*args)
    return (time.perf_counter() - t0) / loops


def test_compiled_expressions_are_about_as_fast_as_plain_numpy(capsys) -> None:
    if _numpy_avx512() == 'on':
        pytest.fail("numpy's AVX-512 loops are on, so the plain-numpy reference is not the one this "
                    'check bounds (module docstring): run it with NPY_DISABLE_CPU_FEATURES='
                    '"X86_V4 AVX512_ICL AVX512_SPR" set before Python starts, as the CI job does')
    engine = _engine()
    arity = engine.operator_arity
    assert set(PLAIN) == set(arity), 'every operator of the shipped config has a plain spelling'
    rng = np.random.default_rng(SEED)
    X = rng.uniform(0.5, 3.0, (N_ROWS, N_VARIABLES))
    args = tuple(X.T)  # strided columns, as `f(*X.T)` passes them
    names = [f'x{i}' for i in range(1, N_VARIABLES + 1)]
    namespace = {'np': np, 'special': scipy.special}
    compiled, plain = [], []
    with np.errstate(all='ignore'):
        for _ in range(N_EXPRESSIONS):
            prefix = _expression(rng, arity, int(rng.integers(2, 13)))
            f = engine.as_callable(prefix, names)
            g = eval(f'lambda {", ".join(names)}: {_plain_source(prefix, arity)}', namespace)
            f(*args), g(*args)  # warm both
            # interleaved: each round times one batch of each, so drift hits both alike
            loops = max(1, int(2e-3 / max(_per_call(f, args, 3), _per_call(g, args, 3))))
            tf, tg = [], []
            for _ in range(5):
                tf.append(_per_call(f, args, loops))
                tg.append(_per_call(g, args, loops))
            compiled.append(float(np.median(tf)))
            plain.append(float(np.median(tg)))
    compiled_a, plain_a = np.array(compiled), np.array(plain)
    ratio = float(np.median(compiled_a / plain_a))
    report = (f'compiled-expression speed check, {N_EXPRESSIONS} expressions, {N_ROWS} x '
              f'{N_VARIABLES} strided columns: median per evaluation (info only): compiled '
              f'{np.median(compiled_a) * 1e6:.1f} us, plain numpy {np.median(plain_a) * 1e6:.1f} us; '
              f'median ratio compiled / plain numpy (lower is better, limit {LIMIT}): {ratio:.3f}; '
              f"numpy's AVX-512 loops (info only): {_numpy_avx512()}")
    with capsys.disabled():
        print('\n' + report)
    assert ratio <= LIMIT, report
