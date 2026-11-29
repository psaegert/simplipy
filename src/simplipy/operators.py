"""Numerically safe realizations of the mathematical operators.

Provides the element-wise functions that back the engine's operator tokens: the unary maps
(``neg``, ``inv``, ``abs``, the trig/hyperbolic families, ``exp``, ``log``, ``floor``,
``ceil``, ``erf``, ``erfc``, ``harmonic``), the arithmetic (``add``, ``sub``, ``mul``,
``div``) and the binary functions ``pow`` (``x ** y``, NaN for a negative base under a
non-integer exponent), ``rootn`` (the real n-th root: finite nonzero integer index, odd signed /
even principal), ``max``, ``min``, ``mod``, ``atan2`` and the Bessel functions ``besselj``,
``bessely``, ``besseli`` and ``besselk`` (order first). The retired hyper-operator families
(``mult2``..``div5``, ``pow2``..``pow5``, ``pow1_2``..``pow1_5``) were deleted with the 0.12
clean vocabulary -- their spellings are handled at the conversion boundary, never realized.

EVERY REALIZATION IS THE ENGINE'S OWN KERNEL. On real operands each function evaluates the
float64 kernel the engine's evaluator uses for its token (``simplipy._core``, through
``kernel_unary``/``kernel_binary``), so the deployed value, the constant fold, the miner's
evaluator and the rule judge compute the same bits on every host. The transcendentals come
from the platform's libm (as Python's ``math`` module does), the exact operations are
IEEE-754's, ``harmonic`` is the core's own kernel, and ``erfc`` and the Bessel functions are
scipy 1.18.1's code (``scipy.special.erfc``, ``jv``, ``yv``, ``iv``, ``kv``), carried in the
core, whose elementary functions (``exp``, ``log`` and the complex ones) are the platform's libm
too, so their bits can differ on another libm. Singular inputs give signed infinities or NaN
rather than raising.

Scalars give numpy float64 scalars and array-likes arrays, broadcast like numpy. A torch
tensor takes torch's own functions (the torch branch is torch's arithmetic, not the core's);
a complex operand of an operator that has a complex continuation takes numpy's.
"""
import builtins
import math
from typing import Any
from types import ModuleType
import numpy as np

# The declared surface: the operator realizations that engine configs name
# (`simplipy.operators.sin`, ...). These spellings are normative -- the trust
# model resolves them and shipped config.yaml files reference them.
__all__ = [
    'neg', 'inv', 'div', 'abs',
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan',
    'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
    'exp', 'log', 'rootn', 'pow',
    'add', 'sub', 'mul',
    'floor', 'ceil', 'max', 'min', 'mod', 'harmonic', 'erf', 'erfc', 'atan2',
    'besselj', 'bessely', 'besseli', 'besselk',
]

_torch_module: ModuleType | None = None
_torch_checked = False


def _is_tensor(x: Any) -> bool:
    """Is `x` a torch tensor, a subclass included (`torch.nn.Parameter`)? Read off the type's
    MRO, so torch is never imported to answer it."""
    return any(t.__name__ == 'Tensor' and t.__module__ == 'torch' for t in type(x).__mro__)


def _torch_of(*xs: Any) -> ModuleType | None:
    """The torch module if any operand is a torch tensor (torch imported on first use), else
    None."""
    global _torch_module, _torch_checked
    if not any(_is_tensor(x) for x in xs):
        return None
    if not _torch_checked:
        try:
            import torch  # type:ignore
            _torch_module = torch
        except ImportError:
            _torch_module = None
        _torch_checked = True
    if _torch_module is None:
        raise ImportError("PyTorch is required to process torch tensors")
    return _torch_module


def _torch_pair(torch: ModuleType, a: Any, b: Any,
                floating: bool = False) -> tuple[Any, Any]:
    """Both operands as tensors, a non-tensor one taking the other's dtype and device (with
    `floating`, an integer dtype becomes torch's default float). Either operand may be the
    tensor, a subclass included, and a tensor operand keeps its gradient."""
    ref = a if _is_tensor(a) else b
    dtype = ref.dtype
    if floating and not ref.is_floating_point():
        dtype = torch.get_default_dtype()

    def as_tensor(v: Any) -> Any:
        if _is_tensor(v):
            return v if v.dtype == dtype else v.to(dtype)
        return torch.as_tensor(v, dtype=dtype, device=ref.device)
    return as_tensor(a), as_tensor(b)


_F64 = np.dtype(np.float64)
#: Scalars that are already float64 values (`np.float64` is a `float`).
_FLOATS = (float, np.float64)
_core_module: ModuleType | None = None


def _load_core() -> ModuleType:
    """The compiled core, imported on first use (`import simplipy` never needs it)."""
    global _core_module
    if _core_module is None:
        from simplipy import _core as core
        _core_module = core
    return _core_module


def _f64(x: Any) -> np.ndarray:
    """`x` as a float64 array. A complex operand is refused: the kernels are real."""
    if type(x) is np.ndarray and x.dtype == _F64:
        return x
    if np.iscomplexobj(x):
        raise TypeError('this operator is defined on the real numbers; got a complex operand')
    return np.asarray(x, dtype=np.float64)


def _contiguous(a: np.ndarray, shape: tuple) -> np.ndarray:
    """`a` laid out for the kernel: a one-element operand flat (the kernel broadcasts it
    without a copy; a 0-d array has no shape to hand a buffer), any other at `shape`,
    C-contiguous."""
    if a.size == 1:
        return a.reshape(1)
    if a.shape != shape:
        a = np.broadcast_to(a, shape)
    return a if a.flags.c_contiguous else np.ascontiguousarray(a)


def _kernel1(name: str, x: Any) -> Any:
    """The engine's float64 kernel `name` (``simplipy._core``) on `x`, element-wise, with the
    GIL released for large arrays. A scalar takes the kernel's scalar entry and gives a numpy
    float64."""
    core = _core_module or _load_core()
    if isinstance(x, _FLOATS):
        return np.float64(core.kernel_unary_scalar(name, x))
    a = _f64(x)
    if a.ndim == 0:
        return np.float64(core.kernel_unary_scalar(name, float(a)))
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    out = np.empty(a.shape, dtype=np.float64)
    core.kernel_unary(name, a, out)
    return out


def _kernel2(name: str, x: Any, y: Any) -> Any:
    """The binary kernel `name` over the numpy broadcast of `x` and `y`, as `_kernel1`."""
    core = _core_module or _load_core()
    if isinstance(x, _FLOATS) and isinstance(y, _FLOATS):
        return np.float64(core.kernel_binary_scalar(name, x, y))
    a, b = _f64(x), _f64(y)
    if a.ndim == 0 and b.ndim == 0:
        return np.float64(core.kernel_binary_scalar(name, float(a), float(b)))
    shape = a.shape if a.shape == b.shape else np.broadcast_shapes(a.shape, b.shape)
    out = np.empty(shape, dtype=np.float64)
    core.kernel_binary(name, _contiguous(a, shape), _contiguous(b, shape), out)
    return out[()] if out.ndim == 0 else out


def _plain(x: Any) -> bool:
    """A float scalar or a float64 array: neither a tensor nor complex, no test needed."""
    return isinstance(x, _FLOATS) or (type(x) is np.ndarray and x.dtype == _F64)


def _unary(token: str, x: Any, torch_name: str, complex_fn: Any = None) -> Any:
    """A unary realization: torch's `torch_name` on a tensor, `complex_fn` (numpy's) on a
    complex operand where the function has a complex continuation, else the core's kernel."""
    if not _plain(x):
        torch = _torch_of(x)
        if torch is not None:
            return getattr(torch, torch_name)(x)
        if complex_fn is not None and np.iscomplexobj(x):
            return complex_fn(x)
    return _kernel1(token, x)


def _binary(token: str, a: Any, b: Any, torch_fn: Any, complex_fn: Any = None) -> Any:
    """A binary realization: `torch_fn(torch, a, b)` on tensors, `complex_fn` on a complex
    operand where the function has a complex continuation, else the core's kernel."""
    if not (_plain(a) and _plain(b)):
        torch = _torch_of(a, b)
        if torch is not None:
            return torch_fn(torch, a, b)
        if complex_fn is not None and (np.iscomplexobj(a) or np.iscomplexobj(b)):
            return complex_fn(a, b)
    return _kernel2(token, a, b)


# ------------------------------------------------------------------ arithmetic

def neg(x: float) -> float:
    """Return the element-wise negation of x."""
    if not _plain(x) and (_torch_of(x) is not None or np.iscomplexobj(x)):
        return -x
    return _kernel1('neg', x)


def inv(x: float) -> float:
    """Return the element-wise multiplicative inverse of x (IEEE: ``1/+0 = +inf``,
    ``1/-0 = -inf``)."""
    if not _plain(x) and (_torch_of(x) is not None or np.iscomplexobj(x)):
        return 1 / x
    return _kernel1('inv', x)


def add(x: float, y: float) -> float:
    """Return the element-wise sum x + y."""
    return _binary('+', x, y, lambda t, a, b: a + b, lambda a, b: np.add(a, b))


def sub(x: float, y: float) -> float:
    """Return the element-wise difference x - y."""
    return _binary('-', x, y, lambda t, a, b: a - b, lambda a, b: np.subtract(a, b))


def mul(x: float, y: float) -> float:
    """Return the element-wise product x * y."""
    return _binary('*', x, y, lambda t, a, b: a * b, lambda a, b: np.multiply(a, b))


def div(x: float, y: float) -> float:
    """Return the element-wise division of x by y (IEEE: the sign of a zero divisor
    participates, ``1/-0 = -inf``; ``0/0 = nan``)."""
    if not (_plain(x) and _plain(y)):
        if _torch_of(x, y) is not None:
            return x / y
        if np.iscomplexobj(x) or np.iscomplexobj(y):
            with np.errstate(divide='ignore', invalid='ignore'):
                return np.divide(x, y)
    return _kernel2('/', x, y)


def abs(x: float) -> float:
    """Return the element-wise absolute value of x (``+0`` at either zero). A Python scalar
    keeps its own type, an int staying an int; a list or a tuple gives an array; a complex
    operand gives its magnitude."""
    torch = _torch_of(x)
    if torch is not None:
        return torch.abs(x)
    if isinstance(x, (list, tuple)):
        x = np.asarray(x)  # an array-like gives an array, as every other realization's does
    if isinstance(x, np.ndarray):
        return np.abs(x) if np.iscomplexobj(x) else _kernel1('abs', x)
    if isinstance(x, complex):
        return (x.real ** 2 + x.imag ** 2) ** 0.5
    # an exact operation: the scalar's own abs gives the kernel's bits in its own type
    return builtins.abs(x)


# ------------------------------------------------------------------ transcendentals

def sin(x: float) -> float:
    """Return the element-wise sine of x."""
    return _unary('sin', x, 'sin', np.sin)


def cos(x: float) -> float:
    """Return the element-wise cosine of x."""
    return _unary('cos', x, 'cos', np.cos)


def tan(x: float) -> float:
    """Return the element-wise tangent of x."""
    return _unary('tan', x, 'tan', np.tan)


def asin(x: float) -> float:
    """Return the element-wise inverse sine of x."""
    return _unary('asin', x, 'asin', np.arcsin)


def acos(x: float) -> float:
    """Return the element-wise inverse cosine of x."""
    return _unary('acos', x, 'acos', np.arccos)


def atan(x: float) -> float:
    """Return the element-wise inverse tangent of x."""
    return _unary('atan', x, 'atan', np.arctan)


def sinh(x: float) -> float:
    """Return the element-wise hyperbolic sine of x."""
    return _unary('sinh', x, 'sinh', np.sinh)


def cosh(x: float) -> float:
    """Return the element-wise hyperbolic cosine of x."""
    return _unary('cosh', x, 'cosh', np.cosh)


def tanh(x: float) -> float:
    """Return the element-wise hyperbolic tangent of x."""
    return _unary('tanh', x, 'tanh', np.tanh)


def asinh(x: float) -> float:
    """Return the element-wise inverse hyperbolic sine of x."""
    return _unary('asinh', x, 'asinh', np.arcsinh)


def acosh(x: float) -> float:
    """Return the element-wise inverse hyperbolic cosine of x."""
    return _unary('acosh', x, 'acosh', np.arccosh)


def atanh(x: float) -> float:
    """Return the element-wise inverse hyperbolic tangent of x."""
    return _unary('atanh', x, 'atanh', np.arctanh)


def exp(x: float) -> float:
    """Return the element-wise exponential of x."""
    return _unary('exp', x, 'exp', np.exp)


def log(x: float) -> float:
    """Return the element-wise natural logarithm of x."""
    return _unary('log', x, 'log', np.log)


# ------------------------------------------------------------------ powers and roots

def _rootn_table(xp: ModuleType, x, n):  # type: ignore[no-untyped-def]
    """`rootn`'s table over one array namespace (here torch's), for arrays `x`, `n`."""
    k = xp.where((n == xp.floor(n)) & xp.isfinite(n) & (n != 0), xp.abs(n), math.nan)  # |index|, NaN if invalid
    mag = xp.abs(x) ** (1.0 / k)
    odd = xp.remainder(k, 2) == 1
    root = xp.where(odd, xp.copysign(mag, x), xp.where(x < 0, math.nan, mag))  # odd: signed, even: principal
    root = xp.where(k == 1, x, root)                                           # unit index: identity, exactly
    out = xp.where(n < 0, 1.0 / root, root)                                    # negative index: reciprocal
    return xp.where(xp.isnan(k), math.nan, out)


def rootn(x: float, n: float) -> float:
    """Return the real n-th root of x: IEEE-754 rootn's cells, honest for EVERY integer index.

    * n odd:  the signed root, total on R (``rootn(-8, 3) = -2``) and odd at zero as
      everywhere else (``rootn(-0, 3) = -0``, so ``rootn(-0, -3) = -inf``);
    * n even: the principal root, NaN on negatives, ``+0`` at either zero; the value of
      ``pow(x, 1/n)`` except at n = 2, where ``pow(x, 0.5)`` is numpy's ``sqrt``: that keeps
      ``-0`` (``rootn(-0, 2) = +0``) and is correctly rounded, which the libm's
      ``pow(x, 0.5)`` is not at about 0.09% of points (one ulp apart);
    * n == 1: the identity; n negative: ``1 / rootn(x, -n)``; n == 0 or a non-integer
      index: NaN (invalid operation).

    The value is ``pow(|x|, 1/|n|)`` with ``1/|n|`` rounded to a double, the sign restored at
    an odd index, so it is not correctly rounded as IEEE-754's recommended ``rootn`` is: within
    ``pow``'s own error where ``|n|`` is a power of two, and otherwise up to about
    ``|ln x| 2^-53 / |n|`` more, relative (measured: 120 ulp at n = 3, 73 at 5, 37 at 10, near
    the subnormals).

    One semantics, five surfaces: this realization (the core's kernel), ``numeric.rs``,
    ``interval.rs`` and both ``hiprec.rs`` evaluators implement the same table, pinned
    against each other by the cross-evaluator parity tests. Scalars give a Python float.
    """
    torch = None if (_plain(x) and _plain(n)) else _torch_of(x, n)
    if torch is not None:
        xt, nt = _torch_pair(torch, x, n, floating=True)
        return _rootn_table(torch, xt, nt)
    out = _kernel2('rootn', x, n)
    return out if np.ndim(out) > 0 else float(out)


def pow(x: float, y: float) -> float:
    """Return x raised to the power of y, element-wise: C's ``pow``, except that a negative
    base, ``-inf`` included, under a finite non-integer exponent is NaN (the real-analysis
    reading; C99 gives ``pow(-inf, 0.5) = inf``). A zero base under a finite non-integer
    exponent gives +0 (or +inf for a negative exponent) whatever the zero's sign, and integer
    exponents keep IEEE's signed results (``pow(-0, 3) = -0``). At the exponents numpy computes
    without ``pow`` the value is numpy's ``array ** scalar``: ``x*x`` at 2, ``1/x`` at -1,
    ``sqrt(x)`` at 0.5 (so ``pow(-0, 0.5) = -0``), 1 at 0 and ``x`` at 1. A tensor has the same
    cells (NaN, infinities, zeros and their signs); its finite values are torch's arithmetic, a
    unit off numpy's on some doubles (torch's float64 sqrt on the CPU is MKL's, not correctly
    rounded)."""
    if not (_plain(x) and _plain(y)):
        torch = _torch_of(x, y)
        if torch is not None:
            xt, yt = _torch_pair(torch, x, y)
            nonint = torch.isfinite(yt) & (yt != torch.floor(yt))
            half = yt == 0.5
            # a zero base under a finite non-integer exponent other than 0.5 reads as +0
            out = torch.pow(torch.where((xt == 0) & nonint & ~half, torch.zeros_like(xt), xt), yt)
            # at 0.5 the value is torch's sqrt, with numpy's cells (pow(-0, 0.5) = -0; torch.pow
            # gives +0); the base is replaced by 1 where the exponent is not 0.5, so no NaN of
            # the branch not taken reaches a gradient
            out = torch.where(half, torch.sqrt(torch.where(half, xt, torch.ones_like(xt))), out)
            # a -inf base under a finite non-integer exponent is NaN (torch, as C99, gives inf)
            return torch.where((xt == -torch.inf) & nonint, torch.full_like(out, float('nan')), out)
        if np.iscomplexobj(x) or np.iscomplexobj(y):
            return np.power(x, y)
    return _kernel2('pow', x, y)


# ------------------------------------------------------------------ the 0.15 operators


def floor(x: Any) -> Any:
    """The largest integer not above x, element-wise (exact; ``floor(-0) = -0``, infinities
    and NaN unchanged)."""
    return _unary('floor', x, 'floor')


def ceil(x: Any) -> Any:
    """The smallest integer not below x, element-wise (exact; ``ceil(-0.5) = -0``)."""
    return _unary('ceil', x, 'ceil')


def max(a: Any, b: Any) -> Any:
    """The larger of a and b, element-wise: IEEE 754-2019 ``maximum``. NaN if either operand
    is NaN, and -0 < +0, so ``max(-0, +0) = max(+0, -0) = +0``: commutative bit for bit
    (``np.maximum`` returns its second operand on a zero tie)."""
    def torch_max(torch: ModuleType, a: Any, b: Any) -> Any:
        at, bt = _torch_pair(torch, a, b)
        return torch.where((at == bt) & (at == 0), at + bt, torch.maximum(at, bt))
    return _binary('max', a, b, torch_max)


def min(a: Any, b: Any) -> Any:
    """The smaller of a and b, element-wise: IEEE 754-2019 ``minimum``. NaN if either operand
    is NaN, and -0 < +0, so ``min(-0, +0) = min(+0, -0) = -0``: commutative bit for bit."""
    def torch_min(torch: ModuleType, a: Any, b: Any) -> Any:
        at, bt = _torch_pair(torch, a, b)
        return torch.where((at == bt) & (at == 0), -((-at) + (-bt)), torch.minimum(at, bt))
    return _binary('min', a, b, torch_min)


def mod(a: Any, b: Any) -> Any:
    """The remainder of a by b with the sign of the divisor, element-wise: ``np.mod`` on
    float64 (Python's ``%``). ``mod(-7, 3) = 2``, ``mod(7, -3) = -2``; NaN for a zero divisor
    (integer operands too: they are taken as float64) and for an infinite dividend; a zero
    result takes the divisor's sign; ``mod(3, inf) = 3``, ``mod(-3, inf) = inf``,
    ``mod(3, -inf) = -inf``, ``mod(-3, -inf) = -3``; a tiny negative dividend can give b
    itself (``mod(-1e-20, 3) = 3``, the correctly rounded 3 - 1e-20)."""
    def torch_mod(torch: ModuleType, a: Any, b: Any) -> Any:
        # integer operands are taken as floats, as the kernel takes them as float64 (an integer
        # tensor's fmod by zero raises)
        at, bt = _torch_pair(torch, a, b, floating=True)
        m = torch.fmod(at, bt)  # numpy's npy_remainder, step for step
        m = torch.where((m != 0) & ((bt < 0) != (m < 0)), m + bt, m)
        return torch.where(m == 0, torch.copysign(torch.zeros_like(m), bt), m)
    return _binary('mod', a, b, torch_mod)


def harmonic(x: Any) -> Any:
    """The harmonic number H(x) = digamma(x + 1) + euler_gamma, element-wise:
    ``H(n) = 1 + 1/2 + ... + 1/n`` and ``H(x) - H(x - 1) = 1/x``.

    The core's own kernel (the literal ``digamma(x + 1) + euler_gamma`` loses every digit near
    0, where it is exactly 0 on ``|x| < 1e-17``): within 0.53 ulp of the true value on
    x > -1, except on 1e-320 < |x| < 1e-306, where the double-double's low word falls below
    the subnormals and the error reaches 1.5 ulp (1.48 measured); below -1 within one ulp plus
    2^-58 of the larger reflection term (H's zero between two poles is where those cancel).
    ``H(+-0) = +-0``, ``H(+inf) = +inf``, ``H(-inf) = nan``, and NaN at every negative integer,
    where H has a pole whose one-sided limits differ. The torch branch is torch's digamma, whose
    accuracy is torch's, near 0 and elsewhere (it gives ``H(1) = 0.9999999999999999``)."""
    torch = _torch_of(x)
    if torch is not None:
        xt = x if x.is_floating_point() else x.to(torch.get_default_dtype())
        pole = (xt < 0) & (xt == torch.floor(xt))
        h = torch.where(pole, torch.full_like(xt, math.nan), torch.special.digamma(xt + 1) + np.euler_gamma)
        return torch.where(xt == 0, xt, h)
    return _kernel1('harmonic', x)


def erf(x: Any) -> Any:
    """The error function, element-wise: ``erf(+-0) = +-0``, ``erf(+-inf) = +-1``, and exactly
    +-1 in float64 beyond about |x| = 5.92 (from the platform's libm)."""
    return _unary('erf', x, 'erf')


def erfc(x: Any) -> Any:
    """The complementary error function ``1 - erf(x)``, element-wise: scipy 1.18.1's
    ``scipy.special.erfc`` (Cephes), carried in the core, its bits scipy's where measured.
    ``erfc(+-0) = 1``, ``erfc(+inf) = 0``, ``erfc(-inf) = 2``; exactly 2.0 in float64 at and below
    x = -5.863584748755168, and 0.0 at and above x = 26.64174755704633 (subnormal from about
    x = 26.55, where the true value is still positive)."""
    return _unary('erfc', x, 'erfc')


def atan2(y: Any, x: Any) -> Any:
    """The angle of the point (x, y) in [-pi, pi], element-wise, argument order as numpy's
    ``arctan2(y, x)`` (from the platform's libm, with C99's cells: ``atan2(+-0, +0) = +-0``,
    ``atan2(+-0, -0) = +-pi``, ``atan2(+-0, x < 0) = +-pi``, ``atan2(+-inf, +-inf) = +-pi/4``
    or ``+-3pi/4``; so -pi is the angle of a negative zero y on the negative x axis)."""
    def torch_atan2(torch: ModuleType, a: Any, b: Any) -> Any:
        at, bt = _torch_pair(torch, a, b)
        return torch.atan2(at, bt)
    return _binary('atan2', y, x, torch_atan2)


def besselj(nu: Any, x: Any) -> Any:
    """The Bessel function of the first kind J_nu(x) of real order nu, element-wise.

    The core carries scipy 1.18.1's ``scipy.special.jv`` code (AMOS, with the reflection
    through Y for a negative order and Cephes where AMOS fails), and so scipy's accuracy. Its
    bits are scipy's where measured, not on every platform: on the development host (Linux,
    glibc 2.43) none of the 167,361 points of the repository grid differ, and another host
    measured 65 of them apart, by at most 30 ulp. Accuracy: measured against 50-digit mpmath on
    nu in [0, 50], x in [0, 100], within 1.4e-14 absolute (6.1e-15 the largest error found).
    In ulps of the value the median is about 8 at an integer order and 17 at a non-integer
    one, and the error reaches about 7,000 ulp where J_nu is small, 0.1 away from one of its
    zeros (6,853 ulp at ``J_38.13958621743932(98.89217889943711)``, 0.1003 from a zero). NaN
    for a non-integer order of a negative argument (the value is complex there) and for an
    infinite argument; ``J_0(0) = 1``, ``J_nu(0) = 0`` for nu > 0 and for a negative integer
    nu, ``J_nu(0) = +-inf`` for a negative non-integer nu, with the sign of
    ``1/Gamma(nu + 1)`` (``J_-0.5(0) = inf``, ``J_-1.5(0) = -inf``); at an infinite order of
    either sign, 0 on 0 <= x <= 2 and NaN elsewhere. Torch has no Bessel function
    of real order, so a tensor is evaluated by the same kernel on the host and returned as a
    tensor of its dtype and device (not differentiable)."""
    def torch_besselj(torch: ModuleType, a: Any, b: Any) -> Any:
        at, bt = _torch_pair(torch, a, b)
        host = lambda t: t.detach().to('cpu', torch.float64).numpy()  # noqa: E731
        return torch.as_tensor(besselj(host(at), host(bt)), dtype=at.dtype, device=at.device)
    return _binary('besselj', nu, x, torch_besselj)


def _on_host(fn: Any) -> Any:
    """A torch branch for a function torch has no real-order kernel of: the operands evaluated
    by the core's kernel on the host, the result a tensor of their dtype and device (not
    differentiable)."""
    def branch(torch: ModuleType, a: Any, b: Any) -> Any:
        at, bt = _torch_pair(torch, a, b)
        host = lambda t: t.detach().to('cpu', torch.float64).numpy()  # noqa: E731
        return torch.as_tensor(fn(host(at), host(bt)), dtype=at.dtype, device=at.device)
    return branch


def bessely(nu: Any, x: Any) -> Any:
    """The Bessel function of the second kind Y_nu(x) of real order nu, element-wise: scipy
    1.18.1's ``scipy.special.yv`` (AMOS, through the Hankel functions, with the reflection or the
    rotation through J for a negative order and Cephes where AMOS fails), carried in the core, its
    bits scipy's where measured. NaN at x < 0 (Y has no real value there, at any order), at
    x = +inf, and at an infinite order with x > 0; at x = 0, -inf for nu >= 0 (+inf included) and
    the reflection or rotation of it below (``yv(-1, 0) = inf``, ``yv(-0.5, 0) = -inf``,
    ``yv(-inf, 0) = -inf``); -inf where the value passes the doubles near 0, and at every order
    >= 0 below x = 2.2250738585072014e-305 (AMOS's cut: the true value of Y_0 there is about
    -447), where a negative order takes the reflection or rotation of it
    (``yv(-1, 1e-306) = inf``, ``yv(-0.5, 1e-306) = -4.9e136``); +-0 on about 7.16e8 <= x <= 2^51
    at orders from about 85.93 (and integer orders to -86) up to an order that grows with x
    (about 2.7e6 at x = 7.2e8, 1.9e8 at 1e9, 0.99 x from 1e12; past it the value is finite again
    or -inf), where the true magnitude is about sqrt(2/(pi x)). At a nonzero order below about
    1.77e-309 in magnitude (where the rotation's division by sin(pi nu) overflows) scipy's Y
    leaves the function on 0 < x < 2: +-inf, 0, or far off (``yv(5e-324, 2) = -1.9e306``;
    Y_0(2) is 0.51). Torch has no Bessel function of real order, so a tensor is evaluated
    by the same kernel on the host and returned as a tensor of its dtype and device (not
    differentiable)."""
    return _binary('bessely', nu, x, _on_host(bessely))


def besseli(nu: Any, x: Any) -> Any:
    """The modified Bessel function of the first kind I_nu(x) of real order nu, element-wise:
    scipy 1.18.1's ``scipy.special.iv`` (Cephes: Temme's method, the uniform expansion above
    order 50), carried in the core, its bits scipy's where measured. ``I_-n = I_n`` and
    ``I_n(-x) = (-1)^n I_n(x)`` at an integer order; NaN for a non-integer order at x < 0 (the
    value is complex there) and at an infinite argument; ``I_0(0) = 1``, ``I_nu(0) = 0`` for
    nu > 0 and for a negative integer nu, +inf for a negative non-integer nu (scipy's cell,
    whatever the sign of the pole); +inf past the doubles (from about x = 714 at order 0); 0 at
    an infinite order and a finite argument (NaN at x = +-inf, as at every order); NaN near 0 at
    orders to 50 in magnitude, at every argument below about 1.1e-308 and at scattered ones up to
    6e-307 (above order 50 the uniform expansion gives 0 or +-inf there instead), and 0 near 0
    below order 50 wherever the Wronskian's K_nu+1(x) overflows (``iv(0.5, 1e-250)`` is 0, the
    true value 8.0e-126). Torch: on the host, as ``bessely``."""
    return _binary('besseli', nu, x, _on_host(besseli))


def besselk(nu: Any, x: Any) -> Any:
    """The modified Bessel function of the second kind K_nu(x) = K_-nu(x) of real order nu,
    element-wise: scipy 1.18.1's ``scipy.special.kv`` (AMOS), carried in the core, its bits
    scipy's where measured. +inf at x = +-0 (at every order, NaN and +-inf included) and below
    x = 2.2250738585072014e-305 (AMOS's cut: the true value of K_0 there is about 702), NaN at
    x < 0 and at an infinite order with x > 0, 0 past x = 710 (1 + |nu|) and wherever AMOS's
    value underflows (from about x = 697.87 at order 0, where the true value is about 4e-305);
    at x = +inf, 0, and NaN past order 2.53e305 (where ``710 (1 + |nu|)`` overflows). At a
    nonzero order below about 1.77e-309 in magnitude scipy's K leaves the function on 0 < x < 2:
    +inf or NaN (``kv(5e-324, 1)`` is NaN, K_0(1) = 0.42).
    Torch: on the host, as ``bessely``."""
    return _binary('besselk', nu, x, _on_host(besselk))
