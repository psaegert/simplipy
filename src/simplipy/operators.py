"""Numerically safe realizations of the mathematical operators.

Provides the element-wise functions that back the engine's operator tokens: the unary maps
(``neg``, ``inv``, ``abs``, the trig/hyperbolic families, ``exp``, ``log``, ``floor``,
``ceil``, ``erf``, ``erfc``, ``harmonic``), the arithmetic (``add``, ``sub``, ``mul``,
``div``) and the binary functions ``pow`` (``x ** y``, NaN for a negative base under a
non-integer exponent), ``rootn`` (the real n-th root: finite nonzero integer index, odd signed /
even principal), ``max``, ``min``, ``mod``, ``atan2`` and the Bessel functions ``besselj``,
``bessely``, ``besseli`` and ``besselk`` (order first). The retired hyper-operator families
(``mult2``..``div5``, ``pow2``..``pow5``, ``pow1_2``..``pow1_5``) have no realization here.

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

THE FAST PATHS. Every call first tests its operands' exact types. A FLOAT64 ARRAY below is
exactly an ``np.ndarray`` (no subclass: no ``np.matrix``, no masked array) whose dtype is float64
in the machine's byte order without metadata, read-only and zero-size ones included; a FAST
SCALAR is a ``float``, an ``np.float64``, or a Python ``int`` (not a ``bool``) from -2^53 to 2^53,
which is a double and is read as that double.

* The exact operations ``add``, ``sub``, ``mul``, ``div`` and ``neg`` evaluate numpy's ufunc
  (``np.add``, ``np.subtract``, ``np.multiply``, ``np.divide``, ``np.negative``) where an operand
  is a float64 array of at most one dimension or C-contiguous (0-d included) and the other is one
  too or a fast scalar. They are IEEE 754's correctly rounded operations, so the values are the
  kernel's, bit for bit, with one exception: the payload (and sign) of a NaN computed from two NaN
  operands, which IEEE 754 leaves open. Measured on x86-64, numpy's ``add`` and ``mul`` keep the
  first operand's NaN, as the kernel's scalar entry does (and its array entry on a one-element
  operand), where the kernel's array entry keeps the second's on longer arrays (all 12 ordered
  pairs of four distinct NaNs differ); ``sub`` and ``div`` agree. So the kernel's two entries
  already disagreed on that payload before the fast path. The fast path never warns or raises,
  as the kernel never does: it runs under ``np.errstate(all='ignore')``, whatever error state the
  caller set (``np.seterr``, ``np.errstate``, ``np.seterrcall``).
* ``abs``, ``floor`` and ``ceil`` evaluate numpy's ufunc (``np.abs``, ``np.floor``,
  ``np.ceil``) on a float64 array of one dimension, or of more and C-contiguous: bit for bit the
  kernel's array entry, zeros, infinities, subnormals and a NaN's sign and payload included (both
  quiet a signalling NaN alike). A float64 array of another layout goes to the kernel on a C-order
  copy, as below; a 0-d array takes the general path, which gives its value to the kernel's scalar
  entry, and that entry returns a signalling NaN as it is. numpy's ``floor`` and ``ceil`` flag a
  signalling NaN as an invalid operation, so this fast path, too, runs under
  ``np.errstate(all='ignore')``.
* Every other kernel function (``inv``, the transcendentals, ``erf``, ``erfc``, ``harmonic``,
  ``pow``, ``rootn``, ``max``, ``min``, ``mod``, ``atan2`` and the Bessel functions) hands a
  float64 array of one or more dimensions (any layout: one that is not C-contiguous is copied to
  C order first, as the general path copies it) straight to its kernel, beside a second one of
  its shape or a fast scalar: the same kernel and the same bits as the general path. (numpy's
  ``maximum`` and ``minimum`` are not the kernel's on a tie of zeros: ``np.maximum(+0, -0)`` is
  -0 and ``np.minimum(-0, +0)`` is +0, where the kernel's ``max`` gives +0 and its ``min`` -0 in
  either order.)
* A pair of fast scalars, not two Python ``int`` operands, takes the kernel's scalar entry, as
  the general path does, and ``neg`` and the unary kernel functions other than ``abs`` take it for
  a ``float`` or an ``np.float64``: the same bits and type as the general path's.
* Everything else takes the GENERAL PATH described above, unchanged: a torch tensor, a complex
  operand, a float32 array or an ``np.float32`` or ``np.int64`` scalar, a Python ``int`` beyond
  2^53, two Python ``int`` operands, a list, a ``bool``, an array subclass, a non-native byte
  order, and, for the exact operations, a float64 array of two or more dimensions that is not
  C-contiguous (so a result is laid out in C order, as the general path lays it out).

A compiled expression (:meth:`simplipy.SimpliPyEngine.code_to_lambda`, ``as_callable``) of an
engine whose every realization is one of these functions, called with a numpy array (exactly an
``np.ndarray``) as its first argument, runs under ``np.errstate(all='ignore')`` entered once per
call instead of once per operation. Its code then runs bound to the COMPILED-CALL VARIANTS of
``add``, ``sub``, ``mul``, ``div``, ``neg``, ``abs``, ``floor`` and ``ceil``, bound once per engine
in place of the public functions: the same tests and paths, the fast path calling the bare
ufunc without asking for the error state. Inside such a call the general path still runs under
the error state of the compiled function's caller. A call whose first argument is anything else
(a tensor, a scalar) runs the public functions, as direct calls do. Either way every realization
gives the values, warnings and exceptions of a direct call. An engine whose config names any
other callable keeps its warnings and raising: its compiled functions are not wrapped, and call
the public functions.
"""
import builtins
import contextvars
import functools
import inspect
import keyword
import math
import sys
from typing import Any, Callable
from types import FunctionType, ModuleType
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


# ------------------------------------------------------------------ the fast paths

_ndarray = np.ndarray
_np_float64 = np.float64
#: Every Python int of at most this magnitude is a double: the fast paths read it as that
#: double, the value the general path converts it to.
_EXACT_INT = 2 ** 53

#: Inside a compiled call that ignores numpy's floating-point errors (`_compiled_call`): the
#: context of the compiled function's caller, in a copy of which the general path runs, under the
#: caller's numpy error state; None outside one. The exact operations' fast path calls the bare
#: ufunc there.
_COMPILED_CALLER: contextvars.ContextVar[contextvars.Context | None] = contextvars.ContextVar(
    'simplipy_compiled_caller', default=None)

#: The compiled-call variants of the realizations that have one (``add``, ``sub``, ``mul``,
#: ``div``, ``neg``, ``abs``, ``floor``, ``ceil``), by name: the public function's own tests, with
#: the bare ufunc on its fast path and no test of `_COMPILED_CALLER`. They run only where a
#: compiled call has set numpy to ignore every floating-point error: `_compiled_namespace` binds
#: them in place of the public functions for the compiled function `_compiled_call` runs there.
_COMPILED_VARIANTS: dict[str, Callable[..., Any]] = {}


def _plain_f64(dtype: np.dtype) -> bool:
    """Is `dtype` float64 in the machine's byte order, without metadata? (``>f8`` on a
    little-endian machine compares unequal to float64; a dtype with metadata compares equal, and
    numpy's ufuncs carry the metadata to their result.) The fast paths test ``dtype is _F64``
    first, inline: an unpickled array's dtype is an equal float64 that is not that object."""
    return dtype is _F64 or (dtype == _F64 and dtype.metadata is None)


#: One-element float64 buffers, read-only, of the fast scalars the binary kernels have broadcast,
#: by value: a compiled expression's numbers (``pow(x, 2)``) recur on every call. A zero (+0 and -0
#: are one key) and NaN (no key) are built each time, and the first 256 values are kept.
_ONE_ELEMENT: dict[float, np.ndarray] = {}


def _one_element(v: float) -> np.ndarray:
    """`v`, a double, as a one-element float64 buffer: ``np.array((v,), dtype=np.float64)``."""
    a = _ONE_ELEMENT.get(v)
    if a is None or v == 0:
        a = np.array((v,), dtype=np.float64)
        if v == v and v != 0 and len(_ONE_ELEMENT) < 256:
            a.flags.writeable = False
            _ONE_ELEMENT[v] = a
    return a


def _fast_scalar(v: Any) -> bool:
    """Is `v` a fast scalar: a ``float``, an ``np.float64``, or a Python ``int`` (not a ``bool``)
    from -2^53 to 2^53?"""
    t = type(v)
    return t is float or t is _np_float64 or (t is int and -_EXACT_INT <= v <= _EXACT_INT)


# The fast paths are their whole cost beside a kernel of a few hundred elements, so their tests
# are written out inline rather than called. A PLAIN FLOAT64 ARRAY there is exactly an
# `np.ndarray` (`type(v) is _ndarray`) whose dtype is plain float64 (`_plain_f64`, its common case
# `is _F64` first); the exact operations take one of at most one dimension or C-contiguous (so
# numpy's ufunc lays its result out in C order, as the general path does). Every operand pair the
# fast path does not take ends in the general path (the decorated function, kept as
# ``__wrapped__``): called as it is, or, inside a compiled call, in a copy of the compiled
# function's caller's context (`_COMPILED_CALLER`), so a complex operand's numpy function warns
# or raises under the caller's error state, as in a direct call. Each factory also registers the
# realization's compiled-call variant (`_COMPILED_VARIANTS`): the same tests, written out again,
# with the bare ufunc where the public function tests the error state first.

def _exact_unary(ufunc: np.ufunc, token: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Give an exact unary operation (`neg`) numpy's `ufunc` on a plain float64 array and the
    kernel's scalar entry `token` on a ``float`` or an ``np.float64`` (as the general path computes
    one), the general path on every other operand."""
    def decorate(general: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(general)
        def realization(x: Any) -> Any:
            tx = type(x)
            if tx is _ndarray:
                if (x.ndim <= 1 or x.flags.c_contiguous) and ((d := x.dtype) is _F64 or _plain_f64(d)):
                    if _COMPILED_CALLER.get() is None:
                        with np.errstate(all='ignore'):
                            return ufunc(x)
                    return ufunc(x)
            elif tx is float or tx is _np_float64:
                return _np_float64((_core_module or _load_core()).kernel_unary_scalar(token, x))
            caller = _COMPILED_CALLER.get()
            return general(x) if caller is None else caller.copy().run(general, x)

        def compiled(x: Any) -> Any:
            tx = type(x)
            if tx is _ndarray:
                if (x.ndim <= 1 or x.flags.c_contiguous) and ((d := x.dtype) is _F64 or _plain_f64(d)):
                    return ufunc(x)
            elif tx is float or tx is _np_float64:
                return _np_float64((_core_module or _load_core()).kernel_unary_scalar(token, x))
            caller = _COMPILED_CALLER.get()
            return general(x) if caller is None else caller.copy().run(general, x)

        _COMPILED_VARIANTS[general.__name__] = functools.wraps(general)(compiled)
        return realization
    return decorate


def _ufunc_kernel_unary(ufunc: np.ufunc, token: str, scalar: Callable[[float], Any] | None = _np_float64
                        ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """A kernel function whose numpy `ufunc` gives the kernel's array entry's bits (`abs`,
    `floor`, `ceil`): the dispatch of `_kernel_unary`, with that ufunc on a plain float64 array of
    one dimension or of more and C-contiguous; a plain float64 array of another layout goes to the
    kernel on a C-order copy. A 0-d array takes the general path, which gives its value to the
    kernel's scalar entry: that entry returns a signalling NaN as it is, where the array entry and
    numpy's ``floor`` and ``ceil`` quiet it. A ``float`` or an ``np.float64`` takes the scalar
    entry, its value given as `scalar` gives it (None: such a scalar takes the general path, for
    `abs`, which keeps a scalar's own type)."""
    def decorate(general: Callable[..., Any]) -> Callable[..., Any]:
        def kernel_copy(x: np.ndarray) -> np.ndarray:
            out = _ndarray(x.shape)  # float64, C order: np.empty's array
            (_core_module or _load_core()).kernel_unary(token, np.ascontiguousarray(x), out)
            return out

        @functools.wraps(general)
        def realization(x: Any) -> Any:
            tx = type(x)
            if tx is _ndarray:
                if x.ndim > 0 and ((d := x.dtype) is _F64 or _plain_f64(d)):
                    if x.ndim == 1 or x.flags.c_contiguous:
                        if _COMPILED_CALLER.get() is None:
                            with np.errstate(all='ignore'):
                                return ufunc(x)
                        return ufunc(x)
                    return kernel_copy(x)
            elif scalar is not None and (tx is float or tx is _np_float64):
                return scalar((_core_module or _load_core()).kernel_unary_scalar(token, x))
            caller = _COMPILED_CALLER.get()
            return general(x) if caller is None else caller.copy().run(general, x)

        def compiled(x: Any) -> Any:
            tx = type(x)
            if tx is _ndarray:
                if x.ndim > 0 and ((d := x.dtype) is _F64 or _plain_f64(d)):
                    if x.ndim == 1 or x.flags.c_contiguous:
                        return ufunc(x)
                    return kernel_copy(x)
            elif scalar is not None and (tx is float or tx is _np_float64):
                return scalar((_core_module or _load_core()).kernel_unary_scalar(token, x))
            caller = _COMPILED_CALLER.get()
            return general(x) if caller is None else caller.copy().run(general, x)

        _COMPILED_VARIANTS[general.__name__] = functools.wraps(general)(compiled)
        return realization
    return decorate


def _exact_binary(ufunc: np.ufunc, token: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Give an exact binary operation (`add`, `sub`, `mul`, `div`) numpy's `ufunc` where one
    operand is a plain float64 array and the other one too or a fast scalar (`_fast_scalar`; a
    Python int is passed as its double), the kernel's scalar entry `token` on a pair of fast
    scalars that are not both Python ints (as the general path computes one), and the general
    path on every other pair."""
    def decorate(general: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(general)
        def realization(x: Any, y: Any) -> Any:
            tx, ty = type(x), type(y)
            fast = False
            if tx is _ndarray:
                if (x.ndim <= 1 or x.flags.c_contiguous) and ((d := x.dtype) is _F64 or _plain_f64(d)):
                    if ty is _ndarray:
                        fast = ((y.ndim <= 1 or y.flags.c_contiguous)
                                and ((d := y.dtype) is _F64 or _plain_f64(d)))
                    elif ty is int:
                        if -_EXACT_INT <= y <= _EXACT_INT:
                            y, fast = float(y), True
                    else:
                        fast = ty is float or ty is _np_float64
            elif ty is _ndarray:
                if (y.ndim <= 1 or y.flags.c_contiguous) and ((d := y.dtype) is _F64 or _plain_f64(d)):
                    if tx is int:
                        if -_EXACT_INT <= x <= _EXACT_INT:
                            x, fast = float(x), True
                    else:
                        fast = tx is float or tx is _np_float64
            elif ((tx is float or tx is _np_float64 or (tx is int and ty is not int))
                    and (ty is float or ty is _np_float64 or ty is int)
                    and _fast_scalar(x) and _fast_scalar(y)):
                return _np_float64((_core_module or _load_core()).kernel_binary_scalar(
                    token, float(x), float(y)))
            caller = _COMPILED_CALLER.get()
            if fast:
                if caller is None:
                    with np.errstate(all='ignore'):
                        return ufunc(x, y)
                return ufunc(x, y)
            return general(x, y) if caller is None else caller.copy().run(general, x, y)

        def compiled(x: Any, y: Any) -> Any:
            tx, ty = type(x), type(y)
            fast = False
            if tx is _ndarray:
                if (x.ndim <= 1 or x.flags.c_contiguous) and ((d := x.dtype) is _F64 or _plain_f64(d)):
                    if ty is _ndarray:
                        fast = ((y.ndim <= 1 or y.flags.c_contiguous)
                                and ((d := y.dtype) is _F64 or _plain_f64(d)))
                    elif ty is int:
                        if -_EXACT_INT <= y <= _EXACT_INT:
                            y, fast = float(y), True
                    else:
                        fast = ty is float or ty is _np_float64
            elif ty is _ndarray:
                if (y.ndim <= 1 or y.flags.c_contiguous) and ((d := y.dtype) is _F64 or _plain_f64(d)):
                    if tx is int:
                        if -_EXACT_INT <= x <= _EXACT_INT:
                            x, fast = float(x), True
                    else:
                        fast = tx is float or tx is _np_float64
            elif ((tx is float or tx is _np_float64 or (tx is int and ty is not int))
                    and (ty is float or ty is _np_float64 or ty is int)
                    and _fast_scalar(x) and _fast_scalar(y)):
                return _np_float64((_core_module or _load_core()).kernel_binary_scalar(
                    token, float(x), float(y)))
            if fast:
                return ufunc(x, y)
            caller = _COMPILED_CALLER.get()
            return general(x, y) if caller is None else caller.copy().run(general, x, y)

        _COMPILED_VARIANTS[general.__name__] = functools.wraps(general)(compiled)
        return realization
    return decorate


def _kernel_unary(token: str, scalar: Callable[[float], Any] = _np_float64
                  ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Hand a plain float64 array of one or more dimensions straight to the kernel `token`, as
    the general path does after its dispatch: C order as is, any other layout copied to it first.
    A ``float`` or an ``np.float64`` takes the kernel's scalar entry, its value given as `scalar`
    gives it."""
    def decorate(general: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(general)
        def realization(x: Any) -> Any:
            tx = type(x)
            if tx is _ndarray:
                if x.ndim > 0 and ((d := x.dtype) is _F64 or _plain_f64(d)):
                    if not x.flags.c_contiguous:
                        x = np.ascontiguousarray(x)
                    out = _ndarray(x.shape)  # float64, C order: np.empty's array
                    (_core_module or _load_core()).kernel_unary(token, x, out)
                    return out
            elif tx is float or tx is _np_float64:
                return scalar((_core_module or _load_core()).kernel_unary_scalar(token, x))
            caller = _COMPILED_CALLER.get()
            return general(x) if caller is None else caller.copy().run(general, x)
        return realization
    return decorate


def _kernel_binary(token: str, scalar: Callable[[float], Any] = _np_float64
                   ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Hand two plain float64 arrays of one shape (one or more dimensions, any layout), or one
    beside a fast scalar (a one-element buffer the kernel broadcasts), straight to the binary
    kernel `token`, as the general path does after its dispatch; a pair of fast scalars that are
    not both Python ints takes the kernel's scalar entry, its value given as `scalar` gives it
    (`rootn` gives a Python float); every other pair takes the general path."""
    def decorate(general: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(general)
        def realization(a: Any, b: Any) -> Any:
            ta, tb = type(a), type(b)
            shape = None
            if ta is _ndarray:
                if a.ndim > 0 and ((d := a.dtype) is _F64 or _plain_f64(d)):
                    if tb is _ndarray:
                        if (b.ndim > 0 and ((d := b.dtype) is _F64 or _plain_f64(d))
                                and b.shape == a.shape):
                            shape = a.shape
                    elif _fast_scalar(b):
                        b, shape = _one_element(float(b)), a.shape
            elif tb is _ndarray:
                if b.ndim > 0 and ((d := b.dtype) is _F64 or _plain_f64(d)) and _fast_scalar(a):
                    a, shape = _one_element(float(a)), b.shape
            elif ((ta is float or ta is _np_float64 or (ta is int and tb is not int))
                    and (tb is float or tb is _np_float64 or tb is int)
                    and _fast_scalar(a) and _fast_scalar(b)):
                return scalar((_core_module or _load_core()).kernel_binary_scalar(
                    token, float(a), float(b)))
            if shape is None:
                caller = _COMPILED_CALLER.get()
                return general(a, b) if caller is None else caller.copy().run(general, a, b)
            if not a.flags.c_contiguous:
                a = np.ascontiguousarray(a)
            if not b.flags.c_contiguous:
                b = np.ascontiguousarray(b)
            out = _ndarray(shape)  # float64, C order: np.empty's array
            (_core_module or _load_core()).kernel_binary(token, a, b, out)
            return out
        return realization
    return decorate


def _ignoring_state() -> tuple[tuple[contextvars.ContextVar, Any], ...]:
    """The context variables ``np.errstate(all='ignore')`` sets, with the values it sets them to.
    numpy (2.0 and later) keeps its error state in a context variable (with the buffer size and
    the error callback, as they were when this module was imported); a compiled call sets it so in
    its own copy of the caller's context, which costs a fraction of entering ``np.errstate``.
    Empty if numpy kept its error state elsewhere: compiled calls are then not wrapped."""
    missing = object()
    before = contextvars.copy_context()
    with np.errstate(all='ignore'):
        after = contextvars.copy_context()
    return tuple((var, value) for var, value in after.items() if before.get(var, missing) is not value)


_IGNORING_STATE = _ignoring_state()


def _compiled_frame(caller: contextvars.Context, fn: Callable[..., Any], *args: Any) -> Any:
    """`fn(*args)` in a compiled call's context, a copy of `caller`'s: numpy's error state set to
    ignore every floating-point error, and `caller` recorded for the general path."""
    for var, value in _IGNORING_STATE:
        var.set(value)
    _COMPILED_CALLER.set(caller)
    return fn(*args)


#: The names the compiled-call wrapper's own source uses: a compiled function whose parameters
#: take one of them is wrapped by the generic wrapper instead.
_WRAPPER_PREFIX = '_simplipy_'


@functools.lru_cache(maxsize=512)
def _wrapper_factory(params: tuple[str, ...]) -> Callable[..., Callable[..., Any]]:
    """A factory of compiled-call wrappers whose signature is `params`, positional parameters
    without defaults, the signature ``as_code`` compiles (so the wrapper's ``__code__`` names the
    compiled function's parameters, as the compiled function's own does). One per signature."""
    names = ', '.join(params)
    if params:
        body = (f'        if type({params[0]}) is _simplipy_ndarray:\n'
                f'            _simplipy_caller = _simplipy_copy()\n'
                f'            return _simplipy_caller.copy().run(\n'
                f'                _simplipy_frame, _simplipy_caller, _simplipy_inside, {names})\n'
                f'        return _simplipy_function({names})\n')
    else:
        body = '        return _simplipy_function()\n'
    source = ('def _simplipy_factory(_simplipy_function, _simplipy_inside):\n'
              f'    def call({names}):\n' + body + '    return call\n')
    namespace: dict[str, Any] = {'_simplipy_frame': _compiled_frame,
                                 '_simplipy_copy': contextvars.copy_context,
                                 '_simplipy_ndarray': _ndarray}
    exec(compile(source, '<simplipy compiled call>', 'exec'), namespace)
    return namespace['_simplipy_factory']


def _compiled_namespace(namespace: dict[str, Any]) -> dict[str, Any]:
    """The namespace a compiled function runs in inside a compiled call: `namespace` (an engine's
    evaluation namespace) with its ``simplipy`` replaced by a stand-in package whose
    ``operators`` is a stand-in of this module, the compiled-call variants (`_COMPILED_VARIANTS`)
    in place of their public functions. Each stand-in holds the attributes of the module it stands
    in for as they are now (a copy of its namespace, not a module ``__getattr__``, which would keep
    the interpreter from specializing the attribute reads of every operation). `namespace` as it
    is where its ``simplipy`` is not the package of this module."""
    module = sys.modules[__name__]
    package = namespace.get('simplipy')
    if not isinstance(package, ModuleType) or getattr(package, 'operators', None) is not module:
        return namespace
    operators = ModuleType(module.__name__)
    operators.__dict__.update(module.__dict__)
    operators.__dict__.update(_COMPILED_VARIANTS)
    stand_in = ModuleType(package.__name__)
    stand_in.__dict__.update(package.__dict__)
    stand_in.__dict__['operators'] = operators
    return {**namespace, 'simplipy': stand_in}


def _compiled_call(fn: Callable[..., Any], namespace: dict[str, Any] | None = None
                   ) -> Callable[..., Any]:
    """`fn`, a compiled expression, wrapped so that a call whose first argument is exactly an
    ``np.ndarray`` runs it in a copy of the caller's context with numpy's error state set to ignore
    every floating-point error (`_IGNORING_STATE`) and the caller's context recorded
    (`_COMPILED_CALLER`) for the general path; the copy is dropped when the call returns or
    raises, so the caller's error state is never touched. Such a call runs `fn`'s code bound to
    `namespace` (`_compiled_namespace`: the compiled-call variants of the realizations), where one
    is given and `fn` is a function. Any other call (a tensor, a scalar) calls `fn` as it is, each
    fast path then entering the ignoring state itself: the realizations give the same values,
    warnings and exceptions either way, and a tensor's operations, all on the general path, do
    without a context switch each. ``functools.wraps`` keeps `fn`'s name, docstring and signature
    (``inspect.signature`` reads ``__wrapped__``, which is `fn`); a function of plain positional
    parameters (``as_code``'s) is wrapped by one of that very signature, so its ``__code__`` names
    the same parameters too. Without `_IGNORING_STATE`, `fn` as it is."""
    if not _IGNORING_STATE:
        return fn
    inside = fn
    if namespace is not None and isinstance(fn, FunctionType):
        inside = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
        inside.__kwdefaults__ = fn.__kwdefaults__
    if (isinstance(fn, FunctionType) and fn.__defaults__ is None and fn.__kwdefaults__ is None
            and fn.__code__.co_posonlyargcount == 0 and fn.__code__.co_kwonlyargcount == 0
            and not fn.__code__.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)):
        params = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        if all(p.isidentifier() and not keyword.iskeyword(p) and not p.startswith(_WRAPPER_PREFIX)
               for p in params):
            return functools.update_wrapper(_wrapper_factory(params)(fn, inside), fn)

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        if args and type(args[0]) is _ndarray:
            caller = contextvars.copy_context()
            return caller.copy().run(_compiled_frame, caller,
                                     functools.partial(inside, **kwargs) if kwargs else inside, *args)
        return fn(*args, **kwargs)
    return call


# ------------------------------------------------------------------ arithmetic

@_exact_unary(np.negative, 'neg')
def neg(x: float) -> float:
    """Return the element-wise negation of x."""
    if not _plain(x) and (_torch_of(x) is not None or np.iscomplexobj(x)):
        return -x
    return _kernel1('neg', x)


@_kernel_unary('inv')
def inv(x: float) -> float:
    """Return the element-wise multiplicative inverse of x (IEEE: ``1/+0 = +inf``,
    ``1/-0 = -inf``)."""
    if not _plain(x) and (_torch_of(x) is not None or np.iscomplexobj(x)):
        return 1 / x
    return _kernel1('inv', x)


@_exact_binary(np.add, '+')
def add(x: float, y: float) -> float:
    """Return the element-wise sum x + y."""
    return _binary('+', x, y, lambda t, a, b: a + b, lambda a, b: np.add(a, b))


@_exact_binary(np.subtract, '-')
def sub(x: float, y: float) -> float:
    """Return the element-wise difference x - y."""
    return _binary('-', x, y, lambda t, a, b: a - b, lambda a, b: np.subtract(a, b))


@_exact_binary(np.multiply, '*')
def mul(x: float, y: float) -> float:
    """Return the element-wise product x * y."""
    return _binary('*', x, y, lambda t, a, b: a * b, lambda a, b: np.multiply(a, b))


@_exact_binary(np.divide, '/')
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


@_ufunc_kernel_unary(np.abs, 'abs', None)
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

@_kernel_unary('sin')
def sin(x: float) -> float:
    """Return the element-wise sine of x."""
    return _unary('sin', x, 'sin', np.sin)


@_kernel_unary('cos')
def cos(x: float) -> float:
    """Return the element-wise cosine of x."""
    return _unary('cos', x, 'cos', np.cos)


@_kernel_unary('tan')
def tan(x: float) -> float:
    """Return the element-wise tangent of x."""
    return _unary('tan', x, 'tan', np.tan)


@_kernel_unary('asin')
def asin(x: float) -> float:
    """Return the element-wise inverse sine of x."""
    return _unary('asin', x, 'asin', np.arcsin)


@_kernel_unary('acos')
def acos(x: float) -> float:
    """Return the element-wise inverse cosine of x."""
    return _unary('acos', x, 'acos', np.arccos)


@_kernel_unary('atan')
def atan(x: float) -> float:
    """Return the element-wise inverse tangent of x."""
    return _unary('atan', x, 'atan', np.arctan)


@_kernel_unary('sinh')
def sinh(x: float) -> float:
    """Return the element-wise hyperbolic sine of x."""
    return _unary('sinh', x, 'sinh', np.sinh)


@_kernel_unary('cosh')
def cosh(x: float) -> float:
    """Return the element-wise hyperbolic cosine of x."""
    return _unary('cosh', x, 'cosh', np.cosh)


@_kernel_unary('tanh')
def tanh(x: float) -> float:
    """Return the element-wise hyperbolic tangent of x."""
    return _unary('tanh', x, 'tanh', np.tanh)


@_kernel_unary('asinh')
def asinh(x: float) -> float:
    """Return the element-wise inverse hyperbolic sine of x."""
    return _unary('asinh', x, 'asinh', np.arcsinh)


@_kernel_unary('acosh')
def acosh(x: float) -> float:
    """Return the element-wise inverse hyperbolic cosine of x."""
    return _unary('acosh', x, 'acosh', np.arccosh)


@_kernel_unary('atanh')
def atanh(x: float) -> float:
    """Return the element-wise inverse hyperbolic tangent of x."""
    return _unary('atanh', x, 'atanh', np.arctanh)


@_kernel_unary('exp')
def exp(x: float) -> float:
    """Return the element-wise exponential of x."""
    return _unary('exp', x, 'exp', np.exp)


@_kernel_unary('log')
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


@_kernel_binary('rootn', float)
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
    ``|ln x| 2^-53 / |n|`` more, relative (near the subnormals about 124 ulp at n = 3, 74 at 5,
    37 at 10).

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


@_kernel_binary('pow')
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


@_ufunc_kernel_unary(np.floor, 'floor')
def floor(x: Any) -> Any:
    """The largest integer not above x, element-wise (exact; ``floor(-0) = -0``, infinities
    and NaN unchanged)."""
    return _unary('floor', x, 'floor')


@_ufunc_kernel_unary(np.ceil, 'ceil')
def ceil(x: Any) -> Any:
    """The smallest integer not below x, element-wise (exact; ``ceil(-0.5) = -0``)."""
    return _unary('ceil', x, 'ceil')


@_kernel_binary('max')
def max(a: Any, b: Any) -> Any:
    """The larger of a and b, element-wise: IEEE 754-2019 ``maximum``. NaN if either operand
    is NaN, and -0 < +0, so ``max(-0, +0) = max(+0, -0) = +0``: commutative bit for bit
    (``np.maximum`` returns its second operand on a zero tie)."""
    def torch_max(torch: ModuleType, a: Any, b: Any) -> Any:
        at, bt = _torch_pair(torch, a, b)
        return torch.where((at == bt) & (at == 0), at + bt, torch.maximum(at, bt))
    return _binary('max', a, b, torch_max)


@_kernel_binary('min')
def min(a: Any, b: Any) -> Any:
    """The smaller of a and b, element-wise: IEEE 754-2019 ``minimum``. NaN if either operand
    is NaN, and -0 < +0, so ``min(-0, +0) = min(+0, -0) = -0``: commutative bit for bit."""
    def torch_min(torch: ModuleType, a: Any, b: Any) -> Any:
        at, bt = _torch_pair(torch, a, b)
        return torch.where((at == bt) & (at == 0), -((-at) + (-bt)), torch.minimum(at, bt))
    return _binary('min', a, b, torch_min)


@_kernel_binary('mod')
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


@_kernel_unary('harmonic')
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


@_kernel_unary('erf')
def erf(x: Any) -> Any:
    """The error function, element-wise: ``erf(+-0) = +-0``, ``erf(+-inf) = +-1``, and exactly
    +-1 in float64 beyond about |x| = 5.92 (from the platform's libm)."""
    return _unary('erf', x, 'erf')


@_kernel_unary('erfc')
def erfc(x: Any) -> Any:
    """The complementary error function ``1 - erf(x)``, element-wise: scipy 1.18.1's
    ``scipy.special.erfc`` (Cephes), carried in the core, its bits scipy's where measured.
    ``erfc(+-0) = 1``, ``erfc(+inf) = 0``, ``erfc(-inf) = 2``; exactly 2.0 in float64 at and below
    x = -5.863584748755168, and 0.0 at and above x = 26.64174755704633 (subnormal from about
    x = 26.55, where the true value is still positive)."""
    return _unary('erfc', x, 'erfc')


@_kernel_binary('atan2')
def atan2(y: Any, x: Any) -> Any:
    """The angle of the point (x, y) in [-pi, pi], element-wise, argument order as numpy's
    ``arctan2(y, x)`` (from the platform's libm, with C99's cells: ``atan2(+-0, +0) = +-0``,
    ``atan2(+-0, -0) = +-pi``, ``atan2(+-0, x < 0) = +-pi``, ``atan2(+-inf, +-inf) = +-pi/4``
    or ``+-3pi/4``; so -pi is the angle of a negative zero y on the negative x axis)."""
    def torch_atan2(torch: ModuleType, a: Any, b: Any) -> Any:
        at, bt = _torch_pair(torch, a, b)
        return torch.atan2(at, bt)
    return _binary('atan2', y, x, torch_atan2)


@_kernel_binary('besselj')
def besselj(nu: Any, x: Any) -> Any:
    """The Bessel function of the first kind J_nu(x) of real order nu, element-wise.

    The core carries scipy 1.18.1's ``scipy.special.jv`` code (AMOS, with the reflection
    through Y for a negative order and Cephes where AMOS fails), and so scipy's accuracy. Its
    bits are scipy's where measured, not on every platform: on the development host (Linux,
    glibc 2.43) none of the 167,361 points of the repository grid differ, and another host's
    libm can give other bits. Accuracy: measured against 50-digit mpmath on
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


@_kernel_binary('bessely')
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


@_kernel_binary('besseli')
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


@_kernel_binary('besselk')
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
