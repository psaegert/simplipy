"""How an engine evaluates expressions: the explicit constant fold, the host libm's fingerprint, and
expressions compiled to Python callables."""

import hashlib
import os
import platform
import warnings
from types import CodeType, FunctionType
from typing import Any, Callable, cast

import numpy as np
from packaging.version import InvalidVersion, Version

from simplipy._reading import _Reading
from simplipy._schema import _SPECIAL_LEAVES
from simplipy.operators import __all__ as _OPERATOR_NAMES, _compiled_call, _compiled_namespace
from simplipy.utils import is_named_constant

#: The realizations that are SimpliPy's own (`simplipy.operators.<name>`): an engine whose every
#: realization is one of them compiles wrapped functions (`_Evaluation.code_to_lambda`).
_OWN_REALIZATIONS = frozenset(_OPERATOR_NAMES)

#: The strict rule files whose libm mismatch this process has announced
#: (``_Evaluation._warn_on_libm_mismatch``), keyed by the file and the two fingerprints: one
#: warning per process and engine.
_LIBM_MISMATCH_WARNED: set[tuple[str, str | None, str]] = set()

#: The first simplipy whose sidecars record the fingerprint over this probe battery
#: (``_Evaluation._LIBM_PROBES``, which 0.15 extended to its new heads).
_LIBM_BATTERY_SINCE = '0.15'


def _older_probe_battery(version: Any) -> bool:
    """Did the simplipy ``version`` a sidecar records compute its libm fingerprint over an
    earlier probe battery? A sidecar that records no readable version is read as this one's."""
    try:
        return isinstance(version, str) and \
            Version(version).release < Version(_LIBM_BATTERY_SINCE).release
    except InvalidVersion:
        return False


def _short(fingerprint: str | None, where: str | None) -> str:
    """A fingerprint as the messages name it: its first eight hex digits, and where it was
    computed."""
    return f"{(fingerprint or '')[:8]}{f' ({where})' if where else ''}"


def libm_summary(comparison: dict[str, Any]) -> str:
    """The libm line of a ``verify-mine`` summary (``_Evaluation._libm_comparison``): both
    fingerprints and whether they match, and what a mismatch means for the gates below it."""
    recorded = _short(comparison['recorded'], comparison['recorded_on'])
    host = _short(comparison['host'], comparison['host_libc'])
    if comparison['recorded'] is None:
        return f"libm: the sidecar records no libm fingerprint; this host's is {host}"
    if comparison['match'] is None:
        return (f"libm: the sidecar's fingerprint {recorded} was computed by a simplipy before "
                f"{_LIBM_BATTERY_SINCE} over another probe battery and does not compare with "
                f"this host's, {host}")
    if comparison['match']:
        return f"libm: this host's fingerprint {host} matches the sidecar's, {recorded}"
    return (f"libm: this host's fingerprint {host} differs from the sidecar's, {recorded}: the "
            f"mine judged the file's rules through that libm's float64 values and this check "
            f"judges them through this host's, so a gate can fail here for a rule that holds "
            f"where the file was mined")


class _Evaluation(_Reading):
    """Evaluation of expressions."""

    def evaluate_constants(
            self, expression: str | list[str] | tuple[str, ...] | np.ndarray) -> str | list[str]:
        """Fold every variable-free subtree to its f64 value -- EXPLICITLY, on request.

        This is the front door for the numeric evaluation :meth:`simplify` does not do on
        its own: :meth:`simplify` folds a fully numeric part to a value only where the mode
        admits that value and it is cheaper than the part as written (the *fold* step of
        the formal specification), so ``simplify(['tan', '1'])`` returns ``tan 1`` in
        every mode, and this returns ``1.5574077246549023``.

        Having it as its own method is the whole point: the capability exists, it is
        named for what it does, it is opt-in, and it can never contaminate a canonical
        form. Someone who wants a number asks for one; someone canonicalising a training
        corpus does not get one by accident.

        A subtree is foldable when it contains no variable and no slot -- a
        ``<constant>`` is a FITTED degree of freedom, not a value, and so is a named
        constant (``<constant_NAME>``), so a subtree carrying one is left alone. Folding is
        MAXIMAL: the largest foldable subtrees go first, so ``tan(1) + x`` folds the
        ``tan(1)`` and stops.

        A subtree whose value is NOT FINITE is left unevaluated (``log(0) + x0`` stays as
        it is): substituting ``float("inf")`` or ``float("nan")`` would inject a non-finite
        token into an expression that did not have one, and the caller can still evaluate
        the expression themselves.

        NEVER called by :meth:`simplify`, in any mode. Returns the input's dialect: infix
        text for a ``str``, otherwise the tagged or binary-prefix tokens it was given. To
        change the notation, convert the answer (:meth:`to_infix`, :meth:`to_tagged`,
        :meth:`to_prefix`).
        """
        in_form, tokens = self._read_input(expression)
        if not tokens:
            return '' if in_form == 'infix' else []
        # an infix `str` was already read (strictly) by `_read_input`
        prefix = self._core.to_prefix_syntactic(tokens) if in_form == 'tagged' else tokens
        self._core.check_form(prefix)

        # The walk reads the expression as written, a defined function at its arity.
        arity = self._syntax_arity
        # A variable is what `expression_variables` says it is, the engine's one definition.
        variables = set(self.expression_variables(prefix))

        def blocks(t: str) -> bool:
            return (t in variables or t == '<constant>' or is_named_constant(t)
                    or t[:1] in '_!?$' and t[1:].isdigit())

        # Each subtree's end and whether it holds a token that keeps it from folding, in one pass
        # from the right over an explicit stack: an expression's depth sets no limit.
        end = [0] * len(prefix)
        held = [False] * len(prefix)
        stack: list[int] = []
        for i in range(len(prefix) - 1, -1, -1):
            j, h = i + 1, blocks(prefix[i])
            for _ in range(arity.get(prefix[i], 0)):
                child = stack.pop()
                j, h = end[child], h or held[child]
            end[i], held[i] = j, h
            stack.append(i)

        out: list[str] = []
        i = 0
        while i < len(prefix):
            j = end[i]
            if j - i > 1 and not held[i]:
                sub = prefix[i:j]
                try:
                    # a defined function evaluates as its definition
                    value = float(np.asarray(self._core.evaluate_batch(
                        self._expand_defined(sub), ['x0'], [0.0], 1, [])).ravel()[0])
                except ValueError:  # an operator the evaluator has no kernel for: left as is
                    value = float('nan')
                if np.isfinite(value):
                    out.append(repr(value))
                    i = j
                    continue
            out.append(prefix[i])
            i += 1

        if in_form == 'tagged':
            return cast(list, self.to_tagged(out))
        if in_form == 'infix':
            return cast(str, self.to_infix(out))
        return out

    # The libm probe battery: expressions whose folded values are
    # decided by the SYSTEM libm the deployed folder calls -- the C symbols bound in
    # rust/numeric.rs resolve on THIS machine at load, so the exposure is runtime, not
    # build-time, and no wheel qualification can cover it. Chosen to discriminate real
    # builds: the cosh(acosh(k)) family (the 0.14 file acj-4-3, mined on glibc 2.39, holds
    # `cosh(acosh(k)) -> k` for k = 5, 8, e and pi; glibc 2.43 computes each of those as k, so
    # a mine there folds them and finds no such rule), argument-reduction-sensitive trig at a
    # large argument, atanh near its edge (libm-routed), exp/log/pow at
    # spread magnitudes, and ulp-amplifying compositions. Fixed and ordered: the
    # fingerprint must be comparable across sidecars.
    _LIBM_PROBES: tuple[tuple[str, ...], ...] = (
        ('cosh', 'acosh', '2'), ('cosh', 'acosh', '5'), ('cosh', 'acosh', '8'),
        ('cosh', 'acosh', 'np.e'), ('cosh', 'acosh', 'np.pi'),
        ('sin', '1'), ('sin', '2'), ('sin', '1000000000'),
        ('cos', '1'), ('cos', '1000000000'), ('tan', '1'), ('tan', '100'),
        ('asin', '0.5'), ('asin', '0.9999'), ('acos', '0.5'), ('atan', '2'),
        ('sinh', '1'), ('sinh', '20'), ('cosh', '1'), ('tanh', '1'),
        ('asinh', '2'), ('acosh', '1.5'), ('atanh', '0.5'), ('atanh', '0.999'),
        ('exp', '1'), ('exp', '40'), ('exp', '-40'), ('log', '2'), ('log', 'np.pi'),
        ('pow', 'np.pi', 'np.e'), ('pow', '2', '0.5'), ('pow', '10', '-7'),
        ('rootn', '2', '3'), ('sin', 'exp', '3'), ('log', 'cosh', '10'),
        ('tan', 'exp', '2'),
        # the 0.15 heads that call libm: erf, and atan2 off its exact cells
        ('erf', '0.5'), ('erf', '2'), ('atan2', '1', '2'), ('atan2', '-3', '0.5'),
        # besselj, whose port calls libm in each regime: AMOS's power series and its large-
        # argument expansion, a non-integer order, and the rotation through Y of a negative one
        ('besselj', '0', '1'), ('besselj', '1', '1000'), ('besselj', '2.5', '30'),
        ('besselj', '-1.5', '2'),
        # erfc and the other Bessel functions, ported as scipy ships them, in each regime:
        # erfc's `1 - erf` and its two rational tails; Y and K through AMOS (small and large
        # arguments, a large order's uniform expansion, Y's rotation of a negative order); I
        # through Temme's method, its asymptotic expansion and the uniform one above order 50
        ('erfc', '0.5'), ('erfc', '2'), ('erfc', '10'),
        ('bessely', '0', '1'), ('bessely', '1', '1000'), ('bessely', '-1.5', '2'),
        ('bessely', '100', '30'),
        ('besseli', '0.5', '1'), ('besseli', '1', '1000'), ('besseli', '60', '10'),
        ('besselk', '0', '1'), ('besselk', '2.5', '30'), ('besselk', '100', '30'),
    )

    def libm_fingerprint(self) -> str:
        """A sha256 fingerprint of the host's libm, computed through the deployed
        folding path.

        The transcendental folds go through the SYSTEM libm (the C symbols
        `rust/numeric.rs` binds), which resolves on the running machine -- so two
        hosts with identical wheels and identical `pip freeze` can mine different
        artifacts. The fingerprint makes that difference a recorded,
        comparable fact: it is stored in every mine's provenance sidecar
        (`environment.libm_fingerprint`), and two sidecars with different values are
        mines over different arithmetic. It is compared with the host's where a strict
        rule file is loaded (a ``RuntimeWarning`` on a mismatch,
        :meth:`_warn_on_libm_mismatch`) and in ``verify-mine`` (:meth:`_libm_comparison`).
        """
        assert self._core is not None
        lines = []
        for probe in self._LIBM_PROBES:
            # `None` is the core's own answer for a probe it cannot fold (an operator the
            # config lacks); an error is not an answer and propagates.
            out = self._core.evaluate_constant_subtree(list(probe))
            lines.append(f"{' '.join(probe)}={out}")
        return hashlib.sha256('\n'.join(lines).encode()).hexdigest()

    def _libm_comparison(self, sidecar: Any) -> dict[str, Any]:
        """This host's libm beside the one a rule file's provenance sidecar records.

        Returns ``{'recorded', 'host', 'match', 'recorded_on', 'host_libc'}``: the sidecar's
        ``environment.libm_fingerprint`` (``None`` where it records none), this host's
        (:meth:`libm_fingerprint`), whether the two are one, where the recorded one was computed
        (the sidecar's host and libc) and this host's libc. ``match`` is ``None`` where there is
        nothing to compare: the sidecar records no fingerprint, or one a simplipy before 0.15
        computed over another probe battery (the fingerprint digests the battery's answers, so two
        compare only over one battery).
        """
        record = sidecar if isinstance(sidecar, dict) else {}
        environment = record.get('environment')
        environment = environment if isinstance(environment, dict) else {}
        recorded = environment.get('libm_fingerprint')
        recorded = recorded if isinstance(recorded, str) and recorded else None
        host = self.libm_fingerprint()
        comparable = recorded is not None and not _older_probe_battery(record.get('simplipy_version'))
        recorded_on = ', '.join(str(v) for v in (record.get('host'), environment.get('libc')) if v)
        return {'recorded': recorded, 'host': host,
                'match': (recorded == host) if comparable else None,
                'recorded_on': recorded_on or None,
                'host_libc': '-'.join(v for v in platform.libc_ver() if v) or None}

    def _warn_on_libm_mismatch(self, rules_path: str, sidecar: Any) -> None:
        """Warn where the strict rule file at ``rules_path`` was certified against another libm
        than this host's: its provenance sidecar records a libm fingerprint that is not this
        host's (:meth:`_libm_comparison`). One ``RuntimeWarning`` per process and rule file; the
        engine loads either way. No sidecar, no fingerprint, or one over another probe battery
        has nothing to compare."""
        comparison = self._libm_comparison(sidecar)
        if comparison['match'] is not False:
            return
        key = (os.path.realpath(rules_path), comparison['recorded'], comparison['host'])
        if key in _LIBM_MISMATCH_WARNED:
            return
        _LIBM_MISMATCH_WARNED.add(key)
        warnings.warn(
            f"the strict rules at '{rules_path}' were certified against another libm's float64 "
            f"values: the rule file's provenance sidecar records the libm fingerprint "
            f"{_short(comparison['recorded'], comparison['recorded_on'])}, and this host's libm "
            f"has the fingerprint {_short(comparison['host'], comparison['host_libc'])}. Where "
            f"the two libms round a function differently, a few strict answers may differ from "
            f"this host's float64 evaluation of their input. The engine is loaded and serves "
            f"these rules; `simplipy verify-mine` on this host names the rules that disagree "
            f"here.",
            RuntimeWarning, skip_file_prefixes=(os.path.dirname(__file__) + os.sep,))

    def expression_variables(
            self, expression: 'str | list[str] | tuple[str, ...] | np.ndarray') -> list[str]:
        """The free variables of an expression, IN ORDER OF FIRST APPEARANCE.

        Order is the contract, not an accident: it is the signature
        :meth:`as_callable` binds, so `f(*values)` has to mean what the expression
        reads. A token is a variable when it is none of the things that are not one --
        an operator (of the effective schema: the config's and the core's own), a numeric
        literal, a special constant, or a slot. Slots are
        excluded because a `<constant>` is a fitted degree of freedom, not an argument,
        and so is a named constant (``<constant_NAME>``): a parameter, never a variable.
        """
        from .utils import is_numeric_string
        tokens = self.to_prefix(expression)
        # a defined function is a function of the expression as written, never a variable
        operators = self._syntax_arity
        out: list[str] = []
        for t in tokens:
            if t in operators or t in out:
                continue
            if is_numeric_string(t) or t in _SPECIAL_LEAVES:
                continue
            # The PARENTHESIZED negative literal (`(-3)`) is the engine's own spelling and
            # is not caught by `is_numeric_string`; `!` is a slot sigil like the rest.
            # Missing both made 3,389 of the shipped artifact's 10,638 rule sides report a
            # literal as a free variable, and `as_callable` then compiled a bad signature.
            if t.startswith('(') and t.endswith(')') and is_numeric_string(t[1:-1]):
                continue
            if t.startswith(('<', '_', '$', '?', '!')):
                continue
            out.append(t)
        return out

    def to_realization(
            self, expression: 'str | list[str] | tuple[str, ...] | np.ndarray') -> list[str]:
        """The expression in REALIZATION notation: prefix tokens, operators spelled as
        the callables they run (``sin`` -> ``simplipy.operators.sin`` in the shipped configs).

        The fourth notation of the conversion family, and reversible like the other
        three: :meth:`to_prefix`, :meth:`to_infix` and :meth:`to_tagged` all accept
        realization-spelled input and read it back. It is what the compile pipeline
        consumes, and it is occasionally what you want directly -- to see which callable
        an operator actually resolves to, without running anything.

        Reading realization notation back needs an injective realization map; writing it
        does not, so this direction never refuses. A defined function has no callable of its
        own: it is written as the callables of its definition.
        """
        return self.operators_to_realizations(self._expand_defined(self.to_prefix(expression)))

    def as_code(
            self, expression: 'str | list[str] | tuple[str, ...] | np.ndarray',
            variables: list[str] | None = None) -> CodeType:
        """Compile the expression to a Python code object.

        ``as_``, not ``to_``: this is TERMINAL. Every ``to_*`` in this API is a notation
        that converts back, and a code object has no syntax to recover -- naming it
        ``to_compiled`` would advertise a round-trip that cannot exist.

        Every literal is read as its nearest float64 (:func:`simplipy.utils.evaluator_literal`):
        an integer beyond 2^53 is written as a float, and one beyond float64's range as
        ``inf``. Integers up to 2^53 stay Python ``int``s, so arithmetic between two of them
        is exact integer arithmetic.

        A named constant (``<constant_NAME>``) is a PARAMETER of the compiled function, one
        per name, written ``constant_NAME`` in the code: with ``variables=None`` the
        signature is :meth:`expression_variables` followed by the named constants in order of
        first appearance (``<constant_a>*x1 + <constant_a>*x2`` compiles to
        ``lambda x1, x2, constant_a: ...``); an explicit ``variables`` list names each of them
        by its token, where the caller wants it. The anonymous ``<constant>`` is not a
        parameter of its own: name its slots first (:func:`simplipy.utils.explicit_constant_placeholders`).

        Every leaf is written into the source, so a leaf must be a number, a special constant
        (``np.pi``, ``float("inf")``) or a Python identifier, and every entry of ``variables`` an
        identifier: anything else (``__import__('os').getpid()``, ``?0``, an anonymous
        ``<constant>``) raises ``ValueError`` before anything is compiled.

        The code is the nested rendering (:meth:`prefix_to_infix` with ``realization=True``) as
        a lambda, except where it would nest deeper than Python's parser reads (about 200
        parentheses): there an operation whose rendering reaches 32 levels is assigned to a local
        of its own (single assignment), and so is every operand Python evaluates before it, in the
        order Python evaluates the nested rendering. So every expression within the nesting limits
        compiles (see "How deeply an expression may nest" in the simplify guide), and the function
        runs the nested rendering's operations on the same operands in the same order: its values,
        and the exception it raises, are the nested rendering's. The height of 32 keeps the
        statements few, since Python compiles each statement at a cost of its own: an expression
        nested less than 32 levels deep compiles to exactly the nested lambda, as before.

        .. warning::
           Compiling runs the expression's realizations through :func:`compile`, so the
           usual trust rules apply -- the evaluation namespace is scoping, not a sandbox
           (:mod:`simplipy.trust`).
        """
        from .utils import _codify_assignments, evaluator_literal
        written = self.to_prefix(expression)
        named: list[str] = []
        for t in written:
            if is_named_constant(t) and t not in named:
                named.append(t)
        if variables is None:
            variables = self.expression_variables(written) + named
        # The signature is the expression's as written; the code computes each defined
        # function's definition, so the value is the expanded expression's, bit for bit.
        prefix = self._expand_defined(written)
        if named:
            missing = [t for t in named if t not in variables]
            if missing:
                raise ValueError(
                    f"the named constants {missing} are parameters of the compiled function: "
                    f"list them in `variables` (or pass variables=None)")
            identifier = {t: 'constant_' + t[len('<constant_'):-1] for t in named}
            clash = set(identifier.values()) & (set(variables) | set(prefix))
            if clash:
                raise ValueError(
                    f"the identifiers {sorted(clash)} of named constants are already names in "
                    f"the expression or in `variables`")
            prefix = [identifier.get(t, t) for t in prefix]
            variables = [identifier.get(v, v) for v in variables]
        self._refuse_non_code_leaves(prefix, variables)
        names = self._python_identifiers(prefix, variables)
        # Every literal is read as its nearest float64 (`evaluator_literal`): an integer
        # beyond 2^53 would otherwise reach Python as an exact int, which numpy's ufuncs and
        # float arithmetic reject above int64 and float64's range.
        prefix = [evaluator_literal(t) for t in prefix]
        # The locals of the single-assignment form (`_t0`, `_t1`, ...) are named apart from
        # every identifier of the expression and of the signature, as Python reads them.
        temporary = '_t'
        while any(n.startswith(temporary) and n[len(temporary):].isdigit() for n in names):
            temporary += '_'
        lines, result = self._core.prefix_to_assignments(list(prefix), 'func', True, temporary)
        return _codify_assignments(lines, result, variables)

    def _python_identifiers(self, prefix: list[str], variables: list[str]) -> set[str]:
        """The identifiers the code names: every variable and every name leaf of ``prefix``,
        as Python reads it. Python reads an identifier in its NFKC form (PEP 3131), so ``ｘ1``
        and ``x1`` are one identifier to it and two names to SimpliPy, which would otherwise
        compute ``x1 - ｘ1`` as ``0`` and give ``variables=['x', 'ｘ']`` one parameter twice.
        Two names with one identifier are refused (``ValueError`` naming both)."""
        import unicodedata

        arity = self._effective_arity
        leaves = [t for t in prefix if not arity.get(t) and t.isidentifier()]
        identifiers: dict[str, str] = {}
        for name in dict.fromkeys([*variables, *leaves]):
            identifier = unicodedata.normalize('NFKC', name)
            first = identifiers.setdefault(identifier, name)
            if first != name:
                raise ValueError(
                    f"the names {first!r} and {name!r} are one Python identifier, "
                    f"{identifier!r} (Python reads a name in its NFKC form): the compiled "
                    f"function could not tell them apart; rename one of them")
        return set(identifiers)

    def _refuse_non_code_leaves(self, prefix: list[str], variables: list[str]) -> None:
        """Refuse, before anything is compiled, a leaf of ``prefix`` or an entry of ``variables``
        that would reach the Python source as something other than a number, a constant or a
        name: the token grammar admits any whitespace-free string as a variable, so a leaf
        ``__import__('os').getpid()`` would otherwise RUN when the compiled function is called.
        A leaf is a numeral, a special constant (``np.pi``, ``float("inf")``) or a Python
        identifier that is no keyword; ``variables`` holds identifiers only."""
        from keyword import iskeyword

        from .utils import is_numeric_string

        def name(t: str) -> bool:
            return t.isidentifier() and not iskeyword(t)

        arity = self._effective_arity
        for t in prefix:
            if arity.get(t) or t in _SPECIAL_LEAVES or name(t):
                continue
            bare = t[1:-1] if t.startswith('(') and t.endswith(')') else t
            if is_numeric_string(bare):
                continue
            if t == '<constant>':
                raise ValueError(
                    "as_code cannot compile an anonymous '<constant>': it is no parameter of its "
                    "own; name its slots first (simplipy.utils.explicit_constant_placeholders)")
            raise ValueError(
                f'as_code compiles every leaf into Python source, and {t!r} is neither a number, '
                f'a constant nor a Python identifier')
        for v in variables:
            if not isinstance(v, str) or not name(v):
                raise ValueError(
                    f'as_code compiles each variable into a Python signature, and {v!r} is not '
                    f'a Python identifier')

    def as_callable(
            self, expression: 'str | list[str] | tuple[str, ...] | np.ndarray',
            variables: list[str] | None = None) -> Callable[..., float]:
        """Compile the expression to a callable bound to THIS engine's namespace.

        The one-step form of :meth:`as_code` followed by :meth:`code_to_lambda`, which
        is the pipeline nearly every caller wanted. Terminal, for the reason given on
        :meth:`as_code`. :meth:`code_to_lambda` states the error state the function runs under.
        """
        return self.code_to_lambda(self.as_code(expression, variables))

    def code_to_lambda(self, code: CodeType) -> Callable[..., float]:
        """Converts a Python code object into an executable lambda function.

        The compiled expression is bound to THIS engine's evaluation namespace: the
        modules its own realizations needed, plus ``np`` for the ``np.pi``/``np.e``
        token grammar, so one engine's imports are not reachable from another's
        expressions. Python still injects builtins, and a hostile EXPRESSION is
        still unsafe to compile -- the namespace is scoping, not a sandbox
        (:mod:`simplipy.trust`). It is an instance method: call it on an engine.

        THE ERROR STATE. Where every realization of the engine is one of SimpliPy's own
        (``simplipy.operators.*``, as in the shipped configs), the function is wrapped: a call
        whose first argument is a numpy array (exactly an ``np.ndarray``) runs under
        ``np.errstate(all='ignore')``, entered once for every operation inside it, and leaves
        the caller's error state as it was, on return or on an exception. SimpliPy's
        realizations never warn or raise on a floating-point error (:mod:`simplipy.operators`),
        so such a call runs the compiled code bound to the realizations' compiled-call variants
        (bound once per engine), whose fast path does without an error state of its own per
        operation; the general path of a realization (a complex operand, a Python list) still
        runs under the caller's error state. A call whose first argument is anything else (a
        torch tensor, a scalar) runs its operations as direct calls do. Either way every
        realization gives the values, warnings and exceptions of a direct call; code passed in
        that computes with numpy itself (``np.sin(x)``, ``x + y`` on arrays) runs under the
        ignored state in a call of the first kind. The wrapper keeps the compiled function's
        name and signature (``inspect.signature``; ``__code__`` names the same parameters for
        the code ``as_code`` compiles), and the compiled function itself, bound to this
        engine's namespace and to the public realizations, is its ``__wrapped__``.
        An engine whose config names any other callable (``np.sin``, a bare ``+``) keeps its
        warnings and raising: its compiled functions are not wrapped.

        Parameters
        ----------
        code : CodeType
            The compiled code object to convert.

        Returns
        -------
        Callable[..., float]
            An executable lambda function.
        """
        function = FunctionType(code, self._eval_namespace)()
        if isinstance(function, FunctionType):
            inside = self._inside_namespace()
            if inside is not None:
                return _compiled_call(function, inside)
        return function

    def _inside_namespace(self) -> 'dict[str, Any] | None':
        """The namespace this engine's compiled functions run in inside a compiled call
        (:func:`simplipy.operators._compiled_namespace`: the compiled-call variants of the
        realizations bound in place of the public functions), or None where every realization is
        not one of SimpliPy's own (``simplipy.operators.<name>`` for a name of
        ``simplipy.operators.__all__``, the config's and the core's own for the serialization
        operators the config does not declare): such an engine's compiled functions are not
        wrapped. Decided and built once per evaluation namespace (``import_modules`` builds one)."""
        namespace = self._eval_namespace
        binding = self.__dict__.get('_compiled_binding')
        if binding is None or binding[0] is not namespace:
            inside = _compiled_namespace(namespace) if self._read_realizations_are_own() else None
            binding = self._compiled_binding = (namespace, inside)
        return binding[1]

    def _read_realizations_are_own(self) -> bool:
        realizations = list(self.operator_realizations.values())
        realizations += self._core_realizations().values()
        return all(isinstance(r, str) and r.startswith('simplipy.operators.')
                   and r[len('simplipy.operators.'):] in _OWN_REALIZATIONS for r in realizations)
