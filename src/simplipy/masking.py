"""Structure-aware masking toolkit.

Masking is DOWNSTREAM POLICY, not engine behavior: the engine simplifies and delivers the
full expression with explicit constants; consumers decide what to abstract. This module is
the MECHANISM. It walks the engine's output (the native tagged form or the explicit binary
form) and tells a policy the structural ROLE of every literal it meets -- a multiplicative
coefficient, an additive constant, a ``pow`` exponent, a ``rootn`` index, a ``besselj`` or
``besseli`` order -- so a policy
like "mask constants, but keep in-vocabulary integer exponents" is a single conditional,
and position-blind accidents (masking a ``rootn`` index into a skeleton that is NaN almost
everywhere) are impossible to write by accident.

THE KINDS SIMPLIPY SHIPS. Choosing what to abstract is a real decision with real failure
modes, so the kinds live here rather than being re-invented by every consumer:

* :func:`mask_all` -- every number, the special constants included. For structural
  comparison.
* :func:`mask_fittable` -- every number a constant optimizer can actually fit, KEEPING the
  ones it cannot (``pow`` exponents, ``rootn`` indices, ``besselj`` and ``besseli``
  orders). For training data.

WHAT :func:`mask_fittable` KEEPS, AND WHY. It partitions :class:`Role` into
``{COEFFICIENT, ADDEND, VALUE}``, masked, and ``{EXPONENT, ROOT_INDEX, ORDER}``, kept: an
unfittable literal controls the expression's DOMAIN rather than its magnitude.

A custom ``(value, role) -> str | None`` policy remains the primitive, so any other rule
(mask only floats, keep a given vocabulary, ...) is a one-line function.

REDUNDANT CONSTANTS, the ones the engine recognises, are removed. Masking is TWO stages:
(a) the positional substitution the policy drives, then (b) a COLLECT pass that re-runs the
engine over the result. Stage (b) removes the redundancies the engine's canonical form and
rules recognise; it does not establish one constant per degree of freedom in general:
``(a*x + b)/(c*y + d)`` keeps its four constants, though scaling all four by one value changes
nothing. Every number is one token, but ONE degree of freedom can still be written as
several literals: a multiple of a special constant is its coefficient and the constant
(``* 4/9 np.pi``), and numbers whose product leaves the number domain are kept apart, so a
positional pass alone would abstract it into TWO ``<constant>``s for ONE degree of freedom,
and ``c1*c2*x`` is a flat direction for the refiner. Re-running the engine collapses
``c1*c2`` and ``c1+c2`` (one degree of freedom each) while correctly LEAVING
``c1*x0 + c2*x1`` alone (two), because each ``<constant>`` occurrence is an independent
free value, not a shared symbol.

Stage (b) additionally normalizes the SHAPE, which is why a masked coefficient reads the
way a human would write it: ``x0 / <constant>`` becomes ``<constant> * x0`` and
``x0 - <constant>`` becomes ``x0 + <constant>`` -- for a free constant the reciprocal and
the negation are just another free constant, so the engine's own ordering prefers the
multiplicative/additive form.

``mask(..., collect=False)`` gives the raw positional substitution, one token for one.

MASK ONCE. Masking DESTROYS information: feed :func:`mask` an expression, never a
skeleton. It is not promised to be idempotent: stage (b) re-runs the engine, and where a
rule turns STRUCTURE into a literal (an exponent into a coefficient: ``exp(x1)**2`` into
``exp(2*x1)``), a second pass would abstract that literal into a degree of freedom the
original never had.

KEEPING A SYMBOLIC CONSTANT BESIDE A MASKED ONE IS POINTLESS. A policy
may keep ``np.pi`` while masking its coefficient, and the mechanism will honour it -- but
the result ``<constant> * np.pi`` is worth nothing: the constant optimizer just fits an
arbitrary float, and an arbitrary float times pi is an arbitrary float, so the
factorization it looks like it preserves is not there. The shipped kinds mask both and
collapse them to ONE ``<constant>``, which is the honest skeleton. Keep a symbol only if
the DOWNSTREAM consumer can predict its coefficient exactly (an integer or a fraction);
if those coefficients are masked anyway, keeping the symbol buys nothing.

Skeleton SIGN placement is decided entirely by the serializers' shared sign doctrine,
so masking needs no sign handling of its own: a coefficient's sign lives inside the
literal in both dialects (``* -0.84 x0``, ``<mul> -0.84 x0 </mul>``), so masking it
leaves no wrapper behind (``* <constant> x0``); additive term signs are STRUCTURE (the
``<sub>`` section, the explicit binary minus) and stay as spelled -- ``x - C`` and
``x + C`` are distinct canonical states, and collapsing the masked families
(``- x0 <constant>`` == ``+ x0 <constant>`` as skeletons) is downstream skeleton
normalization, deliberately outside this module's positional contract.

Example (the flash-ansr-style policy)::

    from simplipy import masking

    def keep_structure(value: str, role: masking.Role) -> str | None:
        if role in (masking.Role.EXPONENT, masking.Role.ROOT_INDEX, masking.Role.ORDER):
            return None            # keep structural integers: pow x0 2 stays pow x0 2
        return "<constant>"        # abstract every value-position literal

    skeleton = masking.mask(engine.simplify(tokens), engine, keep_structure)
"""
import enum
from typing import TYPE_CHECKING, Callable, Optional, cast

from simplipy.utils import is_named_constant, is_numeric_string, reserved_numeric_spelling

if TYPE_CHECKING:
    from simplipy.engine import SimpliPyEngine

# The DECLARED surface. The typing helpers this module imports are not part of it.
__all__ = ["Role", "literal_sites", "mask", "mask_all", "mask_fittable"]


class Role(enum.Enum):
    """The structural position of a literal inside a canonical expression."""

    COEFFICIENT = "coefficient"  # a factor in a multiplicative context (incl. / operands)
    ADDEND = "addend"            # a term in an additive context (incl. - operands)
    EXPONENT = "exponent"        # the second operand of ``pow``
    ROOT_INDEX = "root_index"    # the second operand of ``rootn``
    ORDER = "order"              # the first operand of ``besselj``/``besseli`` (nu of J_nu(x))
    VALUE = "value"              # everything else: function argument, pow base, lone literal


#: The STRUCTURAL roles: a literal whose value decides the expression's domain, which types
#: its whole subtree (the exponent ``3/2`` is three literals, each an exponent).
_TYPED = (Role.EXPONENT, Role.ROOT_INDEX, Role.ORDER)

# A lattice bag's members are function arguments (VALUE), as in ``max a b``; it has no
# inverse section.
_OPENERS = {"<add>": ("</add>", "<sub>", Role.ADDEND),
            "<mul>": ("</mul>", "<div>", Role.COEFFICIENT),
            "<max>": ("</max>", None, Role.VALUE),
            "<min>": ("</min>", None, Role.VALUE)}
#: The tokens only the tagged dialect writes (its bag delimiters).
_TAGGED_DELIMITERS = frozenset(_OPENERS) | frozenset(c for c, _, _ in _OPENERS.values())
# Sign/reciprocal wrappers are role-transparent: the literal in ``neg 2`` plays whatever
# role the wrapped position plays.
_TRANSPARENT = {"neg", "inv"}
# Special constants are SITES like any numeric literal ("mask
# all should mask all, even pi or e or other specials") -- the POLICY decides their fate,
# which keeps a future pi-vocabulary pipeline a one-line policy away. Poles and nan are
# deliberately NOT here: a fitted `<constant>` is finite by doctrine, so masking an
# infinity would manufacture an unfittable skeleton.
_SPECIAL_CONSTANTS = {"np.pi", "np.e"}


def literal_sites(tokens: list[str], engine: "SimpliPyEngine") -> list[tuple[int, str, Role]]:
    """Every numeric literal AND special constant (``np.pi``/``np.e``) in ``tokens``
    with its index and structural :class:`Role`.

    Accepts both the tagged and the explicit projection (and any mix the shared parser
    accepts). ``engine`` supplies the config's function arities and its DEFINED FUNCTIONS;
    the tag delimiters and the core serialization language (``pow``/``rootn``/``*``/``/``/
    ``+``/``-``/``neg``/``inv``) are understood natively. Raises ``ValueError`` on a
    malformed sequence.

    A DEFINED FUNCTION is read as written, each argument in the role its definition reads
    that argument in, so the sites are the ones its expansion has: ``sqrt(3)``'s ``3`` is a
    VALUE, as in ``rootn(3, 2)``, and ``pow(x0, sqrt(3))``'s is an EXPONENT. A literal
    written in an argument its definition reads in more than one role (``x^x`` defined as
    ``pow(_0, _0)``: a base and an exponent) has no single role: ``ValueError``. The same
    head with no literal in that argument reads as usual.
    """
    # Read the tables DIRECTLY: a wrong `engine` must fail here at the boundary, never
    # degrade the walk to an empty arity map -- function tokens would read as leaves,
    # giving misleading "malformed" errors on explicit input and silently wrong roles
    # on tagged input (the argument literal takes the enclosing bag's role).
    # The same token-boundary ruling as the core -- a reserved numeric spelling
    # (``inf``, ``1_000``, ``0x10``) must never reach the role walk as a "symbol".
    for t in tokens:
        if reserved_numeric_spelling(t):
            raise ValueError(
                f"invalid token {t!r}: reserved numeric spelling -- a value to Python or a "
                f"malformed numeral, but not a simplipy numeric literal; use the "
                f"canonical spelling "
                f"('5', '0.5', '1e-05', '1/3', '1/1.01', float(\"inf\"), float(\"-inf\"), float(\"nan\"))")
    sites: list[tuple[int, str, Role]] = []
    for i, t, role in _RoleWalk(engine).leaves(tokens, Role.VALUE, _is_literal):
        if isinstance(role, _NoSingleRole):
            raise ValueError(f"literal {t!r} at index {i}: {role.reason}")
        sites.append((i, t, role))
    return sites


def _is_literal(token: str) -> bool:
    """A leaf :func:`literal_sites` reports: a number or a special constant, never ``<constant>``."""
    return token != "<constant>" and (token in _SPECIAL_CONSTANTS or is_numeric_string(token))


class _NoSingleRole:
    """What a walk reads inside an argument its defined function's definition reads in more
    than one role (or in none): every leaf of that argument, whatever it nests in, has no
    single role. Harmless for a variable; a literal there is refused."""

    def __init__(self, reason: str) -> None:
        self.reason = reason


class _RoleWalk:
    """The role walk over one engine's tables: every leaf of an expression with the
    :class:`Role` it is read in."""

    def __init__(self, engine: "SimpliPyEngine") -> None:
        self.engine = engine
        self.arity = dict(engine.operator_arity)
        self.defined = {name: int(spec['arity']) for name, spec in engine.defined_functions.items()}
        self._argument_roles: dict[tuple[str, Role], tuple[Role | _NoSingleRole, ...]] = {}

    def argument_roles(self, name: str, role: Role) -> tuple[Role | _NoSingleRole, ...]:
        """The role of each argument of the DEFINED FUNCTION ``name`` read in ``role``: the role
        in which the walk reads that argument in the expansion (``name`` applied to fresh
        variables, expanded by the engine), the reading every canonical entry gives it."""
        key = (name, role)
        if key not in self._argument_roles:
            params = [f"x{k}" for k in range(self.defined[name])]
            read: dict[str, set[Role | _NoSingleRole]] = {p: set() for p in params}
            for _, t, r in self.leaves(self.engine._expand_defined([name, *params]), role,
                                       read.__contains__):
                read[t].add(r)
            roles: list[Role | _NoSingleRole] = []
            for k, p in enumerate(params):
                (single,) = read[p] if len(read[p]) == 1 else (None,)
                if isinstance(single, Role):
                    roles.append(single)
                else:
                    how = ("in no role" if not read[p] else "in more than one role ("
                           + ", ".join(sorted(r.value if isinstance(r, Role) else "none"
                                              for r in read[p])) + ")")
                    roles.append(_NoSingleRole(
                        f"the definition of {name!r} reads its argument {k} {how}, so a "
                        f"literal written there has no single role"))
            self._argument_roles[key] = tuple(roles)
        return self._argument_roles[key]

    def leaves(self, tokens: list[str], start: Role,
               keep: Callable[[str], bool]) -> list[tuple[int, str, Role | _NoSingleRole]]:
        """Every leaf of ``tokens`` (a literal, a constant, a variable) that ``keep`` accepts,
        with its index and the role it is read in, the whole expression read in ``start``."""
        arity, defined = self.arity, self.defined
        sites: list[tuple[int, str, Role | _NoSingleRole]] = []

        # The walk is ITERATIVE, so every depth the core reads (up to its 4,096-token cap) reads
        # here too; a recursive walk raised RecursionError from depth 1,000 on. `work` holds
        # what is still to read, top last: a Role is one subtree read in that role, a tuple an
        # open bag `(opener, closer, section, member_role)` reading members until its closer (a
        # lattice bag has no section: None).
        work: list[Role | _NoSingleRole | tuple[str, str, str | None, Role | _NoSingleRole]] = [start]
        i = 0
        while work:
            item = work.pop()
            if isinstance(item, tuple):
                opener, closer, section, member_role = item
                if i >= len(tokens):
                    raise ValueError(f"malformed tagged expression: unclosed {opener}")
                if tokens[i] == closer:
                    i += 1
                elif tokens[i] == section:
                    i += 1
                    work.append(item)
                else:
                    work.extend((item, member_role))
                continue
            role = item
            if i >= len(tokens):
                raise ValueError("malformed prefix expression: ran out of tokens")
            t = tokens[i]
            i += 1
            # A TYPED position types its whole subtree: an exponent written as arithmetic of
            # literals (``pow x0 / 3 2``, ``pow x0 <mul> 3 <div> 2 </mul>``, which the readers
            # accept) controls the DOMAIN in each of them exactly as a bare exponent does -- so every
            # operator inside an exponent / root index / order passes the typed role down: the
            # openers and the arithmetic instead of their COEFFICIENT / ADDEND roles, and a
            # function, a power, a root and a Bessel function instead of their own operands'
            # roles (``pow(x, abs(2))``'s ``2`` is an exponent).
            # An argument with no single role passes that down the same way.
            typed = role in _TYPED or role.__class__ is _NoSingleRole
            children: tuple[Role | _NoSingleRole, ...]
            if t in _OPENERS:
                closer, section, member_role = _OPENERS[t]
                work.append((t, closer, section, role if typed else member_role))
                continue
            if t == "pow":
                children = (Role.VALUE, Role.EXPONENT)
            elif t == "rootn":
                children = (Role.VALUE, Role.ROOT_INDEX)
            elif t in ("besselj", "besseli") and arity.get(t) == 2:
                children = (Role.ORDER, Role.VALUE)
            elif t in ("*", "/"):
                children = (Role.COEFFICIENT, Role.COEFFICIENT)
            elif t in ("+", "-"):
                children = (Role.ADDEND, Role.ADDEND)
            elif t in _TRANSPARENT:
                children = (role,)
            elif t in defined:
                children = ((role,) * defined[t] if typed
                            else self.argument_roles(t, cast(Role, role)))
            elif arity.get(t):
                children = (Role.VALUE,) * int(arity[t])
            else:
                if keep(t):
                    sites.append((i - 1, t, role))
                continue
            # the children are read first to last: pushed last to first
            work.extend(reversed((role,) * len(children) if typed else children))

        if i != len(tokens):
            raise ValueError("malformed prefix expression: trailing tokens")
        return sites


def mask(tokens: list[str], engine: "SimpliPyEngine",
         policy: Callable[[str, Role], Optional[str]], *, collect: bool = True) -> list[str]:
    """Apply a masking ``policy``: ``policy(value, role)`` returns the replacement token,
    or ``None`` to keep the literal as written.

    Two stages. (a) The policy is applied POSITIONALLY, one literal at a time, so a policy
    is a pure ``(value, role)`` decision and nothing else. (b) ``collect`` then re-runs the
    engine over the substituted tokens, which removes the redundant ``<constant>``s the
    engine recognises -- see the module docstring. The emitted dialect is preserved.

    Pass ``collect=False`` for the raw positional substitution (a strict 1:1 token
    correspondence with ``tokens``), redundant constants included.

    NAMED CONSTANTS (``<constant_NAME>``) are parameters, never literals: the policy does not
    see them, and stage (b) keeps every name the expression uses more than once. A ground part
    (no data variable) that holds such a name and a parameter used nowhere else (a
    ``<constant>``, or a name used once) becomes one fresh ``<constant>``:
    ``c_a*c_b*x1 + c_a*x2`` is ``<constant>*x1 + c_a*x2``, and ``3.7*c_a*x1 + c_a*x2``, its
    3.7 masked, likewise, while ``c_a*c_b*x1 + c_a*x2 + c_b*x3`` keeps both names (each is
    used elsewhere) and ``c_a*x1 + c_a*x2`` has nothing to merge.

    ONE-SHOT -- feed it an unmasked expression, never a skeleton. ``mask`` is not promised
    to be idempotent: where stage (b) turns STRUCTURE into a literal (an exponent into a
    coefficient: ``exp(x1)**2`` into ``exp(2*x1)``), a second pass would abstract that
    literal into a free constant -- a degree of freedom the original never had.
    """
    out = list(tokens)
    for idx, value, role in literal_sites(tokens, engine):
        replacement = policy(value, role)
        if replacement is not None:
            out[idx] = replacement
    if collect and any(is_named_constant(t) for t in out):
        # The ground parts that hold a name used more than once and a parameter used nowhere
        # else, each one fresh `<constant>` (the core's `collect_parameters`), in the input's
        # dialect. The simplification below never collects such a part: it reads a name used
        # more than once as a variable.
        form = 'tagged' if _TAGGED_DELIMITERS.intersection(out) else 'explicit'
        out = engine._core.collect_parameters(out, form)
    if collect and out != list(tokens):
        # simplify mirrors the input container AND the input DIALECT, so the collect
        # stage needs no projection argument: a tagged
        # sequence comes back tagged, an explicit one explicit. The masked `out` carries
        # the same delimiters as `tokens` -- a policy replaces literals, never tags.
        out = cast(list[str], engine.simplify(out))
    return out


def mask_all(value: str, role: Role) -> Optional[str]:
    """KIND 1 -- mask everything. Every number becomes ``<constant>``: an integer, a
    fraction, a decimal, and the special constants (``np.pi``/``np.e``) too.

    This masks EXPONENTS and ROOT INDICES as well, which makes the skeleton hard or
    impossible to fit (see :func:`mask_fittable` for why). Use it when the skeleton is
    for structural comparison rather than for a constant optimizer.
    """
    return "<constant>"


def mask_fittable(value: str, role: Role) -> Optional[str]:
    """KIND 2 -- mask every number a constant optimizer can actually fit, and KEEP the
    ones it cannot.

    The criterion is not a taste call: a literal is UNFITTABLE when its value controls the
    expression's DOMAIN rather than its magnitude, so moving it off its exact value does
    not make the fit worse, it makes the function undefined.

    * ``rootn`` INDEX -- ``rootn(x, 3.5)`` is ``nan`` for EVERY ``x``. The index lives on
      the integers, so a continuous optimizer has no gradient anywhere to descend.
    * ``pow`` EXPONENT -- ``pow(x, 2.5)`` is ``nan`` wherever ``x < 0``. The exponent's
      integrality decides the domain, so masking it silently deletes half the data.
    * ``besselj`` and ``besseli`` ORDER -- ``besselj(2.5, x)`` is ``nan`` wherever ``x < 0``,
      and an integer order's parity decides the function's: the order controls the domain as
      an exponent does.

    Everything else is smooth in its literal (``c*x``, ``x+c``, ``log(c*x)``) and is
    masked, the orders of ``bessely`` and ``besselk`` among them: both are defined on
    ``x > 0`` alone at every order. This is the policy for training-data preparation.
    """
    if role in _TYPED:
        return None
    return "<constant>"
