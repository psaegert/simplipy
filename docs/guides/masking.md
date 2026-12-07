# Masking

Masking is the user's policy, applied by the library, never a side effect of
simplification: the engine simplifies and delivers the full expression with explicit
constants; which of those constants to abstract into `<constant>` placeholders is your
decision, because it depends on what your application can represent (a model's numeric
vocabulary, a fitter's parameter budget), not on the algebra. `simplipy.masking` is the
mechanism for exactly that decision. It walks the engine's
output (the native tagged form or the explicit binary form) and tells a policy
the structural role of every literal it meets: a multiplicative
coefficient, an additive constant, a `pow` exponent, a `rootn` index, a
`besselj` or `besseli` order. A
policy like "mask constants, but keep in-vocabulary integer exponents" is a
single conditional, and position-blind accidents (masking a `rootn` index into
a skeleton that is NaN almost everywhere) are impossible to write by accident.

Masking is a separate **terminal** step: apply it to `simplify`'s output.

```python
import simplipy as sp
from simplipy import masking

engine = sp.SimpliPyEngine.load("acj-4-llm_0.15", install=True)

# The front door takes any form, with policies by name:
engine.mask(engine.simplify('x1 + 3.14'), 'fittable')
# -> 'x1 + <constant>'

# The module is the mechanism, with explicit policy objects over token forms:
masking.mask(engine.simplify(['+', 'x1', '3.14']), engine,
             masking.mask_fittable)
# -> ['+', 'x1', '<constant>']
```

## The shipped policies

Choosing what to abstract is a real decision with real failure modes, so the
kinds ship in the module rather than being re-invented by every consumer:

- **`mask_all`** — every number, the special constants included. For
  structural comparison.
- **`mask_fittable`** — every number a constant optimizer can actually fit,
  *keeping* the ones it cannot (`pow` exponents, `rootn` indices, the orders of
  `besselj` and `besseli`, which decide where the function has a value). For
  training data. The special constants are masked too wherever they are
  fittable: `x1 * pi` becomes `<constant> * x1`, while `pow(x1, np.pi)` keeps
  its exponent. The orders of `bessely` and `besselk` are masked: both
  functions are defined on `x > 0` alone, at every order.

A custom `(value, role) -> str | None` policy remains the primitive
(`masking.Role` is the role enum, `masking.literal_sites` enumerates the
literal positions with their roles), so any other rule — mask only floats,
keep a given vocabulary — is a one-line function.

`literal_sites` reads a formula as written. A defined function such as `sqrt`
stays a head, and each of its arguments has the role the definition reads it
in, so a literal has the role it has in the definition written out: the `3`
of `sqrt(3)` is a value, as in `rootn(3, 2)`, and in `pow(x0, sqrt(3))` it is
an exponent.

## Redundant constants

Masking runs **two** stages: (a) the positional substitution the policy
drives, then (b) a **collect** pass that re-runs the engine over the result.
Stage (b) removes the redundant `<constant>`s the engine recognises: every
number is one token, but one degree of freedom can still be written as several
literals (a multiple of pi is its coefficient and the constant, `* 4/9 np.pi`),
so a positional pass alone would abstract it into two `<constant>`s for one
degree of freedom — a flat direction for any downstream refiner. It does not
find every redundancy: `(a*x + b)/(c*y + d)` keeps its four constants, though
scaling all four by one value changes nothing. The collect pass also collapses
`c1*c2` and `c1+c2` (one degree of freedom each) while correctly leaving
`c1*x0 + c2*x1` alone (two), and normalizes the shape the way a human would
write it (`x0 / <constant>` → `<constant> * x0`).
`mask(..., collect=False)` gives the raw positional substitution instead.

## Named constants

A named constant, `<constant_NAME>` with NAME letters and digits, is a
parameter shared by every occurrence of its name (see the
[simplify guide](simplify.md#named-constants)). Masking never masks one: it
is not a literal. The collect pass turns a ground part (a part with no data
variable) into one fresh `<constant>` only if the part holds a parameter used
nowhere else in the expression, a `<constant>` or a name used once; a name
used more than once stays, since it ties its uses together:

```python
engine.mask('<constant_a>*<constant_b>*x1 + <constant_a>*x2')
# -> '<constant> * x1 + <constant_a> * x2'
engine.mask('3.7*<constant_a>*x1 + <constant_a>*x2', 'fittable')
# -> '<constant> * x1 + <constant_a> * x2'
engine.mask('<constant_a>*<constant_b>*x1 + <constant_a>*x2 + <constant_b>*x3')
# -> '<constant_a> * <constant_b> * x1 + <constant_a> * x2 + <constant_b> * x3'
```

The number 3.7 is masked and then collected with the name beside it, never
absorbed into `<constant_a>`; in the last example each name is used
elsewhere, so nothing is collected.

## Mask once

Masking **destroys information**: feed `mask` an expression, never a
skeleton. The collect pass can turn structure into a literal (the exponent
of `exp(x1)**2` becoming the coefficient of `exp(2*x1)`), and a second masking
pass then abstracts that literal into a degree of freedom the original never
had. Mask exactly once, as
the last step.
