# Description length

SimpliPy simplifies symbolic expressions: formulas such as `x1*exp(-x2/x3)`, built from
variables, numbers, operators and functions. A formula may hold slots, each written
`<constant>`, for numbers that are not known yet. Such a formula is a template. A fit is a
numerical search for the numbers that make a formula match data, and it fills the slots. When
several candidate formulas fit the same data, a common rule ranks them by fit and length
together: a short formula wins unless a longer one fits much better. SimpliPy measures that
length as the formula's description length, in thousandths of a bit, in two ways:
`complexity()` measures what a formula is, the canonical form SimpliPy reads it into, and
`written_complexity()` measures the formula exactly as it is written.
[srbf](https://srbf.readthedocs.io/), a benchmark for methods that find formulas in data,
reports a formula's description length in bits as MDL, named after the minimum description
length principle.

```python
import simplipy as sp

engine = sp.SimpliPyEngine.load("acj-4-llm_0.15", install=True)
engine.complexity('pi*x1')           # -> 13000
engine.written_complexity('pi*x1')   # -> 13000
```

An engine is SimpliPy's vocabulary of operators and functions together with its rule sets, the
rewrites that `simplify` may apply; `install=True` downloads `acj-4-llm_0.15`, SimpliPy's
default engine. The description length does not depend on the rule sets: an engine without
rules gives each formula the description length that `acj-4-llm_0.15` gives it.
`complexity()` depends on the mode, `strict` (the default) or `permissive`, only through
[reading](#complexity-measures-the-form-a-mode-reads); `written_complexity()` takes no mode.
Every description length on this page is that of `complexity()`, unless the text or a table
names the written price, and it is the same in both modes unless the text or a table names a
mode.

## A description length is modelled on the length of a message

Picture sending a formula, as a string of bits, to someone who knows SimpliPy's vocabulary but
not the formula. The description length is modelled on the length of that message. The encoding
is fixed in advance and gives each symbol a fixed number of bits: a sum or a product costs 3
bits, `sin` 6 bits, and `asin` 8 bits. A number's length grows roughly with its significant
digits: `2` costs 2.585 bits, `3.14` costs 10.884 bits, and `3.141592653589793` costs 56.480
bits. Lengths are in bits and need not be whole: choosing among 3 equally likely options takes
\(\log_2 3 \approx 1.585\) bits. Unlike a real message, a few parts cost nothing; the
[formula](#the-description-length-is-a-sum-over-the-parts) lists them.

Under this measure, a shorter description length means a simpler formula. `pi*x1` costs 13 bits
and `3.141592653589793*x1` costs 65.480 bits, although their values agree to 16 digits, and
`simplify` turns the second into the first.
[Simplifying a formula never raises its description length](#simplification-never-raises-the-description-length).

## complexity() measures the form a mode reads

Before `complexity()` measures a formula, SimpliPy reads it into its canonical form, a standard
spelling, and `complexity()` returns the description length of that form. In both modes,
reading:

- removes the grouping of sums and products and puts their parts in a fixed order;
- collects like terms and like factors;
- drops a factor 1, a term 0 and an exponent 1, and reads `x1^0` as `1` and `0*x1` as `0`;
- merges a power of a power into one power when both exponents are whole numbers, as
  `(x3^2)^-1` becomes `x3^-2`;
- holds each number exactly, as a fraction, and computes with these numbers exactly; in
  `strict`, a number's numerator and denominator are at most \(2^{1022} \approx 4.5 \cdot
  10^{307}\), and a literal outside that range, such as `1e-320`, is kept as written, and so is
  a product of numbers whose value would fall outside it, such as `1e200*1e200`;
- in `strict`, reads a number that is not a whole number at the value float64, 64-bit floating
  point, reads it as, written as its shortest decimal, where that costs less than the number
  as written; `permissive` can read such a number at another value near it, as the last row
  of the second table below shows;
- computes a power, a root or the absolute value of a number where the result is a number:
  `abs(-2)`, `rootn(4, 2)` and `8^(1/3)` are read as `2`;
- writes `exp(1)` as `e`; `pi` and `e` are the two mathematical constants SimpliPy writes by
  name;
- writes a power with the exponent \(1/2\), or another even unit fraction, as a root:
  `x1^(1/2)` as `rootn(x1, 2)` and `x1^(1/4)` as `rootn(x1, 4)`, where `rootn(x, n)` is the
  real \(n\)-th root of \(x\);
- drops a number that multiplies a `<constant>` or is added to it;
- multiplies out a product of a sum with a factor that appears again inside the sum, so that
  no quantity's powers are nested: `x1*(x1 + 1)` is read as `x1 + x1^2`, while `x1*(x2 + x3)`
  stays a product;
- places minus signs, as the [next section](#a-minus-sign-costs-one-bit) describes;
- applies a few more identities that the mode accepts, such as `rootn(x1^3, 3)` and
  `log(exp(x1))` read as `x1`; the [formal specification](../formal.md#3-the-normalization-function)
  describes when it accepts one.

<!-- price-table -->
| typed | read as | bits |
|---|---|---|
| `x2 + x1` | `x1 + x2` | 15 |
| `(x1 + x2) + x3` | `x1 + x2 + x3` | 21 |
| `x1 + x1` | `2*x1` | 11.585 |
| `x1*x1` | `x1^2` | 11.585 |
| `x1/x1` | `1` | 2 |
| `1*x1 + 0` | `x1` | 6 |
| `(x3^2)^-1` | `x3^-2` | 12.585 |
| `2*3` | `6` | 3.807 |
| `0.1 + 0.2` | `3/10`, printed `0.3` | 4 |
| `0.1000000000000000055511151231257827` | `0.1` | 3 |
| `exp(1)` | `e` | 4 |
| `x1^(1/2)` | `rootn(x1, 2)` | 14.585 |
| `x1/9.81` | `100/981*x1`, printed `x1/9.81` | 22.525 |
| `2*<constant>*x1` | `<constant>*x1` | 76 |
| `x1*(x1 + 1)` | `x1 + x1^2` | 20.585 |
| `acos(-1)` | `acos(-1)` | 11 |

- `0.1 + 0.2` is read as \(3/10\): SimpliPy adds \(1/10\) and \(1/5\) exactly.
- `0.1000000000000000055511151231257827` is the value float64 holds for `0.1`, to 34 digits.
  float64 reads it as that value, whose shortest decimal is `0.1`, so it costs 3 bits.
- `x1/9.81` is read as `100/981*x1`: numbers are exact, so dividing by \(9.81\) multiplies by
  its exact reciprocal, \(100/981\), which costs least written as the divisor `9.81`
  ([numbers](#a-number-costs-the-shortest-of-its-codes)).
- `x1^(1/2)` costs 14.585 bits because it is read as `rootn(x1, 2)`, and `x1*(x1 + 1)` costs
  20.585 because it is read as `x1 + x1^2`. Neither typed spelling is what `complexity()`
  measures; [`written_complexity()`](#the-written-price) prices them at 12.585 and 20 bits.

Reading gives each formula one fixed form, so that formulas that differ only in the ways listed
above get the same description length. The fixed form can cost more than the typed one, as
`x1^(1/2)` shows. Finding a cheaper formula is the job of [simplification](simplify.md):
`acos(-1)` is read as written, at 11 bits, and simplification turns it into `pi`, at 4.

The two modes accept different identities while reading. `strict` follows the float64
evaluator, and `permissive` the real numbers, together with identities that hold only up to
sign or domain:

<!-- price-table -->
| typed | strict reads | strict bits | permissive reads | permissive bits |
|---|---|---|---|---|
| `atanh(tanh(x1))` | `atanh(tanh(x1))` | 22 | `x1` | 6 |
| `acosh(cosh(x1))` | `abs(x1)` | 12 | `x1` | 6 |
| `rootn(x1^2, 2)` | `rootn(x1^2, 2)` | 20.170 | `x1` | 6 |
| `sin(0)` | `sin(0)` | 8 | `0` | 2 |
| `exp(log(2))` | `exp(log(2))` | 14.585 | `2` | 2.585 |
| `0.3000000000000000444` | `0.30000000000000004` | 59.906 | `0.3` | 4 |

- `strict` keeps `atanh(tanh(x1))`: float64's `tanh` rounds to exactly 1 for large arguments,
  where `atanh` is infinite.
- `acosh(cosh(x1))` is `abs(x1)` in the real numbers, and `permissive`, which also accepts
  identities that hold only up to sign, reads it as `x1`.
- `strict` reads a function applied to a number, such as `sin(0)`, as written, and so does
  `permissive` except for a few such applications it reads as their value. Simplification
  turns `sin(0)` into `0` in both modes, and keeps `sin(2)` in both, because the value of
  `sin(2)`, 0.9092974268256817, costs more.
- `0.3000000000000000444` lies between two float64 values. `strict` reads it as the nearer,
  `0.30000000000000004`; `permissive` takes the other, whose shortest spelling, `0.3`, is
  shorter.

An engine without rules reads these the same way, so this is reading, not a rewrite. The
argument `mode` picks the mode, and the result is again in thousandths of a bit:

```python
engine.complexity('atanh(tanh(x1))')                     # -> 22000
engine.complexity('atanh(tanh(x1))', mode='permissive')  # -> 6000
```

Since the modes read a formula into different forms, the description lengths of two modes are
not compared with each other. The [simplification guide](simplify.md#soundness-modes) describes
the modes.

## A minus sign costs one bit

A minus sign costs one bit wherever it stands. On a number it is the number's sign bit: `-2`
costs 3.585 bits and `2` costs 2.585. On a product it is one bit: `-x1*x2` costs 16 bits and
`x1*x2` 15. A minus sign standing alone is a sign, not a product with \(-1\), and pays no
product's 3 bits: `-x1` costs 7 bits, one more than `x1`, and `x1 - x2` costs 16 bits, one more
than `x1 + x2`. On `inf`, a minus sign gives the symbol `-inf`, which costs 8 bits, as `inf`
does.

Since every minus sign costs one bit, reading keeps as few as it can. Where two placements keep
the same number of signs, it takes the one whose signs stand further out, and where that ties
too, a fixed order on the forms decides:

- A sum is held with its terms' signs as typed, or as one minus sign in front of the sum with
  every term's sign flipped, whichever has fewer signs: `-x1 - x2 - x3` is read as
  `-(x1 + x2 + x3)`, one sign instead of three, and `-(x1 - x2)` as `x2 - x1`.
  `x1 - x2 - x3` and `-(-x1 + x2 + x3)` keep two signs either way, and both read as
  `x1 - x2 - x3`.
- An odd function is one with \(f(-a) = -f(a)\): `sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`,
  `asinh`, `atanh`, `erf`, and `rootn` with an odd index, such as `rootn(x1, 3)`. A minus sign
  on its argument moves out in front of it:
  `sin(-x1)` is read as `-sin(x1)`, and `x1*sin(-x2)` as `-x1*sin(x2)`. `-tanh(x1 - x2)` is
  read as `tanh(x2 - x1)`, one sign instead of two.
- A minus sign on a function of a number stays with the number: `-sin(2)` is read as
  `sin(-2)`, and `-x1*tanh(3)` as `x1*tanh(-3)`.
- An odd power takes a minus sign out of its base: `(-x1)^3` is read as `-x1^3`. An even power
  drops a minus sign on its base, and `cos`, `cosh` and `abs` drop one on their argument:
  `(-x1)^2` is read as `x1^2`, and `cos(-x1)` as `cos(x1)`.

The printed result shows each term of a sum with its own sign, so `-(x1 + x2 + x3)` prints as
`-x1 - x2 - x3`.

<!-- price-table -->
| typed | read as | bits |
|---|---|---|
| `-2` | `-2` | 3.585 |
| `-2*x1` | `-2*x1` | 12.585 |
| `-x1*x2` | `-x1*x2` | 16 |
| `-x1` | `-x1` | 7 |
| `x1 - x2` | `x1 - x2` | 16 |
| `x1 - 1` | `x1 - 1` | 12 |
| `1 - x1` | `1 - x1` | 12 |
| `-x1 - x2 - x3` | `-(x1 + x2 + x3)` | 22 |
| `-(x1 - x2)` | `x2 - x1` | 16 |
| `x1 - x2 - x3` | `x1 - x2 - x3` | 23 |
| `sin(-x1)` | `-sin(x1)` | 13 |
| `x1*sin(-x2)` | `-x1*sin(x2)` | 22 |
| `-tanh(x1 - x2)` | `tanh(x2 - x1)` | 24 |
| `-sin(2)` | `sin(-2)` | 9.585 |
| `-x1*tanh(3)` | `x1*tanh(-3)` | 21 |
| `(-x1)^3` | `-x1^3` | 13 |
| `(-x1)^2` | `x1^2` | 11.585 |
| `cos(-x1)` | `cos(x1)` | 12 |
| `-inf` | `-inf` | 8 |

## The description length is a sum over the parts

The description length of a read form is a sum over its parts:

$$
\text{description length} \;=\; \sum_{\text{symbols } s} c(s) \;+\; \sum_{\text{signs}} 1 \;+\; \sum_{\text{numbers } v} L(v)
$$

A symbol \(s\) is an operator, a function, a variable, `pi`, `e`, `<constant>`, a named
constant, `inf`, `-inf` or `nan`, and \(c(s)\) is its entry in the [symbol table](#every-symbol-costs-a-fixed-number-of-bits).
A sum, a product and a power each count once, however many terms or factors they have. A sign
is a minus sign on anything but a number, and costs one bit; a number's sign is part of
\(L(v)\). The exponent \(-1\) of a power, as in `x1/x2` or `1/x1`, is division: it is not a
number \(v\) and costs nothing. A number \(v\) costs

$$
L(v) \;=\; 1 \;+\; [\,v<0\,] \;+\; \min\!\big(\,\ell(p) + [\,q\neq 1\,]\,\ell(q),\;\; \ell(m) + \ell(k),\;\; 1 + \ell(m') + \ell(k')\,\big),
\qquad \ell(x) \;=\; \max\!\big(1,\; \log_2(1+|x|)\big).
$$

- The first 1 is the selector bit, which says which code follows. A number with only one code
  pays it too, since the receiver reads it before it knows the number.
- \([\,v<0\,]\) is 1 for a negative number and 0 otherwise: the sign bit.
- The fraction code writes \(v\) as \(\pm p/q\) in lowest terms. \([\,q\neq 1\,]\) is 1 when
  \(v\) is not a whole number, so a whole number pays only for \(p\).
- The decimal code writes \(v\) as \(\pm m \cdot 10^{k}\), with \(m\) a whole number that does
  not end in 0 and \(k \neq 0\): \(0.25\) is \(25 \cdot 10^{-2}\), and \(1000\) is
  \(1 \cdot 10^{3}\). The minimum takes it only where it exists. \(1/3\) has none, and neither has
  \(7\), whose \(k\) would be 0.
- The reciprocal code writes \(v\) as \(\pm 1/c\), with \(c = m' \cdot 10^{k'}\) in the decimal
  code: \(100/981\) is \(1/9.81\), and its 1 costs \(\ell(1) = 1\) bit. It exists only for a
  \(v\) that is not a whole number, whose reciprocal has a decimal code, and whose \(q\) is above
  24: \(10/27\) is \(1/2.7\), while \(10/23\) has no reciprocal code.
- \(\ell(x)\) is the cost of writing one whole number, about the number of binary digits it
  needs: \(\ell(1) = 1\), \(\ell(2) = 1.585\), \(\ell(3) = 2\). It ignores the sign of \(x\), and
  it is never below 1 bit, which matters only for the number 0.

`complexity()` rounds each logarithm to three decimal places before the sum. A literal kept as
written, such as `1e-320`, is measured from its value by the same codes. These parts cost
nothing: the exponent \(-1\) above, the coefficient 1 of a product such as `x1*x2`, the sign of
\(k\) and of \(k'\), whether a \(q\) follows, and the number of terms or factors of a sum or
product. So `1000` and `0.001` both cost 4 bits. The [formal specification](../formal.md#5-the-reduction-ordering) states this
formula, and its proof that simplification always ends rests on it.

## Every symbol costs a fixed number of bits

The table is set by hand. For sums, products, powers, `rootn` and the inverse and hyperbolic
functions, its bits are within one bit of what their frequencies give in a corpus of 400
templates from symbolic regression, the search for formulas that fit data: a kind of part, such
as a sum or `tanh`, that makes up a fraction \(f\) of all parts in the corpus would cost
\(\log_2(1/f)\) bits. A variable costs more than its frequency gives, because it also names
which variable it is: 6 bits, whatever its name and however many variables a formula has. `pi`
and `e` occur nowhere in the corpus; they cost less than the cheapest formula for either value,
`acos(-1)` at 11 bits and `exp(1)` at 8, so that writing the name lowers the description
length. A minus sign costs one bit, the bit that tells an expression from its negation.
`<constant>` costs 67 bits: the largest \(L(v)\) of a float64 number written in its shortest
decimal spelling is 66.649 bits, the cost of `-8.9002954340287245e-308`, and 67 is that,
rounded up. A [named constant](simplify.md#named-constants), `<constant_NAME>`, a slot whose
occurrences all hold one value, costs 67 bits at every occurrence too. The
table is part of SimpliPy and the same for every engine; an engine's vocabulary only decides
which symbols exist.

<!-- symbol-table -->
| symbol | bits |
|---|---|
| a variable, such as `x1` or `x12` | 6 |
| a sum, a product, a power | 3 |
| `pi`, `e` | 4 |
| `exp`, `log`, `abs`, `sin`, `cos`, `tan`, `rootn` | 6 |
| `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, any other function, `inf`, `-inf`, `nan` | 8 |
| `<constant>`, `<constant_NAME>` | 67 |
| a minus sign | 1 |

<!-- price-table -->
| typed | bits | parts |
|---|---|---|
| `x1 + x2` | 15 | sum 3 + `x1` 6 + `x2` 6 |
| `x1 + x2 + x3` | 21 | sum 3 + `x1` 6 + `x2` 6 + `x3` 6 |
| `x1*x2` | 15 | product 3 + `x1` 6 + `x2` 6 |
| `x1/x2` | 18 | product 3 + `x1` 6 + power 3 + `x2` 6 |
| `1/x1` | 9 | power 3 + `x1` 6 |
| `x1^2` | 11.585 | power 3 + `x1` 6 + `2` 2.585 |
| `-x1` | 7 | sign 1 + `x1` 6 |
| `x1 - x2` | 16 | sum 3 + `x1` 6 + sign 1 + `x2` 6 |
| `sin(x1)` | 12 | `sin` 6 + `x1` 6 |
| `asin(x1)` | 14 | `asin` 8 + `x1` 6 |
| `rootn(x1, 3)` | 15 | `rootn` 6 + `x1` 6 + `3` 3 |
| `pi*x1` | 13 | product 3 + `pi` 4 + `x1` 6 |

- `x1 + x2 + x3` costs one sum, not two: SimpliPy holds a sum of any length as one sum.
- `x1/x2` costs 3 bits more than `x1*x2`. SimpliPy reads a division as a product with a power,
  `x1*x2^-1`, and pays for the power; its exponent \(-1\) is free.
- `1/x1` is the power `x1^-1` alone, 3 bits more than `x1`.

## A number costs the shortest of its codes

For a number held exactly, the value is measured, not the way it is typed: `0.5` and `1/2` cost
the same.

<!-- price-table -->
| number | bits | code |
|---|---|---|
| `0` | 2 | fraction, the only code |
| `2` | 2.585 | fraction, the only code |
| `7` | 4 | fraction, the only code |
| `10` | 3 | decimal \(1 \cdot 10^{1}\), the cheapest code |
| `1000` | 4 | decimal \(1 \cdot 10^{3}\), the cheapest code |
| `1000000` | 4.807 | decimal \(1 \cdot 10^{6}\), the cheapest code |
| `-2` | 3.585 | fraction, the only code, and the sign bit |
| `0.5` | 3.585 | fraction \(1/2\), the cheapest code |
| `0.1` | 3 | decimal \(1 \cdot 10^{-1}\), the cheapest code |
| `0.001` | 4 | decimal \(1 \cdot 10^{-3}\), the cheapest code |
| `1/3` | 4 | fraction, the only code |
| `22/7` | 8.524 | fraction, the only code |
| `3.14` | 10.884 | decimal \(314 \cdot 10^{-2}\), the cheapest code |
| `3.141592653589793` | 56.480 | decimal, the cheapest code |
| `9.81` | 12.525 | decimal \(981 \cdot 10^{-2}\), the cheapest code |
| `100/981` | 13.525 | reciprocal \(1/9.81\), the cheapest code |
| `10/27` | 7.807 | reciprocal \(1/2.7\), the cheapest code |
| `10/23` | 9.044 | fraction, the only code |
| `6.674e-11` | 17.612 | decimal \(6674 \cdot 10^{-14}\), the cheapest code |
| `1e-320` | 10.326 | decimal \(1 \cdot 10^{-320}\), the cheapest code |

- `10` costs less than `7`. Ten is the selector bit and two whole numbers of 1 bit each, 3 bits;
  seven is the selector bit and 3 bits for 7, 4 bits.
- `1000000` costs only 4.807 bits: it is \(1 \cdot 10^{6}\), and writing the 6 costs 2.807 bits.
- `0.5` costs more than `0.1`. One half is cheapest as the fraction \(1/2\), while one tenth is
  \(1 \cdot 10^{-1}\), as cheap as `10`.
- `0.001` costs the same as `1000`: both write the whole numbers 1 and 3, and the sign of \(k\)
  is free.
- `100/981` costs 13.525 bits as \(1/9.81\), one bit more than `9.81`; its fraction code would
  cost 17.598.

A number's digits all count: `0.30000000000000004` costs 59.906 bits where `0.3` costs 4, and
`3.141592653589793` is measured as the decimal it is, although simplification recognizes it as
`pi`.

No code writes a power, so a power of numbers read as its exact whole number costs that number's
digits. This is a known limitation, and a fix is coming soon: in `strict`, a power of numbers up
to \(2^{1022}\) is read as its exact whole number, so `2^1000*x1` costs 1,010 bits where it is
written at 18.585, and simplification writes it as a 302-digit whole number times `x1` (0.14.7
kept `2^1000*x1`). `2^1023*x1` stays a power in `strict`, and `permissive` writes it as a
308-digit whole number.

## A formula is measured with the numbers it has

A template is measured with its slots, at 67 bits each, and a fitted formula with its fitted
numbers in place. Flash-ANSR, a neural network that proposes formulas for data, and srbf both
measure a fitted formula this way. The table shows a template and one fit of it.

<!-- price-table -->
| typed | bits | parts |
|---|---|---|
| `<constant>*x1 + <constant>` | 146 | sum 3 + product 3 + `<constant>` 67 + `x1` 6 + `<constant>` 67 |
| `1.9871384520976654*x1 + 0.4140937651248972` | 128.195 | sum 3 + product 3 + `1.9871384520976654` 59.229 + `x1` 6 + `0.4140937651248972` 56.966 |

## The written price

`written_complexity()` measures a formula exactly as it is written: the same symbol table, sign
bit and number codes, applied to the formula without reading it into a canonical form. It takes
no mode, because nothing is read and nothing is simplified: every operator, function, variable,
sign and number written is charged. Only what the notation itself leaves open is settled:

- a run of `+` and `-` is one sum, and a run of `*` and `/` one product, whatever the brackets,
  except that a bracketed subtrahend or divisor stays whole: `(x1 + x2) + x3` costs 21 bits, as
  `x1 + x2 + x3` does, and in `x1*x2/(4*pi*x3)` the divisor `4*pi*x3` is a product of its own;
- `1/y` is the reciprocal of `y`, a power with the free exponent \(-1\), and dividing by a number
  holds its reciprocal: `x1/3` is `x1` times the number \(1/3\), 13 bits;
- a number costs the codes of the exact value written, every digit counted; a fraction `p/q`
  costs its division, `p` times the number \(1/q\), so `3/4` costs 10.322 bits where `0.75` costs
  5.322, while `1/2` is one number, 3.585 bits;
- a function an engine defines through its operators, such as `sqrt(x1)` for `rootn(x1, 2)`,
  pays its own name once, at the price of the function it applies: `sqrt(x1)` costs 12 bits
  written.

The [simplification guide](simplify.md#the-written-price) lists every case.

<!-- price-table -->
| typed | written bits | strict bits | permissive bits |
|---|---|---|---|
| `x1 + 0` | 11 | 6 | 6 |
| `2*x1 + 3*x1` | 26.585 | 12.585 | 12.585 |
| `x1*x1` | 15 | 11.585 | 11.585 |
| `exp(1)` | 8 | 4 | 4 |
| `-(x1 - x2)` | 17 | 16 | 16 |
| `3/4` | 10.322 | 5.322 | 5.322 |
| `0.1000000000000000055511151231257827` | 115.753 | 3 | 3 |
| `sqrt(x1)` | 12 | 14.585 | 14.585 |
| `x1^(1/2)` | 12.585 | 14.585 | 14.585 |
| `x1*(x1 + 1)` | 20 | 20.585 | 20.585 |
| `x1*x2/(4*pi*x3)` | 34.322 | 35.322 | 35.322 |
| `atanh(tanh(x1))` | 22 | 22 | 6 |
| `0.3000000000000000444` | 66.702 | 59.906 | 4 |

Two spellings of one canonical form have one `complexity()` and can have two written prices,
and neither price bounds the other. `x1*x2/(4*pi*x3)` costs 34.322 bits written and 35.322 in
its canonical form, which divides by each factor apart, `x1*x2/4/pi/x3`.

The two answer different questions. `complexity()` asks what a formula is, so it gives two
spellings of one formula one price, and simplification never raises it (the
[known exceptions](#simplification-never-raises-the-description-length) aside).
`written_complexity()` charges a formula for how it was written, so a longer way of writing a
formula costs more, and simplification can raise it: `x1*(x1 + 1)` costs 20 bits written, and
its simplified form, `x1 + x1^2`, 20.585.

```python
engine.written_complexity('3/4')     # -> 10322
engine.complexity('3/4')             # -> 5322
engine.written_complexity('sqrt(x1)')  # -> 12000
engine.complexity('sqrt(x1)')          # -> 14585
```

## Worked examples, from a product to a law

Each part costs its entry in the tables above, or \(L(v)\) for a number not in them, and the
parts add up to the total.

<!-- price-table -->
| typed | bits | parts |
|---|---|---|
| `0.5*x1*x2^2` | 24.170 | product 3 + `1/2` 3.585 + `x1` 6 + power 3 + `x2` 6 + `2` 2.585 |
| `6.674e-11*x1*x2/x3^2` | 45.197 | product 3 + `6.674e-11` 17.612 + `x1` 6 + `x2` 6 + power 3 + `x3` 6 + `-2` 3.585 |
| `x1*exp(-x2/x3)` | 34 | product 3 + `x1` 6 + `exp` 6 + sign 1 + product 3 + `x2` 6 + power 3 + `x3` 6 |
| `(x1 + x2)^2` | 20.585 | power 3 + sum 3 + `x1` 6 + `x2` 6 + `2` 2.585 |
| `x1^2 + 2*x1*x2 + x2^2` | 43.755 | sum 3 + power 3 + `x1` 6 + `2` 2.585 + product 3 + `2` 2.585 + `x1` 6 + `x2` 6 + power 3 + `x2` 6 + `2` 2.585 |
| `2*pi*rootn(x1/9.81, 2)` | 40.695 | product 3 + `2` 2.585 + `pi` 4 + `rootn` 6 + product 3 + `100/981` 13.525 + `x1` 6 + `2` 2.585 |
| `6.283185307179586*rootn(x1/9.81, 2)` | 91.590 | product 3 + `6.283185307179586` 57.480 + `rootn` 6 + product 3 + `100/981` 13.525 + `x1` 6 + `2` 2.585 |

- `6.674e-11*x1*x2/x3^2` is Newton's law of gravitation. Its division by `x3^2` is the power
  `(x3^2)^-1`, which reading merges into `x3^-2`; the exponent \(-2\) costs 3.585 bits.
- In `x1*exp(-x2/x3)`, the minus sign costs one bit.
- `x1^2 + 2*x1*x2 + x2^2` costs more than twice `(x1 + x2)^2`. Both have the same value, and the
  factored form writes each variable once.
- A pendulum's period is \(2\pi\sqrt{x_1/9.81}\). Typed with the decimal `6.283185307179586`
  for \(2\pi\), it costs 91.590 bits instead of 40.695. The decimal costs 57.480 bits, where `2`
  and `pi` cost 2.585 and 4, and simplification turns the decimal into `2*pi`.

## Calling complexity()

`complexity()` and `written_complexity()` take a formula as an infix string, such as
`'pi*x1'`, or as a prefix token list, which writes each operator before its operands:
`['*', 'np.pi', 'x1']`. In tokens, `pi` and `e` are written with NumPy's names, `np.pi` and
`np.e`; a token `pi` costs 6 bits, as a variable does. A slot is the token `'<constant>'`, and
a number is its decimal string, such as `'2.5'`. Both return an integer, in thousandths of a
bit. `complexity()` takes the mode as `mode='strict'`, the default, or `mode='permissive'`.

```python
engine.complexity('pi*x1')                       # -> 13000
engine.complexity(['*', 'np.pi', 'x1'])          # -> 13000
engine.complexity(['*', 'pi', 'x1'])             # -> 15000
engine.complexity(['*', '<constant>', 'x1'])     # -> 76000
engine.complexity(['*', '2.5', 'x1'])            # -> 14170
engine.complexity('sin(0)', mode='permissive')   # -> 2000
engine.written_complexity(['/', '3', '4'])       # -> 10322
```

## Simplification never raises the description length

In each mode, `engine.complexity(engine.simplify(expr, mode=mode), mode=mode)` is never more
than `engine.complexity(expr, mode=mode)`, and it may be the same. Two kinds of answer are known
exceptions in 0.15, and a fix is coming soon: in `strict`, 2 of srbf's 125,127 model predictions
come back 1 bit dearer than their input, and in `permissive`, 2 of srbf's 6,531 ground truths,
where a recognised π stands beside another number (`0.638550856814101*3.141592653589793*x1`
costs 64.833 bits in `permissive`, and its answer, `0.638550856814101*pi*x1`, 67.182).

```python
expr = 'x1*x2 + x1*x3'

engine.complexity(expr)                     # -> 33000
engine.simplify(expr)                       # -> 'x1*(x2 + x3)'
engine.complexity(engine.simplify(expr))    # -> 24000
```

The guarantee is measured in the mode's reading of the input, not on the input as written, and
the written price has no such guarantee:

```python
engine.written_complexity('x1*(x1 + 1)')                    # -> 20000
engine.simplify('x1*(x1 + 1)')                              # -> 'x1 + x1^2'
engine.written_complexity(engine.simplify('x1*(x1 + 1)'))   # -> 20585
```

With `acj-4-llm_0.15` at the default effort, the answer's written price is above the input's on
665 of srbf's 6,531 ground truths in `strict` and 630 in `permissive`, on 7.60% and 7.37% of a
tenth of flash-ansr's training-data inputs (12,949), and on 2.68% and 2.29% of a tenth of srbf's
model predictions (12,513).

## What the description length does not measure

- How well a formula fits data.
- How fast the formula evaluates.
- How many tokens it has: `sin(x1)` costs 12 bits and `asin(x1)` costs 14, with the same number
  of tokens in the same shape.
- Simplicity in any absolute sense: description lengths compare formulas under this one
  encoding.

## Flash-ANSR ranks formulas by it, and srbf reports it

- [Flash-ANSR](https://flash-ansr.readthedocs.io/en/stable/getting_started/) ranks its candidates
  by a two-part code that adds a term for how well a formula fits the data to the description
  length `complexity()` gives the fitted formula; its documentation explains the data term.
- [srbf](https://srbf.readthedocs.io/en/stable/metrics/) reports the description length of each
  predicted and each true formula, and their ratio.
- [Flash-ANSR with PySR](https://flash-ansr.readthedocs.io/en/stable/hybrid/) adds the candidates
  of PySR, an evolutionary search for formulas, and measures them the same way as Flash-ANSR's
  own.
