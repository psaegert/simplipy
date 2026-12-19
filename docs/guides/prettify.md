# Displaying expressions

`simplify` returns the canonical form and writes each number as the cheapest value its mode
admits: in `strict` float64's double where that is cheaper than the exact value, so a literal
longer than a float becomes its double. A canonical form can still hold numbers longer than a
float: a fraction cheaper than its double stays exact, and an expression given to `prettify` as
it is keeps every digit it was given (read in `strict`, the default). `prettify` is the display of a canonical form. It decides
how each number is written for a reader and leaves the expression's structure as it is: it
changes how a number is written, never the structure, and applies no rules.

```python
import simplipy as sp

engine = sp.SimpliPyEngine.load("acj-4-llm_0.16", install=True)

answer = engine.simplify("2.14583142772210003669120562399025*x1")
answer
# -> '2.1458314277221002*x1'
engine.prettify("2.14583142772210003669120562399025*x1")
# -> '2.1458314277221002*x1'
```

Nothing inside SimpliPy calls `prettify` or reads what it returns, so the answer of `simplify`
is the same whether or not it is displayed. Call it where people read expressions: tables,
plots, logs and reports.

## The rules

The digit budget `digits` (default 3) counts the significant digits a spelling writes, never an
exponent's or the zeros around them, a numerator of 1 included: `1/12` counts 3, `2.5e307`
counts 2, `0.05` counts 1, `2500` counts 2. A number counts the same however it is written:
`1000` and `1e3` count 1.
Each number is written in the first of three forms that fits: exactly, as one number; as a
short exact sum; or as its float.

A **number that fits the budget is written exactly, as `simplify` writes it**. The budget
decides only whether a number is written exactly or as its float; how an exact number is
written is `simplify`'s own rule: the decimal where it is the cheaper spelling (`0.3`), else a
fraction, or the divisor where the reciprocal of a decimal is the cheaper (`x1*10/33` is `x1/3.3`; `5/21`
beside a factor is `5*x1/21`).

```python
engine.prettify(engine.simplify("x1*3/10"))
# -> '0.3*x1'
engine.prettify(engine.simplify("x1*5/21"))
# -> '5*x1/21'
engine.prettify(engine.simplify("22/7*x1"))
# -> '22*x1/7'
engine.prettify(engine.simplify("x2 + 0.5"))
# -> 'x2 + 1/2'
```

**Else a short exact sum**, `s + r` or `s - r`: `s` the number's first significant digits and
`r` the rest to its value, each written exactly as one number, within the budget in total. It
keeps the value, so `1.000000000000000000003` is not 1 (`simplify` writes it as its double, 1,
in both modes; the display keeps the value of the form it is given). A number float64 writes
exactly in 15 digits (`1905`, `1.0001`) is written as its float instead, never as a sum.

```python
engine.prettify("x1 + 1.000000000000000000003")
# -> 'x1 + 1 + 3e-21'
engine.prettify(engine.simplify("x1*(2.5e30 + 1e15)"))
# -> '(2.5e30 + 1e15)*x1'
engine.prettify(engine.simplify("0.30000000000000004*x1"))
# -> '(0.3 + 4e-17)*x1'
```

**Otherwise the value is one float**: the float64 nearest to it, in its shortest form, as a
multiplier. A number shown as a float is read as a float.

```python
engine.prettify(engine.simplify("x1/1024"))
# -> '9.765625e-4*x1'
engine.prettify(engine.simplify("x1/0.225147640565301"))
# -> '4.441529999999994*x1'
engine.prettify(engine.simplify("0.0009853704666076428*x1"))
# -> '9.853704666076429e-4*x1'
```

**The structure stays.** Where writing a number by these rules would change the expression's
structure -- the number would be 1 and a multiplier or an exponent would drop, an integer where
a non-integer exponent stood, or equal to another number so that parts collect or cancel -- it
is written as that spelling and the rest to its value, `s + r` or `s - r`, the rest written by
the same rules. Of two numbers that would be equal, the one written first keeps its spelling.

```python
engine.prettify("1.0000000000000000000031*x1")
# -> '(1 + 3.1e-21)*x1'
engine.prettify(engine.simplify("sin(1.0001*x1) - sin(x1)"), precision=3)
# -> 'sin((1 + 1e-4)*x1) - sin(x1)'
engine.prettify(engine.simplify("sin(1.0001*x1) - sin(x1)"))
# -> 'sin(1.0001*x1) - sin(x1)'
```

**Precision.** `precision=k` shows a number written as a float with `k` significant digits
instead of its shortest float64 form, and with no rest unless the structure needs one: the
reader asked for `k` digits, so no short exact sum is written either (`0.043000000000000003`
is `0.043 + 3e-18` in full and `0.043` at `precision=3`). A number written exactly is not
affected. The shortened
number is written as every number is, so the display reads back as itself: `0.175` is 7/40,
written `7/40`. Pi stays pi (below). The default, `precision=None`, writes floats in full.

```python
engine.prettify(answer, precision=3)
# -> '2.15*x1'
engine.prettify(engine.simplify("x1*5/21"), precision=1)
# -> '5*x1/21'
engine.prettify(engine.simplify("x0/(2*3.141592653589793)"), precision=3)
# -> 'x0/(2*pi)'
```

**pi.** A value that is a number written exactly times the literal `3.141592653589793`, or over
it, is written with pi factored out as the symbol `pi` (`np.pi` in the token forms), at every
precision: pi is never shortened, and a precision applies to the other numbers only. In `strict`
the symbol is that float, so the display evaluates as the literal does. (`simplify` reads that
literal as pi itself, as it reads every literal on its recognition list, wherever the number it
is part of holds no arbitrary number.)

```python
engine.prettify(engine.simplify("x0/(2*3.141592653589793)"))
# -> 'x0/(2*pi)'
engine.prettify(engine.simplify("3*x0^2/(20*3.141592653589793*x1*x2)"))
# -> '0.15*x0^2/(pi*x1*x2)'
```

In a form that holds the literal (one given to `prettify` as it is), the literal stays where
the symbol would read back as another expression: reading `sin(x1 + pi)` builds `-sin(x1)`. It
also stays where the expression holds the symbol pi itself, so the two are not read back as one.
(`simplify` reads the literal as pi, so its answers are `-sin(x1)` and `0`.)

```python
engine.prettify("sin(x1 + 3.141592653589793)")
# -> 'sin(x1 + 3.141592653589793)'
engine.prettify("sin(pi*x1) - sin(3.141592653589793*x1)")
# -> 'sin(pi*x1) - sin(3.141592653589793*x1)'
```

**Divisors.** Every divisor of a product joins one denominator, functions and sums included:
one slash. The display is of the product reading it back builds, so it is the same whether the
canonical form holds a reciprocal per factor or one of their product. A float whose reciprocal
float64 holds as written stays a divisor where the product has another divisor; a bare
`x1/0.225147640565301` becomes a multiplier (above).

```python
engine.prettify(engine.simplify("x1/x2/log(x3)"))
# -> 'x1/(x2*log(x3))'
engine.prettify(engine.simplify("x1/sin(x3)/(x2 + 1)"))
# -> 'x1/(sin(x3)*(x2 + 1))'
engine.prettify(engine.simplify("x1/243/x2"))
# -> 'x1/(243*x2)'
```

Tagged tokens write a section member per reciprocal, as the tagged form reads them, so there a
reciprocal of a product holding a sum or a function stays one bag in the section.

**A function of floats is one float.** A function of numbers that would all be written as
floats is written as its float64, computed as SimpliPy's evaluator computes it and shown at the
`precision`. A function of a number written exactly stays a function, and so does one whose
float would be 0, infinite or subnormal, and one whose float would let reading the display
build another sum, as a term that collects with a like term. A number its group shares reads
back as the same group. No numbers combine to inf, 0 or a subnormal.

```python
engine.prettify(engine.simplify("x1*exp(-381/2)"))
# -> '1.8488479557720672e-83*x1'
engine.prettify(engine.simplify("x1*exp(-381/2)"), precision=3)
# -> '1.85e-83*x1'
engine.prettify(engine.simplify("sin(sin(9463/890))"))
# -> '-0.8045036621463277'
engine.prettify(engine.simplify("x1 + sin(2)"))
# -> 'x1 + sin(2)'
engine.prettify(engine.simplify("x3 + atan(1.2345678)*(x1 + x2)"))
# -> 'x3 + 0.8899874577727933*(x1 + x2)'
```

**Exponents** follow the same rules, and `x^(1/n)` and `x^(-1/n)` are written `rootn(x, n)`
and `1/rootn(x, n)` for even `n`. Odd roots stay powers: `rootn(x, 3)` and `x^(1/3)` differ for
negative `x`.

```python
engine.prettify(engine.simplify("x1^(-1/2)"))
# -> '1/rootn(x1, 2)'
engine.prettify(engine.simplify("(x2 + 0.5)^(500000000000000/4427)"))
# -> '(x2 + 1/2)^1.1294330246216399e11'
```

**Notation**: scientific from `1e6` and below `1e-3`, with a lowercase `e`.

## The form of one number

`number_form` answers which of these forms `prettify` writes a number in, at the same digit
budget: `'exact'`, `'pi'`, `'sum'` or `'float'`. The same code decides both, so the two cannot
disagree. A number is given as text, an `int`, a finite `float` or a `Fraction`, and its sign
does not count.

```python
engine.number_form("22/7")
# -> 'exact'
engine.number_form(1e23)
# -> 'exact'
engine.number_form(2 * 3.141592653589793)
# -> 'pi'
engine.number_form("1.000000000000000000003")
# -> 'sum'
engine.number_form("355/113")
# -> 'float'
engine.number_form("355/113", digits=6)
# -> 'exact'
```

A float that writes as an integer is still a float: `1905` is written `1905` at the default
budget, the float64 that stands for it, and a precision shortens it (`2000*x1` at
`precision=1`), where `22/7` stays `22/7`.

`place=` says where the number stands: `'coefficient'` (the default: `c*x1`, `c/x1`),
`'alone'` (a term of a sum, an argument, a base) or `'exponent'`. It can decide how an exact
number is written: outside an exponent an integer over a decimal where that is shorter, in an
exponent `p/q`.

```python
engine.number_form("7/6283.185306", digits=11, place="alone")
# -> 'exact'
engine.number_form("7/6283.185306", digits=11, place="exponent")
# -> 'float'
```

It is the form of the number on its own. Inside an expression `prettify` writes a number with
its rest where its short spelling would change the structure, as above (`(1 + 3.1e-21)*x1`),
and a `'float'` coefficient of a product with a divisor as that divisor where its reciprocal's
float64 holds as written (`x1/(243*x2)`). `mode=` reads the number as `prettify` reads it.

Every finite number has a form. A number whose numerator or denominator is beyond 2^1022, which
the f64 number domain keeps apart for its size, is written by `prettify` as every number is
where that is one numeral, and as written where it would take several. Unlike two numbers of
the domain, it is not written alike with another number: where its short spelling would read as
the value another number's spelling reads as, reading the display back would take the two for
one number, so it is written as given (`1.37085999584293e-299*x1 + 1.37085999584291e-299*x2`
keeps both literals at `precision=1`). Another literal of the same value is such a number,
however either is written: `x1^7e307 + x1^7.0e307` keeps both texts, and
`3.33333333e-400*x1 + 3.3e-400*x2` keeps the long literal at `precision=2`, where `3.3e-400`
is the other's text. Nor is it written short where its short spelling is a number of the domain
that would be combined where the display does not combine it: as the coefficient of a term alike
another, which reading collects into one term, and inside a function of numbers, which a display
folds (`sin(1.37085999584293e-299)*x1` is `x1*sin(1.37085999584293e-299)` at `precision=4`,
where `x1*sin(1.371e-299)` would display as `1.371e-299*x1`). It has the form of its exact value
by the same rules:

```python
engine.number_form(7e307)
# -> 'exact'
engine.number_form(1.37085999584293e-299)
# -> 'float'
```

Where that form takes several numerals, the form is still its value's, though `prettify` writes
the literal as given: `3.141592653589793e-300` is `'pi'` (its value is `1e-300*pi`) and
`5e-324` is `'exact'` (`1/2e323`); `prettify` writes each as given.

## Forms

`prettify` answers in the dialect it was given, as `simplify` does: infix text for a `str`,
tokens for tokens. `form=` chooses one: `'infix'`, `'explicit'` or `'tagged'`.

```python
tokens = engine.simplify(["/", "1", "*", "2", "3.141592653589793"])
engine.prettify(tokens)
# -> ['/', '1', '*', '2', 'np.pi']
engine.prettify(tokens, form="infix")
# -> '1/(2*pi)'
engine.prettify(tokens, form="tagged")
# -> ['<mul>', '1', '<div>', '2', 'np.pi', '</mul>']
```

At the default `precision=None` a number is written exactly, as a short exact sum, or as the
float64 nearest to it, so the display reads back to the same float64 values: it
evaluates as the expression does, up to
the order of its operations (a number the explicit tokens write as a quotient,
`x1/0.225147640565301`, is written as the float of that quotient, `4.441529999999994*x1`, one
rounding apart). A display at a `precision` does not read back to them.
The display keeps the structure, and displaying a display gives it back, at every precision:

```python
shown = engine.prettify(answer)
engine.prettify(shown) == shown
# -> True
```

## Grouping

The display writes a sum as one flat chain and an infix product as one run of factors, which
reading groups from the left. SimpliPy's explicit tokens group them from the right
(`+ x1 + x2 exp x3`), and that is the order in which SimpliPy evaluates the canonical form.
Floats are not associative: where the terms of a sum nearly cancel, or a function amplifies its
argument, the two orders give different float64 values. `keep_grouping=True` writes every sum
and product with the grouping of the explicit tokens, so the display, read as infix text or as
explicit tokens, evaluates every sum and product in the canonical form's order. A sum's
positive terms are grouped from the right and each subtracted term follows in turn; a number
written with its rest is one term. The tagged form writes bags, which have no order, and is the
same either way.

```python
grouped = engine.simplify("x1 + x2 + exp(x3)")
engine.prettify(grouped)
# -> 'x1 + x2 + exp(x3)'
engine.prettify(grouped, keep_grouping=True)
# -> 'x1 + (x2 + exp(x3))'
engine.prettify(engine.simplify("2*x1*x2/(x3*x4*x5)"), keep_grouping=True)
# -> '2*(x1*x2)/(x3*(x4*x5))'
engine.prettify("x1 + 1.000000000000000000003", keep_grouping=True)
# -> 'x1 + (1 + 3e-21)'
```

The grouping is that of the canonical form's tokens, not of the input: `simplify` orders the
terms and factors of the canonical form, and the display groups them in that order. At full
precision each number the tokens write is written at its exact value, so where the explicit tokens
divide by an integer (`/ * 3.1415926535897e37 * x1 x2 3313`) the display writes the quotient,
`3.1415926535897e37*(x1*x2)/3313`, where the default display writes its float,
`9.482621954692726e33`, and the one-slash layout still joins every divisor of a product into one
denominator.

## Modes

`prettify` reads the expression with the canonical constructors of a mode, `strict` unless
`mode=` says otherwise, as `simplify` answers in `strict` unless told otherwise. Pass the mode
the answer was simplified in, and the display is that mode's reading of it. Both modes write a
number a sum's terms share once, and display the group as it is written; `keep_grouping` groups
the state the mode builds.

```python
answer = engine.simplify('3.71649*x1 + 3.71649*x2 + x3', mode='permissive')
engine.prettify(answer, mode='permissive')
# -> 'x3 + 3.71649*(x1 + x2)'
engine.prettify(engine.simplify('3.71649*x1 + 3.71649*x2 + x3'))
# -> 'x3 + 3.71649*(x1 + x2)'
```
