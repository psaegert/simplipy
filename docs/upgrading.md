# Upgrading to 0.16

This page is for users of SimpliPy 0.15 and 0.14. [From 0.15](#from-015) lists what changes in
0.16 and what to do about it; [From 0.14](#from-014) lists what changed in 0.15, in the order you
are likely to meet it, and every change there holds in 0.16 too. The
[compatibility policy](compatibility.md) has the full tables of removed and renamed names, and
the CHANGELOG has every change in detail.

```python
import simplipy as sp
from simplipy import Mode

engine = sp.SimpliPyEngine.load("acj-4-llm_0.16", install=True)
```

## From 0.15

**In short:** load the engine published for 0.16, `acj-4-llm_0.16`, the default, and regenerate
anything that stores answers as tokens, or answers whose names run past `x9`.

- **The engine.** `acj-4-llm_0.16` is mined under 0.16 with the mine kit of `acj-4-llm_0.15`.
  0.16 refuses `acj-4-llm_0.15`: its config declares `requires_simplipy: ">=0.15,<0.16"`, and
  loading it raises `IncompatibleArtifactError`, naming `pip install "simplipy>=0.15,<0.16"` for
  those who keep it. A rule set you mined with 0.15 holds 0.15's canonical forms: mine it again
  with 0.16.
- **Every number is one token** in the explicit prefix form and in the tagged form, and a
  coefficient of 1 or -1 writes no literal: `4/9*x1` is `* 4/9 x1` (0.15.1: `/ * 4 x1 9`), and
  `-1/x1` is `neg inv x1` (0.15.1: `/ -1 x1`). A reader of literal positions sees one literal per
  number. `simplify` of an infix string writes its numbers as 0.15.1 did; `to_infix` of a token
  answer follows the tokens (`4/9 * x1`).
- **Names take their natural order**, a run of digits compared as its number: `x1 + x10 + x2` is
  `x1 + x2 + x10` (0.15 compared names character by character).
- **The mode's old names are gone.** `Mode.f64`, `mode='f64'` and `mode='default'`, deprecated
  in 0.15, raise in 0.16: write `Mode.strict` and `mode='strict'`, which 0.15 reads too.
- **Answers that change.** A named constant's digits beside an arbitrary number are one number
  (`0.638550856814101*3.141592653589793*x1` is `2.0060666807106475*x1`), `permissive` moves the
  sign of a nonzero number out of `atan2`, and a power of numbers past 2^1022 stays a power in
  `permissive`. The CHANGELOG has each with examples.

## From 0.14

**In short:** install 0.16 with the engine published for it, rename `f64` to `strict`, and
regenerate anything that stores answers or prices (test expectations, caches, datasets). Every
mode's answers change from 0.14, and so do the prices `complexity` returns. The sections below
name 0.15, the release that made these changes.

### 1. Rule files from 0.14 do not load

0.15 changed the canonical forms, the price of an expression and the rule judge, so a rule set
mined by 0.14 is no longer minimal, correctly ordered, or, for some rules, true under 0.15's
criterion. Loading one raises:

- a rule file whose provenance sidecar (`rules.json.provenance.json`) records a simplipy version
  before 0.15 raises `IncompatibleArtifactError`, naming the version that mined it;
- a config that names a `rules_real:` set raises `ValueError`, since the `real` mode is retired.
  `acj-5-4-llm` and `acj-4` as published for 0.14 name one, but their rule files' version is
  checked first, so they raise the `IncompatibleArtifactError` above.

What to do: load the engine published for your version, `acj-4-llm_0.16`, the default of 0.16
(`acj-4-llm_0.15` on 0.15), or pin `simplipy<0.15` to keep serving a 0.14 artifact. A rule file
without a sidecar is treated as hand-written and still loads. An artifact of 0.15 or 0.16 holds two
rule files, the strict file and `rules_permissive.json`, and its `config.yaml` names them:
`acj-4-llm_0.16` calls its strict file `rules.json`, and a mine of your own writes it where
`find-rules -o` says (`rules_strict.json` by convention). To mine rules of your own, start from
`base_0.15`, the operator table and defined functions of 0.15 and 0.16 with no rules; `base`,
published for 0.12 to 0.14, cannot read the thirteen operators 0.15 added.

### 2. The `f64` mode is now `strict`

The default mode has a new name and a precise promise.

| 0.14 (info only) | 0.15 (info only) |
|---|---|
| `Mode.f64`, `mode='f64'` | `Mode.strict`, `mode='strict'` (the old names, and `mode='default'`, work in 0.15 with a `DeprecationWarning` and raise in 0.16) |
| `Mode.real`, `mode='real'` | removed: `Mode.real` raises `AttributeError`, `mode='real'` raises `ValueError` |
| `Mode.permissive`, `mode='permissive'` | `Mode.permissive`, `mode='permissive'` |

```python
Mode('strict') is Mode.strict
# -> True
```

**What `strict` promises.** Each step it takes either keeps float64's value within rounding (the
two sides agree within 8 units in the last place) or is an identity over the reals that keeps
each value's kind wherever the reals give the input a value: both finite, the same infinity,
both undefined, and a zero's sign wherever it changes a value on a region. The answer as a whole
is not promised to evaluate like the input in float64: `log(exp(x0))` is `x0`, where float64
gives `inf` past x0 = 709.78, and `floor(1 - exp(-200))` is `0`, where float64 gives 1.
[What `strict` mode does and does not promise](guides/simplify.md#what-strict-mode-does-and-does-not-promise)
explains this with examples.

**What changed for `permissive`.** It includes `strict`: every rule `strict` holds, `permissive`
holds too, so `permissive` simplifies at least as far as `strict` wherever a strict rule applies,
except a rule whose float64 truth rests on a division by an exact zero, which `permissive` reads as
no value (tier `strict`: `exp(-inf/x0) -> 0^(1/x0)`), and a fully numeric rule only float64's value
holds (`floor(tanh(100)) -> 1`; each mode's ground fold writes such a part's value itself, so no
file needs the rule). Its own promise is per
rule as well: each rule agrees with the reals' values up to float resolution, or holds in
`strict`; its named simplifications (such as `sqrt(x^2)` becoming `x`) may drop a domain or a
sign. Use it only to canonicalize training data, never on an inference or scoring path.

### 3. Numbers are exact

A decimal is the rational number it spells, and `+`, `-`, `*`, `/` and integer powers between
numbers are computed exactly, in both modes. Other functions of a number are float64's function
of the nearest double in `strict`, and the real function in `permissive`.

```python
engine.simplify('0.1 + 0.2')          # -> '0.3'
engine.simplify('1e16 + 1 - 1e16')    # -> '1'
```

numpy gives `0.30000000000000004` and `0` for the same sums.

A fully numeric part is written as the cheapest number the mode admits. In `strict` that is
float64's value, or the real value where float64 agrees with it in kind; in `permissive`, the
real value. A part with no real value is NaN in `permissive`; `strict` keeps float64's value.
`floor(tanh(100))` is 0 in both modes, though float64 rounds `tanh(100)` to 1.

```python
engine.simplify('sin(np.pi)')                     # -> '0'
engine.simplify('exp(log(3))')                    # -> '3'
engine.simplify('exp(sin(np.pi))')                # -> '1'
engine.simplify('1/0')                            # -> 'inf'
engine.simplify('1/0', mode=Mode.permissive)      # -> 'nan'
```

A literal that float64 reads as exactly the double of a short symbolic number is read as that
number: `3.141592653589793` is `pi`, `0.3333333333333333` is `1/3`, `0.6931471805599453` is
`log(2)` (the full list is under
[How numbers are printed](guides/simplify.md#how-numbers-are-printed)).

```python
engine.simplify('0.3333333333333333*x0')   # -> 'x0/3'
```

### 4. Canonical forms changed

Both modes write a number that several terms of a sum share once, and write polynomials
expanded rather than nested:

```python
engine.simplify('3.71649*x1 + 3.71649*x2 + x3')   # -> 'x3 + 3.71649*(x1 + x2)'
engine.simplify('x1*(x1*(0.4*x1 + 2.7) + 1.3)')    # -> '1.3*x1 + 2.7*x1^2 + 0.4*x1^3'
```

So a masked answer holds one `<constant>` for a shared number where it held one per term.
In `permissive`, a zero factor absorbs the whole product, defined or not, with or without
rules loaded:

```python
engine.simplify('0*log(x2)', mode=Mode.permissive)   # -> '0'
```

A default call now has a bounded amount of work, set by the input's size
(`simplipy.DEFAULT_EFFORT` is `None`; it was 4): the search for a cheaper form runs until a round
finds nothing or that work is spent, and where a step needs a proof the call has not finished by
then, that part of the expression stays as written. Answers stay true; a few come out longer than
an unbounded search makes them. `effort=simplipy.UNBOUNDED` (`math.inf`) removes the bound.

The call counts all of its work in one meter, each kind of work weighted by its cost: its search
may spend `10,000,000 + 150,000 n` units for an input of `n` nodes, and the
whole call one and a half times that. The meter is counted, not timed, so it binds the same way on
every machine and whatever any cache holds. On srbf's 6,531 ground truths and 125,127 model
predictions (median 16 and 34 tokens) it binds on 29 rows in `strict` and 430 in `permissive`,
and 9 and 213 answers differ from the unbounded search's: 7 and 174 are longer, 0 and 13 shorter.
It binds more often on larger inputs: on 1,000 sums and products of 3 to 12 of the skeletons in
`simplipy/verify/data/raw_skeletons_nv.json` (59 to 398 tokens, median 219) it binds on 147 calls in
`strict` and 206 in
`permissive`. Where it binds, the call reports `'allowance'` in `SimplifyStatus.caps` and a second
call can continue. Pass `effort=4` for the old cap, or `effort=0` on throughput-critical paths.

### 5. Prices changed, and there is a second price

`complexity(e, mode=m)` prices `e` as mode `m` reads it, and every number costs its own exact
spelling, so prices change in both modes and are not comparable across modes. The `canon=`
argument is removed; `simplipy.mining.cross_mode_complexity` compares answers of different
modes on one scale.

`written_complexity(e)` is new. It prices an expression exactly as it is written, with the same
code book and no simplification, so a redundant spelling costs more:

```python
engine.written_complexity('x0 + 0')   # -> 11000
engine.complexity('x0 + 0')           # -> 6000
```

Both return milli-bits. The [written price](guides/simplify.md#the-written-price) section
explains the difference, and the [description-length guide](guides/description-length.md) how
each part of a formula is priced.

### 6. What the engine reads

- **Named constants.** `<constant_NAME>` (NAME letters and digits) is one unknown shared by every
  occurrence of the name; `<constant>` stays one independent constant per occurrence. 0.14 read
  `<constant_a>` as an ordinary variable. See [Named constants](guides/simplify.md#named-constants).
- **More operators.** The engines published for 0.15 declare thirteen operators beyond 0.14's
  23: `floor`, `ceil`, `max`, `min`, `mod`, `atan2`, `erf`, `erfc`, `harmonic` and the Bessel
  functions `besselj`, `bessely`, `besseli` and `besselk`. Their float64 values are the package's own kernels or the platform's libm, listed
  in [the float64 realizations](guides/simplify.md#what-strict-mode-does-and-does-not-promise)
  table. Where they have no value: `harmonic` at the negative integers; `bessely` and `besselk`
  for `x <= 0` (infinite at 0); `besselj` and `besseli` for `x < 0` at a non-integer order;
  `mod` by zero.
- **Supported but not mined.** `erfc` and `harmonic` are read, evaluated, priced and written,
  but no mined rule mentions them, so no answer introduces them: `1 - erf(x0)` stays as written.
- **Slow operators.** The four Bessel functions are slow to evaluate and form one family: a rule
  may bring one into an answer only where the input already holds one of the family. See
  [Slow operators](rules.md#slow-operators).
- **Defined functions.** `sqrt`, `cot`, `sec`, `csc`, `acot`, `asec` and `acsc` are defined over
  the operators (`sqrt(u)` is `rootn(u, 2)`, `cot(u)` is `1/tan(u)`, and so on, with SymPy's
  conventions), and so is the two-argument logarithm `logn(n, x)`, the base first as numpy's
  `np.emath.logn(n, x)`: `log(x)/log(n)`. The readers keep them as written; `simplify` expands
  them, so `simplify('cot(x0)')` is `'1/tan(x0)'` and `simplify('logn(2, x0)')` is
  `'log(x0)/log(2)'`. A two-argument `log` stays refused: SymPy's `log(u, b)` is `logn(b, u)`.
  See [Defined functions](guides/artifacts.md#defined-functions).
- **Aliases.** `Abs(x)` reads as `abs(x)` and `div(a, b)` as `a/b`.
- **Variable names.** An expression over `v1`, `x_1` or `alpha` now gets the answer it gets over
  `x1`, renamed. In 0.14 some simplifications did not happen over such names.

### 7. Everything else

- `load` compiles every rule set it is asked for before it returns (0.14 compiled each on its
  first use); as in 0.14, `load(..., modes=('strict',))` builds only the strict set, and
  `engine.unload_mode(mode)` frees one.
- Messages go through the `simplipy` logger. The library prints only what is asked for:
  `list_assets`'s list (also shown for an unknown asset name), `verify_ruleset`'s report and
  `verbose=True` output. Silence the logger with
  `logging.getLogger('simplipy').setLevel(logging.ERROR)`.
- An installed asset loads without the network.
- `simplify(..., return_status=True)` returns `(answer, status)`, and the status says whether a
  resource cap stopped the call.
- Mining: `prune_covered_rules`, `deduplicate_rules` and `promote` require `rule_mode=`, and a
  mine writes one file per mode. See [Creating rulesets](rules.md) and the
  [compatibility tables](compatibility.md).

### A checklist

1. Install 0.16 and load the engine published for it.
2. Replace `f64` with `strict`, and remove any use of `real`.
3. Regenerate stored answers, prices and masked datasets.
4. If you mine your own rules, mine them again with 0.16.
5. If you compared `DEFAULT_EFFORT` with an integer, it is now `None`.
