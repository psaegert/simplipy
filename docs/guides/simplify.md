# Simplifying expressions

```python
import simplipy as sp

engine = sp.SimpliPyEngine.load("acj-4-llm_0.16", install=True)
```

## The pipeline

```text
function simplify(expr, max_passes=48, mode=strict, effort=DEFAULT_EFFORT):
    state = canon(parse(expr))            # infix→prefix or validate, then the CANONICAL
                                          # form: flat AC bags, exact rationals, like
                                          # terms collected — this is state ZERO

    loop:                                 # a DETERMINISTIC chain, no search
        next = canon(rewrite_pass(state, mode))   # one rules pass, re-canonicalized
        if next == state: break           # fixpoint
        state = next
    return state                          # μ(state) ≤ μ(state zero): every changed pass
                                          # output strictly descends the well-founded
                                          # reduction ordering, so termination is a
                                          # THEOREM; max_passes and the step cap are
                                          # resource limits, not the mechanism
```

Every step (like-term collection inside the canonical constructors, rule application, and
the exact fold) keeps the promise of its mode: in `strict`, the step holds as described under
[What `strict` mode does and does not promise](#what-strict-mode-does-and-does-not-promise);
in `permissive`, the step agrees with the reals up to float resolution, holds in `strict`, or
is one of permissive's own named simplifications, which can drop a domain or a sign
(`sqrt(x^2)` becomes `x`), and can leave an answer undefined where its input is defined (powers
compose ignoring the sign, so `x*rootn(x, 3)` becomes `x^(4/3)`, which has no value for x < 0).
The promise is per step, not for the whole answer. The result is
never costlier than the input in the measure the chain itself descends — each
mode's own canonical pricing — and idempotent where a call reaches its fixpoint; where the
call's work allowance binds, a second call can continue. `complexity(e,
mode=m)` is that measure: each mode reads an expression into its own canonical form,
because the modes accept different simplifications as true (`strict` follows the float
evaluator, so `atanh(tanh(x))` is not `x`, as `tanh` saturates to `1` in floats; `permissive`
follows the reals, so it is, and also what holds only up to sign or domain, so `(x^2)^(1/2)`
is `x`, where `strict` gives `abs(x)`), and prices
that form. So
`complexity(simplify(e, mode=m), mode=m) ≤ complexity(e, mode=m)` in every mode, and
prices of different modes are prices of different readings, not comparable across
modes. Two *different spellings* of the same value may still settle at different
fixpoints; each obeys its own bound.

The guarantee is measured in the mode's own reading of the input, not on the input as written:
`complexity(e, mode=m)` prices the state mode `m` reads `e` into, and that state can cost more
than `e` as written (`x1*(x1 + 1)` is written at 20 bits and read as `x1 + x1^2`, 20.585 bits).
So the answer's written price, [`written_complexity`](#the-written-price), can be above the
input's: with `acj-4-llm_0.16` at the default effort it is on 664 of srbf's 6,531 ground truths in
`strict` and 629 in `permissive`, on 7.60% and 7.38% of a tenth of flash-ansr's training-data
inputs (12,949) and on 2.68% and 2.29% of a tenth of srbf's model predictions (12,513).

A number written as the decimals of a named constant (π's, `e`'s, or another on the
[recognition list](#what-strict-mode-does-and-does-not-promise)) is read as that constant only
where the number it is part of holds no arbitrary number. An arbitrary number is a literal that
is neither on the list nor an exact number. An exact number is an integer or a small fraction (a
numerator of at most 10^6 in magnitude over a denominator of at most 1000), or an integer of at
most 10^6 in magnitude times a power of ten: a power of ten makes no number arbitrary, so
`0.0001`, `2.0e-7` and `3.71649` are exact, while `1000001` and `6.62607015e-34` are arbitrary.
An arbitrary number times π is one arbitrary number, and the π in it means nothing.
`2*3.141592653589793*x1` is `2*pi*x1`, `0.5*3.141592653589793*x1` is `pi*x1/2` and
`0.0001*3.141592653589793*x1` is `0.0001*pi*x1` in both modes. `0.638550856814101*3.141592653589793*x1`
is the one number the two make: `2.006066680710647*x1` in `permissive`, and float64's product
`2.0060666807106475*x1` in `strict`, which is the input's own reading (68,242 milli-bits, about
one bit above `0.638550856814101*pi*x1`). The number a literal is part of is the one that exact
arithmetic makes, in both modes, of the numbers of the product or sum around it: its literals,
and sums, products, quotients and integer powers of literals, however the product or sum is
bracketed. So `0.638550856814101*x1 + 3.141592653589793` is `0.638550856814101*x1 + pi`, and
`x1 + 0.638550856814101 + 3.141592653589793` is `x1 + 3.780143510403894`. A root or a function
of the literal keeps the name beside an arbitrary number, because exact arithmetic does not make
one number of the two: `0.638550856814101*x1/sqrt(3.141592653589793)` is
`0.638550856814101*x1/pi^(1/2)`. A constant written as a name stays as written:
`0.638550856814101*pi*x1` is its own answer.

The chain itself does not search: **cancellation IS canonicalization** — like-term
collection in flat bags, computed by one deterministic function, so inside a pass there
is nothing to branch over. Every changed pass output strictly descends the reduction
ordering (μ, then the canonical order), and that ordering is well-founded, so the chain
never revisits a state and reaches its fixpoint in finitely many passes as a theorem;
the `max_passes` parameter (default 48) and the internal step cap are resource limits,
not part of the argument: termination is finite, not short, so a valid descent can need
more steps than the cap allows, and a binding cap is reported rather than read as a bug
([What `strict` mode does and does not promise](#what-strict-mode-does-and-does-not-promise)).
`max_passes` bounds the number of times that `loop` body runs — **passes, not nodes**: one pass reaches the
fixpoint (it re-enters every node it changes; debug builds assert it), so the next pass
only confirms it, the default of 48 is never reached, and the knob is not a performance
dial. It must be at least 1. What strict descent alone cannot do —
pass through a state that prices *higher* on the way to a cheaper one — is the job of
the [search budget](#the-search-budget) below.
The full ledger of what is theorem, what is enforced, and what is empirical is
[formal.md](../formal.md).

**Masking is part of the same machinery.** Relabelling numeric literals to the generic
`<constant>` placeholder is a *representation* step for a downstream model that cannot
consume literals, and which literals to abstract is the caller's policy, so it is its own
call, `mask()`, never a side effect of `simplify` (see the [Masking guide](masking.md)).
It is not outside the engine, though: `<constant>` is a first-class token inside
`simplify` — rules bind it, and the exact fold collapses constant subtrees into it under
the positive-measure licence — and `mask()`'s collect stage is itself a `simplify` call
over the substituted tokens, which is what enforces one `<constant>` per degree of
freedom (`2*x0/3` is one free value, not two).

The same call as one procedure, with the memo state each stage touches noted where
it applies:

1. **Intern** the input tokens to token ids (the token store: the engine table plus a
   per-call overlay).
2. **Canonicalize** into state zero: flat AC bags, exact rationals, like terms
   collected. Cancellation lives here.
3. **Loop** — one rewrite pass over the state, then re-canonicalize; stop at the first
   pass that changes nothing (the fixpoint). Every changed pass output is strictly
   below its predecessor in the reduction ordering. Inside the pass, per subtree,
   top-down:
    1. exact rule lookup; on a miss, the pattern scan, most specific pattern first (the
       most nodes beyond one per placeholder; file order among equals), first match wins;
    2. a match that binds wide slots must pass the bind-time `!`/`$` certificates
       (skipped in permissive mode); verdicts are memoized per call and, outside a
       default call, in a generational per-engine cache;
    3. no match: the exact fold with the `<constant>` collapse (positive-measure
       licence; relaxed in permissive mode);
    4. still nothing: recurse into the operands and re-check the rebuilt node.
4. **Serialize** back out: μ ≤ input, sound,
   idempotent where the call reaches its fixpoint. Callers that need
   placeholders then run `mask()` — the separate call above.

The compiled core implements one engine line: numeric constant folding (including
non-finite results such as `1/0 -> float("inf")`) and real-semantics power evaluation.

## The written price

`complexity(e, mode=m)` prices what an expression *is* in a mode: its canonical state (the
[description-length guide](description-length.md) explains its prices with worked examples).
`written_complexity(e)` prices what was *written*: the same code book (the symbol table, the sign
bit and the literal code, in milli-bits) applied to the expression exactly as written. It takes no
mode and no certificate, because nothing is read into a state and nothing is simplified: every
operator, function, variable, sign and number written is charged. The only identifications are
the ones infix notation forces, and where the notation leaves a choice, the reading is the one
the code book prices:

- a run of `+` and `-` is one sum, and a run of `*` and `/` one product, whatever the bracketing:
  a left operand and a `+` (`*`) operand continue the run, a bracketed subtrahend or divisor stays
  whole, and operands are unordered; a call of `max` or `min` with more than two arguments,
  `max(a, b, c)`, is one call and pays its head once (`max(max(a, b), c)` writes two calls);
- `-y` and `neg(y)` are a sign, one bit; a written `-inf`, and `inf` as a subtrahend, is the
  symbol `float("-inf")`, 8 bits;
- `1/y` is the reciprocal of `y` (the 1 is the notation's) and `inv(y)` is the same, and `-1/y`
  is the sign of the reciprocal, `-(1/y)`; dividing by a written power `y^k` is `y^-k` when `k`
  is one number (a literal, `1/c` or `-1/c`), the division's sign merging into it (`x/y^-2`
  holds `y^2`), and the reciprocal of the power otherwise (`x/y^z`); dividing by a number, `x/3`,
  holds the literal 1/3, as `complexity` prices it;
- a number pays the literal code on the exact value written, every digit (a long literal is not
  rounded to its double); as written, a fraction costs its division and a decimal its value:
  `p/q` is `p` and the literal `1/q`, as any number divided by a
  number, so `3/4` costs 10.322 bits where `0.75` costs 5.322, and `3/4*x0` and `4*x0/3` cost the
  same; only `1/q` and `-1/q` are one literal, the reciprocal's 1 being the notation's (`1/2`
  3.585 bits). In the canonical state a fraction is one number and `complexity` prices its value;
  `np.pi`, `np.e`, the infinities, NaN and the constants `<constant>` and `<constant_NAME>` are
  priced as `complexity` prices them;
- an alias is priced as its target, and a defined function (see
  [Defined functions](artifacts.md#defined-functions)) pays its own head once, at the tier of the
  function its definition applies, and its arguments: `sqrt`, `cot`, `sec` and `csc` 6 bits,
  `acot`, `asec` and `acsc` 8, and `logn(n, x)` pays its own head once, at log's tier (6 bits),
  plus its two arguments. Any other head the engine neither declares nor defines is refused.

| expression | written (bits) | `complexity` (bits) |
|---|---|---|
| `x0 + 0` | 11 | 6 |
| `x0*x0` | 15 | 11.585 |
| `exp(1)` | 8 | 4 |
| `-(x0 - x1)` | 17 | 16 |
| `sqrt(x0)` | 12 | 14.585 |
| `x0**0.5` | 12.585 | 14.585 |
| `logn(2, x0)` | 14.585 | 26.585 |
| `log(x0)/log(2)` | 26.585 | 26.585 |
| `logn(x0, x1)` | 18 | 30 |
| `x0 - x0/1 + 2` | 23.585 | 2.585 |
| `-1/x0` | 10 | 10 |
| `-inf` | 8 | 8 |
| `x0/x1**x2` | 27 | 27 |
| `max(x0, x1, x2)` | 26 | 26 |
| `0.75` | 5.322 | 5.322 |
| `3/4` | 10.322 | 5.322 |
| `x0**(3/2)` | 18.585 | 13.585 |
| `3/4*x0` | 16.322 | 14.322 |
| `4*x0/3` | 16.322 | 14.322 |
| `6.674e-11*x0*x1/x2**2` | 45.197 | 45.197 |
| `x0*x1/(4*np.pi*x2*x3**2)` | 45.907 | 47.907 |

The last row shows that neither price bounds the other: the canonical form distributes the
reciprocal of a product (`x0*x1/4/pi/x2/x3^2`), which costs one reciprocal per factor where the
written bracket pays one reciprocal and one product head.

```python
engine.written_complexity('x0 + 0')                    # -> 11000
engine.written_complexity('exp(1)')                    # -> 8000
engine.written_complexity('-(x0 - x1)')                # -> 17000
engine.written_complexity('x0**0.5')                   # -> 12585
engine.written_complexity('x0 - x0/1 + 2')             # -> 23585
engine.written_complexity('6.674e-11*x0*x1/x2**2')     # -> 45197
engine.written_complexity('x0*x1/(4*np.pi*x2*x3**2)')  # -> 45907
engine.complexity('x0*x1/(4*np.pi*x2*x3**2)')          # -> 47907
```

On a canonical form written as its state is held — one run per bag, one divisor per reciprocal,
each sign where the state holds it — the two prices agree, but that is measured, not promised:
the canonical *serializations* write some states otherwise. Over the canonical answers of a
measurement set from `acj-4-llm_0.16` (31,993 per mode: srbf's 6,531 ground truths and a tenth of flash-ansr's
training inputs and of srbf's predictions), the written price of the answer equals `complexity`:

| answer | `strict` | `permissive` |
|---|---|---|
| infix print (`simplify(str)`) | 28,720 (89.77%) | 28,464 (88.97%) |
| prefix tokens | 28,008 (87.54%) | 27,856 (87.07%) |

Every difference is the serializer's (an answer can show more than one cause):

- **F**, a fraction the state holds as one number, printed `p/q`: written it costs its division,
  canonical its value (`3/4`, 10.322 bits against 5.322; `x0^(3/2)`, 18.585 against 13.585);
- **N2**, a negation distributed over a sum: the printers write `-(x0 + x1)` as `-x0 - x1` (17
  bits written, 16 canonical);
- a coefficient p/q printed `p*x/q`, its numbers written apart (`4*x0/3`, 16.322 against 14.322);
- **G**, in the prefix tokens a product of reciprocals written as the reciprocal of a product
  (`inv * x0 x1`, 18 against 21);
- **N1**, in the prefix tokens a sign on a product inside a product (`/ neg * x0 x1 x2`, 28 against
  25; the infix print `-x0*x1/x2` agrees);
- **D**, an answer printed factored that `complexity` reads distributed.

## The search budget

Strict descent cannot cross a μ-hill. `(x1 + 1)**2 - x1**2` reaches the strictly
cheaper `2*x1 + 1` only by expanding the power first — which prices *higher* at that
node — and recollecting after, so the chain above, which only ever takes descending
steps, never finds that valley. The search budget exists for exactly this class.

With a budget, the chain first runs unchanged to its fixpoint. An exploration
phase then proposes the moves of the distributive law the descent refuses — distributing a
product over its sums (or one factor into a sum factor, or the other factors over one term of
it), expanding an integer power of a sum, and factoring what some terms of a sum share out of
exactly those terms — runs every candidate through the same certified constructors and the
same descent loop, and replaces the incumbent only when the candidate's endpoint lands
strictly below it in the engine's one reduction ordering. Acceptance is that ordering test
and nothing else; no new measure or tolerance enters. No rule states the law: factoring has
several answers (`x1*x2 + x1*x3 + x2*x4` factors two ways) and which one pays depends on the
whole expression, so the search owns it, in every mode alike, and `effort=0` does not factor.
Each move is a law of the catalogue with its own premise (`search.distribute`,
`search.pow_expand`, `search.factor`, `search.reciprocal_join`): the two sides of the law differ
only where a piece it multiplies into two or more terms, or collects out of them, is infinite, so
in `strict` such a piece is infinite only at points and may have no value on a region
(`x1*sqrt(x0) + sqrt(x0)` is `rootn(x0, 2)*(x1 + 1)`), and a pole two or more terms keep is split
only where each of those terms carries two-signed poles only, the sign of its infinity an isolated
zero's, no value kept, or where they take one strict sign there: `(x1 + x2)/abs(x0)` is not split
(it is `abs(1/x0)*(x1 + x2)`), `+inf` at `x0 = 0` where `x1 = x2 = 1`, whose split is NaN wherever
`x1` and `x2` differ in sign, and `(1/x0 + x1)^2 - x1^2` is not expanded, `+inf` at `x0 = 0`, where
`1/x0^2 + 2*x1/x0` is NaN for `x1 < 0`.
`(x1 + x2)/x0 - x2/x0` is `x1/x0` in one factoring. `permissive` reads no value at a pole.

The chain takes a step that rises at its node where the whole expression's price falls, the
price not being monotone in a part's (a cheaper part can make the expression around it dearer,
and the reverse); a rebuild that rises in the whole too is proposed to the search as the state it
builds (the composite step), and kept where that state's descent ends cheaper.

The budget is the `effort` parameter. The default, `effort=None`
(`simplipy.DEFAULT_EFFORT`), gives a call a bounded amount of work, set by the input's size. Its
search runs until a round finds nothing or that work is spent, and a step that needs a proof the
call has not finished by then is not taken: that part of the expression stays as written. Every
answer stays true; where the bound binds, a few come out longer than an unbounded search makes
them. `effort=simplipy.UNBOUNDED` removes the bound.

The work is counted in one meter: every member the constructors are handed, every node the walk
visits, every rule it tries, every node the price walk visits, every interval cell a certificate
reads, every zero-set question, every ground reading, each with a weight for its cost. The search
may spend its ALLOWANCE,
`A(n) = 10,000,000 + 150,000 n` units for an input of `n` nodes, and the whole call `1.5 A(n)`, in
both modes. The meter is a count, never a clock, so the bound and every answer are the same on
every machine, and whatever any cache holds. Where a limit binds, the search returns the cheapest
state it accepted, a certificate asked past it refuses (fails closed), the walk takes no further
step past the call's ceiling, and the call reports the `'allowance'` cap (`return_status=True`); a
second call can continue it. On srbf's 6,531 ground truths and 125,127 model predictions the
allowance binds on 30 rows in `strict` and 381 in `permissive`, and 7 and 190 answers come out
longer than the unbounded search makes them. `effort=simplipy.UNBOUNDED`
(`math.inf`, so `float('inf')` is the same) searches without it, until a round finds nothing
however long that takes. `simplify(expr, effort=64)` caps the search at 64
candidate descents, and `effort=0` never enters the phase — byte-identical to the chain alone.
Pass `effort=0` on throughput-critical paths.

A cap counts every candidate tried, refused ones included, over the whole expression, so
the cap a search needs grows with the expression: a sum of copies of an expression needs more
candidates than the expression alone, so no fixed cap is enough. Capped at 4, the 0.14.7
default, 731 of srbf's 125,127 model predictions change on a second call in `strict`, because
the first call stopped between two improvements. At the default, none does wherever the
allowance does not bind, on any of the three sets. On the predictions 1,487 answers are cheaper
than at cap 4 in `strict`, and 6 are costlier, each one the allowance cut short. The search is one
walk: it rebuilds each candidate of the current answer into the whole expression it makes,
tries them cheapest first, steps to the first whose descent ends cheaper than the current
answer, and stops when a whole round finds nothing; `effort=k` is the first `k` descents of that
walk. A round tries a sum's pairs of terms only once every other move found nothing: their count
grows with the square of the terms, and a factor every term shares goes first
(`x0*x1 + ... + x0*x64` factors `x0` out before any of its 2,016 pairs is read; past 64 terms
the pairs are not read, and a longer sum still factors what all its terms share). The library's
own checks search unbounded (`effort=UNBOUNDED`): the
mine's gates (the preempted gate, the overlap gate, the marks), the promotion refund, the
verification monitor and the dominance check. The user-facing helpers (normalization, masking)
follow the default, as `simplify` does.

`permissive` is one walk, like every mode: its chain to a fixpoint, then the search, in its own
canon and rules. No constructor folds a transcendental, so a constructor identity always
sees the shape it reads (`atanh(tanh(30))` is `30`); its ground fold is a step of the chain,
tried after the rules at each node and kept only when it is cheaper, as in `strict`. It takes the
table's value in the reals, written as the double nearest to it, where `strict` computes the
deployed evaluator's (`asin(1e-8)` is `1e-8` in both; `exp(9.55893790547399)` is
`14170.787488305128`, where `strict` gives `14170.787488305119`), and like `strict` it reads a whole
ground node before its parts (`rootn(exp(19.11787581094798), 2)` is `14170.787488305128`, not the
root of `200811218.03870487`). Its literals are exact and rounded once, where
they land: a literal that becomes a constant term, a coefficient, a function's argument or a
power's operand beside a non-literal moves to whichever of the two floats around it prints
shorter, when that spelling is cheaper (`3*(1/3 + 1e-20)` is `1`, `x1*0.0766…` with 64 digits is
`0.07665412684716773*x1`, and `4/(2.7167019109484434*3.1415926535897)` is `0.4686710527952964`,
not the nearest float's `0.46867105279529636`). A written integer is a literal too: past 2^53 it
can land on the shorter of its two doubles (`89875517873681764*x1` is `89875517873681760*x1` and
`10000000000000000001*x1` is `1e19*x1`, where `strict` keeps both as written). A number that already spells
its nearest float keeps its spelling, written or computed (`x1 + 6.286223954398879` stays, and
`x1 + 1.000602477555869 + 6.23278492333406` is `x1 + 7.233387400889929`). The limit: a number it computes
through several folds is not always the nearest double of the real value; carrying exact values
through the walk is coming soon. Its search has one move of its own, joining reciprocal sums
(`c/(A*B)` is held as `c * A^-1 * B^-1`, and the move proposes `(A*B)^-1` and `(A/c)^-1` with the
inside distributed). So, as in every mode, its answer never prices above the input and, wherever
the call's work allowance does not bind, never above its answer at a smaller `effort`, and a
second call returns it unchanged.

What the search buys, on the [published benchmark](#performance)'s unmasked corpus
(simplipy 0.16.0 with `acj-4-llm_0.16`; 65,536 symbolic-regression
inputs; output price over input price, both
priced by `complexity()`, the one measure of the benchmark): in `strict` the mean ratio is 0.9856 with
the search off (`effort=0`), 0.9708 with it capped at 4 candidate
descents (`effort=4`, the default before 0.15) and 0.9695 at the default
call, and the strictly simplified answers are 7.8%,
30.5% and 31.2%, at a median of
146, 322 and
335 µs per call. In `permissive` the search moves the mean
ratio from 0.9551 to 0.9399 and the
strictly simplified answers from 17.5% to
38.4%, at a median of 215
and 578 µs per call. The default call's allowance binds on
7 of these inputs in `strict` and
26 in `permissive`
([figure](../assets/benchmarks/ecdf_effort_sweep.png)).

Every guarantee above survives any budget: candidates are built under the same
certificates (soundness), the incumbent is only ever replaced by something strictly
below it (the result is never worse than the fixpoint, hence never costlier than the
input), both
phases move only on strict descent of a well-founded ordering
(termination, independent of the budget), and the walk order is deterministic
(reproducibility). Idempotence needs the search to run
until a round finds nothing, which the default does wherever its work allowance does not bind:
a cap or the allowance can stop it between two improvements, which a second call then continues.

## Named constants

`<constant>` is a fitted constant, and every occurrence is an independent one. A **named
constant**, `<constant_NAME>` with NAME letters and digits, is one unknown finite real shared
by every occurrence of its name; distinct names are independent. All three dialects read it,
infix text included.

A name's uses are counted on the answer, after simplification, in both modes:

- A name whose remaining uses all lie in **one** absorbable part is a name used once: it is
  exactly a `<constant>`, absorbed with the numbers beside it, and the answer writes it with its
  name. `<constant_a> + 1` is `<constant_a>`, and so are the uses that cancel or divide out:
  `x1 + <constant_a>*x2 - <constant_a>*x2 + <constant_a> + 1` and
  `(<constant_a>*x1 + 1)/<constant_a>` are both `x1 + <constant_a>`. Where fitted constants
  become one, the one keeps a name if any of them had one, the least in natural order. A name the
  answer uses once is read as a fitted constant too, so an answer simplifies to itself.
- While a name's uses survive in **more than one** part, the tie between them stays: the name is
  read as a variable, and nothing is absorbed into it or folded with it.
  `<constant_a>*x1 + <constant_a> + 1` is `<constant_a>*(x1 + 1) + 1`, and
  `<constant_a>*x1 + sin(<constant_a>)` stays.
- An absorbed name keeps its name but not its value: the answer holds for some value of the
  name, not necessarily the input's (`<constant_a> + 1` and `<constant_a>` are one family of
  functions, not one function).
- The complexity measure prices a name as a `<constant>` at every occurrence, however often the
  expression uses it, so an answer never prices above its input.

```python
engine.simplify('<constant_a>*x1 + <constant_a>*x2 + x3')   # -> 'x3 + <constant_a>*(x1 + x2)'
engine.simplify('<constant_a>*x1 + sin(<constant_a>)')      # -> 'sin(<constant_a>) + <constant_a>*x1'
engine.simplify('<constant_a>*x1 + <constant_a> + 1')       # -> '<constant_a>*(x1 + 1) + 1'
engine.simplify('(<constant_a>*x1 + 1)/<constant_a>')       # -> 'x1 + <constant_a>'
engine.simplify('sin(<constant_a>)')                         # -> '<constant_a>'
engine.simplify('<constant_b> + 3.7*<constant_a>')           # -> '<constant_a>'
engine.simplify('exp(<constant_a>) + exp(<constant_a>)*x1')  # -> '<constant_a>*(x1 + 1)'
```

A name is a parameter, not a variable, everywhere else too: `expression_variables` leaves it
out, `evaluate_constants` folds no part that holds one, `as_code` and `as_callable` bind one
parameter per name after the variables (written `constant_NAME` in the code), the
code-generation helpers give all occurrences of a name one identifier and one value, and
masking never masks it (see the [masking guide](masking.md#named-constants)). The canonical
order compares names last, so renaming the constants consistently changes no choice between
parts that differ in more than their names.

## Soundness modes

`simplify(expr, mode=...)` selects a point on an **axis**, not a rung on a ladder.
`simplipy.Mode` has two members: `strict` (the default) and `permissive`. The `real` mode is
retired: naming it raises, and its values in the reals are what `permissive` reads.

The axis exists because soundness is two *incomparable* notions, not one ordering. A rewrite
can be true in mathematics and not reproduced by floating point, or reproduced exactly by
floating point and mathematically false:

| rewrite | true over ℝ? | what float64 computes |
|---|---|---|
| `atanh(tanh t) → t` | yes, for every real `t` | `inf` once `tanh t` rounds to exactly `1.0` — from `t ≈ 19.06` on the release host; the exact threshold is libm-dependent |
| `asin(1e-8) → 1e-8` | no — wrong by the cubic term, `1.667e-25` | bit-identical |

Neither rule is "more sound" than the other, so there is no rung to put them on, and `<`
between modes raises `TypeError`. The rule sets are nested all the same: `permissive` includes
`strict`. Every rule that holds in `strict` holds in `permissive` (except a rule whose float64
truth rests on a division by an exact zero, below), which serves it with its own
matcher and promises for that step what `strict` promises; `permissive` adds the rules true in the
reals at float resolution and its own simplifications.

- **`Mode.strict`** (the default) is for outputs that will be evaluated in floating point. Every
  step it takes is reproduced by the deployed float64 evaluator (within 8 units in the last
  place), or is true in the reals with float64 giving both sides the same kind of value (both
  finite, the same infinity, both undefined) at every point where the reals give its input a
  value. Where they give it none, the input's real limit decides (`x0/x0` is `1`, where float64
  computes NaN at x0 = 0), and an infinity's sign at an isolated pole is not promised. Where an
  operation overflows or underflows, an answer may hold the evaluator's value there or the true
  one: `log(exp(x0))` is `x0`, where float64 computes `inf` past x0 = 709.78. A step of arithmetic
  alone promises nothing at float64's exceptional points (below). The promise is per step: the answer is not
  promised to match float64's evaluation of the input within rounding (see
  [What `strict` mode does and does not promise](#what-strict-mode-does-and-does-not-promise)).

- **`Mode.permissive`** is for training-corpus canonicalisation ("beautification"). It
  includes `strict`: every rule that holds in `strict` holds in `permissive` too, except a rule whose
  float64 truth rests on a division by an exact zero (`exp(-inf/x0) -> 0^(1/x0)`: in `permissive` a
  division by zero has no value, tier `strict`). Its promise is per
  rule:
  every rule it applies agrees with the reals' values up to float resolution (8 units in the
  last place), or gives a value where its input has none, or holds in `strict`. A whole
  answer carries no such bound: rounding-sized differences compose over the steps, and
  `floor`, `ceil` and cancellations magnify them (`floor` of a value one unit in the last place
  below an integer is a whole unit off). Every rule placeholder binds any subtree (the `!`-certificate is skipped), cancellation drops
  its group-axiom gate, the constant-fold drops its finiteness gate, and an exact literal whose
  fraction prices above the shortest float spelling of its value folds to that float
  (`4/(2.7167019109484434*3.1415926535897)` becomes `0.4686710527952964` instead of a 60-digit
  fraction; `1/2` and `15/37` stay, being cheaper as fractions). It is *not*
  equivalence-preserving. Do not use it on an inference or scoring path: the training data is
  generated *from* the simplified form, so the target equals the data and there is no external
  function to violate.

Both modes write a number a sum's terms share once: its terms are grouped by the exact value of
their coefficient up to sign, and each group of two or more is written `c*(group)`, the sign in
the coefficient, where that costs no more than its terms distributed, so a masked answer
abstracts a shared inexact number into one `<constant>`; an exact number whose group costs more
stays distributed. The key is the exact value, so the grouping is deterministic and does not
depend on how the sum was built; with the whole sum as the group it is the content every mode
takes out. A coefficient of magnitude one is no number to share, and a term holding a fitted
constant keeps its own. In `strict` each group is the factoring of a whole sum, which float64 only
rounds otherwise (`c*a + c*b` against `c*(a + b)`), with that factoring's premise: a sign leaves
a group only where nothing reads the zero of the group's sum. Where two spellings of a sum then
cost the same in `permissive`, the one `strict` prices lower is taken.
`prettify` displays the groups.

```python
engine.simplify('3.71649*(x1 + x2) + x3')                           # -> 'x3 + 3.71649*(x1 + x2)'
engine.simplify('3.71649*x1 + 3.71649*x2 + x3', mode='permissive')  # -> 'x3 + 3.71649*(x1 + x2)'
engine.simplify('2*x1 + 2*x2 + 4*x3 - x4')                          # -> '4*x3 + 2*(x1 + x2) - x4'
engine.simplify('-3.71649*x1 + 3.71649*x2 + x3')                    # -> 'x3 + 3.71649*(x2 - x1)'
```

The canonical form reads like a law, in both modes: a quantity's own powers are never nested.
A product of a sum with a factor that reappears in it, itself or the base of one of its powers,
as a multiplicative factor of a term, is multiplied out (the reappearing factors only), and the
search takes no move that nests one. A factor that does not reappear inside is taken out;
products and powers of sums stay products, and in `strict` a quotient by a power keeps the form it
comes in (`(x1 + 1)/x1^2`, which `permissive` writes `1/x1^2 + 1/x1`).
The step is the distributive law with its `strict` premises, in both modes; where they refuse it,
the product stays.

```python
engine.simplify('x1*(x1*(0.4*x1 + 2.7) + 1.3)')   # -> '1.3*x1 + 2.7*x1^2 + 0.4*x1^3'
engine.simplify('x1^2 + 3*x1 + 2')                 # -> '3*x1 + x1^2 + 2'
engine.simplify('x1*(x2 + x3) + x4')                # -> 'x4 + x1*(x2 + x3)'
engine.simplify('2*x1*(x1 + 1)')                    # -> '2*(x1 + x1^2)'
```

### How numbers are printed

Every literal is its exact rational value (`0.1` is 1/10), and arithmetic between numbers is
exact. A number is then written as the cheapest value its mode admits, and costs what its
written spelling costs: `strict` writes float64's double where that is cheaper than the exact
value, and the exact value where it is not; `permissive` writes the exact value or one of the
two doubles around it. A number `strict` builds (a coefficient, a constant term, a spread, like
terms, a distributed power) is float64's own result of the operation that builds it, on the
doubles of its operands as written, never the exact value's nearest double where that differs.

```python
engine.simplify('x0*0.30000000000000004*0.30000000000000004')  # -> '0.09000000000000002*x0'
engine.simplify('0.1 + 0.2')                                   # -> '0.3'
engine.simplify('x0*0.6161904304948905/2.010813809437')        # -> '0.30643833238215895*x0'
```

A literal that float64 reads as exactly the double of a short symbolic number is that number:
`k*pi/m` and `k*e/m` (k and m coprime, each at most 24), a fraction `k/m` with no finite decimal
(m at most 24, at most 100 in size), `log(2)`, `log(3)`, `log(10)`, `sqrt(2)`, `sqrt(3)` and
`sqrt(5)`, with either sign. The same list spells an answer's numbers, so an answer reads back
as itself:

```python
engine.simplify('6.283185307179586*x0')       # -> '2*pi*x0'
engine.simplify('0.3333333333333333*x0')      # -> 'x0/3'
engine.simplify('x0 + 0.6931471805599453')    # -> 'x0 + log(2)'
engine.simplify('1/(2*3.141592653589793)')    # -> '1/2/pi'
```

A value whose denominator has a prime factor other than 2 and 5 has no finite decimal. Where
its reciprocal terminates and its denominator is above 24, its price is that reciprocal, written
as the divisor in every dialect: `1/(2*3141.592653)` is `1/6283.185306`. Otherwise its price is
the fraction: `7/(2*3141.592653)` is 3500000 / 3141592653. A decimal is just as exact as an
integer, though, so the infix answer prints such a fraction with its numerator's factors 2 and
5 moved into the denominator, which then terminates. That spelling needs a factor 2 or 5 in the
numerator and is used where it is shorter than the two integers, outside exponents: short
fractions such as `1/3` keep theirs, and an exponent keeps the fraction
(`x0^(3500000/3141592653)`). It is the one spelling written for a reader alone: every other
number, in every dialect, is written by the codeword it is priced at. It is the same value
either way, so the state, `complexity()` and every rewrite are unaffected:

```python
engine.simplify('7/(2*3141.592653)')                  # -> '7/6283.185306'
engine.simplify('7*x0/(20*3141.592653)')              # -> '7*x0/62831.85306'
engine.simplify('x0*rootn(7*x1/(2*3141.592653), 2)')  # -> 'x0*rootn(7*x1/6283.185306, 2)'
engine.simplify('1/(2*3141.592653)')                  # -> '1/6283.185306'
engine.simplify('5/8')                                # -> '5/8'
```

The token answers keep the fraction as one token (`['3500000/3141592653']` in both token
forms): the engine prints states as tokens and reads them back, and callers mask and compare
token answers, so one fixed spelling serves them, one literal per number.

A power of numbers that a mode reads as its exact value is written as that value, and the price
has no code for a power, so a large one pays every digit. This is a known limitation, and a fix
is coming soon: `strict` folds a power of numbers up to 2^1022 to its exact integer, so
`2^1000*x1` is a 302-digit integer times `x1` (0.14.7 kept `2^1000*x1`); `2^1023*x1` and
`2^-1074`, past 2^1022, stay powers in both modes.

Each mode names one **distinct, complete** rule set — `rules_strict.json` /
`rules_permissive.json` (a config may name the strict file `rules.json`, as the published
`acj-4-llm_0.16` and the artifacts before it do) — so selecting a mode selects a file, and
what is loaded is what is served.

```python
from simplipy import Mode

# A fitted constant owes a value only where its expression is finite: log(C) is finite on
# C > 0, so every mode reads exp(log(C)) as a fitted constant. (-1)^C is finite only at the
# integers, which no fit lands on; the default keeps it, the permissive mode collapses it.
engine.simplify('exp(log(<constant>))', mode=Mode.strict)  # -> '<constant>'
engine.simplify('(-1)^<constant>', mode=Mode.strict)       # -> '(-1)^(<constant>)'
engine.simplify('(-1)^<constant>', mode=Mode.permissive)   # -> '<constant>'

# sqrt(x^2) is |x| over the reals; the permissive mode takes the sign-ignoring
# algebraic collapse instead:
engine.simplify('rootn(x0^2, 2)')                          # -> 'abs(x0)'
engine.simplify('rootn(x0^2, 2)', mode=Mode.permissive)    # -> 'x0'

# A finite-a.e. subtree (pole at a single measure-zero constant) folds in every mode:
engine.simplify('1/<constant>')                            # -> '<constant>'
```

The two modes disagree on a single expression where float64 saturates:

```python
engine.simplify('atanh(tanh(30))', mode=Mode.strict)      # -> 'inf'   what float64 computes
engine.simplify('atanh(tanh(30))', mode=Mode.permissive)  # -> '30'    what is true
```


### What `strict` mode does and does not promise

**Every rule it applies** has been checked against the deployed evaluator itself. Both sides
of the rewrite are evaluated in floating point across the verifier's battery and grid, and a
rule enters the `strict` set where they agree to within 8 ULP, or where the rule is true in the
reals wherever they give both sides a value and the two floating-point sides agree in kind --
both finite -- at every such point, and within 8 ULP at every other point, except where the
reals give the left side no value: there its real limit decides what the right side owes
(`x0/x0` is `1`, NaN against 1 at x0 = 0). The 8 ULP are a chosen tolerance, not a theorem: a rewrite has two sides, each a
composition of up to four implementation-defined library calls whose errors are independent
and can oppose. The second reading admits the identities float64 only rounds: `sin(x0 + pi)`
is `-sin(x0)` in the reals, and float64's two sides differ by its rounding of `x0 + pi` (at
x0 = 0, 1.2e-16 against -0), as `floor(x0 + 1)` and `floor(x0) + 1` differ at x0 = -1e-17
(1 against 0). A zero's sign counts where it changes a value on a region: a rule whose sides
float64 makes zeros of opposite sign there (`0*asin(x0)` and `0*acos(x0)` for x0 < 0), or whose
one side turns on a zero's sign that the other does not read (`atan2(0*x0, -1)` against `pi`),
is not in the `strict` set; one whose sides differ at an isolated point only (`log(exp(x0))` and
`x0` at x0 = -0) is. So a rewrite keeps float64's kind of every value wherever the reals give
its input one. It does not promise
that float64 computes the answer within rounding of the input: where float64's own evaluation
of the input is ill-conditioned (a jump or a pole between float64's argument and the real one,
or a function so steep that its rounding is magnified), the two can differ by much more than
rounding, though never in kind (arithmetic aside, below, and a recognized literal, next). The
answer is then the closer of the two to the real value.

A literal that float64 reads as the double of a number on the recognition list is that number
from then on, so the identities of that number apply to it, wherever the number it is part of
holds no arbitrary number ([above](#the-pipeline)). `1/(atan(x1) - 1.5707963267948966)`
is `-1/atan2(1, x1)`: the literal is read as π/2, and `π/2 - atan(x) = atan2(1, x)` holds in the
reals. At x1 = 1e16 float64 gives the input `+inf`, the input's exact value (its literal read as
its double) is -2.58e16, and the answer gives -1e16, the value with the literal read as π/2. The
answer does not evaluate like the input in float64, there not even in kind.

Overflow and underflow are a special case. An operation overflows when its operands and its
exact value are finite but its float is `±inf` (`exp(800)`), and underflows when its exact
value is nonzero but its float is zero or subnormal (`exp(-800)`). At a point where an
operation of the input does, a rewrite may give the true value instead of the evaluator's,
which is what the canonical constructors have always done. An operation of the answer alone
excuses nothing: where only the answer overflows or underflows, to an infinity, 0 or NaN that is
not its true value, the rule is not in the `strict` set (`exp(-0.1*x0)` and
`rootn(exp(x0), -10)` at x0 = -800: 5.5e34 against `inf`; `2*sin(x0)*cos(x0)` and
`sin(2*x0)` past |x0| = 9e307, where `2*x0` overflows and the answer is NaN; both are in
`permissive`, whose promise is the reals):

```python
engine.simplify('exp(x0)/exp(x0)')        # -> '1'    (inf/inf is nan in float64 past x0 = 709.78)
engine.simplify('x0*x1/x1')               # -> 'x0'   (x0*x1 can overflow first)
engine.simplify('x0*exp(1000)/exp(1000)')  # -> 'x0'   (exp(1000)/exp(1000) is 1, float64's inf/inf nan)
```

Arithmetic is the exception. A step whose two sides differ only by the laws of
arithmetic and of exponents (sums, differences, products, quotients, negations, reciprocals,
absolute values, and powers and roots with numeric exponents; every other operation applied to
arguments equal in the reals) promises nothing about float64's value at its exceptional points:
where an operation of either side overflows or underflows from finite, nonzero operands, with
every value computed from it (E1), and where float64 rounds a divisor of either side to ±0 while
its real value is not zero (E2). Any regrouping of a product moves where float64 leaves its range,
and these points may fill regions near the range's edges: `(0.25*x0)^4` is written `x0^4/256`,
`inf` against 1.63e308 at x0 = 4.52e77, and `(x0*x1)^3` is written `x0^3*x1^3`, NaN against
1e-150 at (1e-200, 1e150). Collecting numbers is such a step too: `x1 + 1e308 + 1e308` is `inf`,
where float64 in the written order gives 1e308 at x1 = -1e308. The rule above still binds every
other step: `exp(-0.1*x0)` is not
rewritten to `1/exp(x0)^0.1`. The judge and monitor do not yet read this exception and
refuse at these points, which is stricter ([the formal semantics](../formal.md)).

A fully numeric part is valued whole, and its value is the cheapest the mode admits: float64's
`inf` for `rootn(exp(800.5), 2)` (its true value, `exp(1601/4)`, is admitted too, and dearer).
The test reads the maximal fully numeric part alone, and a part written as its real value keeps that
value where a further operation reads it across a region: `sin(np.pi)` is 0, so `x1*sin(np.pi)` is
0, `log(x1*sin(np.pi))` is `-inf`, `rootn(x1*sin(np.pi), 2)` and `floor(x1*sin(np.pi))` are 0 and
`x1 + sin(np.pi)` is `x1`, though float64 reads `x1*sin(np.pi)` as a tiny number of `x1`'s sign.
Where the maximal part itself holds the further operation, float64's value decides:
`log(sin(np.pi))` keeps float64's value, -36.63870901270898, in `strict`.

A pole is not an overflow (`atanh(1)` and `log(0)` are infinite exactly), and saturation is
not one either: `tanh(20)` is exactly `1.0` in float64 without leaving the range, so
`atanh(tanh(x0))` keeps the evaluator's `inf` and `strict` does not rewrite it to `x0`. Where `|x|`
is shown at most 19, short of that, it does: `atanh(tanh(19*sin(x0)))` is `19*sin(x0)`. Both
are finite everywhere, so the kinds agree, but the digits need not: at x0 = pi/2 float64
evaluates the input to 18.71 (`tanh(19)` rounds to the double just below 1) and the answer to 19,
the real value.

It does **not** promise that a *sequence* of rewrites carries the same bound. Each rule
carries it individually; simplification composes rules, and floating-point error composes
with them.

A step cap bounds each call (10^6 accepted rewrite steps). It is a resource limit, not
proof of a bug: a valid terminating descent can take more steps (a chain of n rules can take
2^n - 1 of them). When it binds, rewriting stops at a state reached by sound steps, which may
not be minimal, and the call says so: `simplify(x, return_status=True)` returns the answer with
a `SimplifyStatus` whose `interrupted` is true and whose `caps` names the cap that bound
(`'steps'`; `'max_passes'` where the passes ran out before one confirmed the fixpoint, and
`'effort'` where the search budget ran out with candidates left, and `'allowance'` where the
default call's work reached a limit its input's size sets). The process-wide count of
step-cap bindings stays readable (`engine._core.step_cap_binds()`).

**The float64 realizations.** `strict` means the shipped realizations, `simplipy.operators`, each the
core's float64 kernel, so the deployed value, the constant fold, the miner and the rule judge
compute the same bits. Where they differ from numpy, they differ by name:

| operator | realization | difference from numpy |
|---|---|---|
| `+`, `-`, `*`, `/`, `neg`, `inv`, `abs`, `floor`, `ceil` | IEEE 754 arithmetic | none |
| `exp`, `log`, the trigonometric and hyperbolic functions and their inverses, `erf`, `atan2` | the platform's libm, as Python's `math` computes them | none where numpy uses the same libm. On x86-64 numpy's `tanh` is its own vectorized code, never the libm's (19.6% of 1,000,001 evenly spaced points on [-20, 20] differ, by up to 3 ulp, numpy 2.5.4), and on a CPU with AVX-512 so are its `exp`, `log`, `pow`, `cosh`, `sinh`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2` and the inverse hyperbolic functions |
| `pow` | C's `pow`; a negative base under a non-integer exponent is NaN | at the exponents numpy computes without `pow` (`x*x` at 2, `1/x` at -1, `sqrt` at 0.5) the value is numpy's `array ** scalar`; at a `-inf` base under another non-integer exponent numpy keeps C's value (`np.power(-inf, 0.25)` is `inf`) |
| `mod` | numpy's floored remainder, the divisor's sign | none |
| `max`, `min` | IEEE 754-2019 maximum and minimum: NaN if either operand is, and `max(-0, +0) = max(+0, -0) = +0` | `np.maximum` and `np.minimum` return their second operand at a zero tie |
| `rootn` | the package's own kernel, IEEE 754 `rootn`'s cells; its value is the libm's `pow` of the magnitude of x to the double nearest 1/n, so it is not correctly rounded (up to 120 ulp at n = 3, near the subnormals) | numpy has none |
| `harmonic` | the package's own kernel, within 0.53 ulp on x > -1, except on 1e-320 < abs(x) < 1e-306 (1.5 ulp there) | numpy has none |
| `besselj` | the package's own kernel, scipy 1.18.1's `jv` code | numpy has none; against `scipy.special.jv`, measured on the development host (Linux, glibc 2.43): 0 of the 167,361 points of the repository grid differ; another host's libm can give other bits. Its complex product and quotient are the core's own, GCC's runtime's algorithms, the same on every platform; where a platform's scipy divides complex numbers with another routine (LLVM's on macOS), the values differ from that scipy in the last bits ([environment qualification](../method/environment-qualification.md)) |
| `erfc`, `besseli` | the package's own kernels, scipy 1.18.1's `erfc` and `iv` code (Cephes) | numpy has none; against `scipy.special.erfc` and `scipy.special.iv`, measured on the development host (Linux, glibc 2.43): 0 of the repository grids' 407,025 and 246,897 points differ |
| `bessely`, `besselk` | the package's own kernels, scipy 1.18.1's `yv` and `kv` code (AMOS, and Cephes for `yv` where AMOS gives up) | numpy has none; against `scipy.special.yv` and `scipy.special.kv`, measured on the development host: 0 of the repository grid's 246,897 points differ for either. Their complex arithmetic is `besselj`'s, and so is their difference from another platform's scipy ([environment qualification](../method/environment-qualification.md)) |

**The host's libm.** `strict`'s rules are certified against float64 as the libm of the host
that mined them computes it. Each rule file's provenance sidecar records that host and its libm:
both files of `acj-4-llm_0.16` record `host` solomon, `environment.libc` glibc-2.39 and
`environment.libm_fingerprint`. A host whose libm rounds a function differently can disagree with
a rule at isolated points: glibc 2.43 gives `acosh(cosh(1.0))` = 0.9999999999999999, so float64's
`floor(acosh(cosh(1)))` is 0 there, while the rule `floor(acosh(cosh(x))) -> floor(abs(x))`
gives 1. `verify-mine` on such a host refuses those rules: on glibc 2.43 it refuses 3 of
`acj-4-llm_0.16`'s 3,963 strict rules, `floor(acosh(cosh(x))) -> floor(abs(x))`,
`1/cos(atan(x)) -> cosh(asinh(x))` and `max(x, acosh(x)) -> cosh(acosh(x))`. On glibc 2.39, the
libm the sidecars record, both files pass every gate. Run `verify-mine` on a host with the
recorded fingerprint. Loading a strict rule file whose sidecar records another
fingerprint than the host's warns (a `RuntimeWarning`, once per process and file; the engine
loads), and `verify-mine` prints both fingerprints and whether they match before its gate
lines.
{: #the-hosts-libm }

It does **not** promise to preserve your evaluation order. The canonical form flattens sums
and products into bags and re-emits them, and IEEE-754 addition commutes but does not
associate:

```python
engine.simplify(['+', '+', 'x0', 'x1', 'x2'])   # -> ['+', 'x0', '+', 'x1', 'x2']
# at x0=1e16, x1=-1e16, x2=1 the input evaluates to 1.0 and the output to 0.0
```

The association is deterministic — the same input always gives the same output — and for
expressions that are well-conditioned in float64 the value is preserved. For ill-conditioned ones
it may not be. This is the standard position for any AC-normalising simplifier, and it is
stated here rather than left to be discovered.

**Why two modes, and how flash-ansr uses them.** The downstream trainer
([flash-ansr](https://github.com/psaegert/flash-ansr), a transformer for symbolic regression)
uses each mode on a different side of its pipeline:

- **Training-data generation uses `Mode.permissive`.** A skeleton is permissive-simplified and the numeric
  data is then generated *from that simplified form* — so the target the model learns and the data
  it is trained on are the *same* expression (`target == data`). There is no external ground-truth
  function for `permissive` to violate, so the aggressive reductions are safe here and they give the model
  the shortest, most canonical target. (A `(-1)^<constant>` that survives cancellation, for
  instance, becomes a plain `<constant>`, which is what the generated data reflects.)

- **Inference and recovery scoring use `Mode.strict`.** At test time the data comes from an unknown
  true function; the predicted skeleton must be simplified *without* changing what it computes, or
  the fit and the score would drift, and the data is evaluated in floating point. `strict`'s
  per-step promise (each step true in float64, or true in the reals with float64's kinds kept)
  is what makes that safe.

That split is the whole reason the permissive mode exists: `permissive` maximizes canonicalization where the
simplified form *defines* the data, and `strict` keeps every step faithful to float64, or to the
reals with float64's kinds, where the function must not change.

## Key components

- **Parsing & normalization** – `SimpliPyEngine.read_infix` and
	`SimpliPyEngine.convert_expression` convert infix input, harmonize power
	operators, and propagate unary negation without losing prefix fidelity.
- **Canonicalization (cancellation lives here)** – the canonical constructors keep
	every associative-commutative operator as a flat bag with exact rational
	arithmetic and collect like terms as they build, so opposite-parity subtrees and
	redundant factors cancel *by construction*, before and between rule passes, and
	identical expressions share identical layouts under the stable canonical order.
- **Rule execution** – `SimpliPyEngine.compile_rules` syncs machine-discovered or
	human-authored simplifications into the compiled core, which performs fast
	top-down rewriting in each pass, the most specific matching rule first.
- **Rule discovery workflow** – `SimpliPyEngine.find_rules` explores expression
	space natively on the compiled core (parallelized across all cores via rayon),
	confirms identities with numeric sampling, and writes back deduplicated
	rulesets that future engines can load instantly.

## Normalization helpers

Besides the engine, SimpliPy exports the two canonical expression FORMS at the
package root: `to_skeleton`, `to_expression`, and the single-token helper
`normalize_variable_token` (also available as `simplipy.normalization`). They
canonicalize an expression so that two expressions that are "the same" up to
variable renaming / constant values compare equal, giving downstream consumers
(holdout matching, symbolic-recovery scoring) identical behavior by construction.
Each takes all three forms (infix `str`, explicit prefix, tagged) and returns the
one it was given; the canonicalization runs through the engine's internal state,
so the answer does not depend on the dialect you passed.

```python
import simplipy as sp

# Skeleton form: variables -> x{n}, EVERY numeric literal -> <constant>
sp.to_skeleton(['+', 'v1', '2.5'], engine)
# -> ['+', 'x1', '<constant>']

# Expression form: variables canonicalized, numeric values kept
sp.to_expression(['+', 'V1', '3'], engine)
# -> ['+', 'x1', '3']

# Classify / canonicalize a single token -> (normalized_token, is_variable)
sp.normalize_variable_token('X3')
# -> ('x3', True)
sp.normalize_variable_token('sin')
# -> ('sin', False)
```

See the [Normalization](../api.md#normalization) API reference for details.

## How deeply an expression may nest

Every method that reads an expression measures how deeply it nests before anything walks its tree
(infix text is first read into tokens, by a reader that keeps its pending operators on the heap),
and refuses one nested past either of two limits with a `ValueError` that names the measure, its
value and the limit; `is_valid` answers `False`. The measure and the readers read one operator
table. A token the engine declares no operator for is a leaf, to the measure and to every method
that reads tokens (`pow7 x1` is two leaves, which no method reads as one expression);
`convert_expression` and every method that reads infix text refuse a power token the engine does
not declare (`pow7`, `pow1_7`) by name, as SimpliPy 0.2 refused it.

- The **explicit depth** counts the nodes on the longest path from the whole expression down to a
  leaf: every operator is one level, a tagged bag is one level, and the leaf is one. `sin(x1)` has
  explicit depth 2, `x1 - (x2 - (x3 - x4))` has 4. The limit is 480.
- The **collapsed depth** counts the same path, except that a `+` or `-` directly inside a `+`, `-`
  or `<add>`, and a `*` or `/` directly inside a `*`, `/` or `<mul>`, adds no level: a sum or a
  product counts once, however it is written. `x1 - (x2 - (x3 - x4))` has collapsed depth 2, while
  `x1 - x2/(x3 - x4/x5)`, whose levels alternate between a sum and a product, has 5. The limit is
  200.

A defined function counts as its definition: `sec(x1)`, defined as `inv(cos(x1))`, has depth 3.

```python
chain = 'x1 - (' * 479 + 'x2' + ')' * 479   # explicit depth 480, collapsed depth 2
engine.is_valid(chain)  # -> True
engine.simplify(chain)  # -> 'x1 - x2'
engine.is_valid('x1 - (' + chain + ')')  # -> False

fraction = 'x1 - x1/(' * 99 + 'x2' + ')' * 99   # explicit and collapsed depth 199
engine.is_valid(fraction)  # -> True
try:
    engine.simplify('x1 - x1/(' * 100 + 'x2' + ')' * 100)
except ValueError as error:
    refusal = str(error)
refusal.split(' (')[0]  # -> 'expression nested too deeply: its collapsed depth is 201 and the limit is 200'
```

Within both limits every method runs on any thread of at least 2,000,000 bytes of stack, which is
the default of every thread Python starts on the platforms SimpliPy ships wheels for: on Linux the
main thread and `threading`'s threads take the stack limit (`ulimit -s`, 8 MiB by default; at
least 2 MiB for threads where it is unlimited); on macOS CPython links the main thread with 16 MiB
and starts its threads with 16 MiB (`THREAD_STACK_SIZE` 0x1000000 in `configure.ac`, which
`Python/thread_pthread.h` applies, in CPython 3.12.0, 3.13.0 and 3.14.0); on Windows `python.exe`
reserves 2,000,000 bytes, which its threads reserve as well (`StackReserveSize` in
`PCbuild/python.vcxproj`, the same releases; there `threading.stack_size` sets the stack a thread
commits, not the stack it reserves, so it does not lower this). Measured on the wheels themselves,
built and run on each system by SimpliPy's continuous integration, the deepest expressions within
both limits need at most 928 KiB on Linux x86-64, 912 KiB on macOS arm64 and 1,088 KiB on Windows
x64: 2.10, 2.14 and 1.80 times less than 2,000,000 bytes (the Linux aarch64 and macOS x86-64
wheels are not measured). Not covered: a thread started with less, for example after
`threading.stack_size(2**20)` on Linux or macOS, a stack limit set below 2,000,000 bytes, a thread
that native code starts outside Python on macOS, whose default is 512 KiB, and a build for a
platform SimpliPy ships no wheel for.

Every answer of `simplify` and of `prettify`, in every form, is read by every method, `simplify`
included, except where a tagged expression's bags, written as chains, pass a limit (the second and
third known limits below). An answer can be deeper than its input: the canonical form can take one more level at the
deepest leaf, where like terms are collected (`x1 + x1 + x2` is `2*x1 + x2`, a product inside the
sum) or, in `simplify`, a factor is taken out (`x1 - x1/x2` is `x1*(1 - 1/x2)`). Infix text also
reads as a tree of its own, which can be deeper than the tokens of the same answer: `5*x1/21` is a
division over the whole product, and the reader nests `x1*x2*x3` to the left. Where an answer would
pass a limit or the token cap (4,096 tokens), as the method that reads it next measures it, the
call returns its input as it was written, which every method read, and
`simplify(..., return_status=True)` names `'nesting'` among its caps. `prettify` returns the input
as it was written too: in its own form as given (a realization name stays one), in another form as
`to_infix`, `to_prefix` or `to_tagged` writes it. Infix text written from tokens can read deeper
than they are (the first known limit below), so where `prettify(form='infix')` of tokens would
return such text past a limit, it raises a `ValueError` (`cannot be written as infix within the
nesting limits`), and the input's own form answers. An infix answer is measured as the infix
reader reads it, except that one of at most 100 bytes in UTF-8 is within every limit unread, on an
engine that declares no `pow<N>` and no `pow1_<N>` (every engine SimpliPy publishes): the reader
writes at most two tokens per character (a Unicode code point, one to four bytes), the conversion
no more tokens than it reads, and an expression of n tokens is nested at most n deep, except that a
defined function counts as its definition (`sec(x1)`, 2 tokens, is 3 deep). A call's name and
parentheses, L + 2 characters, still account for at most two levels per character where its
definition adds at most 2(L + 2) - 2 levels to it: every defined function SimpliPy publishes adds
one, and on an engine with one that adds more, every text is read.

`read_infix` and `convert_expression` are held to the limits on what they write as well as on what
they read. On an engine that declares `pow<N>`, the conversion writes a power as a
chain of them, one level per factor of its exponent: `x1**2**62` is 62 `pow2` where `pow2` is the
only one. The conversion's first pass writes a power with a negative or a fractional exponent as up to three
levels for the one it read (an `inv`, a root and a power over the base), so there a text read
within the limits can reach up to three times their depth: 197 powers of `(-3/5)` over a chain of
280 subtractions reach 871 levels, which need 144 KiB of stack. The second pass, which writes the
chains, measures each level it writes and raises the `ValueError` of the limit (`as converted, its
explicit depth is at least 481`) as soon as one passes it. Measured on such an engine, the deepest
inputs within the limits need at most 720 KiB, below the 928 KiB above.

Three known limits remain, each about one of the conversions between the written forms. None of the
26,934 formulas of 126 published catalogs of symbolic regression benchmarks comes near any of
them: the deepest has explicit depth 106 and collapsed depth 16, and the longest sum or product has
99 terms.

- **A negative number or a fraction at the deepest leaf, at a limit.** The infix reader reads the
  sign of `-1.5` and the bar of `1/3` as operators (`neg 1.5`, `/ 1 3`), so infix text written by
  `to_infix` or `prefix_to_infix` reads one or two levels deeper than the tokens it was written
  from. Where those tokens sit at a limit with such a number at the deepest leaf, the method that
  reads the text raises the `ValueError` of the limit; `prettify(form='infix')` raises instead of
  returning such text (above).
- **A tagged expression whose bags, written as chains, nest deeper than 480.** A bag is one level,
  but `to_prefix`, `to_infix` and `as_code` write a sum or a product of n members as a chain of
  n - 1 binary operations, and a bag that is the last member of another nests below that one's
  whole chain. `simplify` answers the tagged product of a sum of 460 variables and 24 other
  variables as `<mul> x461 ... x484 <add> x1 ... x460 </add> </mul>`, of tagged depth 3, whose
  chains nest 484 deep; 120 bags of five members, each the last member of the one before, have
  tagged depth 121 and nest 481 deep as chains; one bag of 485 members nests 485 deep. There
  `to_prefix` returns tokens that every method refuses, and so does `prettify(form='explicit')`
  where its own explicit display passes the limit too (484 deep for the answer above, 485 for the
  bag; it writes the 120 bags 301 deep); `to_infix`, `as_code`, `as_callable`,
  `written_complexity`, `to_realization`, `evaluate_constants`, `normalization.to_expression` and
  `normalization.to_skeleton` raise the `ValueError` of the explicit limit, and so does
  `prettify(form='infix')` where its infix display passes it (the bag of 485); `to_tagged`,
  `simplify`, `complexity`, `mask`, `is_valid` and `prettify` in the tagged form answer the bags.
- **A tagged expression whose bags, written as chains, take more than 4,096 tokens.**
  `<add> x1 x2 ... x4094 </add>` is 4,096 tokens and 8,187 written as a chain: `to_prefix` and
  `prettify(form='explicit')` return them, every method refuses them (`prefix expression too
  long`), and the methods the second limit names raise, `prettify(form='infix')` among them.

`as_code` and `as_callable` compile every expression within the limits. An operation nested deeper
than Python's parser reads (Python refuses source nesting 200 parentheses) is assigned to a local
of its own, in the order Python evaluates the nested expression, so the function computes the same
operations in the same order and returns the same value, bit for bit. Python reads every identifier
in its NFKC form (`ｘ1`, fullwidth, is `x1`), so two names of an expression or of `variables` with
one NFKC form are refused with a `ValueError` naming both, and the locals are named apart from every
name as Python reads it.

## Performance

The inline phase (`simplify`, conversions, validation) runs in a compiled Rust extension
(`simplipy._core`) on interned token ids. `!`-sort certificates are memoized —
per call, and in a generational per-engine cache — so repeated match attempts cost
nothing, and the fixpoint loop memoizes whole passes and rule-normal subtrees. There is one compiled
engine line; the published ruleset artifacts are the distinguishing factor between engines,
and rule application always considers every pattern in the loaded artifact.

The published benchmark is pre-registered, and `benchmarks/ecdf_vs_sympy.py` runs it end to end.
Each arm is paired per row against SymPy 1.14.0's `simplify()` under a 1 s cap, on three declared
corpora: a symbolic-regression training prior of flash-ansr (seed 20260830,
n = 65,536), the same prior under the engine mask policy 'all'
(n = 65,536), and an external neutral problem set (SOOSE fc/nc/wc,
n = 600; every row compiles in the engine language). The published run
measured simplipy 0.16.0 with that release's default engine, `acj-4-llm_0.16` at its
pinned revision, loaded with `SimpliPyEngine.load(install=True)`: `strict` is `simplify(expr)`, the shipped default, and
`permissive` is `simplify(expr, mode='permissive')`, both at the default call. The machine is an
otherwise idle AMD Ryzen 9 9950X (BLAS and Rayon thread caps at 1). For each corpus SymPy's rows
run first, on 14 worker processes, each pinned to a core of its own, the
core's second hardware thread idle, and each row is timed in its worker from building the SymPy
expression through `simplify()`, the 1 s cap covering the same span (SymPy already simplifies
while it builds, and SimpliPy's clock includes reading its input); SimpliPy's arms then run one after another on one pinned core, timed as the median of 3
calls per row after a 20-row warm-up. Scoring: ratio = `complexity(output)` /
`complexity(input)`, every arm's answers, SymPy's included, priced in one measure, `strict`'s
(the default of `complexity`), so every arm's ratio on a row has the same denominator; lower is
better, means carry bootstrap 95% CIs, and "made bigger" is the share of rows where an arm's
answer prices above its input. The pre-registered scoring priced each SimpliPy arm in its own
mode's measure instead; it was changed after the run, because each mode reads an input at its own
price, so the two modes' ratios did not share a denominator and could not be compared. In its own
measure, the one its `simplify` descends, `permissive`'s mean ratio is
0.980 / 0.970 /
0.963 across the corpora (`strict`'s own measure is the
one used here). SymPy
is censored (a 1 s timeout, or an answer with no spelling in the engine's language) on
7,116 / 4,790 /
8 rows of the three corpora
(10.9% / 7.3% /
1.3%); censored rows score ratio 1.0 in every mean and
table stat, the charitable choice, and end the ratio ECDFs below 1.
4,545 / 4,380 /
8 rows (6.9% /
6.7% / 1.3%) hit
the cap and end the wall-clock ECDFs below 1.

| corpus (info only) | arm (info only) | mean ratio [95% CI] ↓ | strictly simplified ↑ | made bigger ↓ | median time ↓ |
|---|---|---|---|---|---|
| SR prior, unmasked | SimpliPy strict (default) | 0.969 [0.969, 0.970] | 31.2% | 0.0% | 335 µs |
| SR prior, unmasked | SimpliPy permissive | 0.940 [0.938, 0.941] | 38.4% | 0.8% | 578 µs |
| SR prior, unmasked | SymPy simplify | 1.110 [1.105, 1.115] | 18.1% | 45.3% | 65.9 ms |
| SR prior, masked | SimpliPy strict (default) | 0.980 | 30.4% | 0.002% | 187 µs |
| SR prior, masked | SimpliPy permissive | 0.951 | 47.0% | 0.5% | 289 µs |
| SR prior, masked | SymPy simplify | 1.074 | 18.8% | 43.3% | 56.9 ms |
| external set | SimpliPy strict (default) | 0.975 | 21.5% | 0.0% | 67 µs |
| external set | SimpliPy permissive | 0.962 | 33.2% | 0.0% | 99 µs |
| external set | SymPy simplify | 1.009 | 15.2% | 15.2% | 19.9 ms |

Rows made bigger: 1 of the 131,072 SR
rows in `strict`, 844 in `permissive`, and
58,079 for SymPy's `simplify`; on the external set
0, 0 and
91 of 600. A `permissive` answer prices above
its input in `strict`'s measure where `permissive` reads the input differently from `strict`: an
input that divides by an exact zero (`pow(x8 - x8, -2)`), which `strict` reads by its limit and
`permissive` as `nan`, or an exact constant `permissive` keeps where `strict` folds the number
(`8*log(4) + 81.40001106055401` against `92.49036594951315`). In each mode's own measure,
1 and 1 of the
SR rows are made bigger, and 0 and
0 of the external ones. SymPy's medians cover the
rows it finished. Paired wall clock on the same rows: median speedup
208× / 298× /
324× across the corpora (`strict` against SymPy,
over the rows SymPy finished), and the slowest `strict` row took
18.5 / 16.5 /
1.1 ms.

**SymPy's answers in SimpliPy's reading.** On a random sample drawn before the judgment (seed 20261202, the same rows for every arm): 2,048 of the 65,536 rows of the unmasked SR prior, 2,048 of the 65,536 rows of the masked SR prior, all 600 rows of the external set, each rewrite SymPy made (its
censored rows aside) is judged by SimpliPy's rule judge as a whole answer, as SimpliPy's own
answers are held to their modes, here without SimpliPy's steps or its record of the numbers it
computed, which only SimpliPy's answers have: in `strict`, float64's values of the two sides
agree within rounding at every point the judge reads, or the identity holds over the reals and
float64 gives both sides the same kind of value (both finite, the same infinity, or both
undefined; a zero's sign counts where an operation reads it); in `permissive`, the reals' values
agree at float resolution, or `strict` allows the rewrite, or one of permissive's named steps
makes it (they may drop a domain or a sign: `sqrt(x^2)` becomes `x`). This is SimpliPy's reading
in float64 over the reals, not SymPy's own semantics: SymPy reads its symbols as real numbers
too, but makes its own choices where an expression has no value. SymPy's rewrite is judged from
the input as SymPy received it: the benchmark hands SymPy each root `rootn(x, n)` as the power
`x**(1/n)`, which SymPy reads as the principal root (not real for `x < 0` and odd `n`), so in the
451 / 977 /
0 judged rows whose input holds a root of odd
index or of an index that is no integer, the judged input writes every root as that power,
`pow(x, 1/n)`; every other input is judged as it stands. One reading of constants holds for
SymPy's answers and SimpliPy's: a constant of the input takes any value, and a constant of the
answer is fitted to it (SymPy's constants are written back as such); where the judge cannot fit
an answer's constants, it reaches no answer. Every number of an answer is read as the exact
value of its double: a number SymPy or SimpliPy computed (`0.1*3` written as
`0.30000000000000004`) is judged as written, not as the computation it came from.
SimpliPy's own answers are judged the same way, from the input as it stands, as the control.
This reading refuses some of SimpliPy's own answers as well, so the control's counts stand
beside SymPy's. These refusals come from float64's rounding of a regrouped expression or from
the judge's own search: a zero's sign on a region, a divisor float64 rounds to an exact zero
on one side only, an argument rounded onto the edge of a function's domain on one side only
(`acosh` at 1, `asin` at -1), a large argument of a periodic function rounded differently
(`cos` of 10^10), a value that underflows on one side only, a number computed from several
others, and, where the answer holds constants, a constant of the answer the judge's search
sets to another value than the input's. An answer equal to its input token for
token is no rewrite and is not judged ("unchanged"). A rewrite is undecided, not refused, where
its judgment runs past 60 s, reaches no answer, or would refuse it only
because one of the judge's checks could not be finished (SimpliPy's own monitor refuses such a
rewrite as it stands, to be safe; it is not counted as refused here); the second table below
counts the reasons. Censored, unchanged, allowed, refused and undecided answers add up to the
rows; shares are of the answers, censored rows aside. The column
"refused, value changed at a named point" counts the refusals with a point the judge names
where the input evaluates in float64 to a finite value, no operation leaving float64's range,
and SymPy's or SimpliPy's answer there is infinite or undefined, or differs by more than the
judge's agreement of 8 units in the last place at a point where the judge refutes the rewrite
over the reals. Points where the input is undefined (an answer may take any value there),
infinite, or out of float64's range (where the agreement does not apply) are not counted:
57 / 8 /
1 of SymPy's `strict` refusals and
1 / 0 /
1 of SimpliPy's show a change only
there. The other refusals show no change at the judge's points: values apart only where the
reals hold or the judge reaches no answer over the reals (float64's rounding of a rearranged
expression), an infinity's or a zero's sign, or values within that agreement. Before any answer,
a gate runs through the same pipeline: `sqrt(x0^2) -> x0` must be refused in `strict`,
`log(x0^2) -> 2*log(x0)`, `sin(x0) -> x0` and `C*x0 -> x0^2` in both modes, and
`x0 + x0 -> 2*x0` and `C1*x0 + C2*x0 -> C*x0` allowed in both; any other verdict voids the
measurement.

| corpus (info only) | answers by (info only) | reading (info only) | answers (info only) | unchanged (info only) | allowed ↑ | refused ↓ | refused, value changed at a named point¹ ↓ | undecided (info only) | censored, not judged (info only) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| SR prior, unmasked | SymPy | `strict` | 1,821 | 3 (0.2%) | 451 (24.8%) | 351 (19.3%) | 144 (7.9%) | 1,016 (55.8%) | 227 |
| SR prior, unmasked | SymPy | `permissive` | 1,821 | 3 (0.2%) | 1,521 (83.5%) | 164 (9.0%) | 105 (5.8%) | 133 (7.3%) | 227 |
| SR prior, unmasked | SimpliPy strict (default) | `strict` | 2,048 | 6 (0.3%) | 653 (31.9%) | 138 (6.7%) | 40 (2.0%) | 1,251 (61.1%) | 0 |
| SR prior, unmasked | SimpliPy strict (default) | `permissive` | 2,048 | 6 (0.3%) | 1,896 (92.6%) | 35 (1.7%) | 12 (0.6%) | 111 (5.4%) | 0 |
| SR prior, unmasked | SimpliPy permissive | `strict` | 2,048 | 6 (0.3%) | 603 (29.4%) | 244 (11.9%) | 89 (4.3%) | 1,195 (58.3%) | 0 |
| SR prior, unmasked | SimpliPy permissive | `permissive` | 2,048 | 6 (0.3%) | 1,874 (91.5%) | 56 (2.7%) | 44 (2.1%) | 112 (5.5%) | 0 |
| SR prior, masked | SymPy | `strict` | 1,912 | 7 (0.4%) | 166 (8.7%) | 90 (4.7%) | 25 (1.3%) | 1,649 (86.2%) | 136 |
| SR prior, masked | SymPy | `permissive` | 1,912 | 7 (0.4%) | 430 (22.5%) | 17 (0.9%) | 15 (0.8%) | 1,458 (76.3%) | 136 |
| SR prior, masked | SimpliPy strict (default) | `strict` | 2,048 | 434 (21.2%) | 368 (18.0%) | 63 (3.1%) | 8 (0.4%) | 1,183 (57.8%) | 0 |
| SR prior, masked | SimpliPy strict (default) | `permissive` | 2,048 | 434 (21.2%) | 633 (30.9%) | 10 (0.5%) | 1 (0.05%) | 971 (47.4%) | 0 |
| SR prior, masked | SimpliPy permissive | `strict` | 2,048 | 303 (14.8%) | 354 (17.3%) | 87 (4.2%) | 12 (0.6%) | 1,304 (63.7%) | 0 |
| SR prior, masked | SimpliPy permissive | `permissive` | 2,048 | 303 (14.8%) | 635 (31.0%) | 9 (0.4%) | 0 (0.0%) | 1,101 (53.8%) | 0 |
| external set | SymPy | `strict` | 592 | 17 (2.9%) | 346 (58.4%) | 186 (31.4%) | 85 (14.4%) | 43 (7.3%) | 8 |
| external set | SymPy | `permissive` | 592 | 17 (2.9%) | 418 (70.6%) | 157 (26.5%) | 71 (12.0%) | 0 (0.0%) | 8 |
| external set | SimpliPy strict (default) | `strict` | 600 | 121 (20.2%) | 309 (51.5%) | 147 (24.5%) | 52 (8.7%) | 23 (3.8%) | 0 |
| external set | SimpliPy strict (default) | `permissive` | 600 | 121 (20.2%) | 380 (63.3%) | 99 (16.5%) | 34 (5.7%) | 0 (0.0%) | 0 |
| external set | SimpliPy permissive | `strict` | 600 | 106 (17.7%) | 276 (46.0%) | 197 (32.8%) | 108 (18.0%) | 21 (3.5%) | 0 |
| external set | SimpliPy permissive | `permissive` | 600 | 106 (17.7%) | 338 (56.3%) | 156 (26.0%) | 96 (16.0%) | 0 (0.0%) | 0 |

¹ Refusals of a computed number's spelling alone (below) not counted.

Why answers are undecided, by reason (each undecided answer counted once):

| corpus (info only) | answers by (info only) | reading (info only) | undecided (info only) | ran past the time limit (info only) | no values found for the answer's constants (info only) | region check not finished (info only) | other (info only) |
|---|---|---|---:|---:|---:|---:|---:|
| SR prior, unmasked | SymPy | `strict` | 1,016 | 83 | 0 | 931 | 2 |
| SR prior, unmasked | SymPy | `permissive` | 133 | 83 | 0 | 45 | 5 |
| SR prior, unmasked | SimpliPy strict (default) | `strict` | 1,251 | 68 | 0 | 1,180 | 3 |
| SR prior, unmasked | SimpliPy strict (default) | `permissive` | 111 | 68 | 0 | 40 | 3 |
| SR prior, unmasked | SimpliPy permissive | `strict` | 1,195 | 69 | 0 | 1,124 | 2 |
| SR prior, unmasked | SimpliPy permissive | `permissive` | 112 | 69 | 0 | 40 | 3 |
| SR prior, masked | SymPy | `strict` | 1,649 | 310 | 1,124 | 198 | 17 |
| SR prior, masked | SymPy | `permissive` | 1,458 | 310 | 1,122 | 16 | 10 |
| SR prior, masked | SimpliPy strict (default) | `strict` | 1,183 | 297 | 656 | 212 | 18 |
| SR prior, masked | SimpliPy strict (default) | `permissive` | 971 | 297 | 652 | 13 | 9 |
| SR prior, masked | SimpliPy permissive | `strict` | 1,304 | 272 | 814 | 200 | 18 |
| SR prior, masked | SimpliPy permissive | `permissive` | 1,101 | 272 | 808 | 12 | 9 |
| external set | SymPy | `strict` | 43 | 0 | 0 | 43 | 0 |
| external set | SymPy | `permissive` | 0 | 0 | 0 | 0 | 0 |
| external set | SimpliPy strict (default) | `strict` | 23 | 0 | 0 | 23 | 0 |
| external set | SimpliPy strict (default) | `permissive` | 0 | 0 | 0 | 0 | 0 |
| external set | SimpliPy permissive | `strict` | 21 | 0 | 0 | 21 | 0 |
| external set | SimpliPy permissive | `permissive` | 0 | 0 | 0 | 0 | 0 |

"Ran past the time limit": the judgment did not finish in 60 s.
"No values found for the answer's constants": the answer holds constants, and the judge's search
found no values of them at which to check the answer against the input, so it neither confirms
nor refutes the rewrite. "Region check not finished": the judge could not finish deciding
whether the two sides differ on a region of inputs rather than at isolated points (its interval
search reached its depth or work limit). "Other": the judge could not read the rewrite, or
reached no answer for another reason.

Of SymPy's answers `strict` refuses, 75 /
25 / 0
are judged from an input whose roots are written as powers
(40 /
8 /
0 of them in the column
above), and 332 /
72 / 166
spell a number the input does not (109 /
36 / 111
of SimpliPy's `strict` refusals). Each refused answer is judged again with every number it
computed written back as the part of the input made of numbers alone that has the same double
(`0.30000000000000004` as `0.1*3`, a 17-digit literal of the input as written there):
4 / 0 /
44 of SymPy's `strict` refusals and
3 / 0 /
32 of SimpliPy's are then allowed: the
number's spelling alone was refused. Without them, the refusals whose value changes at a named
point are 7.9% /
1.3% /
14.4% of SymPy's answers
and 2.0% /
0.4% /
8.7% of SimpliPy's in
`strict`. Among the rows SymPy made smaller, `strict` refuses
22.5% / 5.3% /
74.7%. Some of SymPy's answers `strict`
refuses whose value changes at a point the judge names, each with the input as judged, that
point and both sides' doubles there, evaluated by SimpliPy's evaluator:

- `2.5990088921741314 * log(0.6187895596058275 * x1 / sin(0.52652051283009779 / x1))` → `-1.2474983624313842 + 2.5990088921741314 * log(x1 * (1/sin(0.5265205128300978 * (1/x1))))` (external set; `permissive` refuses it too): at x1 = 0.011173112300825303 the input is `72.46050970200677` and SymPy's answer `nan` in float64.
- `-x3 + (-x1 + x2) / log(x2) - 1` → `1/log(x2) * (x2 + -1 * x1 + -1 * (1 + x3) * log(x2))` (external set; `permissive` refuses it too): at x1 = 0.0, x2 = 0.0, x3 = -1.0 the input is `0.0` and SymPy's answer `nan` in float64.
- `sinh(acos(x3 / sin(pow(x12 / pow(x6 / x17, -4), -3.8834219296))))` → `sinh(acos(x3 * (1/sin(pow(x12 * pow(x17, -4), -3.8834219296) * abs(pow(x6, -15.5336877184))))))` (unmasked SR prior; `permissive` refuses it too): at x12 = 0.5, x17 = 3.0, x3 = -0.25, x6 = -1.5 the input is `3.0342950143680136` and SymPy's answer `nan` in float64.
- `-x3 + 0.2211178642328785 * (-x1 + x2) / log(x2) - 1` → `1/log(x2) * (0.2211178642328785 * x2 + -0.2211178642328785 * x1 + -1 * (1 + x3) * log(x2))` (external set; `permissive` refuses it too): at x1 = 0.0, x2 = 0.0, x3 = -1.0 the input is `0.0` and SymPy's answer `nan` in float64.
- `x13 + x3 + x16 * x9 / (x3 + (x13 * log(x8) + x1))` → `1/(x1 + x3 + x13 * log(x8)) * (x16 * x9 + (x13 + x3) * (x1 + x3 + x13 * log(x8)))` (masked SR prior; `permissive` refuses it too): at x1 = -0.5, x13 = 3.0, x16 = 0.7853981633974483, x3 = 0.7853981633974483, x8 = 0.0, x9 = 2.718281828459045 the input is `3.7853981633974483` and SymPy's answer `nan` in float64.
- `pow(abs(-(x8 * (sin(x8) * (x8 + x8) + x8))), 1/3) / (atanh(x8) * x8) + x8` → `x8 + 1/x8 * (1/atanh(x8)) * abs(pow(x8, 2/3) * pow(1 + 2 * sin(x8), 1/3))` (unmasked SR prior; its roots as the powers SymPy received; `permissive` refuses it too): at x8 = -0.5 the input is `0.2918599263552103` and SymPy's answer `nan` in float64.

![ECDF, masked corpus](../assets/benchmarks/ecdf_masked_raw.png)

Full panels: [unmasked](../assets/benchmarks/ecdf_unmasked.png) ·
[masked](../assets/benchmarks/ecdf_masked_raw.png) ·
[external](../assets/benchmarks/ecdf_external.png) ·
[search budget](../assets/benchmarks/ecdf_effort_sweep.png)
