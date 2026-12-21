# The Simplification Engine (Formal)

This page is the mathematical specification of the AC simplification core
(`SimpliPyEngine.simplify`): how mined rule sets are *applied* — how they are
*discovered* is described in [Creating rulesets](rules.md). It covers: the term algebra, the
normalization function, the rewrite relation, the reduction ordering, and exactly which
properties hold with which strength.

**Faithfulness convention.** Every claim carries one of five tags, and the tag is part of
the claim:

| Tag (info only) | Meaning (info only) |
|---|---|
| **[THEOREM]** | Proven here from stated premises; the proof is in this page. |
| **[BY CONSTRUCTION]** | Holds because the code checks or computes it on every run (the check is cited); audited at the source level, not mechanized. |
| **[ENFORCED]** | An explicit runtime bound or gate makes violation impossible, without claiming the bound is ever reached. |
| **[EMPIRICAL]** | Measured on named corpora/tests; re-measured by CI or the release gates; not claimed beyond the measured data. |
| **[OPEN]** | Believed plausible, **not proven**; the operational cover for the gap is named. |

Semantic soundness (that a rewrite preserves the denoted function, with which
almost-everywhere licences) is out of scope here; it is governed by the operator
documentation and the per-fold licences cited in `rust/ac/expr/`. This page covers
*structure*: well-definedness, termination, canonicity.

---

## 1. Architecture: a two-layer system

The published system (arXiv:2602.08885, §4.1) was formalized as "a length-reducing
rule-based term rewriting system (TRS) $R$ *paired with* a multiplicity-based cancellation
procedure" — already a two-layer object, with the proof covering $R$ only. The AC core
keeps the two-layer shape and redraws the layers:

1. **The normalization function** $\mathrm{nf}$ (§3) — the canonical constructors. It
   absorbs the old cancellation procedure *and* the arithmetic rule family: like-term and
   like-factor collection, exact rational coefficient/exponent arithmetic, and the licensed
   structural folds. It is a *function*, not a rewrite relation: deterministic by
   construction, with no proof obligation about rule application order.
2. **The rule layer** $R$ (§4) — the mined rules, applied *modulo* the bag structure:
   sub-multiset matching on flattened associative-commutative arguments with the unmatched
   remainder preserved. This is rewriting modulo AC in the sense of Peterson–Stickel
   extension rules; the composite system (rules applied between renormalizations) is a
   *normalized rewriting* system in the sense of Marché (1996).

Both layers fire under one Knuth–Bendix-style orientation: the reduction ordering of §5.

## 2. Terms

The term set $T$ is the canonical expression algebra (`rust/ac/expr/ex.rs`, `Ex`):

$$ t ::= q \mid \pi \mid e \mid +\infty \mid -\infty \mid \mathrm{NaN} \mid \diamond
   \mid x \mid \mathrm{Add}\,M \mid \mathrm{Mul}\,M \mid \mathrm{Pow}(t, t)
   \mid f(t_1, \dots, t_n) $$

where $q$ ranges over exact rationals (`Rat`: $p/q$ with $|p|$ and $q$ of at most 1,100 bits
each, `CAP_BITS`; normalized $q > 0$, $\gcd(|p|, q) = 1$; held as `i128` whenever it fits, never
`i128::MIN`; in both modes -- "the float64 domain" below -- only zero and the
numbers whose numerator and denominator are both at most $2^{1022}$, so that the number and its
reciprocal are normal float64 values and every printed spelling reads back as the same number;
any other literal stays a token leaf as written: `1e400`, the subnormal `5e-324` and `5e307`;
a negative one is that leaf beside the factor $-1$ and stays as written too, so `-1e-400`, which
float64 reads as -0, stays the leaf it is written as, as `1e-400` does), $\diamond$ is the
abstract fitted constant
(`Const`), $x$ over vocabulary leaves, $f$ over operator tokens, and $M$ over multisets of
terms with $|M| \geq 2$.

**Canonical-form invariants** [BY CONSTRUCTION — established by the constructors
`add`/`mul`/`pow`/`fun`, spot-checked by the debug assertions `no_nested_bags` and the
serialization-stability check `stable()` in `ac_simplify_ex`]:

- **I1 (flatness):** no $\mathrm{Add}$ directly inside an $\mathrm{Add}$, no $\mathrm{Mul}$
  directly inside a $\mathrm{Mul}$, and no `max` (`min`) application directly inside a `max`
  (`min`): the lattice heads are bags of two members or more (`lattice`), held as
  $f(M)$ and written as the right-nested chain of their members.
- **I2 (bag order):** $\mathrm{Add}$ members are sorted by their coefficient-stripped
  structural key (constant-like terms last); $\mathrm{Mul}$ members by their
  exponent-stripped base (rational coefficient first); a lattice bag's members by the canonical
  total order, distinct (a `<constant>`-bearing member aside). Stripping makes the order invariant
  under sign and exponent edits, which is what makes the sign orientation of sums
  well-defined (`rust/ac/expr/order.rs`, "STRIPPED comparators").
- **I3 (coefficient normal form):** a $\mathrm{Mul}$ carries one rational factor and an
  $\mathrm{Add}$ one rational term, unless a fold is refused. The literals of a bag, the
  coefficients of one like-term bucket and the exponents of one like-base pool fold to a
  CANONICAL PARTITION (`Rat::partition_with`): sorted ascending, each member folds into the
  lowest kept member it folds with, until no two members fold. A fold refuses beyond the cap,
  and in the float64 domain where the result is not admissible (numerator and denominator at most
  $2^{1022}$, a set closed under negation and reciprocals); an exponent merge also needs its
  branch-cut licence. No two members of a partition fold, so it is the partition of each of its
  subsets and re-reads to itself in any printed order. *Known residuals* [EMPIRICAL]:
  the partition makes each group re-read to itself, not every form around it. Two boundary
  fuzzes with literals at the 128-bit, float64-range and cap boundaries gave canonical-form
  idempotence failures (at effort 0) in every mode. The classes: sums whose sign orientation stays open
  because they hold literals that stay opaque leaves (beyond the cap, or in the float64 domain outside the
  admissible set: `1e400`, subnormals, `1.7976931348623157e308`, and the decimal
  `2.2250738585072014e-308`, whose exact denominator is $10^{324}$) or stand beside a
  $\pm\infty$ factor; a like term whose coefficient is itself a refused two-member partition,
  whose coefficient and key split differently on re-read; and
  odd-function sign extraction. The like-term class is closed: a term's coefficient is every
  literal member of the term, the whole partition, so `add`'s collection, its scaling of a
  factored sum and the primitive-sum content all read one coefficient, and two of a key fold
  over the members they share (`{2e300, 1e300} - {1e300, 1e300} = {1e300, 1e300}`); the product
  decides its placements with the sign on the coefficient slot and writes a negative
  partition's sign on its smallest member (`-1e300*1e300*x1`), which a re-read factors out
  again. A class independent of literal size is
  closed: a product with more than six sign-trade sites kept the placement it entered with, two
  sums that are each
  other's negation stayed apart, and a join whose coefficient became 1 kept its key's signs, so
  a state and the parse of its own print could differ. Each is now decided by the
  orbit (§3), and no strict answer changes on a second call on the 129,490 simplify inputs
  of flash-ansr's training-data generator, srbf's ground truths or its predictions at the
  default effort wherever the call's allowance does not bind. The sign placement keeps the entry
  spelling where an orientation would collide with another factor's base or a negation overflows
  (§3). At a refusal every grouping of a product partitions the same multiset of coefficients,
  because the parse builds the product once from all of its members:
  `(1e200*1e100)*(1e100*x1)` and `1e200*(1e100*(1e100*x1))` reach one canonical form (pinned
  in tests). Uncapped (the default in every mode; L6), the exploration phase can reach states of
  the literal classes above that the chain alone never visits. A capped search, or one a work
  budget stops, can stop between two improvements, which a second call continues.
- **I4 (fold normal form):** the licensed structural folds of §3 have been applied; e.g. no
  $\mathrm{Pow}(t, 1)$, no $\mathrm{rootn}(t, k)$ with $k \leq 0$ or $|k| = 1$, no
  all-literal composite that the constructors fold — and the sign placement between a
  product's coefficient slot and an odd function's literal argument is decided by ONE
  shared pricing orbit on every construction route (the sign-trade owner): $\mu$ picks the cheaper spelling, an exact tie goes
  to the sign key (§3), which leaves a constant's sign on its literal. So $-1 \cdot \sin(2)$ files as $\sin(-2)$ (the product
  node itself dissolves), $-5 \cdot \sin(2)$ as $5 \cdot \sin(-2)$, and
  $-1 \cdot x_0 \cdot \sin(2)$ as $x_0 \cdot \sin(-2)$: a sign costs one bit wherever it sits
  (§5), so the placements tie and the sign key decides.
  **An EVEN index is canonical**: `rootn(t, 2)` and `rootn(t, 4)` are normal forms, not reducible ones --
  `rootn` is the canonical spelling of a principal even root, and the constructors read
  $\mathrm{Pow}(t, 1/k)$ as it, so the two spellings are one state and $\mu$ never chooses
  between them (spelled out, `rootn(t, 2)` would cost 14.585 bits and $\mathrm{Pow}(t, 1/2)$ 12.585).

**Route invariance** [EMPIRICAL — deliberately *not* claimed as a theorem]:
$\mathrm{nf}$ is deterministic *per route*, but a state built incrementally through
the constructors and the same value's parse-route canon are kept equal by shared-owner
design plus a live instrument, not by proof. The instrument: every pass output must
round-trip (serialize → parse → canon) onto the *same state*, debug-asserted on every
`simplify` call and exercised by the full suite and the corpus gates. The one measured
divergence class (the odd-function literal-sign pair: `mul()`-built vs collector-built
spellings of one value) was removed by the shared sign-trade owner; zero
specimens remain. The instrument prints each state as the callers do (with the bare
context), and in a debug build it holds on every state the full test suites reach, in every
mode. The *pricing instrument* prices each mode through that mode's own parse route
[BY CONSTRUCTION — `complexity()` reads the parse and certified canonicalization the mode's
simplify chain starts from], so it prices the state the chain descends from. No proof
that `canon()` is route-invariant is claimed; the assert's failure diagnostics tell a
*value-changing* divergence at entry canon from a μ-equal one.

$T_{\mathrm{can}} \subset T$ denotes the terms satisfying I1–I4. Serialization
(`to_prefix`) and parsing (`from_prefix`) connect $T_{\mathrm{can}}$ to token sequences;
round-trip stability is debug-asserted per pass and covered by the corpus gates
[EMPIRICAL].

## 3. The normalization function

$\mathrm{nf} : T \to T_{\mathrm{can}}$ is defined by structural recursion through the four
canonical constructors (`canon` composes them). Each constructor performs its flattening,
sorting, exact arithmetic, and *licensed* folds — a fold whose soundness needs a
certificate (finiteness, non-vanishing, null infinite set, non-negativity, branch-cut
conditions) fires only when the certificate holds; refusing a fold is always available
and always sound. Each certificate is exactly as sharp as the fold's true disagreement
set: e.g. splitting a reciprocal factor needs only `{A = ±inf}` null — a NaN of `A`
agrees on both spellings, so a fat NaN domain does not refuse it.

**The zero-set certificate reads a zero set on the expression's domain.** A zero is a value,
so only where an expression is defined can it have one; a NaN region holds no zero. The
certificate of a null zero set that the core reads (reading A, the distribution licences,
orientation) applies the identity theorem there. Every operator is real-analytic on an open
domain: the entire ones on R; `log`, an even root and a fractional or symbolic power where
their argument is positive; `asin`, `acos`, `atanh` on (-1, 1); `acosh` above 1; an inverse, a
quotient, a negative power, `abs` and an odd root where their argument is nonzero. Off that
domain an expression is NaN, or its argument sits on the domain's edge. Where each restricted
argument is affine in the variables, or its domain holds over the whole space, the edges are
hyperplanes, a null set, and the domain is a union of convex pieces, one per sign of the
arguments that must be nonzero. The zero set is null when interval evaluation finds in every
piece a cell on which every restricted argument lies in its domain and the expression is
nonzero: an analytic function that vanished on a set of positive measure in a connected piece
would vanish on all of it. So `log(x2) - x2`, `sqrt(x2) - x2`, `log(x3) - log(x2)`,
`asin(x1) - x1` and `sin(x3)/x1 - sqrt(x2)` are null, while `x1 - abs(x1)` (zero on all of
`x1 > 0`) and `asin(sin(x1)) - x1` are not. The certificate fails closed on a piece where it
finds no such cell, on a restricted argument that is not affine, on `tan` (whose poles cut the
line into infinitely many pieces) and on more than three arguments that must be nonzero. The
plain certificate behind the `$`-cancel keeps its strength.

**Where the pieces cannot be listed, the certificate reads one variable at a time.** Fix a
variable $x_k$ and the others $x'$; the *slice* of an expression is $t \mapsto f(x', t)$. If for
almost every $x'$ the slice is real-analytic on an open set $U$ of the line, with countably many
defined points outside $U$, and constant on no interval of $U$, then it vanishes on a countable
set, and by Fubini the zero set is null. The certificate builds that claim bottom-up, as a
*slope* of each subexpression: free of $x_k$, increasing or decreasing on each interval of $U$,
monotone, or merely nonconstant. $x_k$ increases; a summand free of $x_k$ must be finite almost
everywhere, a factor free of it finite and nonzero almost everywhere (a factor of uncertain sign
leaves the direction to $x'$); two summands that increase (or decrease) together do so, as do
two factors of certain sign whose magnitudes do; an analytic function that is constant on no
interval of its domain, whose domain edge is countably many points (`log` at 0, `asin` at ±1,
`tan` at its poles), keeps nonconstancy and, where it is monotone on each interval, the
direction. Any other sum or product of two parts that move is nonconstant where its derivative
in $x_k$ (the textbook rules, exact where every operator is analytic) has a null zero set, read
again, though not through a second derivative. So `log(x1*x2) - x1`, `sqrt(x1 - x2^2) - x3`,
`log(log(x1)) - x2`, `x1 + log(cos(x1))` and `x1 - log(sqrt(x1))` are null, and `x1 - abs(x1)`,
`x2*(x1/x1) - x2` and `x1*|1/x1| + 1` are not. A sum whose terms all share a factor $g$ is $g$
times the sum of its cofactors wherever $g$ is finite, and infinite or NaN where $g$ is not, so its
zero set is null where both are: `-10.7*cos(u) - 8.9*x2*cos(u)` is null wherever `cos(u)` is,
although interval evaluation loses it where `u` moves fast. An entire function's witness cell is
searched in the largest box when its literals put the horizon past it, since one cell anywhere
proves the zero set null. The search reads sixteen small cells first (relative width $2^{-20}$,
four at each of the scales $r$, $r/4$, $r/16$, $r/64$ of its box $(-r, r)^n$, at Halton points),
then bisects the box: a cell either finds is the same proof, and the small cells find the
witnesses of functions whose enclosure over any wider cell holds 0, such as `sin(x2^4)` far out
or a derivative's sum of large cancelling terms, which the bisection's budget does not reach.
It then reads cells near the origin (four at each of the scales $4^2, \dots, 4^{-10}$, relative
widths $2^{-20}$ and $2^{-40}$) and at it (four at each of the scales $2^{-50}, \dots, 2^{-200}$),
where `sin(11343013.5*x1)` or `cos(8e32*x1 - 24.85)` has a witness that no cell of the far box
holds. The domain's search reads the sixteen cells and the near ones inside each of its pieces
before it bisects.
Before it bisects, a search reads the expression as a polynomial with exact rational coefficients
over its atoms (every subtree other than a sum, a product, a negation, a division by a constant
or a natural power, each literal the rational it denotes); where that polynomial is zero
(`0*x13*atanh(x15) + 0*x15`, `log(x1) - log(x1)`, a polynomial identity) no cell can be a
witness, and the search ends without one, as it would after its last cell. So it does where a
NaN ground part sits below operations that all carry NaN through (`x1 + acos(1.5707963267948966)`
is NaN at every point; `pow` is not among them, since `pow(NaN, 0)` is 1 in float64), and, in the
domain's search, where the polynomial vanishes on one piece with each `abs(g)` read by the
piece's sign of g (`x1 + abs(x1)` where x1 < 0). A ground expression is read on one cell, since
every cell reads it alike. These readings serve the certificate the
core reads; the plain one keeps its strength. They fail closed on a sum mixing directions whose
derivative needs a second derivative to read (`x1 + 1/log(x1)`, `log(log(x1)) - x1`), and on two
parts that move whose product has neither a certain sign nor a readable derivative.

**In `strict` the zero-set certificate reads each function on its float64 range.** Two functions of
the vocabulary are exactly constant on a whole tail in float64: `tanh(u)` is ±1 for every
|u| ≥ 19.061547465398498 (the deployed evaluator, the platform's libm; numpy's `tanh` from
18.990341103219276) and
`atan(u)` is ±fl(π/2) for every |u| ≥ 5805358775541310. This was measured on every operator,
with both evaluators, out to the largest float. Every other operator keeps changing on its tails,
or overflows to an infinity or underflows to 0 (`exp`, `sinh`, `cosh`, `pow`), which the overflow
reading covers, or is NaN off its domain. On a tail such a function is not analytic, and a sum
that cancels its limit vanishes on a region: `x2*tanh(x1) - x2` is `+0` wherever x1 ≥ 19.0616, so
its inverse is `+inf` there. In `strict` the certificate therefore splits the space. Off the tails the
expression is the real one, so its zeros there are among the real expression's, which the real
certificate shows null. On a tail it is exactly the expression with that function replaced by
its limit, and the tail adds no zero set when that expression's zero set is null in float64 on
the whole space (a stronger claim, which fails closed). A function whose argument is ground, or
never leaves the middle (`tanh(sin(x1))`), has no tail to read; more than three such functions
fail closed. So `x2*tanh(x1) - x1`, `x2*tanh(x1*x3) - x1`, `sin(tanh(x1^8))` and `atan(x1) - x1`
stay null, while `x2*tanh(x1) - x2`, `tanh(x1 - x3) + 1`, `atan(x1) - fl(π/2)`,
`tanh(tanh(x1)) - tanh(1)` and `1/(1/(tanh(x1) - 1))` are not. The certificates behind the
cancellations, "finite almost everywhere" (`!`) and "finite and nonzero almost everywhere" (`$`),
read an expression the same way: `1/(tanh(x1) - 1)` is not finite on the tail, nor
`tanh(x1) - 1` nonzero, so `(tanh(x1) - 1)/(tanh(x1) - 1)`, NaN there, is not `1` in `strict`.
The merge of `x^y * x^y` into `x^(2y)` needs the levels of `y` off the integers to be null. On a
tail `y` is constant, which is harmless where that constant is an integer (`tanh(x1)` at ±1) and
refused elsewhere (`3*atan(x1)` at ±3·fl(π/2)).
`permissive` reads the real functions, which never reach their limits. Rounding plateaus are not covered by this reading:
`cos` is exactly 1 within 1.05e-8 of every multiple of 2π, `cosh` and `exp` are exactly 1 near 0,
an addend falls off a much larger one (`(x1 + 1) - x1`), and an argument that tends to a plateau
stretches it over a tail (`cos(1/x1)` is exactly 1 for every |x1| ≥ 1e8). Like all rounding, the
certificate reads these as the real functions.

**Lemma L1 (nf is well-defined and terminating)** [BY CONSTRUCTION — audited per call
site]. Every recursive constructor call is on arguments of strictly smaller size, with
exactly three audited exceptions carrying their own strictly decreasing measures:

- *power composition* $(t^{r})^{s} \to t^{r \cdot s}$ recurses on the strict subterm $t$;
- *rootn index normalization* $\mathrm{rootn}(t, -n) \to \mathrm{Pow}(\mathrm{rootn}(t, n), -1)$
  makes one self-call that lands in the non-negative-index branch and cannot re-enter the
  negative branch (a non-negatable index refuses the fold and stays symbolic);
- *the even arm* $g(a) \to g(\bar a)$, for an even $g$ (`abs`, `cos`, `cosh`, and `besselj` of
  an even integer order in its argument) and $\bar a$ the sign-blind representative of $a$,
  re-enters $\mathrm{nf}$ only on a strictly cheaper argument or on one it does not move again
  (`even_move`), so the argument's price $\mu$ falls at every re-entry but the last.

**Determinism** [BY CONSTRUCTION]: $\mathrm{nf}$ makes no random or order-of-arrival
choices; bag merges fold in sorted order (I3).

**What is *not* claimed:** confluence of an underlying rewrite relation. $\mathrm{nf}$ is
canonical *by definition* — the representative of an expression is whatever $\mathrm{nf}$
returns — and the meaningful uniqueness property is invariance: syntactically different
spellings of the same bag reach the same representative. That is gated, not proven:
idempotence and commutative-permutation invariance are pytest properties and corpus gates
(currently 0 violations on the 400-expression canonical corpus and the permutation
property tests; see §7) [EMPIRICAL].

**Convention (infinity-bearing sums are stored flat).** A sum carrying one unabsorbed
infinity is returned as its flat bag without the primitive-sum orientation/content pass. (In
`permissive` such a bag holds its terms with a variable until the pass absorbs them, the
like-term cancellations having run first: a sum holding an infinity, and a product holding one
such sum, is one term to them, so $(x_0 + \infty) - (x_0 + \infty)$ is $0$ and
$(x_0 + \infty)/(x_0 + \infty)$ is $1$.)
This loses nothing, by a two-part argument [BY CONSTRUCTION + EMPIRICAL]: *content*
extraction requires a unanimous coefficient magnitude, and an infinity pins the magnitude
multiset at 1 (it absorbs scalar magnitudes exactly), so a unanimous content $\neq 1$
cannot exist; and the *sign* family is closed without the pass, because $\pm 1$
coefficients distribute totally into the bag (the scaling flips the infinity's sign) and
per-term signs are carried by the serialization sections, so every negation spelling of
the same function lands in the same flat bag. Two conventions coexist knowingly: a finite
mixed-orientation sum files in whichever of its two orientations prices LOWER under
$\mu$ — the $-1$ wrapper (a negation, one bit) appears exactly when the wrapped spelling is the cheaper one.
By design, mirrored subtractions score equal, and a strictly larger expression
never scores the same as a smaller one through a hidden wrapper surcharge.
Infinity-bearing sums never wrap; each family has a single representative, so no
canonicity is at stake.

**Convention (sign placement, three tiers).**
Signs in a product trade legally across ODD carriers — a bare mixed-sign `Add` factor,
$\mathrm{Pow}(S, n)$ for odd integer $n \ge 3$, $\mathrm{rootn}(S, m)$ for odd
$m \ge 3$, and the eight odd functions — because $f(-S) = -f(S)$ is total on those
carriers — and negative odd powers of them, as members of a class that trades its sign as a
whole (the pole convention below). The
sign-placement owner (`ac::expr::sign_place`, shared by `mul()`'s final assembly and
`term_join`'s negative joins so the priced spelling is always the built spelling)
keeps the $\mu$-argmin of every reachable placement, for any number of sites, without
materializing the orbit (`sign_place_groups`): each class flips as a whole and prices as the sum
of its members, a placement's price is the sum of its classes' prices, coupled only by the parity
of the flips (the sign the carrier takes), so the cheapest placement of either sign is each
class's cheaper orientation, with the one class whose switch costs least switched where the
parity differs, and the cheaper of the two is built and priced exactly. A zero check (the pole
convention below) restricts the orientations of the classes it counts, which are decided
together where one check counts several. An orientation in which a flipped factor lands on the
base another factor is collected under (an even root counts as a power of its radicand) is no
candidate. Exact ties go to the sign key (below) and then to the structural order, both
functions of the orbit, never of the entry spelling. The debug build checks the price against
the enumeration of every placement on orbits of up to six classes.

**Convention (opposite classes, one table per product).** A sum $S$ and its negation are one
base up to a sign, and so are $f(S)$ and $f(-S)$ for an odd function $f$ and
$\mathrm{rootn}(S, m)$ and $\mathrm{rootn}(-S, m)$ for odd $m$: each pair $\{B, -B\}$ is one
class (an even function needs none: `fun` files `cos(S)` and `cos(-S)` in one orientation). The
parse builds a product once from all of its members, whatever brackets, `/`, `neg` or the tagged
`<mul>`/`<div>` spell it, so no bracket is decided on its own. A divisor that is itself a product
gives the enclosing product its members' inverses wherever `pow` would distribute the power (one
licence for `pow`, the parse and `canon`); where the certificate refuses, it stays one inverted
product, decided as a whole. `mul()` reads each class as a table of exponent totals per
orientation: the positive integer mass $p$, the negative integer mass $n$ (a fractional exponent
gives its integer part, toward zero, to $p$ or $n$: $S^{5/2} = S^2 S^{1/2}$) and the fixed
factors (fractional remainders, symbolic powers, totals beyond $2^{100}$). All of $p$ may move to
the other orientation, an odd amount with a sign to the bag's host (the coefficient, or a bare
infinity or a bare Const that carries it); the even part of $n$ moves freely, and an odd $n$
moves with its class as a whole under the pole convention below; fractional and symbolic parts
never move.
Every placement, including how a side's mass splits between its integer and its fractional
powers, is priced as the whole product, and the cheapest wins, an exact tie going to the sign
key and then the structurally smaller product, as in `sign_place`. The
classes are decided together while their placements combine to at most 4,096 products (priced
in the order of a lower bound on their prices), else one at a time until none moves. The
decision is a function of the multiset of members, so the product does not depend on how its
factors were bracketed or ordered: `(x1 - x2)*(x2 - x1)` is `-(x1 - x2)^2`,
`(x1 - x2)^2/(x2 - x1)/(x1 - x2)` is `-1`, and `tanh(x1 - x2)*(tanh(x1 - x2)*(-1))` is
`-tanh(x1 - x2)^2`, as written flat. The bare
(certificate-free) context, such as the entry parse, the bare measure or a rule's sides, uses
the same tables and rule and differs only in the collections it may license. A class has one
definition (`class_base`), which the tables, the like terms, the sign trade and the search's shared
factors all read: a sum, or an odd function or odd root (of an odd index of at least 3) of a
negatable argument, a sum or a literal multiple `c u` (a bare `u` is `1 u`, a negation `-1 u`).
So an odd function of a literal multiple is a sign-trade site wherever it stands, alone as in a
product (`sin(-x1)` is `-sin(x1)`, `x2*sin(-x1)` is `-x2*sin(x1)`), and an odd function of a
literal multiple and of its negation are one class: `sin(2*x1)/sin(-2*x1)` and
`sin(x1)/sin(-x1)` are `-1`, `sin(2*x1)*sin(-2*x1)` is `-sin(2*x1)^2`, and an even power of one over a negative literal files
the positive one (`sin(-2*x1)^2` is `sin(2*x1)^2`); `x2*atan(-2*x1)` and `-x2*atan(2*x1)` are
one answer, so their difference is `0`, and `x3*sin(x1) - sin(x1)` is `sin(x1)*(x3 - 1)`. A join whose
coefficient becomes 1 re-places its key's
signs (`term_join`). The decision is two-tier:

1. $\mu$ decides where it can (strict argmin over the materialized orbit);
2. an exact $\mu$ tie goes to the sign key, and a tie in that to the structural order `cmp_ex`.

**Convention (the sign key: fewest signs, then outermost).** A *sign* is a negative number of
the canonical form: a negative coefficient of a product or of a sum's term (a negation is the
coefficient $-1$) or a negative literal argument. A literal exponent is not a sign (a negative one
is a reciprocal, printed as a division), nor is the sign of an infinity, which is its value
($-\infty$ and `log(0)` are one constant, not two placements). A sign inside a *ground* argument of a
function (one without a variable, a pattern variable or $\diamond$) belongs to that constant and
is not counted, so a constant keeps its sign on its literal: `-sin(2)` is `sin(-2)` and
`x1 - sin(2)` is the state `x1 + sin(-2)`. The sign key of a form is the number of its signs,
then the sum of their depths (the root at depth 0). Wherever two spellings cost the same $\mu$ --
a sign-trade site, the product table, a sum's orientation, and the reduction ordering (§5), so
every rule application -- the one with fewer signs wins, then the one whose signs stand
further out, then `cmp_ex`: `sin(-x1)` is `-sin(x1)`, `x1 + sin(-x1)` is `x1 - sin(x1)`, and
`-sin(x1 - x2)` is `sin(x2 - x1)` (one sign, not two). A site standing alone is decided as a
product's one factor, so a class has one orientation wherever it stands: `(x3*(x3 - x1) - x2)^3`
is `-(x2 + x1*x3 - x3^2)^3` alone as beside other factors (`x4*(x3*(x3 - x1) - x2)^3` is
`-x4*(x2 + x1*x3 - x3^2)^3`; two signs either way, the second's further out). A power over a negated site reads its class, $(-F)^s = \bar F^s$ for the flip
$\bar F$ of $F$, so `1/S^3` and `(S^3)^(1/2)` are read over one class whichever orientation `S^3`
stands in. A rule whose two sides differ only in
where the core places a sign has one canonical state on both sides and is refused at load as
subsumed (G2).

The toggle rides the bag's SIGN CARRIER, mirroring the absorption arms: a Const
carrier dominates (the forall-exists refit eats every sign — coefficient and bare
infinities normalize positive, orientations are then free), else a bare-infinity
factor carries the sign itself, else an absorbing sum takes it member-wise, else the
rational coefficient. Sums under the absorption owners (Const-bearing, absorbing-member,
or holding a bare-infinity term) are never trade sites — absorption owns their signs.
Distributing $\mathrm{Pow}(\mathrm{Mul}, n)$ for negative odd $n$, a negative bag coefficient
pre-folds into the first trade site before distribution, so the spellings $(S)^{-n}$ and
$-(-S)^{-n}$ are chosen entry-independently.

**Convention (poles are read by their limits).** Where the two sides of a pole disagree, the
value there is not part of the function (`1/(x1 - 3)` at `x1 = 3`); where they agree, the answer
has that limit. A *class* is the set of factors of a product that are odd in one sum $S$, read
compositionally (`zero_read`): $S$, $-S$ and $cS$ for a constant $c \neq 0$ (sums equal up to a
constant factor and to factors every term shares are one class, keyed by the primitive part, an
odd function of a negated argument read as the negated term), and a sum $T = S^m R$ that holds $S$
as an exact polynomial factor ($S \nmid R$, decided by division over the rationals with every
non-polynomial subterm an indeterminate) where $S$ is linear in one of its variables $v$ with a
literal coefficient, so irreducible: $T$ is odd in $S$ for odd $m$ and even for even $m$, and its
sign beside the zero is read where $R$ with $v$ eliminated by $S = 0$ is a constant
(`class_multiple`: `9 - x1^2` is odd in `x1 - 3` with cofactor `-(x1 + 3)`, `-6` at the zero); the parity of a product is the
product of its factors' parities; an odd function or odd root of an odd argument is odd; an even
function or an even integer power is even; a sum has a parity only if all its terms share it.
A class is written in one orientation with its sign in the coefficient, in every mode, and is a
sign-trade site only as a whole, so a single member never flips: `-1/(x1 - 3)` and `1/(3 - x1)`
are one answer, and `1/((x1 - 3)*(3 - x1))` is `-1/(x1 - 3)^2`. At the zero of $S$ each member's
float value is read from its parts (an exactly cancelling sum evaluates to $+0$); a placement is a
candidate only if the product's value at the zero is its limit, so an even product with an odd
count of members whose zero sign differs is refused and no sign moves through a pole whose two
sides agree. A member defined beside the zero on one side only (a log, an even root, a fractional
or symbolic power of an odd member, or a sum such members dominate there because they are infinite
at the zero and its other terms finite) fixes that side: the class is written in the orientation
positive there, so every base over $S$ is $+0$ at the zero and the float value is that side's
limit (`(3 - x1)^(-1/2)/(x1 - 3)` and `-(3 - x1)^(-1/2)/(3 - x1)` are `-1/(3 - x1)^(3/2)`,
`-inf` at `x1 = 3` like the limit from `x1 < 3`, where the first input gives `+inf`). Members defined on opposite sides leave no domain and fix nothing, and a product that is
NaN at the zero in every orientation (an infinity times a zero, `log(x1 - 3)*(3 - x1)`) keeps no
value there. The sign trade, the product table's placements and the sum's like terms ask one
predicate (`zero_limit`); where a member's value at the zero is not read, the product keeps no
value there and the class takes its cheapest orientation. A lossy context keeps no value at a
point. A sign never moves where the class's zero set may hold a region (`zero_set_null`, decided
once per base and call). Like terms collect up to sign (`add()`
keys a term by its classes in one orientation), and a pattern variable that occurs twice binds a
class up to sign (in every mode for `_`, `!` and `$`, where they bind a class; for `?` only where
it binds any subtree, in `permissive`), the matcher retrying in one orientation only after a
binding was refused by its own negation; the search's FACTOR move (§4) takes a factor shared up
to sign the same way. So `x1/(x2 - x3) + x4/(x3 - x2)` is `(x1 - x4)/(x2 - x3)` and
`x1 + sin(x3 - x2) - sin(x3 - x2)` is `x1`. Residuals [EMPIRICAL]: where a member's value at the
zero is not read, the class's cheapest orientation can leave that value off the limit (a polynomial
multiple whose cofactor has no constant sign at the zero: `1/((x2^2 - x3^2)*(x2 - x3))` is `+inf`
at `x2 = x3 = -1` where its limit is `-inf`); a sum one of whose terms is defined on one side of
its zero only is a class like any other, so its pole is not read as one-sided
(`-2/(sqrt(x1) - x1)` is `2/(x1 - rootn(x1, 2))`, `+inf` at `x1 = 0`, where the limit from `x1 > 0` is
`-inf`); FACTOR asks its content to be infinite only on a null set, as the law
fails only where the content is infinite, so a content with no value on a region factors in `strict`
too: `log(3 - x3)/(x3 - 3) + log(3 - x3)` is `log(3 - x3)*(1/(x3 - 3) + 1)` in both modes, `-inf`
at `x3 = 3` as float64 gives the input there; one class split across the
terms of a sum with a dominant even term can give NaN at its zero where the limit is infinite, as
the input does at other such points (`x5/abs(x3 - x2) - 2*x1/tan(x2 - x3)` at `x2 = x3`, limit
`+inf` where `x5 > 2 abs(x1)`: the answer is NaN for `x1 < 0`, the input for `x1 > 0`; the sign of
the odd term's infinity follows `x1`, so no orientation is right at every such point);
where two singularities meet, the float value can differ from the joint limit (most such points
have none); a polynomial multiple of a sum linear in none of its variables is not read, and a sum that
vanishes at a class's zero only through a term that vanishes faster there
(`(3 - x1) + x2*exp(-1/(x1 - 3)^2)`) is a class of its own, so its sign can move alone. An odd
root keeps the sign of zero like every odd function (IEEE-754 `rootn(-0, n) = -0` for odd `n`), so
it reads at the zero as its radicand does.

A zero that holds everywhere (`x2 - x2`) has no limit to read. In `strict`, whose
evaluator is float64, it is IEEE-754's signed zero: where a product holding an exact zero is
inverted, the inverse distributes over its members, the zero giving `+inf` (it is `+0`) and each
other member its own power, so the answer keeps the sign the members give the zero:
`1/(x1*(x2 - x2))` is `inf/x1`, `1/(-(x1 - x1))` is `-inf` and `x1/(0/x2)` is `inf*x1*x2`.
In `strict` a written product or negation of numbers that is
zero is float64's signed zero, `-0.0` where its sign is negative (`-1*0`, `0*(-2)` and the
infix `-(0)` and `-0` are `-0.0`, as `['neg', '0']` is; the token `-0` is the integer 0, an
integer having one zero, and renders in infix as `0`), which an odd function keeps:
`1/tan(-(x1 - x1))` is `-inf` there. float64 subtracts by adding the negation, so a written zero
subtrahend is the zero of the other sign: `-0.0 - 0` is `-0.0` and `1/(0*(-2) - 0)` is `-inf`
in `strict`, as float64 gives it (`-0.0 + 0` is `+0`, and `x - 0` is `x`). A product of a zero
keeps its sign in `strict` wherever a later step can read it (`mul.zero`): a factor whose sign may
vary stays beside the zero, and the zero is `+0` or `-0` (the written negative zero) by the sign
of the other members, the reciprocal of `-inf` being `-0` too. A head that keeps a zero, its
sign and NaN (an odd function with $f(\pm 0) = \pm 0$, `floor`, `ceil`, an odd root, `sqrt`) is
the product itself. So the sign reaches an inverse taken later, through such a head, an odd power
or a sum: `1/sin(0*x1)` is `inf/x1`, `1/(0*x1 + 0*x2)` keeps its sum (`-inf` where
`x1, x2 < 0`, as float64 gives it) and `1/(x1/(-inf))` is `(-inf)/x1`. Where nothing reads the
sign the product drops the factors that only gave it its sign: the answer itself (`0*x1` and
`0*x1 + 0*x2` are `0`), a sum whose other terms are not -0 on a region (`x2 + 0*x1` is `x2`, as for
the `+0` term below), a head with $f(-0) = f(+0)$ (`exp(0*x1)` is `1`) and a power that makes every
zero `+0` (`(0*x1)^(3/2)` is `0`). `permissive` reads one zero.

**In `strict` the sign of an isolated zero of a sum is no value the answer keeps, nor the sign of
the infinity a pole makes of it** (`class.pole_orientation`). An exactly cancelling sum is `+0` in
either orientation, so float64 gives a pole at its zero the infinity of the sign written
(`-1/(x1 - 3)` is `-inf` at `x1 = 3`, `1/(3 - x1)` is `+inf`). Where the zero is an isolated
point, that sign is the sign of a zero at a point, which the answer does not keep (below); the
pole is read by its limit (the convention above): a two-signed pole's orientation is the
product's choice in both modes (`-1/(x1 - 3)` and `1/(3 - x1)` are one answer, and
`1/(x1 - 3) + 1/(3 - x1)` is 0), and a one-signed pole keeps its limit (`1/((x1 - 3)*(3 - x1))` is
`-1/(x1 - 3)^2`, `-inf` at `x1 = 3`, where float64 gives the input `+inf`). A sum whose zero may
hold a region keeps its zero's sign under its readers (below).

**A sum that vanishes on a region keeps its zero's sign where it is inverted, in `strict`.** float64
adds to `+0` wherever a sum cancels, however the sum is written: `abs(x1) - x1` and `x1 - abs(x1)` are
both `+0` for every x1 > 0, and the negation `-(abs(x1) - x1)` is `-0` there. The canonical form holds
a sum and its negation as one sum in one orientation, so it read `1/-(abs(x1) - x1)` as
`1/(x1 - abs(x1))`: `+inf` there, where float64 gives `-inf`. Where a sum's zero set is null, the sign
of its zero is no value the answer keeps, at a pole either (above). Where it may hold a
region, because the zero-set certificate cannot show it null, and the sum is inverted, `strict` keeps
the sign with the inverse instead of in the sum: `1/-(abs(x1) - x1)` is `-1/(abs(x1) - x1)`. The same
holds through an odd power, an odd function or an odd root of such a sum (`1/-(S^3)`,
`1/sin(-S)`, `1/rootn(-S, 3)`), and in a product holding one, whose inverse then distributes over
its members (`1/(x2*-(abs(x1) - x1))` is `-1/x2/(abs(x1) - x1)`). Under an inverse the search does
not factor out of such a sum a content that is not certainly positive. A ground sum, and a sum
holding a `<constant>` or an infinity, are read as before. `permissive` reads a value up to the
sign of a zero.

The rule acts where an inverse meets the sum, and a sum turned around before that would lose its
zero's sign: `1/(-x1 - abs(x1))` is `+inf` for every x1 < 0, where the sum is `+0`, and
`-1/(x1 + abs(x1))` is `-inf` there. So in `strict` a sum the zero-set test cannot clear holds its sign
wherever the expression around it reads the sign of its zero: its sign does not leave it
(`-a - b` is not `-(a + b)`), no sign trades into it (`2(-a - b)` is not `-2(a + b)`, nor is
`sin(-a - b)` `-sin(a + b)`), and inside a sum no negative coefficient spreads over it
(`c - 2(a + b)` keeps its product). Around the sum the sign is read as a zero product's is
(above): an inverse, an odd negative power, `atan2` and any head not known to be blind read it; a
product, an odd power, `sqrt`, an odd function, an odd root, `besselj` of an odd order, `floor`
and `ceil` carry it up to what reads it;
a sum carries it only where its other terms may all be -0 on a region; and the answer itself, an
even power and a head blind to it (`exp`, `cos`, `cosh`, `abs`, `log`, `acos`, `acosh`, `erfc`)
do not read it. Where nothing reads it, or the certificate shows its zero set null, the sum takes
the orientation the constructors give any sum: `-ceil(x1) - ceil(x2)` is the state
`-(ceil(x1) + ceil(x2))` (prefix `neg + ceil x1 ceil x2`, printed `-ceil(x1) - ceil(x2)`) as an
answer and under `exp`, and `1/(-ceil(x1) - ceil(x2))` stays as written. A construction does
not see what is around it, so it holds every sum whose form does not show its zero set null (a
polynomial, or a sum with a variable that one term alone holds, as a function of that variable
with null level sets and no `tanh` or `atan`, which float64 holds constant on a tail, beside
factors whose zero sets are null: for almost every value of the other variables such a sum
vanishes on a null set of that one), and the walk that lands each state at its root gives every
held sum its orientation where nothing reads its zero or the certificate clears it. A held sum's
negation is written as the negation it is (`-(a - b)`, not `b - a`), so an answer reads back to
its state. `permissive` reads a value up to the sign of a zero.

**A sum keeps a `+0` term where its other terms may all be -0 on a region, in `strict`.** float64's
sum of zeros is -0 only where every term is -0 (`-0 + 0` is `+0`, and a cancellation is `+0`), and
some terms are -0 on a whole region: `ceil(x1)` on (-1, 0), `-floor(x1)` on [0, 1),
`min(x1, -0.0)` on x1 ≥ 0, `mod(floor(x1), -1)` everywhere, `x2*ceil(x1)` wherever x2 > 0 there,
and scipy's `besseli(3, x1)` where it underflows at x1 < 0, `bessely(100, x1)` on stretches of
7.2e8 ≤ x1 ≤ 2^51. A zero term (literals that sum to zero) and two like terms of opposite signs make a sum `+0`
wherever its other terms vanish, so the constructor drops the zero term, or collects the pair,
only where one remaining term is shown not to be -0 on a region: its zero set is null (the region
test), or its sign at zero is `+0` (a step, lattice, `mod`, `atan2`, root, power or odd function
read through to its argument, a product through its one member that may vanish where every other
member is positive). Elsewhere the sum keeps a `+0` term: `ceil(x1) + 0` and
`2*ceil(x1) - ceil(x1)` are `ceil(x1) + 0`, and their inverses `+inf` on (-1, 0) as float64
gives them. Such a sum has no other orientation (`-(t + 0)` is no sum of the negated terms).
Terms of one class written in its two orientations stay apart where their key may vanish on a
region, since both orientations of a sum that cancels there are `+0`. `x1 + 0` is `x1`, -0 at the
one point `x1 = -0`, a null set.

**Convention (factored vs. flat scaling, finite and infinite alike).** The constructors
extract a sum's content only in the unanimity case (it must never lengthen a term), so with
the search off (`effort=0`) a factored spelling like `2*(5/2 - x1)` and its distributed equal
`5 - 2*x1` are *both* stable representatives. The search (§4) joins such a pair where
distributing is strictly cheaper: at the default effort both are `5 - 2*x1`, in every mode. It
does not factor a numeric content out of a sum (FACTOR takes shared bases, not a shared
coefficient), so `2*x1 + 6` stays as written although `2*(x1 + 3)` prices lower, and both remain
stable representatives. This is a knowing restriction on cross-spelling convergence of
*scaled* families, identical for finite and infinity-bearing sums — not an infinity-specific
defect.

## 4. The rule layer

A **rule** is a pair $(\ell, \rho)$ of canonical patterns — terms over $T$ extended with
sorted wildcard leaves (sorts `_`, `!`, `$`, `?` bind under certificate side conditions;
see the matcher). Rules come from a mined asset in raw prefix form and pass through
**translation** (`AcRules::translate`), which parses both sides with the *same* boundary
converter as subjects, canonicalizes them with a bare (certificate-free) context in the
reading of the mode whose file it is, and applies eight load-time gates, G1–G8. They are the
policies the specification names for the load and well-formedness, never truth: a
hand-written false rule such as `sin(x0) -> x0` loads, and `simplipy.verify.licensed` and
`verify_ruleset` read these same gates (`load_policy_refusal`):

| Gate (info only) | Drops / normalizes (info only) | Why (info only) |
|---|---|---|
| G1 | unparseable sides | fail closed |
| G2 | $\mathrm{nf}(\ell) = \mathrm{nf}(\rho)$ (arithmetic-subsumed) | the engine's own arithmetic already performs the rewrite |
| G3 | rules whose canonical RHS holds more $\diamond$ than their canonical LHS | masking is representation, not simplification |
| G4 | non-composite LHS | catch-alls below the arithmetic waterline |
| G5 | an RHS without a variable that is not a single leaf (`asin(1) -> acos(0)`) | a composite ground right side only obscures its input, and one with a $\diamond$ can absorb almost anything (`cosh(asin(C)) -> log(C)`); the mint's candidate library refuses it by the same predicate |
| G6 | RHS wildcards not bound by the **canonical** LHS | an unbound wildcard would panic substitution at rewrite time; canon can erase LHS wildcards, so the raw check is insufficient |
| G7 | $\mu(\mathrm{nf}(\rho)) > \mu(\mathrm{nf}(\ell))$ (uphill patterns) | no loaded rule climbs; sides of one price load, and the `oriented` gate decides each application under the full ordering (§5) |
| G8 | one FACTOR move of the search turns $\mathrm{nf}(\ell)$ into $\mathrm{nf}(\rho)$, under the search's licence at every binding the wildcard sorts admit | the search owns the distributive law (below); a rule stating it would take the first factoring that lowers its own node. A law the constructors own, such as the collection of powers of e ($e^a e^b = e^{a+b}$), needs no gate of its own: a rule stating it, in either direction, has $\mathrm{nf}(\ell) = \mathrm{nf}(\rho)$ and G2 refuses it |

Both directions of a rewrite whose sides cost the same may load: $<_o$ is strict and total, so on any instance at most one of
them descends it, and the `oriented` gate fires only that one; neither undoes the other, and no
separate check for the inverse of an earlier rule is needed. Each admitted rule $\ell \to \rho$ whose negated LHS absorbs the sign
also loads its orientation twin $-\ell \to -\rho$, through the same gates. Before translation,
the licence registry refuses a rule that changes a defined extended-real value at a pole.
Every drop is counted by reason (`ac_rules_drop_census`). On the published `acj-4-llm_0.16`
[EMPIRICAL — re-verified on every load, since translation runs the gates each time]:

| mode's file (info only) | rows reaching translation (info only) | G2 drops → 0 | G4 drops → 0 | G7 drops → 0 | G8 drops → 0 | twins (info only) | served (info only) |
|---|---|---|---|---|---|---|---|
| `strict` | 3,963 | 0 | 0 | 0 | 0 | 86 | 4,049 |
| `permissive` | 4,635 | 0 | 0 | 0 | 0 | 117 | 4,752 |

No row is dropped by any gate (the drop census is empty in both modes), and the registry refuses
none. A twin is a row's orientation twin: 84 strict rows load one or two (82 one, 2 two), and
117 permissive rows one each.

**Float64 agreement.** Two float64 values *agree* when both are undefined (NaN), both are
the same infinity, or both are finite and at most 8 units in the last place apart (the two
zeros count as one value here), and, at a range event (an operation that overflows or
underflows), when one of them is the true value. The 8 units are a chosen tolerance, not a
theorem. `strict` does not promise float64 agreement at every point: it holds a rule where
float64's two sides agree, or where the rule is true in the reals and, at every point the judge
reads where the reals give both sides a value, float64's two sides are both finite (elsewhere
float64 agreement decides). The difference there is rounding, which cancellation can magnify
past any number of units in the last place: `strict` answers
`x10^2/((x17 + x17)*x10 + (x3 - x17 - x6)*x10)` with `x10/(x17 + x3 - x6)`, and at
(x10, x17, x3, x6) = (1.7, 1.7, 1.7, 3.4000000000000004) float64 gives the input
-3253850730775183.0 and the answer -3828059683264921.5, the true value. The judge refuses that
rewrite as a rule: it does not yet read an arithmetic step's exceptional points (below), and at
x6 = 3.3999999999999995 float64 rounds the input's divisor to 0, a rounding pole, where the
input is +inf and the answer 3828059683264921.5.

**The host's libm.** float64's value of an elementary function is the libm's of the host that
evaluates it, so `strict`'s rules are certified against float64 as the libm of the mining host
computes it. Each rule file's provenance sidecar records that host and its libm (`host`,
`environment.libc`, `environment.libm_fingerprint`; for both files of `acj-4-llm_0.16`: solomon,
glibc 2.39). A host whose libm rounds a function differently can disagree with a rule at isolated
points: glibc 2.43 gives `acosh(cosh(1.0))` = 0.9999999999999999, so float64's
`floor(acosh(cosh(1)))` is 0 there, while the rule `floor(acosh(cosh(x))) -> floor(abs(x))` gives 1.
`verify-mine` on such a host refuses those rules: on glibc 2.43 it refuses 3 of `acj-4-llm_0.16`'s
3,963 strict rules, `floor(acosh(cosh(x))) -> floor(abs(x))`, `1/cos(atan(x)) -> cosh(asinh(x))` and
`max(x, acosh(x)) -> cosh(acosh(x))`. On glibc 2.39, the libm the sidecars record, both files pass
every gate. Run `verify-mine` on a host with the recorded fingerprint. Loading a strict rule
file whose sidecar records another fingerprint than the host's warns (a `RuntimeWarning`, once
per process and file; the engine loads), and `verify-mine` prints both fingerprints and whether
they match before its gate lines.

**How a rule is mined, per mode.** Each mode $m$'s file is mined in $m$. For a source $s$
(the canonical projection of its class in $m$'s reading) the mark is $m$'s own answer
$\mathrm{simplify}_m(s)$ under the rules of the shorter lengths, and a candidate $t$ is
*accepted* iff it passes, in order: the licences (no `<constant>` introduced into a
determined source, no special constant absorbed, $\mathrm{nf}_m(t) <_o$ the mark in $m$'s
serve ordering, no instance of an engine-owned law — G8's predicate — and no defined
extended-real value changed at a pole), the numeric agreement on the mine's matrix (in `strict`
one row agreement, `battery::strict_row_agrees`, at every row it reads: float64 agreement, or both finite
within the mine's tolerances where the reals give both sides a value, the true value at a row
where an operation overflowed; at the special points and the Dirac witnesses strict's two
readings, the judge deciding what lies between; and strict's reading of a zero's sign at the
deployed bar's probes, below; in `permissive` a near miss re-judged at high precision), and
the same agreement on an independent confirm matrix. The scan visits candidates in a fixed
order (μ tiers ascending, library order inside a tier) with per-source seeds that depend
only on the source's global index, so it is a deterministic function $\mathrm{pick}(s, E)$
of the source and a set $E$ of excluded canonical classes, returning the first accepted
candidate whose class is not in $E$. A candidate's class is the mode's canonical key of its
reading, each maximal ground part written as the engine's own ground-value reading of it
(`min(log(1), x0)` and `min(sin(0), x0)` are one class, `min(0, x0)`); the library holds one
candidate per class, written as that reading.

**A zero's sign in `strict`** [BY CONSTRUCTION — one definition, `battery::zero_sign_event`].
At a point where no operation of either side overflows or underflows, float64 gives a rule an
*event* where its two sides are zeros of opposite sign, or finite values that fail float64 agreement where
exactly one side's value *turns on a zero's sign*: it changes when every $-0$ that a divisor,
`inv`, `pow`, `rootn` or `atan2` receives is read as $+0$, the reals' one zero. An event is
*isolated* where, along some data variable or left-side constant, the neighbouring doubles on
both sides show no such event; a slot that matches any subexpression guards no point. A rule
holds in `strict` only if every event the judge reads is isolated: at every point of its f64 lane,
and at the deployed bar's probes for every rule, each slot over its sort's values with $-0$
among them. The strict mint applies the same bar to every pick. A zero's sign is `strict`'s alone:
`permissive` includes `strict` with the two zeros one value, evidence included.

**Division by an exact zero in the float64 `permissive` includes** [BY CONSTRUCTION —
one definition, `table::pole_operand` and `battery::division_refuses`]. `permissive` includes
float64 as it reads numbers: with one zero, and with a division by an exact zero (a divisor, `inv`,
the base of `pow` or `rootn` at a negative exponent, read as a pole) as no value, as in its own
values. Where float64's two sides agree at a point through such a division and, so
read, the left side has a value the right side does not agree with, the inclusion refuses the
rule (`division_refused`); a zero float64 reaches by underflow is no exact zero, so at a point where
either side over- or underflows the range standard reads it, as everywhere; a rule `strict` holds and `permissive`'s own criterion refuses is then
tier `strict`: `strict` serves it and `permissive` does not inherit it. The judge reads it at every
point of its f64 lane and at the bar's probes and magnitude ladder, the permissive mint's float64
route at the same probes. `-0.1*log(x0) -> log(rootn(x0, -10))` (+inf against no value at
x0 = 0), `exp(-inf*x0) -> 0^x0` (x0 < 0) are tier `strict`; `1/(0*x0) -> inf/x0` stays `core`
(only its left side divides: it has no value so read, and `permissive`'s own criterion holds it as
an extension). Composed with `permissive`'s own extension `0^(1/x0) -> 0`, the inherited
`exp(-inf/x0) -> 0^(1/x0)` gave `0` where the true value is +inf (x0 < 0). The dominance
check (`assert_permissive_dominates`) exempts a row where `strict`'s answer rests on a step
of tier `strict`.

**A pole's sign in `strict`** [BY CONSTRUCTION — one definition, `battery::pole_sign_event`]. At a
point where no operation of either side overflows or underflows, float64's two sides differ only
by a *pole's sign* where they fail float64 agreement and agree once the zeros one side's operations read as
poles (a divisor, `inv`'s operand, the base of `pow` or `rootn` at a negative exponent) are read
with the other sign: `-1/(x - 3)` and `1/(3 - x)` are $-\infty$ and $+\infty$ at $x = 3$. Where
the pole is isolated -- along some data variable or left-side constant, at the neighbouring
doubles on both sides no operation reads a zero as a pole, or one overflows or underflows -- the
two sides agree there, in float64 agreement and wherever the reals give a side no value alike: `strict` does not
promise the sign of an infinity at an isolated pole. On a region it is a zero's sign on a region
and stays refused (`1/(0 \cdot x) \to -\infty/x`), as does a pole whose zero holds on a region
though the infinities part at isolated points only ($\lceil x_0\rceil^{x_1}\lceil x_0\rceil^{x_1}
\to \lceil x_0\rceil^{2x_1}$ at $x_1 = -1/2$), and a change of kind at a pole (an infinity against
a finite value) is no such event. The judge's f64 lane and the deployed bar read it at every point where
the sides differ; the mint's rows do not, a pre-filter that refuses more than the judge.

**Where the reals give the left side no value, its limit decides in `strict`** [BY CONSTRUCTION —
one definition, `_contract.limit_point`]. For a rule with no `_` or `!` slot, at a double where the
reals give the left side $L$ no value (a pole, $0/0$, any undefined operation) and its neighbouring
doubles along some data variable do (the exact double), and at the other doubles of a run around
such a point (below), float64's value of the right side $R$ is read against $L$'s real limit,
along each data variable that leaves the set where $L$ has no value, the others fixed, one-sided at
a boundary. At the exact double, the first case that applies decides: float64 gives $L$ NaN, and
$R$ may take any value; the limit is an infinity of one sign, and $R$ is an infinity (its sign
open) or agrees with $L$; the limit is finite, and $R$ agrees with $L$ or with the limit, or is NaN
where $L$ is an infinity; there is none (a two-signed pole, sides that differ), and $R$ may take
any value. At the run's other doubles, where the reals give $L$ a value: float64 gives $L$ NaN, and
$R$ may take any value; otherwise $R$ agrees with $L$ (an infinity's sign open) or with the reals'
value of $L$ there, or is NaN where $L$ is an infinity beside a finite limit. Agreement is float64 agreement
without its range clause; a point whose case the judge cannot certify fails closed ($R$ agrees with
$L$); float64 agreement alone keeps this latitude at the exact double only. The
judge reads the limit at offsets of $10^{-8}$ to $10^{-40}$ times a scale (the run's width, or the
double's magnitude times $10^{-12}$), at 120 digits, the last three deciding: growing $10^4$-fold
at each step with one sign, an infinity; settling, each step at least ten times smaller than
the one before, a value; sides that differ, none; anything else, uncertified (a slow divergence,
$\log x$ at 0, among them). A verdict that rests on this reading is evidence, not a proof. So $1/(x - 3) + 1/(3 - x) \to 0$ ($+\infty$ against 0 at 3, the limit 0),
$x/x \to 1$, $1/\sin(x + 2\pi) \to 1/\sin x$ (no limit at 0) and $1/(\sin x - 1) \to -(1 + \sin
x)/\cos^2 x$ (the reals' $-5.3 \cdot 10^{32}$ beside float64's $+\infty$ near $\pi/2$) hold in
`strict`, while $1/(x - 3)^2 \to 0$, $\exp((x - 1)/x^2) \to \exp(1/x - 1/x^2)$ (0 against NaN at
$+0$, the limit 0), $\operatorname{atan}(-1/(x - 3)^2) \to \operatorname{atan}(1/((x - 3)(3 - x)))$
($-\pi/2$ against $\pi/2$ at 3) and $1/\sin(x + 2\pi)^2 \to 1/\sin(x + 4\pi)^2$ ($1.7 \cdot 10^{31}$
against $4.2 \cdot 10^{30}$ at 0, the limit $+\infty$) do not. The judge's f64 lane reads it for a
rule; a whole answer the monitor reads is no step's input, and there it is not read; the
deployed bar reads a two-signed pole per operation, a pre-filter the judge decides after. The reals
decide that a side has no value at a double only at the digits its operands demand ($\sin(x +
2\pi)$ at $x = 10^{-300}$ reads zero at 50 digits and $10^{-300}$ at 380).

**A run of doubles around a zero of the reals is its point** [BY CONSTRUCTION — one definition,
`_contract.zero_run`]. Where float64 rounds a part to an exact zero on a run of consecutive doubles
(float64's $\sin x$ is exactly $-1$ on about $10^8$ doubles around $-\pi/2$), the run counts as one
point if the reals have an isolated zero of the part in it: an infinity's sign and a zero's
sign are open on the whole run, and the limit's reading above says what else it promises; a run where the reals have no zero is a region
(float64's $\tanh x$ is exactly 1 past 19.06, where $\tanh x - 1 < 0$). The judge walks the run
along a data variable, doubling the step and halving it back, to the first doubles where
float64's part is not zero (a run of any width: float64's $\sin(10^{-10}x) - 10^{-10}x$ is
exactly 0 for $|x|$ up to 214), widens it by four times its length in value on each side to
$[a, b]$ (float64's run sits around the reals' zero up to its own rounding
of the part), and the reals decide, for a part with no jump ($\lfloor\cdot\rfloor$,
$\lceil\cdot\rceil$, mod, atan2 place none): the part's real values at $a$ and $b$ of opposite sign place
a zero of odd order by continuity; otherwise
the part's least $|$value$|$ over $[a, b]$, by golden-section search at 50 and 100 digits, falling
by 20 orders or more places a zero of even order, and holding within three orders places none.
A run that reaches an infinity, or one the reals leave undecided, is no point: the reading stands as
without the run. So $1/(-\sin x - 1) \to -1/(\sin x + 1)$ and $1/(-\cos x - 1) \to -1/(\cos x +
1)$ hold in `strict` (an infinity's sign at a one-signed pole), while $1/(\tanh x - 1) \to -1/(1 -
\tanh x)$ and $0 \cdot \operatorname{asin} x \to 0 \cdot \operatorname{acos} x$ do not. The judge's
f64 lane reads it; the deployed bar and the mint's rows read a point by its neighbouring doubles
alone, a pre-filter that refuses more than the judge.

**Arithmetic may move float64's exceptional points in `strict`** [OPEN — the
judge and the monitor do not yet read it; both refuse at these points, which is stricter, never
wider]. An *arithmetic step* is a step true in the reals whose two sides differ only by the laws of
arithmetic and of exponents applied to sums, differences, products, quotients, negations,
reciprocals, absolute values, and powers and roots with numeric exponents (association and order,
distribution and factoring, collecting like terms and powers, the power or root of a product or
quotient, clearing or placing divisors); every other operation is applied on both sides to
arguments equal in the reals. Who takes it does not matter: an engine law, a search move or a mined
rule. A power with a symbolic exponent is an exponential, not arithmetic. An arithmetic step keeps
`strict`'s float64 promise everywhere except at its *exceptional points*, which may fill regions
near the range's edges:

- (E1) a *range point*: an operation of either side gives an infinite result from finite operands
  (overflow) or a zero from nonzero operands (underflow), with every value computed from such a
  result (an infinity, a zero, a NaN such as $0 \cdot \infty$ or $\infty - \infty$). A value the
  step is given (a slot, a variable, a fitted constant) that is infinite, zero or NaN is no range
  point. `x1 + 1e308 + 1e308` is `inf`: collecting the two numbers overflows, where float64 in the
  written order gives 1e308 at x1 = -1e308.
- (E2) a *rounding pole*: a double at which float64 evaluates a divisor of either side (the second
  argument of `/`, the argument of `inv`, the base of a power or root with a negative exponent) to
  $\pm 0$ while the reals give that divisor a nonzero value there (the run around a real zero of the
  divisor, above, less that zero's own double).

At an exceptional point `strict` promises nothing about float64's value (an infinity, a NaN, a
zero's sign included); the step stays true in the reals. Where the reals give a side no value at a
double, the limit's reading above still decides, so an arithmetic step keeps a one-signed pole's
infinity; a pole moved across a domain edge is no rounding pole either, and stays refused (pred
110340 divides by $\sqrt{D}$ where float64 rounds $D$ to 0 and the reals give it
$-2.3 \cdot 10^{-16}$, so the divisor has no real value, and the input's limit, $-\infty$, decides).
Any regrouping of a product moves where float64 leaves its range
($10^{200}\cdot(10^{200}\cdot 10^{-200})$ is $10^{200}$, $(10^{200}\cdot 10^{200})\cdot 10^{-200}$ is
$+\infty$), and any rearrangement of a sum moves where cancellation makes an exact zero: a promise
against it would forbid the algebra itself, as the rounding of a step's input, magnified around
it, is no step's promise either. So $(0.25 x_0)^4 \to x_0^4/256$ holds ($+\infty$ against
$1.63 \cdot 10^{308}$ at $x_0 = 4.52 \cdot 10^{77}$, on a band of $|x_0|$ in $(1.16 \cdot 10^{77},
4.6 \cdot 10^{77})$), as do $(x_0 x_1)^3 \to x_0^3 x_1^3$ (NaN against $10^{-150}$ at $(10^{-200},
10^{150})$) and $(x_0 x_1)^{-3} \to x_0^{-3} x_1^{-3}$, while a step that is not arithmetic stays
bound: $\exp(-0.1 x_0) \to 1/\exp(x_0)^{0.1}$ ($+\infty$ against $5.5 \cdot 10^{34}$ at
$x_0 = -800$, where only the answer overflows) is refused. No engine law that is not arithmetic
moves float64's range: each keeps a subset of its input's intermediates (the inverse pairs, the
parity and sign laws) or was probed at float64's range edges without a witness
(`exp(a)*exp(b) = exp(a + b)`, `t^y*t^y = t^(2*y)`, `r^(-t) = (1/r)^t`). The judge reads
an answer's own range event on arithmetic rules: it holds `inv(rootn(_0, k)) -> rootn(inv(_0), k)`
for k = 3, 5, 7, 9 in `permissive` alone and the reverse direction in both modes (both sides price
alike, so neither direction is mined), and the monitor refuses an
arithmetic step's exceptional points (`verify` guide); reading them in both is coming soon.

**The judge loop** [THEOREM]. Let $J$ be the contract judge and $L_m$ the tiers $m$
licenses. For each source, start with $E = \emptyset$; while $p = \mathrm{pick}(s, E)$
exists and some spelling of $p$ (its pattern, or an entry $m$ serves from it) has
$J \notin L_m$, add $p$'s class to $E$. Since $\mathrm{pick}$ only skips excluded classes,
the loop ends at the first candidate in scan order that is accepted and whose spellings
$m$ licenses — the result of a scan that asks $J$ about every candidate — or at none. The
candidate set is finite, so the loop terminates; the implementation caps it at 8 refusals
per source and gives the source up there: it gets no rule, and the sidecar records the
incident. Only the loop's survivors are installed before the
next length's marks, so a rule $J$ refuses in $m$ never changes a mark of $m$. The
proposals are one more length of the same loop. The file gates then re-judge the
post-processed file (sort promotion respells) and drop what $m$ does not license, so every
shipped row satisfies $J \in L_m$ in its file spelling and in every entry $m$ serves from it.

**The step relation.** For canonical $t$, one *step* $t \Rightarrow t'$ is one of:

- **(fire)** at some node $u$ of $t$: a rule $(\ell, \rho)$ matches $u$ — for bag nodes, a
  sub-multiset match binding $\ell$'s members and leaving a remainder $\mathrm{rem}$
  (Peterson–Stickel extension behavior); the candidate is
  $u' = \mathrm{nf}(\mathrm{bag}(\mathrm{rem} \cup \{\rho\sigma\}))$, and the step is
  **accepted if** $u' <_o u$, or else if the whole expression falls (below);
- **(fold)** at a node $u$ that is *fully numeric* (no variable, no $\diamond$) or
  $\diamond$-collapsible: $u' =$ the cheapest expression the mode admits for $u$'s value
  (below), resp. $\diamond$, **accepted only if** $u' <_o u$. Exact rational arithmetic lives in
  the constructors (bag coefficient merging, integer/rational `pow`, exact roots, the two
  determined reciprocal arms $0^{-k} = +\infty$ and $(\pm\infty)^{-k} = 0$ in `strict`, as
  float64 computes them; in `permissive` an operation on literals takes the table's value, where
  a division by zero has none however it is written, so $0^{-k}$ is NaN there).

  *One ground evaluator per mode.* A fully numeric node's value is read once, by the evaluator
  the parse, every rule step on a fully numeric subject, the mint, the judge's ground check and
  `verify-mine`'s ground gate also read. It has two readings: float64's (the shipped
  realizations in written order, each literal at its nearest double, every range event noted;
  its elementary functions are `numeric::elementary`'s, the one place their float64 value is
  decided) and the reals' (the table, read at the judge's precision ladder: as many digits as
  the reading asks for, so `floor(tanh(100))` is read at 140 digits and is 0). In `strict` an
  expression $R$ may stand for $u$ where float64 gives $R$ the double it gives $u$, or the reals
  give $R$ $u$'s value and float64's two values agree in kind: both finite (two zeros of one
  sign), the same infinity, both NaN, or a range event on either side whose true value is of
  the other's kind. In `permissive` $R$ may stand for $u$ where the table's two values agree at
  float resolution. The fold offers float64's value (its shortest decimal, $-0.0$, NaN or an
  infinity), a member of $u$ with that value, the exact rational or multiple of $\pi$ the reals
  give, and the recognition list's entry for either double; of those the evaluator admits, the
  cheapest is kept, the reals' value at an equal price. So `floor(tanh(100))` and `sin(np.pi)`
  are 0 and `exp(sin(np.pi))` is 1 in both modes, `tanh(100)` is 1, and `tan(asin(1))` stays
  `tan(asin(1))` in `strict` (float64's 1.633e16, the reals giving it no value) and is NaN in
  `permissive`.

  *A fully numeric part is read first.* The parse reads every maximal fully numeric part, as
  written, before any constructor builds it: where the part's only value is an atom (in `strict`
  float64's NaN or infinity, unless the reals give the part a finite value that float64 reached
  through a range event; in `permissive` no value, or an infinity, in the table) the part is
  that atom, so no law reaches it: `0*tan(asin(1))` and `tan(asin(1))/tan(asin(1))` are NaN in
  `permissive`, `exp(t)/exp(t)` with `t = tan(asin(1))` is NaN in both modes, while
  `x*exp(1000)/exp(1000)` is `x`. Once built, the part stands as the constructors built it
  only where the evaluator reads that as the part (in `strict`, where float64 gives it the part's
  double); where a law or the exact arithmetic between its numbers moved float64's value, the part
  is the cheapest expression the evaluator admits for it, the built form among the candidates
  where it is admitted (`log(sin(1e-20 + np.pi))` is float64's -36.63870901270898, not the NaN of
  the built `log(-sin(1e-20))`; `ceil(1/0.9999999999999999)` is 2). `complexity` parses with the
  same evaluator, so its reading is the walk's start. A step inside a fully numeric part is
  admitted for the whole part, not only for the operand it rewrites (`1/sin(np.pi)` is
  `1/sin(pi)`, float64's 8.2e15, in `strict`: `sin(np.pi)` alone is 0, but `1/0` is no value of the whole). The
  whole part is read on the canonical form too: in a sum or a product that is not fully numeric,
  its fully numeric members are one part, their sum or their product, and a product raised to a
  fully numeric exponent raises its part with it, so a step on one member is admitted for that
  part, and where a member would fold alone the part folds whole
  (`x*(sin(np.pi)/sin(np.pi))` is `x`, float64's 1, never `x*0/0`; `1/(x*sin(np.pi))` is
  `1/(x*sin(pi))`, float64's reciprocal 8.2e15, never `inf/x`). The maximal fully numeric part is read alone: a
  part written as its real value keeps that value where a further operation reads it across a
  region, though float64 reads the product with a
  variable as a tiny number of the variable's sign: `x*sin(np.pi)` is 0, so `log(x*sin(np.pi))` is
  -inf, `rootn(x*sin(np.pi), 2)`, `acosh(x*sin(np.pi) + 1)` and `floor(x*sin(np.pi))` are 0, and
  `x + sin(np.pi)` is `x` (`atan2(x*sin(np.pi), -1)` is `atan2(0*x, -1)`, the zero keeping `x`'s
  sign as in float64). Where the maximal part itself holds the further operation, float64's value
  decides as before: `log(sin(np.pi))` is `log(sin(pi))`, float64's -36.63870901270898. `permissive`'s own simplifications
  never act on a fully numeric operand (`asin(sin(4))` keeps its value, $\pi - 4$).

  *A literal on the recognition list.* A decimal literal that float64 reads as exactly the
  double of a short symbolic number is read as that number, its sign outside it: the list is
  $k\pi/m$ and $ke/m$ for coprime $1 \le k, m \le 24$, $k/m$ for coprime $m \le 24$ whose
  decimal does not terminate and $|k/m| \le 100$, $\log 2$, $\log 3$, $\log 10$, $\sqrt 2$,
  $\sqrt 3$, $\sqrt 5$ (`3.141592653589793` is `pi`, `0.3333333333333333` is `1/3`). In
  `strict` float64 reads the same double, so the step changes no value; in `permissive` it moves
  by less than a unit in the last place. The fold spells a value from the same list. The call
  reads a literal this way only where the number it is part of holds no *arbitrary number*: a
  literal that is neither on the list nor an *exact number*: an integer or a fraction $p/q$ with
  $|p| \le 10^6$ and $q \le 1000$ in lowest terms, or $m \cdot 10^k$ with $m$ an integer,
  $|m| \le 10^6$ and $k$ any integer (`0.0001`, `2.0e-7` and `3.71649` are exact; `1000001` and
  `6.62607015e-34` are arbitrary). The number a literal is part of is the one exact arithmetic
  makes, in every mode, of the *rational* members of the product or sum it is a member of: a
  literal, and a sum, difference, product, quotient, negation or inverse of rational members, or
  one raised to an integer literal; a product's members as its parse reads them, through the
  products it nests, its divisors and `neg`, a sum's through the sums it nests, so the decision
  does not depend on the bracketing. A root or a function of the literal is no rational member,
  so there the literal keeps its name (`0.638550856814101*x1/sqrt(3.141592653589793)` is
  `0.638550856814101*x1/pi^(1/2)`). An arbitrary number and a named constant make one
  arbitrary number, so there the literal is read as written, as `complexity` reads it:
  `0.638550856814101*3.141592653589793*x1` is `2.006066680710647*x1` in `permissive` and
  float64's product `2.0060666807106475*x1` in `strict`, while `2*3.141592653589793*x1` is
  `2*pi*x1`, `0.638550856814101*x1 + 3.141592653589793` is `0.638550856814101*x1 + pi` and
  `x1 + 0.638550856814101 + 3.141592653589793` is `x1 + 3.780143510403894`.

  Two further shapes fold to `nan`: a `rootn` whose index is ground and whose rigorous value set reaches no
  nonzero integer is `nan` at every radicand (`rootn(x1, asinh(tanh(4)))`, the ground form of
  the constructor's literal arm `rootn(x1, 2.5)`; an index whose enclosure holds an integer
  stays, so `rootn(x1, acos(cos(1)))` is kept even in `strict`, whose evaluator rounds that index
  off 1), and a variable-free composite holding a $\diamond$ whose class over every value of its
  constants is `nan` (`acosh(acos(cosh(c)))`, the class dropping a finite part on a null set of
  the constants as for any family). The interval layer reads a positive base under a
  non-integer exponent by its four corner powers, so `acosh(1/pi^(1/6))` classifies as `nan`.
  No constructor folds a transcendental in any mode. The pass reaches an enclosing node before
  its children, and a whole part is read as written, so `rootn(exp(19.11787581094798), 2)` is
  `14170.787488305117` in `strict` (float64's root of its exp) and `14170.787488305128` in
  `permissive` (the root of e^19.11787581094798, the decimal read exactly, is
  14170.7874883051273...); `asin(1e-8)` is `1e-8` in both;
  `sin(91618929858.17857)` is `-0.9807991153359534` in `strict` and `-0.980798411616976` in
  `permissive`, whose argument is the decimal itself and not its nearest double; `sin(1)`
  stays in both (its float costs more). `atanh(tanh(30))` is `30` in `permissive`, the table's
  value, and `inf` in `strict`, where `tanh` saturates to 1.0 within the range and `atanh(1.0)` is
  a pole: float64's `inf` is the part's only value there. `complexity` prices the reading, so a ground constant is priced as written in every mode. Respelling one exact symbol as another is
  a constructor's job in every mode: `exp(1)` $\to$ `e` chooses between two exact names for
  one value and nothing is rounded;
- **(rebuild)** at a node $u$ whose children were rewritten: $u' = \mathrm{nf}(u[\text{new
  children}])$, **accepted if** $u' <_o u$, or else if the whole expression falls (below).
  Otherwise the rebuild is refused and $u$ stands (the children's changes at this position are
  discarded).

*The whole expression's price* (`settle.rule`'s acceptance). The price is not context-monotone: a
cheaper subtree can make an ancestor dearer (a coefficient and an exponent priced jointly, a
literal priced beside one it could merge with), and the reverse. So a fire or a rebuild that does
not descend at its node $u$ is still taken where the whole expression with it falls: each
ancestor of $u$ is rebuilt through its constructor with the new child, up to the root, whose
comparison is the whole's ($t[u \leftarrow u'] <_o t$). The step is then **carried** to the
lowest ancestor $a$ where it descends: every position between $u$ and $a$ takes its rebuild as it
is and ends its loop there, and $a$'s own rebuild is gated as any. The ancestors are read as the
walk visited them; since $a$'s gate reads its real state, that reading decides only where a step
is carried, never what is accepted. Below an `atan2`, rebuilt from its arguments' members, the
whole is not read. A step refused by the whole's price reads the ancestors, which a later step can
change, so no node above it is marked normal in the visit that met it: a later step above walks
it again.

Acceptance is checked on the *instantiated, renormalized* result at the actual node and in the
whole expression — never predicted from the pattern (see §5 for why prediction is impossible).

**The search (exploration phase, `effort`).** After the chain's fixpoint, the search proposes
moves the step relation refuses, because they ascend at their node: the distributive law, in
both directions and on sub-multisets, owned by the engine and not by any rule (G8).
**DISTRIBUTE** multiplies a product out over its sum factors, moves one factor into one sum
factor, or the other factors over one term of a sum factor (and **POW-EXPAND** expands an
integer power of a sum); **FACTOR**, at a sum, takes what a group of its terms share out of
exactly those terms, by everything they share, and leaves the other terms. The groups are the
terms holding a base two or more terms share (as spelled, or up to a class's orientation, §3),
every two terms sharing a base, and every term holding all that two share; a bare term is its own
product with the unit coefficient, and a term $c \cdot S \cdot q$ whose sum factor $S$, or $-S$,
stands spread among the other terms factors as $S \cdot (c q \pm 1)$. In `permissive` the
search also proposes **RECIPROCAL JOIN**: permissive's `pow` distributes a reciprocal over a
product unconditionally, so `c/(A*B)` is held as `c * A^-1 * B^-1`, where no DISTRIBUTE reaches
the product inside the reciprocal; the move joins two reciprocal sums (`A^-1 * B^-1` becomes
`(A*B)^-1`, with `A*B` distributed into one sum), or moves the coefficient or another factor into
one reciprocal sum (`c * A^-1` becomes `(A/c)^-1`, with `1/c` distributed over `A`'s terms). So
`1/((x0 + 1)*(x0 - 1))` is `1/(x0^2 - 1)` in `permissive` (`1/(x0 - 1)/(x0 + 1)` in `strict`); `strict` keeps such a reciprocal
joined where it is not certified to split, and its DISTRIBUTE reaches inside it. Each
move is a law of the catalogue and carries its premise (`search.distribute`, `search.pow_expand`,
`search.factor`, `search.reciprocal_join`; no `<constant>` duplicated or merged): the two sides
of the distributive law differ only where a piece it multiplies into two or more addends (or
collects out of them) is infinite, so in `strict` such a piece is infinite only on a null set, may
have no value on a region, and at each pole either one addend keeps the pole, each addend that
keeps it carries two-signed poles only (the sign of its infinity is an isolated zero's, no value
kept, §3; a co-factor that shares the pole's variable can make it one-sided or even), or those
addends take one strict sign there; where the zero's sign of a sum that keeps it on a region is
read, a content leaves the sum only where it is positive and never zero (§3). Beside the law,
the search proposes the **COMPOSITE STEP** (`search.composite_step`): a rebuild the step relation
refused, because it rises at its node and in the whole, is proposed as the state it builds, and
kept where that state's descent lands below (an integer power distributing over a freshly minted
product, whose all-literal factor then folds). A candidate is the move at one place with its ancestors
rebuilt through the constructors, so it is the **whole state**; it is descended by the step
relation to its fixpoint and accepted **iff** that endpoint is strictly below the current state
in $<_o$ — the one acceptance for every move kind. A round tries the current state's candidates
cheapest rebuilt state first (ties in pre-order), steps to the first accepted one and starts
again there; a round that accepts nothing ends the search. Uncapped, the call then lands the
search's answer and descends it, and searches again only from a new landed state: **it ends at
the first landed state it has already searched from**, deciding that by whether a round has
started from that state, never by comparing a landed state with a read-back one (in `strict` the
two differ wherever the landing releases a sum the constructors hold). `effort=k` is the
first $k$ descents of this walk, and `effort=0` is the chain alone (rules and constructors), which
does not factor.

**The call's work and its allowance (the default, `effort=None`).** A default call has a bounded
amount of work, set by the input's size. Once it is spent the search stops, and a step that needs a
proof the call has not finished is not taken, so that part of the expression stays as written:
every answer stays true, a few come out longer than an unbounded search makes them, and
`effort=UNBOUNDED` removes the bound. The call counts all of its work in one meter (THE CALL'S
WORK, `rust/meter.rs`), charged where the work is done: every member handed to the sum and product
constructors (200 units), every node the rewrite walk visits
(200), every rule it tries past the signature filter (300), every node the price walk visits (200),
every node of every candidate state the search builds, estimated from its move before the rebuild
(200), every pair of terms the
FACTOR move reads (500), every tape the interval layer evaluates on a cell
(32 per node), every token of a zero-set question's recursion (128), every certificate subject
spelled for the interval layer (1,000 per token) and every ground reading (200 per token, and 10,000
per token of its real value). For an input of $n$ nodes as read the search may spend
$A(n) = 10^7 + 1.5 \cdot 10^5\, n$ units and the whole call $C(n) = 1.5\, A(n)$, in both modes.
Where the search's own work reaches $A(n)$ it stops before its next rebuild or descent and returns
the cheapest state an accepted candidate read back as, as an `effort` cap does; that state is
never above the chain's fixpoint. Where either limit is spent, the interval layer reads no further
cell and the zero-set recursion asks no further question, so a certificate asked then fails closed
(refuses), as a search that runs its own cells out does; where the call reaches $C(n)$, the rewrite
walk takes no further step, as at the step cap. Each is reported as the cap `'allowance'` in
`SimplifyStatus.caps`. One meter spans all of a call's readings (a named constant the answer uses
once, read then as a fitted constant).

The count is a function of the input, the engine (its rules and mode) and the code alone: never of
time or of the machine, and never of what a cache holds. A default call reads and writes none of
the certificate verdicts an engine or a thread keeps across calls, charges a ground reading at
every access whether its thread's memo holds the reading or not, and keeps no verdict a spent meter
cut short; its per-call memos stay, their contents a function of the call so far. A debug build's
own consistency checks run with the meter held still, so both builds meter a call alike.
`effort=UNBOUNDED` (`math.inf`) runs without the meter; `effort=k` caps the search's descents and
reads no meter. The library's own checks (the mine's gates, verification, the promotion refund,
the monitor, dominance) search unbounded, and the miner never reaches the default.

What the meter proves is a bound on the call's work: at most $C(n)$ units, plus one piece of work
past it (one rebuild or descent of the search, one step of the walk, one interval evaluation), each
of which the input's size bounds. The weights price each kind of work by its cost, so "fast" is
an expectation calibrated on one machine, not a theorem for every machine [EMPIRICAL: on srbf's
6,531 ground truths and 125,127 model predictions the allowance binds on 30 rows in `strict`
and 381 in `permissive`, and 7 and 190 answers come out longer than the unbounded search makes
them]. A call a limit stops can stop
between two accepted valleys or before a certificate it would have read; a second call then
continues it, as after an `effort` cap.
Whole-state acceptance is what the law needs: factoring is not confluent (`x1*x2 + x1*x3 + x2*x4`
has two factorings, and which pays is decided by the merges it enables in the enclosing product),
so it is not a rule, whose acceptance is local to its node.

## 5. The reduction ordering

The [description-length guide](guides/description-length.md) explains the measure $\mu$ for a
first-time reader, with worked examples; this section states it and the ordering formally.

$$ a <_o b \iff \big(\mu(a), \sigma(a), a\big) <_{\mathrm{lex}} \big(\mu(b), \sigma(b), b\big) $$

where $\mu$ is the **unified simplicity measure** (`ac::expr::complexity` — description
length under an exactness-respecting cost model). The integer carrier is the
**milli-bit** ($\tfrac{1}{1000}$ bit): a literal's cost is the real
quantity $L(n) = \log_2(1+|n|)$ rather than a bit count — bit lengths quantise exactly
where the ordering must discriminate — while the ordering stays integer, no float ever
entering a comparison. In bits, each grammar symbol carries its own price -- the
**symbol table**:

| symbol (info only) | bits (info only) | | symbol (info only) | bits (info only) |
|---|---|---|---|---|
| variable leaf | 6 | | $\pi$, $e$ | 4 |
| `Add`, `Mul`, `Pow` bag or head | 3 | | $\pm\infty$, NaN | 8 |
| elementary head (`exp log abs sin cos tan rootn`) | 6 | | any other head | 8 |
| inverse/hyperbolic head (`asin acos atan sinh cosh tanh asinh acosh atanh`) | 8 | | a sign | 1 |

The entries are read against the $1/8$-bit unit and scale with it, so the
symbol-vs-literal *ratio* — the sensitivity axis that matters — is independent of the unit. Two of them are fixed by
laws a frequency count cannot see: a **named constant costs less than the cheapest
expression denoting it** ($\mathrm{acos}(-1) = 11$ bits, $\exp(1) = 8$, so $4$ has
room), and a **leaf must also name which variable it is** -- the class `Leaf` carries
$1.66$ bits in the corpus's frequency count, a specific variable among seventeen carries $5.75$, and
it is the second number the code has to charge for Kraft's inequality to hold and for
collection ($x + x \to 2x$) to stay a descent. A numeric literal is priced **on its
exact value**, spelling-free, by a
**codebook behind a one-bit selector**: two codewords for every number, and a third, the
reciprocal codeword (below), for some non-integers:

$$ \mu(v) = 1 + \min\Big( \underbrace{\max\big(1,\; L(|p|) + [q \neq 1]\,L(q) + [v < 0]\big)}_{\text{rational}},\;
   \underbrace{\max\big(1,\; L(m)\big) + L(|k|) + [v < 0]}_{\text{decimal-scientific}} \Big) $$

where $p/q$ is the reduced rational — an integer's denominator is implicit and free, a
genuine fraction pays both components — and $m \cdot 10^{k}$ is the shortest exact
decimal spelling, which exists iff $q = 2^a 5^b$ and $k \neq 0$ (for an integer, $k$
is its count of trailing zeros: $1000$ is the codeword $(1, 3)$; $k = 0$ degenerates
to the rational codeword and is refused as redundant). Each codeword total carries its
own **sign bit** ($\mu$ must tell a number from its negation) and a one-bit mantissa
floor (at one bit it binds only where a codeword could not be shorter anyway, and
$\mu$ still tells $x^2$ from $x^3$); a value
with no terminating decimal pays the rational codeword alone — still plus the
selector, so every priced numeric leaf pays exactly one selector bit and the codebook
is a genuine prefix code. An integer, and a value whose decimal codeword is the cheaper
one, prints from the same decomposition $\pm m \cdot 10^{k}$ (`Rat::decimal_parts`): positionally for
$10^{-4} \leq |v| < 10^{16}$, and as `<m>e<exponent>` with one digit before the point
outside that range where that is shorter (`1e-300`, `1e16`, `2.5e21`; `0.001`, `1000` and,
in `strict`, `12345678901234567890` keep their digits). **A sign costs one bit wherever it sits**: the
sign bit of a literal (a number, a coefficient, an exponent), the coefficient $-1$ of a
product beside its other factors ($-x_1 x_2$ costs a bit more than $x_1 x_2$), and a negation
standing alone, which is a sign and not a product: $-x$ pays $x$ and one bit, and no `Mul`
head ($x_1 - x_2$ costs a bit more than $x_1 + x_2$). The bit is absolute, like a literal's,
and does not scale with the symbol unit. So where a sign may stand is never a question of
price, and the sign key decides it ($-x_1 \tanh(3)$ and $x_1 \tanh(-3)$ cost the same; the
second is filed). The coefficient $+1$ is no sign and costs $0$, and a rational exponent of
magnitude $1$ is a reciprocal, priced as division ($x^{-1}$ is the `Pow` head and $x$); every
other coefficient or rational-exponent slot pays its literal cost; a numeric literal that is no number to the engine (beyond the
cap, or not admissible in the float64 domain) lives as a token string and pays the same codeword
rule parsed from its canonical print (`mu_numeric_str`, monotone in significand and
scale within each codeword, with the astronomic knee at scale $2^{32}$ keeping the
codomain inside `u64`); and the
free placeholder $\diamond$ costs $c_{\mathrm{free}} = 67$ — **derived, not
chosen**: the supremum of the codeword
minimum over float64 round-trip spellings ($64.649$ bits, attained at
$8.9002954340287245 \times 10^{-308}$ — the largest 17-digit mantissa a shortest
repr can carry, $m < 10 \cdot 2^{53}$, meeting the deepest scale a 17-digit spelling
reaches) plus the sign bit and the selector bit, ceiled. The ceiling is robust to the
exact argmax — analytically $L(m) < 56.48$ and $|k| \leq 343$ put the supremum below
$64.92$ — and the supremum is scoped to the float64 range on purpose: $\diamond$ stands
for a value a fit will supply, and dominating exactly those is what the construction
guarantees (a literal beyond float64's range can price below it — $\mu(10^{-400}) = 10.647$
via its scientific codeword — and nothing rests on outpricing those). An exact $\mu$ tie goes
to the sign key $\sigma$ (§3: the number of signs, then the sum of their depths, compared as a
pair: fewest signs, then outermost), and a tie in both to the canonical total order `cmp_ex`
(rank, then structural lexicographic comparison, with *exact* rational comparison — the 256-bit
`cmp_exact` — and names in natural order, a run of digits compared as its number: `x2` before
`x10`). There is no separate literal-size tier: $\mu$'s literal component prices a
literal as it is written, and the 1,100-bit cap keeps the literals finite (L5).

**Priced as written.** Every literal is priced by its own exact codeword, as it is written:
the 34-digit exact product `0.0900000000000000240000000000000016` costs its 34 digits. A mode
that may write a cheaper value of the same number writes it, once, where the literal lands (a
sum's constant term, a coefficient, a power's literal operand beside a non-literal one, a
function's argument in `permissive`, the root of a state). `strict`'s arithmetic between numbers
has one reading: a fully numeric part as
written is valued whole (the fold, above), float64's double of the part or its exact value, the
cheaper (at equal price, the real value), and never the exact
value rounded once (`0.7234567890123457*1.3821548250604163` alone,
or as an addend, is float64's `0.9999292916561291`; the exact product's nearest double,
`0.9999292916561292`, is neither); written alone, the exact value is one token, read at its
nearest double, and is written as that double's cheapest spelling (`1/(2*26.67079852507132)`
alone is `0.01874709523713681`, the double of the one token `1/53.34159705014264`, whose
decimal is cheaper than the token and than float64's `0.018747095237136812`); a quotient of two
literals the input writes (`/ 1 3.7`, `inv 3.7`) is no operation but one number,
the exact number its one token denotes, so alone its double is that token's (below); a literal lands at the double float64 reads it as
(`0.1234567890123456789` is `0.12345678901234568`); and a number the constructors build from
numbers that are no part as written (a sum's constant term or a product's coefficient, a group
spread over its terms, like terms collected, a sum divided by its content, a power distributed
over a product, the exponent of a power of a power or of like bases) is a rule step with a
variable, written where it is built by one rule: **a number strict builds by
one operation is the correctly rounded value of that operation on its operands' doubles** --
float64's own result for two operands of `+`, `*` or `/`, the same rule for more members of one
sum or product, libm's `pow` with numpy's cells (`x*x`, `1/x`, `sqrt`) for a power -- or the
operation's exact value where that is cheaper and reads back as itself; at equal price, the real
value, as a part is written (`0.6161904304948905*x + 2.010813809437*x` keeps the exact
`2.6270042399318905*x`, float64's `2.6270042399318903` pricing the same). Float64's value is
spelled as the double's shortest decimal. An operand's double is the double float64 reads strict's spelling of it at (a
decimal its nearest double, `1/c` float64's quotient, so a factor `1/c` of a product divides by
`c`'s double, `p/q` float64's quotient; a quotient of two literals the input writes alone is
the one exact number its token denotes, read at its nearest double:
`x + 1/3.7` is `x + 1/3.7`, read at 0.2702702702702703 where float64's quotient of the two
literals is 0.27027027027027023, and `x + 1/32.21378754356854` is `x + 0.03104260865467989`,
the token's double, whose decimal is cheaper than the token); negation is no step; a number built
in two steps carries
two roundings, its first step's number an operand of its second as written. This differs from the
fully numeric part above only in what defines the value: a written part keeps numpy's double of
the part as written, in the written tree's order of operations, while a built number has no
written tree, so its own operation defines it. So `x*0.30000000000000004*0.30000000000000004` is
`0.09000000000000002*x`, `x*0.7234567890123457*1.3821548250604163` is `0.9999292916561291*x`,
`0.1 + 0.2` is `0.3`, `x*0.6161904304948905/2.010813809437` is float64's quotient
`0.30643833238215895*x`, `(2.9821116070151*x)^2` is `8.892989636694184*x^2`, and
`0.9998480063522432*(x + 4.068682089059823) + 0.6161904304948905` is
`0.9998480063522432*x + 4.684254105722435`, float64's sum of float64's product and the third
literal (the exact product's nearest double, `4.068063675227544`, is no step's value; alone,
`0.9998480063522432*(x + 4.068682089059823)` stays, its spread being dearer). Spreads nested in
one another are one step each, one rounding each: in
`c*(v + d*(e*(f - w) - u))` with `c = 0.9998480063522432`, `d = -1.0002622506057306`,
`e = -0.9776484087309439` and `f = 4.160611645396411`, the constant term is float64's
`((e*f)*d)*c`, `4.068063675227546`, three roundings in the order the spreads nest (the four
doubles multiplied exactly and rounded once give `4.068063675227545`, which no step writes). A
product of divisors divides at once: `x*(1/89875517873681764)*(1/8.854e-12)*(1/1.380649e-23)`
is the correctly rounded `1/(fl(A)*fl(B)*fl(C))`, `91019782591670700*x`. A number lands at the
double it reads as, so a built number lands unchanged.
`permissive`
writes whichever of the two doubles around the exact value prints shorter
(`0.9999292916561292*x`), a fully numeric part's value too (`5.103636245534446*cos(1)` is
`2.757506431774477`, not the nearest `2.7575064317744764`). It writes a coefficient that is a
quotient by a decimal as a decimal too (`x/(4*3.1415926535897*8.854e-12)` is
`8987742437.988483*x`, in `strict` too): the reciprocal placement
is no fixpoint, since a second call reads its divisor as a written literal and lands the
coefficient again; a written-divisor clause that makes it one is coming soon. Every number the input writes
reads exactly as written (`x + 6.286223954398879` stays) and keeps its spelling, but for a
written integer beyond $2^{53}$ and a quotient by a written integer (below); every pure number (the exact result of
arithmetic on written numbers alone) lands once on one of the two doubles around its exact value;
a landed number never lands again. The walk lands numbers as it builds them, a float spelling
keeping its exact value, and the shorter double for a fully numeric part is chosen at the answer
from the part's exact value, so the answer is a fixpoint. A pure number that already spells its
nearest double keeps it (`x + 1.000602477555869 + 6.23278492333406` is `x + 7.233387400889929`,
where float64's sum is `7.23338740088993`): landed on the shorter double, it would no longer differ
from another literal of the answer by the exact number it did, and a second call could take
another path, so that choice is coming soon too. The limit: a number `permissive` computes
through several folds is not always the nearest double of the real value; carrying exact values
through the walk is coming soon. In `strict` a written integer keeps its exact
spelling (`89875517873681764*x1` stays), a divisor as below. In `permissive`, a written integer beyond $2^{53}$
where a literal lands (a coefficient, a sum's term, an exponent, the answer itself) is written as
the shorter of the two doubles around it where that prints cheaper (`89875517873681764*x1` is
`89875517873681760*x1`, `10000000000000000001*x1` is `1e19*x1`), within permissive's number
bound; keeping every written literal is coming soon. A quotient by a written integer keeps the integer in
both modes (`x/89875517873681764`, `x1/18014398509481984`, `x1/7`) unless float64's reciprocal,
written as a decimal coefficient, costs less: `x1/1000` is `0.001*x1`, `x1/9223372036854775807`
is `1.0842021724855044e-19*x1` (the integer reads as $2^{63}$) and `x1/10000000000000000001` is
`1e-19*x1`. A piece whose
exact value is zero and which float64 reads as -0 keeps its sign bit (`(-0.0)^3` prices as
`-0.0`). The float64 domain admits a number
only where its numerator and denominator are at most $2^{1022}$ and holds any other value in
*pieces* -- a numeric string as written, or a sum, product or integer power of numbers that
would leave the domain. Pieces whose exact value is a number within the 1,100-bit cap price as
$\min(\text{their own prices}, \mu(v))$, the price of the one number, never below one bit per
node (`piece_price`); a numeric string beyond the cap keeps its print's price
(`mu_numeric_str`). *Known limitation* (a fix is coming soon): the code book has no codeword for a
power, so a ground power read as its exact integer pays every digit. `strict` folds a ground power
up to $2^{1022}$ to its exact integer: `2^1000*x1` is a 302-digit integer times `x1`, priced at
1,010 bits against the 18.585 written (0.14.7 kept `2^1000*x1`). `2^1023*x1` stays a power in
both modes, as does `2^-1074`: no mode holds a number past $2^{1022}$, `permissive`'s exact
fold of literals included (`table_literal_fold`).

**Two codewords, one value.** The minimum is over *codes for the same exact value*,
never over values — $\mu$ stays spelling-free, and the symmetry the codebook buys is
at the codeword level: $\mu(1000) = \mu(0.001) = 4$, both being the codeword
$(1, 3)$, where a fraction-only code would price them $9.967$ against $10.967$ — a scale
asymmetry with no informational content, since fitted constants arrive as
decimal-printed f64s and a fraction-only code forces them through "two arbitrary
integers" at $\log_2 10 \approx 3.32$ bits per decimal shift.

**The reciprocal codeword.** A non-integer $v$ whose reciprocal $c = 1/|v|$ has a terminating
decimal $m' \cdot 10^{k'}$, and whose reduced denominator exceeds 24 (the bound of the recognition
list), has a third code, its divisor-side spelling $1/c$: the rational
codeword with its denominator written as that decimal, $1 + \max(1, L(m')) + L(|k'|) + [v < 0]$
(the $1$ is $L(1)$, the numerator). The minimum runs over all three, so the reciprocal of a
long decimal costs what its divisor costs: `x1/0.225147640565301` is priced and written as that
division (its fraction, $10^{15}/225147640565301$, costs two long integers), and so are
`x1/6.674e-11` and `1/3.142`. Where it is the cheapest, it is written in every dialect: as the
divisor of a product, and alone as `1/c` (one token in both token forms). A short fraction
keeps its own two codewords (`25*x1/2`, `x2 + 10/3`, `0.05*x1`); past the bound the reciprocal
can win for small values too (`x2 + 10/27` is `x2 + 1/2.7`).

**The emitted spelling is the priced spelling** [BY CONSTRUCTION]. The serializer
chooses each literal's print by the argmin over the *same* codeword totals the
measure minimizes (`decimal_spelling_wins`, `reciprocal_spelling_wins`), so $\mu(t)$ is the description length
of the representation actually emitted, not of a hypothetical one. One spelling is written
for a reader alone, in the infix text: a fraction with its numerator's factors 2 and 5 moved
into the denominator, which then terminates (`7/6283.185306` for $3500000/3141592653$); the
token forms write the codeword. An exact codeword
tie goes to the fraction — the structurally distinguished caller-dialect member,
mirroring tier 2 of the sign-placement convention (§3); states carry no spelling, so
the tie-break must be spelling-free, and either member realizes the same $\mu$. The
clause is defensive: no exact tie is known in the reachable `i128` lattice [EMPIRICAL — a
scan over the denominators $2^a 5^b < 2^{127}$ at sampled numerators found none; numbers beyond
128 bits were not scanned].

- $\mu$ takes values in $\mathbb{N}$ [THEOREM — trivially].
- `cmp_ex` is a strict total order on $T_{\mathrm{can}}$ [BY CONSTRUCTION — rank +
  structural induction; antisymmetry holds because normalized `Rat`s are equal iff
  identical and interned tokens are equal iff their strings are; exactness of the literal
  comparison is oracle-tested against an independent Euclidean-descent comparator].
- $\sigma$ takes values in $\mathbb{N}^2$, ordered lexicographically [BY CONSTRUCTION].
- Hence $<_o$ is a strict total order on $T_{\mathrm{can}}$ [THEOREM, given the above].

**Lemma L5 (finite level sets)** [THEOREM]. For every $\mu_0$, only finitely many
canonical terms $t$ have $\mu(t) = \mu_0$. *Proof.* $\mu$ bounds the node count
(every node and leaf contributes $\geq 1$ bit -- a negation standing alone is one bit, every
other node and leaf $\geq 2$ -- except at most one zero-cost coefficient slot $+1$ per bag and
one zero-cost exponent slot per `Pow`, and the pieces of a literal priced together pay at
least one bit per node, so $\#\mathrm{nodes} \leq \mu_0$ in bits — the carrier
being milli-bits scales both sides by $1000$),
hence finitely many shapes; the non-leaf alphabet (operators) and the variable/special
vocabulary are finite; and there are finitely many numbers at all: a number's numerator
and denominator have at most 1,100 bits each ($\mu_0$ bounds a literal's codeword
components too, since a literal is priced as written). A numeric-string
leaf not admissible in the float64 domain but within the cap denotes one of those numbers; one beyond the
cap pays a cost that grows with its
canonical print (`mu_numeric_str` is strictly monotone in significand digits and in
the scale within each codeword), so $\mu_0$ bounds the print's significand length
and scale magnitude too, leaving finitely many leaf choices per slot.
$\square$

**Theorem T-wf ($<_o$ is well-founded)** [THEOREM]. There is no infinite strictly
$<_o$-descending sequence. *Proof.* Along such a sequence $\mu$ is non-increasing, so
eventually constant; the tail then lives in one finite level set (L5) and descends the
strict total order $(\sigma, \texttt{cmp\_ex})$ on it, so it is finite. $\square$

The dense-literal chain $\mathrm{Mul}[3/2^k, x]$ ascends strictly in $\mu$ with $k$, each
member priced as written, and stays finite: $k$ is bounded by the 1,100-bit cap. A rewrite
cannot walk it anyway: every step preserves the term's value, and changing one literal alone
changes it (pinned in `tests/test_unified_measure.py`: simplifying the chain's members settles
and re-reads to itself). A pure re-sort or re-orientation preserves
$\mu$ (the leaf multiset and shape are unchanged) and is decided by the sign key, then
`cmp_ex`, exactly as before.

**Why numeric-string leaves are priced.** The numeric fold interns its result as a
token; a term can therefore carry literals that exist only as opaque numeric *strings*
(values beyond the 1,100-bit cap, or not admissible in the float64 domain). Pricing them at one
vocabulary symbol would break L5 (unboundedly many strings at one level), invert the
ordering at the number/leaf boundary, and license deep-magnitude roundings;
`mu_numeric_str` closes all three.

**The property that fails, and why it matters.** $<_o$ is **not** closed under
substitution or context: $\mu$ is *not additive* (coefficients and exponents carry
positional costs), and every fire renormalizes. Example: the hypothetical rule
$\mathrm{Pow}(\_0, 2) \to \mathrm{Mul}[2, \_0]$ ties on patterns ($\mu = 11.585$ both, no
signs, decided by `cmp_ex`), but the instance $\_0 \mapsto 5$ folds both sides to literals
($25$ at $\mu = 5.7$, $10$ at $\mu = 3$) whose comparison the pattern cannot see. This is why orientation is enforced **per
instance at the fire site** (the `oriented` gate), and why G7's static pattern check is an
*alignment* gate, not the termination mechanism: it refuses only a rule whose pattern sides climb
in $\mu$, and a rule whose sides cost the same loads, its applications each decided by the
`oriented` gate under $<_o$ (a literal instance that is cheaper fires, a tie fires only down the
sign key). It also means the published system's
static termination conditions (non-duplication + size decrease of the rule) do not
transfer as a proof device — see §8.

## 6. Properties

Throughout, "step" means an accepted fire, a fold, or an accepted rebuild (§4), and a
"run" is the full `ac_simplify_ex` execution: $t_0 = \mathrm{nf}(\text{input})$, then
passes $t_{i+1} = \mathrm{pass}(t_i)$ until fixpoint or budget.

**Lemma L2 (step descent)** [BY CONSTRUCTION]. Every step strictly descends $<_o$ at its
node, or at the ancestor it is carried to: all three step kinds carry an explicit `oriented`
gate — fires and rebuilds in `try_rules_at` / `rewrite_pass` (a carried step's at the ancestor
whose rebuild takes it), and the fold by §4's own acceptance clause ("accepted
only if $u' <_o u$"; the class literal or $\diamond$ is checked
against the ordering, not assumed smaller).

**Lemma L3 (pass contraction)** [THEOREM, from L2]. For every canonical $t$:
$\mathrm{pass}(t) \leq_o t$, with equality iff the pass changed nothing. *Proof.* The
pass's state at each position evolves only through accepted steps (each strictly
$<_o$-descending at that position or at the ancestor it is carried to, hence — by induction up
the spine, since a child change survives only through an accepted or a carried rebuild at the
parent, and a carried one only up to an accepted rebuild — descending at the root) or through
refusals, which leave the pre-refusal state. $\square$

**Lemma L4 (no revisits)** [THEOREM, from L3 and totality of $<_o$]. The run's chain
$t_0 >_o t_1 >_o \cdots$ is strictly descending in a strict total order, hence all states
are pairwise distinct: cycles are impossible, and no seen-set is needed — at any level
(per position, per pass, per run).

**Theorem T5 (complexity-tier bound)** [THEOREM]. Any run contains fewer than $\mu(t_0)$
steps that strictly decrease $\mu$ (each drops $\mu$ by $\geq 1$ within
$\mathbb{N}_{\geq 1}$, and $\mu$ never increases along the chain by L2/L3).

**Theorem T6 (unconditional termination)** [THEOREM, from L2/L3 + T-wf]. Every call
terminates without any fuel: within a pass, each position's chain is a strictly
$<_o$-descending sequence (finite by T-wf) and the walk is structurally recursive; across
passes, the chain of pass outputs is strictly $<_o$-descending while it changes (L3),
hence reaches its fixpoint after finitely many passes. *With carried steps:* a position whose
step is carried ends its loop there, and the ancestor it is carried to takes it by its own
descending rebuild, so each position's chain still descends, and the whole expression with it.

*Resource limits* [ENFORCED]. Two bounds remain in the code: the release-mode step cap
(`STEP_CAP` = $10^6$ accepted steps per call) and the outer pass budget (`max_passes`, default
48; one pass reaches the fixpoint, asserted in debug builds against a fresh memo, so the second
pass only confirms it). T6 makes every call finite, not short: a valid descent can take more
than $10^6$ steps (a chain of $n$ rules, each rewriting one spelling of a counter into the next,
takes $2^n - 1$), so a binding cap is a resource limit, not proof of a bug. Neither binds on the
corpora the gates measure [EMPIRICAL]. When one binds, rewriting stops and the state reached is
returned — sound, possibly non-minimal — and the call reports it: `simplify(...,
return_status=True)` names the caps that bound (the step cap, `max_passes`, and the search's
`effort` budget, or the default call's allowance where its work reached a limit), and each binding
of the step cap is also counted process-wide (`step_cap_binds`).

**Equal-$\mu$ ties.** Because literals pay their bits in $\mu$'s first component, equal-$\mu$
level sets are finite (L5) and every tie is decided by the sign key and `cmp_ex`; pure re-sorts — the
observed benign tie class — preserve $\mu$ and descend the canonical order.

**Soundness of refusal** [BY CONSTRUCTION]. Every state in the chain is a sound form of
the input (each step is a sound rewrite; refusing further steps at cap or budget
exhaustion merely returns an intermediate state). Cap- or budget-truncated outputs are
correct, just possibly non-minimal.

**$\mu$-descent is not a token bound** [EMPIRICAL — the 400-expression canonical corpus
(`simplipy.verify.default_corpus()`), artifact `acj-4-llm_0.16`, the default effort]. $\mu$
prices description length, not serialization length, so the chain's $\mu$-non-increase (L3)
implies nothing about the number of tokens emitted. Measured over the corpus, each mode in its
own measure:

| mode (info only) | $\mu(\mathrm{simplify}(e)) \leq \mu(e)$ → 400/400 | strictly cheaper (info only) | longer, explicit dialect (info only) | of these, at an exact $\mu$ tie (info only) | longer, tagged dialect (info only) |
|---|---|---|---|---|---|
| `strict` | 400/400 | 180 | 63 | 37 | 39 |
| `permissive` | 400/400 | 177 | 63 | 36 | 40 |

The longer outputs not at a tie are strictly $\mu$-cheaper yet longer: a cheaper literal or
factoring can cost more tokens to spell. The tagged dialect writes the bag delimiters
explicitly. No answer changes on a second call in any mode. The engine's carried guarantee is
the $\mu$-non-increase in the mode's own reading of the input, soundness, and
idempotence where a call reaches its fixpoint; no output-token bound is claimed in either
serialization. (The user-facing statement of this is in
[the simplification guide](guides/simplify.md).)

**Lemma L6a (serialization injectivity — the certificate-cache premise)** [THEOREM,
conditional on `stable()`]. The finiteness-certificate caches are keyed on
`to_prefix(t)`; a collision between distinct canonical states would silently alias
certificate verdicts. On the set of canonical states where the round-trip identity
holds ($\mathrm{canon}(\mathrm{parse}(\mathrm{serialize}(t))) = t$, the `stable()`
assertion), `to_prefix` has a left inverse and is therefore injective — two states
sharing a serialization would be mapped back to the same state by the left inverse.
The identity is exercised per state in debug builds (the full suites run green under
debug, so every state reached by the tests and the mini-mines satisfies it). It fails on the documented I3 residuals at literals that stay leaves. These
residuals scope the cache guarantee too.

**Lemma L6 (conditional idempotence)** [THEOREM, conditional]. If a run reaches a pass
fixpoint within budget ($\mathrm{pass}(t_k) = t_k$ — by T6 the fixpoint *exists* and is
reached whenever the budget suffices) *and* the output serialization round-trips
($\mathrm{parse}(\mathrm{serialize}(t_k)) = t_k$ — the `stable()` assertion),
then re-simplifying the output returns it unchanged. *Proof.* By the round-trip premise,
the re-run's start state — parse then $\mathrm{nf}$ of the serialized output — is $t_k$
itself; its first pass is $\mathrm{pass}(t_k) = t_k$, so the fixpoint test fires
immediately, and determinism gives the identical serialization back ($\mathrm{nf}$, asset
order, and the certificate analyses are all deterministic; the pass memo is fresh per
call). $\square$ Whether the premises hold on real data is what the gates measure [EMPIRICAL —
§7]. The run returns its *final* state — which by L3 carries the chain's minimum
complexity — so L6's fixpoint premise is structural whenever the budget does not
truncate. **The exploration phase** (`effort`) keeps L6 when it runs until a round finds
nothing, which the default does wherever its allowance does not bind (§4, the call's work):
its answer is a valley whose own expansions were all
refused against it, the re-run's chain returns that valley (the premises above), and its
search proposes the same candidates in the same order, which descend to the same endpoints
and are refused again. Two further premises: the step cap does not bind (a capped walk
skips fire sites), and the descent of a candidate does not depend on the memo's contents
(the memo only marks fixpoints). A capped search (`effort=k`) can stop between two accepted
valleys, and the re-run then continues it [EMPIRICAL: capped at 4, the 0.14.7 default, 731 of
srbf's 125,127 model predictions change on a second call in `strict`; at the default effort,
none does wherever the allowance does not bind, on these and on srbf's ground truths and the
training-data generator's inputs]. Where
the round-trip premise fails (L6a) the re-run starts from a different state. A further
premise: each accepted candidate's descent reaches its fixpoint within `max_passes`.
`permissive` is one walk like every mode (its chain, then the search, in its own canon and
rules), so L3, L6 and the prefix argument for `effort` cover it as they cover every mode. Its
two steps of its own are ordinary steps: the ground fold is the pass's fold (tried after the
rules at a node, kept only when the result descends, so L3 holds; `strict` takes the same step), and
the
landing rounding ρ moves a literal to one of the two floats around it, the one whose shortest
spelling is cheaper (permissive promises float precision, not the nearest float), and only where
that spelling is cheaper as an exact codeword than the literal, so ρ never raises a price and the
descent arguments and T6 are unchanged (idempotent, since a float's shortest spelling is never
moved). `strict` lands a literal the same way, on the double float64 reads it as. Its
search move that joins reciprocal sums is a candidate like the others, accepted only strictly
below. A literal rounded where it lands is exact from then on, so a later step that combines it
rounds again: an answer's literal can sit an ulp or more from the correctly rounded value of the
input's exact arithmetic (each landing moves less than one ulp), and print a digit longer or
shorter than a single rounding of that value would.

**Canonicity across spellings** [EMPIRICAL]. That all spellings of the same bag (operand
permutations, re-bracketings) reach the same representative is measured, not proven:
commutative-permutation and adjacency-collection property tests, plus the corpus
permutation gate (0 violations / 400 canonical corpus expressions). The known residual class
is the I3 residuals above. Re-bracketings of a product reach one representative: the parse
builds a product once from all of its members and `mul()` decides its opposite classes from
their exponent totals, a function of the multiset of members (§3). Where the certificate
refuses to split an inverse over a product (a
factor that vanishes on a region, such as `abs(x2) - x2`), `1/(a*b)` and `1/a*1/b` are different
functions and keep different answers.

**Permissive mode.** `permissive` is the mode for canonicalizing a training corpus: it
accepts rewrites that hold only up to sign or domain, lets every wildcard sort bind any
subtree, and widens the $\diamond$-collapse licence. It relaxes *soundness* licences, never
the ordering: fires, folds and rebuilds remain `oriented`-gated and the search accepts only a
strictly lower state, so L2–T6 hold verbatim in permissive mode.

## 7. Where each property is checked

| Property (info only) | Code site (enforcement; info only) | Test / gate (evidence; info only) |
|---|---|---|
| I1–I4 canonical invariants | constructors in `ac/expr/` | `no_nested_bags` + `stable()` debug asserts; property tests in `tests/test_ac_core.py` |
| L1 nf termination | structural recursion; the three audited self-calls (`pow`, `fun`/rootn, the even arm's `even_move`) | full suites exercise every self-call site; every spelling to length 5 around the special leaves builds (`test_even_arm_terminates.py`) |
| G1–G8 translation gates | `AcRules::translate` | poisoned-asset test (`test_free_rhs_wildcards_are_dropped_at_translation`): G6 both flavors + G7 dropped at load; translation counts pinned by `test_translation_audit_surface`; per-reason counts from `ac_rules_drop_census` |
| L2 step descent | `oriented` in `try_rules_at` + the rebuild gate in `rewrite_pass`, the whole expression's price (`whole_falls`) | `SIMPLIPY_AC_TRACE=1` logs every accepted fire and every rebuild decision (refused, or carried by the whole expression's price) |
| L5/T-wf ($\mu$ literal component) | `mu_rat`/`mu_numeric_str`/`piece_price` inside `complexity` | `tests/test_unified_measure.py` + `tests/test_mu_prime.py`: the weight table and the codeword pins against independently computed expectations; the dyadic chain ascends and its members settle; a value the float64 domain holds in pieces prices as its one number |
| composite step | the search's proposal of a refused rebuild (`refused_sites`), accepted by the whole state's descent | two-spelling convergence test: the distribution-refusal specimen and its pre-simplified spelling reach the SAME form at the default effort |
| T6 resource limits | `STEP_CAP` in `rewrite_pass`; `max_passes` loop in `ac_simplify_ex` | a binding cap is a resource limit (a terminating descent can need more steps), not proof of a bug; each binding of the step cap is counted (`step_cap_binds`, pinned at 0 on the corpus in every mode); fixpoint break covered by idempotence gates |
| L6 premises | `stable()` debug assert; fixpoint break | corpus idempotence gate: 0/400 |
| ordering exactness | `Rat::cmp_exact` (256-bit) | Euclidean-oracle fuzz (60k pairs, 3 magnitude regimes) + transitivity triples |

## 8. Relation to the published TRS, and what a new proof must contain

| arXiv:2602.08885 (info only) | AC core (info only) | Status of the transfer (info only) |
|---|---|---|
| terms: binary prefix trees | canonical bags (I1–I4) | redefinition required (done here, §2) |
| cancellation procedure outside the TRS | $\mathrm{nf}$ (§3), much larger | same architectural role; L1 replaces the informal argument |
| rule conditions: $\mathrm{Vars}(\rho) \subseteq \mathrm{Vars}(\ell)$, $|\rho| < |\ell|$, non-duplication | G6; G7; (non-duplication measured on the strict file of `acj-4-llm_0.16`: 3,963 of 3,963 rows, not required) | **the static proof device does not transfer** — $c$ is non-additive and fires renormalize (§5), so orientation is enforced per instance instead |
| termination: length is a reduction order | T-wf/T6: the pair $(\mu, \mathrm{cmp\_ex})$ is a well-founded strict total order (no separate literal-size tier — literal content lives in $\mu$, §5) | **new proof, done here, unconditional** |
| iteration cap $K = 5$ | `max_passes` | demoted to defense-in-depth: T6 guarantees the fixpoint in finitely many passes |
| syntactic matching | AC sub-multiset matching with remainder | Peterson–Stickel extension rules; matching soundness is the matcher's contract |

One research direction remains open, now about *completeness* rather than termination.
The whole expression's price takes a step that rises at its node where the whole falls, and the
search's composite step heals a refusal whose uphill intermediate pays for itself once settled
(the two-spelling convergence test's specimen now commits at the default effort, and the two
spellings of its function converge). What remains refusable: reassemblies whose payoff needs two such
intermediates in sequence, and true oscillators. An ordering under which every
$\mathrm{nf}$ fold is non-increasing — e.g. a polynomial interpretation handling power
distribution — would make even those acceptances unconditional and the exploration
machinery unnecessary. That is genuine research on the weight table; the G7 gate would
re-vet any asset against a new order automatically on load, and T-wf-style
well-foundedness would need re-establishing for the new order.

## 9. Change impact

| If you change… (info only) | You must re-establish… (info only) |
|---|---|
| the rule asset | nothing — the translation gates re-vet on every load (drops are counted by reason, visible in `ac_rules_info_in_mode` and `ac_rules_drop_census`) |
| the $\mu$ weight table, the sign key or `cmp_ex` | T-wf (well-foundedness of the new triple — L5's finite-level-set argument must survive, including the numeric-string-leaf clause); G7 re-vets every asset on load; re-run the corpus gates AND the unit-sensitivity grid: the *reachable* normal forms change |
| a constructor (`add`/`mul`/`pow`/`fun`) | L1 (check any new self-call has a decreasing measure), I1–I4; the fold needs no descent premise (it is `oriented`-gated at the pass); then the corpus gates |
| the matcher | the step-relation definition of §4 (binding soundness); L2 is unaffected (orientation checks the result, not the match) |
| `rewrite_pass` control flow | L2 (every state change gated), L3 (no ungated mutation path), memo semantics (§6 L6 caveat) |
| serialization | L6's round-trip premise (`stable()`), the corpus gates |
