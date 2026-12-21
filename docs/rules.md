# Creating Rulesets

SimpliPy's simplification rules are discovered in a one-time offline phase by
exhaustively enumerating candidate expressions and certifying numerically which shorter
expressions are equivalent to longer ones. This page explains the procedure and shows a
complete mining configuration.

## How mining works

`SimpliPyEngine.find_rules` mines two files in one run, one per mode: the strict file
(`Mode.strict`, at the path it is given, `rules_strict.json` by convention) and
`rules_permissive.json` beside it (`Mode.permissive`). Each file is
mined in its own mode from start to end: the mode reads each source, the mode's own answer
is the mark a target must beat, the mode's numerics accept a target, and the contract
judge's tier must be one the mode licenses. The permissive mine runs against the finished
strict set, as its file is served beside it.

**Phase 1 — building the source universe.** All valid prefix expressions up to
`max_source_pattern_length` are enumerated bottom-up, and the enumeration is cross-checked
against an exact counting recurrence.

**Phase 2 — certifying rules, shortest sources first, in each mode.** For each length:

1. **Sources**: each enumerated expression is read in the mode, and one representative per
   canonical class (its canonical projection) is mined; a source the mode reads as a single
   atom yields nothing.
2. **Mark**: the mode's answer for the source (`simplify` in that mode, with the rules of
   the shorter lengths installed). A target must lie strictly below it in the mode's serve
   ordering, the ordering the rewrite pass fires under. An atomic mark mints nothing.
3. **Scan**: the candidates are tried cheapest μ first. A candidate's class is the mode's
   reading of it with each ground part written as the engine reads it (`min(log(1), x0)` and
   `min(sin(0), x0)` are `min(0, x0)`); the library holds one candidate per class, written as
   that reading. Acceptance is decided by the serve
   ordering, so a target may carry more tokens than its source and still certify. A
   candidate passes the licences (no constant introduced into a determined source, no
   special constant absorbed, no instance of a law the engine owns, no defined value
   changed at a pole) before it is judged numerically.
4. **Certify**: the candidate must reproduce the source on a heavy-tailed, seeded evaluation
   matrix across `constants_fit_challenges` re-drawings of the source's constants
   (constants in candidates are fitted by a closed-form solver where possible and a
   restarted optimizer otherwise). A row agrees relatively (`rtol`; zero agrees only with
   zero), rows where the source is undefined may be completed by the target (so
   `x/x → 1` certifies, in the sense of the limit), and a minimum number of informative
   rows is required (`min_informative`). In `strict` the deployed evaluator's values decide,
   except on a row where an operation of either side overflows or underflows: there the
   true value is accepted too, so such a row is re-judged at high precision (the judge
   reads the same event, one definition in the core). In `permissive` a near miss (at most
   half of the points failing in float64) is re-judged at high precision.
5. **Confirm**: the pick is re-judged on an independent, twice-as-wide matrix with fresh
   seeds; a pick that fails yields to the next candidate.
6. **Judge**: the length's picks go to the contract judge (`simplipy.verify`), each as the
   pattern the file will carry and as every entry the mode serves from it. A pick whose
   judged tier the mode does not license (`simplipy.verify.MODE_TIERS`, read off the one tier
   registry; see the [tier table](guides/verify.md)), or that the mode does not serve, is
   excluded by class (every spelling of its value at once) and only its source is scanned
   again. The scan is deterministic, so the result is the
   scan that consults the judge per candidate: a target another mode would keep never
   hides one this mode licenses. A source whose pick is refused 8 times is given up on: it
   gets no rule, the mine goes on, and the sidecar records the incident (`given_up`: the
   mode, the length, the source and its refused targets in order, each with who refused it
   -- the judge, a named policy or liveness -- and why), as the log does in one warning line.
   The proposal channel gives up on a proposal the same way.
7. **Install**: the licensed picks are deduplicated into wildcard patterns (of two targets
   for one canonical source, the one lower in the mode's ordering stays), rows the mode's
   load would mint anyway from another row's orientation twin are dropped, and the set is
   installed before the next length's marks are taken, so a refused rule never prunes a
   longer source.

Every rule the mine considers is decided where it first considers it, never dropped
afterwards, by one acceptance: the licence (the judge's tier and the named policies), the
entries the mode serves from it (each must hold in the mode, an orientation twin included),
and liveness (it fires on its own generic instances beside the rules installed). The picks of
each length, the proposals, the overlap completions, each sort promotion's respellings and the
seeds of a mine that starts from a set (`reset_rules=False`) all go through it: a seed it
refuses is never written, and the sidecar names it (`seeds`).

After the last length, each mode runs its post-pass: the proposals, if any (one more length
of the judge loop), the covered prune (asked of the mode's answer, on the instances each slot
binds in that mode), sort promotion, the covered prune again, the overlap completion, and the
file gates on what ships — every file spelling and served entry licensed in the mode, no
ground rule the mode's constructor already performs, every rule live, no law the engine
applies itself, no row the load mints anyway. A file a rule of which fails one of them fails
the mine, naming the rule; nothing is dropped. Then the file and its sidecar are written.

At each node the engine tries the rules of the node's head most specific first — the nodes
a match must find beyond one per placeholder, so `sin acos tanh _0` before `sin acos _0` —
exact rules before patterns and file order among equals; the first rule that matches and
descends fires. A rule mined for a longer source therefore takes its instances wherever
the file places it.

The permissive mine runs last, and its post-pass is also offered the finished strict file
(`offer_final_rules`, on by default). Permissive includes strict: every rule that holds in strict
holds in permissive (tier `strict` excepted: a rule whose float64 truth rests on a division by an
exact zero, which permissive reads as no value), so the strict file's rules belong in permissive's
too, while a per-mode
mine finds only what its own scan reaches. Every rule of the strict file runs through the proposal
lane right after the proposals, certified by permissive's own acceptance (its mint certifies
what strict's certifies, its judge licenses what strict holds), and enters where permissive's answer
is not already as low, under permissive's own ordering and liveness. A rule is offered at
permissive's reading of its left side wherever its spelling would not match there: permissive
reads a ground pole as its infinity before any rule fires, so the strict rule
`atan2(C, atanh(-1)) -> C` is offered as `atan2(C, -inf) -> C`. The gate `covers_strict` checks
that the permissive file covers the strict file.

The procedure is **deterministic**: a fixed `seed` reproduces the two files byte-for-byte,
independent of process, hash randomization, thread count or the judge's process count. One
master seed derives the evaluation matrices and every per-length, per-source and per-rule
seed, and a source's seed and exclusions follow its global index, so a length mined in
shards equals the length mined at once. A mine writes `<file>.checkpoint.json` after every
completed length; a rerun of the same mine (the same parameters, `promote_sorts` and
`symbolic_gate` among them, mode, universe, starting rules, proposal batch and code) resumes
after the last completed length, any other mine refuses to start
over it, and the checkpoint is removed once the file is final. A final file is not mined
again: its sidecar records the mine's key (`resume.key`, the checkpoint's) and the file's
sha256 (`resume.rules_sha256`), and a rerun of the same mine takes an unchanged file as it
is, its ladder snapshots included; a mine resumed after a ladder snapshot takes that snapshot
as it is and offers it to the next mode, as a mine run through does. So a crash in a later mode costs only that mode; another
mine, or a file edited after the mine, mines the mode anew.

Each file has a **provenance sidecar** (`<file>.provenance.json`) recording every parameter
(`interval_node_budget` included), the derived seeds, the evaluation-matrix specification,
the universe coverage, the mode, how the mode accepted (`acceptance`: tolerances, whether
and at which gate a near miss is re-judged, the licensed tiers, the judge's digest), per
length the classes, picks (every source the scan picked a target for, `picked`), judge rounds,
exclusions, twin-shadowed rows and the picks the merge folded (`per_length`), the
twin-shadowed rows of the proposal channel's lanes and of sort promotion, by the stage they
joined at (`twin_shadowed`), every rule a later stage dropped with its stage and why
(`dropped`), every completion each completion round offered with its verdict (`completion`),
the file gates (`gates`, with the overlaps left unjoined by the strict prefilter and those whose
source the mint cannot decide), the digests of
the code that mined it (`code_digest`), in the
permissive sidecar the strict file it was offered, pinned by name and sha256, with the
lane's outcomes (`offered`), the
versions that serve it (`requires_simplipy`) and every `SIMPLIPY_*` variable set during the
mine (`soundness.env_overrides`), so a published file is reproducible from its artifact.

## Slow operators

An engine config may declare an operator **slow** and name its **family**, the operators it is a
variant or sibling of, in the operator's own spec:

```yaml
operators:
  besselj:
    realization: simplipy.operators.besselj
    alias: [jv]
    arity: 2
    precedence: 2
    commutative: false
    family: bessel
    slow: true
```

A rule may bring a slow operator into its right side only where its left side holds an operator
of the same family (the named policy `slow_operator`). An operator without a `family` is a family
of its own, and a config that declares nothing slow refuses nothing. The engines of 0.15 and 0.16 declare the
four Bessel functions slow, one family: `besselk(0, x0)` may be rewritten with `besselj`, and
`log(x0)` may not, however true the rule. The scan never fits a candidate the policy refuses,
which is most of what a mine of the Bessel functions spends, the mint's licence refuses such a
target, and `simplipy.verify.licensed` and `verify-mine` name the policy, so no rule file carries
one.

## Rule sorts: `_`, `?`, `!`, and `$`

Every placeholder in a shipped rule carries a *sort*: the binding claim its sigil
encodes, enforced by the matcher at apply time:

- **`_i` — any subtree.** The widest claim: the slot binds an arbitrary expression, including subtrees that may evaluate to `nan`.
- **`?i` — variable leaf only.** The narrowest claim: the slot binds a bare variable,
  never a composite subtree, a literal, or `<constant>`.
- **`!i` — finite a.e. subtree.** Binds a variable leaf freely; a composite subtree binds
  only when a match-time certificate proves it defined and finite almost everywhere
  (an adaptive interval analysis over the reals). Fail-closed: what cannot be
  certified is not bound.
- **`$i` — finite a.e. & non-zero a.e. subtree.** Binds a variable leaf freely; a composite subtree
  binds only when the certificate proves it finite **and nonzero** almost everywhere.
  This is the licence behind cancelling a factor against its own inverse
  (`$0 / $0 → 1`, `$0 * inv($0) → 1`): where the bound subtree is zero the source is
  `0/0` while the target says `1`, so nonzero-a.e. is exactly the extra obligation
  beyond `!`. Fail-closed like `!`.

The four claims nest — everything a narrower sort binds, the wider sorts bind too:

    ?i  ⊂  $i  ⊂  !i  ⊂  _i

- `?i` — a bare variable leaf only (narrowest claim);
- `$i` — additionally any composite certified finite **and nonzero** almost everywhere;
- `!i` — any composite certified finite almost everywhere;
- `_i` — any subtree (widest claim).

Sorts exist because a rewrite can be value-sound when a slot holds a variable yet
unsound when it holds a composite carrying poles or infinities into the pattern.
Take `!0 - !0 → 0`: with a bare variable the source is `0` everywhere, but with
`log(x)` in the slot the source is `nan - nan` on the entire negative half-line while
the target says `0` — so the certificate refuses `log(x)`, which is not finite almost
everywhere, and the rule never sees it.

These sort gates define the default **`strict`** apply-time contract. `Mode.permissive`
(see [Soundness modes](guides/simplify.md#soundness-modes)) relaxes them together — every `!`/`$`
placeholder then binds any subtree with the certificate skipped which recovers extra
reductions for training-data canonicalization at the cost of equivalence. Mined rules are
always certified under the sound gates regardless. The mode only changes how they bind
at apply time.

## Running a mine

```sh
simplipy find-rules -e "path/to/my_config.yaml" -c "path/to/create_my_config.yaml" -o "path/to/my_rules_strict.json" -v --reset-rules
```

- `-e` is the path to the engine configuration file to use as a backend, or the name of a
  published engine: `base_0.15` is the operator table and defined functions of 0.15 with no
  rules, the starting point for a mine of your own
- `-c` is the path to the configuration file containing parameters for finding rules
- `-o` is the output path for the collected rules
- `-v` enables verbose output
- `--reset-rules` will start with an empty rule set, otherwise it will append to the existing rules loaded with the engine
- `--modes strict` mines only the listed modes (default: both) and leaves the other file as it is; a mode mined beside an existing file reads it (`permissive` mines beside the strict file and is offered it)

The published `acj-4-llm_0.16` artifact, the default rule set of 0.16, is this machinery at
its shipped scale: complete sources and targets through length 4 over the 36-operator
vocabulary, plus the LLM and manual proposal lane, certified by the same gates as the mined
rules. It holds 3,963 rules in its strict file (`rules.json`) and 4,635 in its permissive file
(`rules_permissive.json`), from one run of its mine kit at commit `f105c63` (simplipy
0.16.0.dev1) on solomon, the host its sidecars record, and `verify-mine` passes both files on
that host (glibc 2.39; on a host whose libm differs it can refuse a rule, below). Its mine kit is
the one `acj-4-llm_0.15`, the default rule set of 0.15, was mined with (4,616 permissive rules
there).
The 0.14 artifact `acj-5-4-llm`, as mined by simplipy 0.14.0, held 138,651 rules in its f64 file
(`rules.json`) and 139,299 in its permissive file (`rules_corpus.json`); 0.15 refuses those files.
The exact mine configuration ships with the asset as `mine.yaml`, and `simplipy find-rules -e config.yaml -c mine.yaml -o rules.json -v --reset-rules`
reproduces the files byte-for-byte at the recorded environment. The
configuration format, annotated:

```yaml
# Special symbols available as expression leaves (beyond the dummy variables).
# <constant> is the wildcard that matches any fitted constant; the integer span
# matches the downstream vocabulary.
extra_internal_terms: ['<constant>', '(-10)', '(-9)', '(-8)', '(-7)', '(-6)', '(-5)',
                       '(-4)', '(-3)', '(-2)', '(-1)', '0', '1', '2', '3', '4', '5',
                       '6', '7', '8', '9', '10', 'np.e', 'np.pi',
                       'float("inf")', 'float("-inf")', 'float("nan")']

# Dummy variables for pattern slots: ceil(max_source_pattern_length / 2) — beyond
# that, a source can only repeat variables it already carries.
dummy_variables: 2

# Maximum number of tokens in a source (left-hand side) expression
max_source_pattern_length: 4

# Maximum number of tokens in a target (replacement) expression. The cap bounds
# only the candidate LIBRARY; acceptance is decided by mu(target) < mu(source),
# so a target may carry more tokens than its source and still certify.
max_target_pattern_length: 4

# Rows of the evaluation matrix (heavy-tailed mixture, drawn from `seed`)
n_samples: 1024

# Re-drawings of source constants per certification (guards against
# coincidental matches at particular constant values)
constants_fit_challenges: 16

# Optimizer restarts per constant fit (accounts for non-convergence)
constants_fit_retries: 16

# Acceptance tolerances (relative / absolute, per row). The rtol window is
# sensitivity-measured on the published mines: 1e-9 admits a tanh-saturation
# near-miss family (residuals ~2e-10, not sound), 1e-7 admits the next shelf
# AND degrades literal resolution; 1e-11 holds.
rtol: 1.0e-11
atol: 1.0e-12

# Evidence floor: minimum informative rows per certification (null = built-in)
min_informative: null

# Master seed: reproduces the entire mine, byte-for-byte
seed: 42

# Re-verify every mined rule on an independent evaluation matrix
confirm: true

# Tighten (rather than skip) sources the rules found so far already shorten
relaxed_kruskal: true

# Post-mine stages: the covered prune and sort promotion
prune: covered
promote_sorts: true

# Optional: the interval layer's subdivision node budget of the mine's scan
# (default 400,000). An exhausted search refuses its candidate; raise it when the
# sidecar's interval_undecided counters flag systematic exhaustion. Recorded in the
# sidecar. The judge and the engine's own answers always read the default.
# interval_node_budget: 800000

# Offer the permissive mine the finished strict file through its proposal lane (the
# default); its sidecar pins the file.
offer_final_rules: true

# Optional: the per-length operator set. An operator named here appears only in
# sources and candidates of at most that many tokens (here: three mined through
# length 4 and not at length 5); the others appear at every length. An operator
# bounded at 0 is supported and not mined: the engine reads, evaluates, prices and
# writes it, and no rule mentions it, so no answer introduces it (the 0.15 and 0.16 mines
# leave out erfc, whose 1 - erf(u) spelling loses its digits past u = 6, and
# harmonic, which no expression over the other operators spells). The mine's
# cell, where overlaps are completed and demanded, is the universe this gives.
# Recorded in the sidecar's parameters, with the mined operators
# (`mined_operators`); a checkpoint written under another setting is not resumed.
# operator_max_length: {erfc: 0, harmonic: 0, bessely: 4, besseli: 4, besselk: 4}

# Optional: LLM/human-proposed rules, certified against the mined state at the
# end of the run (see "LLM-proposed rules" below). Paths starting with ./ are
# resolved relative to this config file. The published artifact's LLM lane is
# this key, enabled in its shipped mine.yaml.
# proposals: ./llm_proposals.json
```

With these leaves and acj-4's 23-operator set (17 unary and 6 binary operators) the
complete universes through length 4 hold 413,772 sources
(29 / 493 / 13,427 / 399,823 at lengths 1–4), the enumeration is cross-checked
against the counting recurrence, and the length-4 tier dominates the cost of a full mine of
this cell. The 36-operator vocabulary of 0.15 and 0.16
has more operators, so its universes, and its mines, are larger. Cost climbs
steeply with either cap. Length 5 — the source tier of `acj-5-4-llm` — adds
roughly 13 million sources, and the target cap sizes the candidate library every
source is judged against.
Progress, per-length rule counts, judge rounds and universe coverage are printed as
the mine advances, and the checkpoint is updated after every completed length.

### A length mined across machines

The first scan of a length, the part of a mine that grows with the universe, can run in
shards on several machines. A source's first pick is a function of the source, its index in
the miner's class order and the rules of the shorter lengths, so the shards' picks together
are the single machine's scan, and the merge runs the rest of the length (the judge loop from
those picks, re-scanning what it refuses) and of the mine as one machine does. The files and
their sidecars equal a single-machine mine's, save the timings and the `resumed` record of the
runs. Every run is the same command with one more option:

```sh
simplipy find-rules -e config.yaml -c mine.yaml -o rules.json --reset-rules --stop-after-length 4
simplipy find-rules -e config.yaml -c mine.yaml -o rules.json --reset-rules --shard 0/200   # ... to 199/200
simplipy find-rules -e config.yaml -c mine.yaml -o rules.json --reset-rules --merge --stop-after-length 4
```

The first run mines the first mode not yet finished through length 4 and leaves its
checkpoint. Shard `i/n` scans every `n`-th source of length 5 from `i`, judges what the first
judge round asks of its picks, and writes `rules.json.shard-5-<i>-of-<n>.json`; it reads the
checkpoint (or `--from-checkpoint FILE`) and the finished files of the modes before it, on
any machine with the environment the checkpoint records. The merge refuses a missing shard, a
shard given twice and a shard of another mine, mode, length or split; a shard that died is run
again alone. Run with `--stop-after-length 4`, the merge then mines the next mode to the same
point, and the same three steps split its length 5.

The judge loop's re-scans can be split the same way. A re-scan's pick is a function of the
source, its index, the targets excluded for it and the rules of the shorter lengths, so with
`--split-loop` the merge ends after a judge round that leaves sources to re-scan, its
checkpoint holding the loop, and the same two commands run the round:

```sh
simplipy find-rules -e config.yaml -c mine.yaml -o rules.json --reset-rules --merge --split-loop --stop-after-length 4
simplipy find-rules -e config.yaml -c mine.yaml -o rules.json --reset-rules --shard 0/200   # ... to 199/200
simplipy find-rules -e config.yaml -c mine.yaml -o rules.json --reset-rules --merge --split-loop --stop-after-length 4
```

Shard `i/n` then re-scans every `n`-th of the round's sources from `i` and writes
`rules.json.shard-5-round-<r>-<i>-of-<n>.json`; the merge refuses a shard of another round as
it refuses one of another mine, judges the next round, and ends again while a round leaves
sources to re-scan. A run without `--shard` or `--merge` re-scans the round itself, so a split
loop can be finished on one machine after any round. The files and their sidecars still equal
a single-machine mine's. The contract judge's worker processes (`--judge-processes`, default
4) change neither: what a worker's judgments move in the sidecar's miss counters is counted as
the parent's.

## Verifying a mine

`simplipy verify-mine` checks one mined file against the re-mine gates in its own mode:

```sh
simplipy verify-mine rules_permissive.json --mode permissive -e config.yaml
```

| gate (info only) | holds when (info only) |
|---|---|
| `sidecar` | the provenance sidecar lies beside the file and records a final, uninterrupted mine of the file's mode |
| `file` | the file is the one the sidecar describes: its bytes' sha256 (`resume.rules_sha256`), its rule count and its count per left-side length (`progress`) are the recorded ones |
| `rules` | the file holds rules |
| `twin_shadow` | no row is one the mode's load mints anyway from another row's orientation twin |
| `engine_owned_law` | no rule respells one canonical state or states the distributive law as the search factors (a sign pull such as `neg sin _0 -> sin neg _0` still passes) |
| `unlicensed` | every file spelling and every served entry carries a judged tier the mode licenses |
| `preempted` | no ground rule is one the rule-less engine already performs, such as a ground fact it folds (`log (-3) → nan`) |
| `dead` | every rule is live: on each generic instance of its left side (each placeholder a fresh variable, a wide one also `1/(x + x')`, with a variable of its own), the engine holding the file reaches the right side or below, so no rule is shadowed by another that takes its instance and ends dearer |
| `overlaps` | where two rules overlap at an instance (their left sides unify) and the two paths end in different states, the rule between them that the judge licenses is in the file, within the mine's cell (a completion source no longer than the mine's sources, holding no operator its `operator_max_length` keeps out of that length and no literal its universe's leaves lack); the overlaps whose completion the judge refuses are listed with its tier and verdict, and those whose licensed completion the mine's acceptance refuses with the check's name (`dead`: it would never fire on its own instance; `overlaps_refused`, counted by name in `overlaps_refused_by`), those beyond the cell are counted, those whose source the mint refuses as undecided (a variable-free source holding a head the interval layer cannot enclose, `besselj(<constant>, acos(0))`) are listed as left undecided (`overlaps_undecided`), and in `strict` those whose licensed completion the mine's row agreement refuses on the mine's rows (an identity whose rounding a function magnifies past the mine's tolerances, which stays permissive's) are listed as left unjoined by the prefilter (`overlaps_prefilter`); none of these fails, and a licensed completion missing for no named reason does |
| `translation` | the mode's load subsumes and drops nothing |
| `fingerprint` | the sidecar's measure record prices every probe as this engine does |
| `env_switches` | the mine ran, and the check runs, with no `SIMPLIPY_*` switch set |
| `operators` | the operator table given is the mine's: its operator names are the ones the sidecar records and, where the sidecar records the table's digest (`operators_digest`, family and slow included), the digest is this table's |
| `offered` | (`permissive` only) the sidecar pins the strict file the mine was offered, and it lies beside the file with the pinned sha256 |
| `covers_strict` | (`permissive` only) the file covers the pinned strict file, as permissive includes strict: on each strict rule's generic instance (each placeholder a fresh variable), the engine holding the file answers with something no dearer, in permissive's price, than the rule's right side; a rule of tier `strict` is owed nothing |
| `unmined` | no rule mentions an operator the mine does not mine (bounded at 0 in the sidecar's `operator_max_length`) |
| `ground_exact` | every ground rule holds in the file's mode by the ground evaluator the engine and the judge read: in `strict` its two sides are the same double, or the reals give them one value and float64's two values agree in kind (`exp(sin(np.pi)) -> 1` holds, 1.0000000000000002 and 1.0 both being finite), in `permissive` the table's two values agree at float resolution (`0*tan(asin(1)) -> 0` fails: the left side has no value) |
| `basis` | the sidecar records one basis per rule of the file, `proved` or `evidence`, and each is the basis the judge gives the rule again here |

It prints one line per gate and exits non-zero when any gate fails (`--report` writes the
full report as JSON). `--judge-fail-s` sets how many seconds one judgment may run before the
check stops (600 by default, below), for every judgment the gates make; a longer limit changes no
verdict, it only waits longer for one. `simplipy.mining.verify_mine` is the same check from Python
(`judge_fail_s=`).

Each judgment runs under the mine's watchdog: a judgment that runs past 600 s (`judge_fail_s`)
stops the check with `the judgment of ... ran past 600 s (judge_fail_s)`, rather than file a
verdict the clock decided, and the gates after it do not run. Verifying `acj-4-llm_0.16`'s
permissive file judges two `besselk` rules whose argument is a large constant,
`besselk(x, cosh(8)) -> 0` and `besselk(x, sinh(8)) -> 0` (an argument near 1490). These are
its slowest judgments, and each uses a small part of that limit on a fast desktop processor
core. On a slow machine, `--judge-fail-s` gives every judgment longer.

The verdict is the host's: the judge reads float64 through the libm of the host it runs on, and
the file's rules are certified against the libm of the host that mined them, which the sidecar
records (`host`, `environment.libc`, `environment.libm_fingerprint`). On a host whose libm rounds
a function differently, `verify-mine` refuses the rules that disagree there: on glibc 2.43 it
refuses 3 of `acj-4-llm_0.16`'s 3,963 strict rules, mined on glibc 2.39, `floor(acosh(cosh(x))) -> floor(abs(x))`, `1/cos(atan(x)) -> cosh(asinh(x))` and
`max(x, acosh(x)) -> cosh(acosh(x))`
(glibc 2.43 gives `acosh(cosh(1.0))` = 0.9999999999999999, so float64's `floor(acosh(cosh(1)))` is
0 there, and the rule gives 1). On glibc 2.39, the libm the sidecars record, both files pass every
gate. Run `verify-mine` on a host with the recorded fingerprint; it prints both fingerprints and
whether they match before its gate lines, so a reader of a failing gate sees a host difference
first. Loading a strict rule file whose sidecar records another fingerprint than the host's
warns (a `RuntimeWarning`, once per process and file; the engine loads).

## LLM-proposed rules

Mining guarantees completeness where enumeration (or sampling) reaches, but the
source universe grows by a factor of about forty per token (23,374 sources of length 3
and 938,440 of length 4 in 0.15's vocabulary), so the
*mathematically salient* long identities sit far beyond any enumerable horizon:
`sin²x + cos²x → 1` is a nine-token source in this vocabulary
(`+ pow sin x 2 pow cos x 2`). A language model,
by contrast, can name such identities directly. SimpliPy therefore supports a complementary channel:

**an LLM proposes candidate source expressions; the engine certifies them with the
exact same gates as mined rules.** Proposals only ever add source expressions, so a
certified proposal is precisely as sound as a mined rule. The LLM's correctness is
never trusted, only its taste in candidates. Wrong proposals cost their certification and
are rejected.

### The reproduction path: `proposals:` in the find-rules config

The channel is wired into the miner itself, so reproducing a mined-plus-proposed
ruleset is **one config and one command**: add a `proposals:` key to the find-rules
YAML and run `find-rules` as usual.

```yaml
# ... the mining configuration from above ...
proposals: ./llm_proposals.json
```

The proposals file is a JSON object with a `"proposals"` key whose entries carry a
`"source"` (a prefix token list) and an optional `"target"` (a prefix token list, used
as the certification *hint*); any other keys (`why`, `family`, `tier`, ...) are
ignored. A bare list of such `{source, target?}` objects is accepted too.

```json
{"proposals": [
  {"source": ["+", "pow", "sin", "x0", "2", "pow", "cos", "x0", "2"],
   "target": ["1"]}
]}
```

```sh
simplipy find-rules -e "path/to/my_config.yaml" -c "path/to/create_my_config.yaml" -o "path/to/my_rules_strict.json" -v --reset-rules
```

After the mining length loop completes and before the optional prune, every proposal is certified against
the just-mined rule state with the exact machinery of the mine: the same evaluation
matrices, constant challenges, tolerances, and seeds derived from the master `seed`.
A proposal the mined rules already shorten is skipped exactly like an
already-reducible source, and a certified proposal joins the ruleset through the same
deduplication path (per canonical source, the target lower in the mode's ordering).

Each proposal ends in exactly one of five outcomes — `certified` (joined the
ruleset and is in the file), `certified_then_dropped` (certified, then removed by a later
stage, which the sidecar names), `already_covered` (the mined rules already shorten it),
`rejected` (invalid, no shorter equivalent found, or failed numerical verification), or
`duplicate` (certified, but canonically identical to an earlier certified proposal)
and the provenance sidecar records the proposals file, its sha256, and the
per-outcome counts. The pass is deterministic: proposals are processed in file order
with content-derived per-proposal seeds, so editing the file never rerolls the
certification of untouched proposals, and two runs from the same seed and file are
byte-identical.

### Programmatic alternative: `certify_rules`

To certify proposals against an already-built engine without re-mining, use the
`certify_rules` API directly:

```python
import simplipy as sp
from simplipy.utils import deduplicate_rules

engine = sp.SimpliPyEngine.load("acj-4-llm_0.16", install=True)

proposals = [
    ["+", "pow", "sin", "x0", "2", "pow", "cos", "x0", "2"],           # sin^2 + cos^2
    ["*", "2", "*", "sin", "x0", "cos", "x0"],                         # 2 sin cos
    ["-", "pow", "+", "x0", "x1", "2", "pow", "-", "x0", "x1", "2"],   # (x+y)^2 - (x-y)^2
]
hints = [None, None, ["*", "4", "*", "x0", "x1"]]  # optional target suggestions

extra_terms = ['<constant>', '0', '1', '(-1)', 'np.pi', 'np.e']  # target vocabulary
certified = engine.certify_rules(proposals, hints, mode="strict",
                                 extra_internal_terms=extra_terms, verbose=True)
# certified: a list of CertifiedRule(source, target, certificate, mode, basis), each
# licensed in the mode it was certified in ('minimal' | 'verified'; 'proved' | 'evidence')

dummies = ["x0", "x1"]
engine.simplification_rules = deduplicate_rules(   # the strict set takes the strict certificates
    engine.simplification_rules + [(r.source, r.target) for r in certified], dummies,
    engine=engine, rule_mode="strict")  # keys on the mode's internal form, not the spelling
engine.compile_rules()
```

`mode` is required: the chain runs in that mode (its serve answer is the mark, its canon
reads the sources, its numerics accept), and the judge keeps only rules whose tier
that mode licenses, so a rule certified in `permissive` (`atanh(tanh(x0)) -> x0`) belongs in
`permissive_simplification_rules`, never in the strict set. Each result carries its `basis`:
`'proved'` where an exact route proves it in the mode, `'evidence'` where it holds at every
point the judge read.

For each proposal, `certify_rules` checks validity, searches the complete candidate
library for a certified-**minimal** target (a source the engine already reduces is
still searched — coverage is decided by the search, with the engine's own result as
the ordering mark to beat), and re-verifies the winning pair on an independent
evaluation matrix. If no library-sized target exists, an optional per-proposal
**hint** is verified instead — sound, but marked `'verified'` rather than `'minimal'`
since no shorter form was ruled out. Targets certified this way may have any
length; what is enforced is the serve-time reduction ordering — the target must
price strictly below the source's mark. Finally, every accepted pair is
re-judged by the independent symbolic verifier (`verify_ruleset`, the
precision-stability discriminator) and KILLs are dropped — the instrument that
separates true exact identities from impostors below every usable numeric tolerance,
such as `tanh(exp(e)) → 1`, false by a stable `1.37e-13`. The mining channel above
runs this same chain per proposal; the only difference is bookkeeping (the mine's
matrices and seeds, and the provenance record).

### How we use this (and what to expect)

The rule packs for the earlier `acj-4-3-llm` engine asset were proposed by two
independent language models under the frozen prompt spec shipped with the asset,
prompted with the
exact grammar (the operator inventory, the leaf symbols including the `<constant>`
wildcard, prefix arity rules, and a source-length window) and split across identity
families — trigonometric, hyperbolic, exponential/logarithmic, algebraic cancellations,
powers and roots, constant arithmetic, multi-variable symmetry, and special values —
with each family asked to enumerate systematically and to include operand-order and
factored variants as separate entries (rule matching is syntactic, so distinct tree
spellings of one identity are distinct rules).

Observed on the published batch (recorded in its provenance sidecar): 169 proposals
from the two models; 73 certified against the freshly mined state — 54 served after
the covered prune and sort promotion, 19 dropped by those later sound stages — 26
already covered by the mine, 70 refused by the gates, and none lost to numerical
confirmation. Generating a wave takes minutes; certification runs at roughly 1–2
seconds per proposal, and the certified rules land at source lengths beyond the
mine's enumerated horizon.

## Replicating a large ruleset end to end

1. **Propose** long identities with an LLM of your choice, prompting with your engine's
   grammar; ask for systematic family-by-family enumeration and tree-spelling variants.
   Save the proposals as a JSON file (either schema above).
2. **Mine + certify** with the configuration above, including its `proposals:` key —
   one command (`simplipy find-rules ...`) runs the mine and then certifies every
   proposal against the freshly mined state. Each sidecar records the wall time of each
   length of the published 4→4 mine over the 36 operators; the provenance
   sidecar records everything needed to reproduce the run from its seed,
   including the proposal file's sha256 and per-outcome counts.
3. **Post-process** (optional): `prune-covered-rules` / `resolve-rules`, below.

Steps 2–3 are deterministic given the seed and the proposals file; step 1 is
inherently not, so keep the proposals file under version control — it, not the model
transcript, is the reproducible artifact.

# Post-processing Rules

Two commands refine an existing rule set loaded from an engine and write the
result to a JSON file (they do not modify the installed asset in place):

```sh
# Remove rules that the remaining rules already cover compositionally
simplipy prune-covered-rules -e "acj-4-llm_0.16" -o "path/to/pruned_rules.json" -v

# Replace <constant> placeholders with concrete numeric values in all-numeric rules
simplipy resolve-rules -e "acj-4-llm_0.16" -o "path/to/resolved_rules.json" -v
```

- `-e` is the engine name (e.g. `acj-4-llm_0.16`) or a path to an engine configuration file
- `-o` is the output path for the post-processed rules
- `-v` enables verbose progress output

## Pruning rulesets

One prune shrinks a ruleset without changing what the engine can simplify:

- **`SimpliPyEngine.prune_covered_rules(rule_mode=...)`** (CLI: `prune-covered-rules`,
  which prunes the strict set) is the compositional prune: it removes any rule of the
  named mode's set whose effect the remaining rules achieve on their own. A rule is
  covered only if every instantiation variant of its source still reaches, in that mode,
  a state at most the corresponding target in the mode's serve ordering: each slot is
  instantiated as a distinct variable leaf, `<constant>` is kept literal so native
  constant folding cannot fake coverage, wide slots (`_`/`!`/`$` sigils) are additionally
  probed with composite subtrees, since leaf-only instantiation under-tests wide-sort
  claims, and in `permissive`, where every slot binds any subtree, each slot is also
  probed with the non-finite literals (`$0 / $0 → 1` takes `inf/inf` to `1` there, which
  permissive's constructor takes to `nan`).
  Rules are processed in source-length waves, longest first; each wave is tentatively
  removed and then repaired to a fixpoint against an engine rebuilt from the kept
  rules, so the result is deterministic for a given rule list and greedy: valid,
  not necessarily minimal.

The prune is also available at the end of a mine through the `prune` parameter:
`find_rules(prune='covered')`, or a `prune: 'covered'` key in the mine configuration.

Note that the covered prune trades ruleset size against one-step reachability: a
covered rule's source still simplifies at least as short, but possibly through
intermediate rewrites inside the same `simplify` call. When set-level closure
guarantees matter, re-verify the pruned engine on a benchmark corpus and check that no
meaningful fraction of outputs got longer.

# Managing Engine Assets

List the engines (and test-data assets) available on Hugging Face and which are
already installed locally:

```sh
simplipy list --type engine    # one line per asset; the descriptions are wrapped here
# --- Available engine assets ---
# - acj-4-llm_0.16  [installed]  Complete AC-judged rule mine of the 36-operator vocabulary
#                                (sources and targets to length 4) plus the LLM and manual
#                                proposal lane, every number one token: 3,963 strict rules
#                                (rules.json) and 4,635 permissive rules (rules_permissive.json),
#                                both files verified by verify-mine. The default engine of
#                                simplipy 0.16. Pairs with simplipy 0.16.
# - acj-4-llm_0.15               Complete AC-judged rule mine of the 36-operator 0.15
#                                vocabulary (sources and targets to length 4) plus the LLM and
#                                manual proposal lane: 3,963 strict rules (rules.json) and 4,616
#                                permissive rules (rules_permissive.json), both files verified by
#                                verify-mine. The default engine of simplipy 0.15. Pairs with
#                                simplipy 0.15.
# - base_0.15                    Bare 36-operator engine configuration of simplipy 0.15 (no rules):
#                                acj-4-llm_0.15's operator table and defined functions, the
#                                starting point for fresh mining. Pairs with simplipy >= 0.15.
# - ...                          (older assets remain listed for older installs, among them `base`,
#                                the 23-operator configuration of 0.12 to 0.14; an artifact mined
#                                for 0.15 refuses to load on 0.16, a rule file mined before 0.15
#                                on >= 0.15, a generation-1 artifact on >= 0.12)

simplipy list --installed        # only assets already downloaded
```

Install or remove an asset by name:

```sh
simplipy install acj-4-llm_0.16  # download an asset from Hugging Face (--force to reinstall)
simplipy remove acj-4-llm_0.16   # remove a locally installed asset
```

The same operations are available from Python (this is also what the engine loader uses under the hood):

<!-- docs-example: skip: cache-mutating -- uninstall/install rewrite the user's shared asset cache; each call is covered by tests/test_asset_manager.py -->
```python
import simplipy as sp

sp.install("acj-4-llm_0.16")    # download an asset from Hugging Face
sp.uninstall("acj-4-llm_0.16")  # remove a locally installed asset
sp.get_path("acj-4-llm_0.16", install=True)  # resolve a local path, installing if needed
```

`sp.SimpliPyEngine.load("acj-4-llm_0.16", install=True)` installs the engine
on demand as part of loading.