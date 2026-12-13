# Compatibility policy

This page states what is stable, what may change, and how you will find out.
It binds to the declared public surface — the `__all__` declarations
introduced in 0.13.0.

## What is stable

The public API of `simplipy` is exactly the set of names declared in
`__all__` at the package root and in each public module. Those names, their
signatures, and their documented behaviour follow the versioning rules below.

Names *reachable* but not declared (helpers, `_`-prefixed modules,
`simplipy._core`, anything imported into a module's namespace from elsewhere)
carry no stability promise, whether or not a documentation generator has ever
rendered them. Being rendered in the API reference is not, and has never
been, a stability promise; 0.13.0 narrows the rendered surface to the
declared one.

The declared surface has three tiers:

- **Public** — stable under this policy.
- **Power-user** (`simplipy.verify`, `simplipy.promotion`, `simplipy.mining`,
  `codify`, `SimpliPyEngine.code_to_lambda`) — same stability rules, but each
  carries a documented sharp edge (environment qualification of verdicts,
  one-miner-per-process, compile-to-source semantics). Read the caveat before
  depending on behaviour details.
- **Internal** — everything else; may change or vanish in any release.

## Versioning

While the major version is 0: breaking changes to declared names happen only
at a **minor** version bump (0.x → 0.x+1) and are listed in the CHANGELOG under
"Changed"/"Removed". Patch releases (0.13.x) never break declared names or change
artifact semantics.

**Deprecation policy.** A removal is usually a hard cut, announced in the release that makes
it: the removed name or keyword raises from that release on, and the CHANGELOG's "Removed"
section and the tables below name the replacement. A rename may instead keep the old name
working for one minor release with a `DeprecationWarning`, as the `f64` → `strict` rename
did in 0.15 (removed in 0.16.0, below). No deprecation is running now.

Removed in 0.14.0:

- `simplipy.utils.numbers_to_constant` — warned since 0.12.0, announced for
  0.14.0 in the 0.13.0 changelog, removed here. Replacement:
  `simplipy.masking.mask(tokens, engine, policy)` or the `engine.mask` front
  door, with the policy that states the intent (`mask_all` for the legacy
  mask-everything behaviour, `mask_fittable` for what a constant optimizer can
  fit). The replacement is not a drop-in and is not meant to be: the removed
  helper classified by a bare `float()` probe, so it minted a
  finite-by-doctrine `<constant>` for `inf`/`nan`/`1_000` (now a loud
  `ValueError`) and walked past `np.pi`/`np.e` and the exact fraction `1/3`
  (now masked). Pass `collect=False` for the positional 1:1 substitution the
  helper approximated. Unaffected: `read_infix(..., mask_numbers=True)`,
  which shares the name but not the surface.

The default mode, for outputs evaluated in float64, is named `strict` from 0.15.0 (it was
`f64`). 0.15 read its earlier names with a `DeprecationWarning`; 0.16.0 removed them, and each
raises as an unknown name does:

| deprecated in 0.15.0, removed in 0.16.0 (info only) | replacement (info only) |
|---|---|
| `Mode.f64`, `Mode('f64')`, `Mode['f64']` | `Mode.strict` |
| the mode names `'f64'` and `'default'` (every entry that takes a mode, the CLI's `--modes`) | `'strict'` |
| a provenance sidecar recording the mode `'f64'` | a mine by 0.16, which records `'strict'` |

0.14.0 retired every alias that was outstanding then, so a name it retired raises rather
than warning:

| removed in 0.14.0 (info only) | replacement (info only) |
|---|---|
| `Mode.SOUND`, `Mode.LOSSY` | `Mode.strict`, `Mode.permissive` |
| `mode='sound'`, `mode='lossy'` | `mode='strict'`, `mode='permissive'` (matched case-insensitively) |
| `SimpliPyEngine.parse` | `read_infix` |
| `simplify(..., form=)` | convert first: `simplify(to_tagged(x))` |
| `simplify(..., node_budget=)` | `max_passes=` — it bounds outer rewrite passes, and never counted nodes |
| `SimpliPyEngine.load(path=)` | `load(engine=)` |
| `normalize_skeleton`, `normalize_expression` | `to_skeleton`, `to_expression`, which now require `engine=` |
| `masking.mask_values_keep_structure` | `masking.mask_fittable` (the same object throughout) |
| `utils.substitude_constants` | `utils.substitute_constants` |

`Mode` also stopped being an `IntEnum`, so `<` between modes raises `TypeError`: the
modes are an axis, not rungs of one ordering, and comparing them is a category error
rather than a question with a wrong answer.

Removed in 0.15.0, again without an alias cycle:

| removed in 0.15.0 (info only) | replacement (info only) |
|---|---|
| `Mode.real`, `mode='real'`, `rule_mode='real'` (every entry that takes a mode or a config: `simplify`, `load`, the verify APIs and CLIs, `find-rules`, the mining helpers, certification; masking and normalization take no mode) | `mode='strict'` for what the deployed float64 evaluator computes, `mode='permissive'` for training-corpus canonicalisation; naming the retired mode raises `ValueError` (`Mode.real` raises `AttributeError`) |
| a config's `rules_real:` key, `SimpliPyEngine(rules_real=)`, `real_simplification_rules` | none: a config naming a real set is refused; the artifact is the strict and the permissive file |
| `verify.verify_triple(f64, real, permissive)` | `verify.verify_artifact(strict, permissive)`; `verify_triple` raises |
| `complexity(..., canon=)` | `complexity(e, mode=m)` prices in mode `m`'s own reading; `simplipy.mining.cross_mode_complexity` compares answers across modes |
| `evaluate_constants(..., form=)` | it answers in the input's dialect; convert the answer with `to_infix`, `to_tagged` or `to_prefix` |
| `find_rules(..., save_every=)`, CLI `find-rules -s/--save-every` | drop the argument: the rule file is written once, when the mode's mine ends, and a mine checkpoints after every completed length |
| `explicit_constant_placeholders(..., convert_numbers_to_constant=)` | drop the keyword; decide which literals are fittable with `simplipy.masking` |
| `utils.remove_pow1` | none needed: it cleaned up generation-1 operators and had no caller |

Signatures changed in 0.15.0:

| changed in 0.15.0 (info only) | what to do (info only) |
|---|---|
| `SimpliPyEngine.prune_covered_rules(..., rule_mode=)` | the keyword is required: `'strict'` or `'permissive'` |
| `utils.deduplicate_rules(..., rule_mode=)` | the keyword is required, as above; the kept target is the one lower in that mode's serve ordering |
| `promotion.promote(..., rule_mode=)` | the keyword is required, as above |
| `simplify(..., max_passes=0)` | raises `ValueError` (it ran one pass); pass `max_passes=1` or leave the default |

0.15.0 also changes answers, prices and the rule files without renaming anything: rule files
mined before 0.15 are refused at load, a fully numeric part is computed exactly, and both
modes write shared numbers once and polynomials expanded. [Upgrading to 0.16](upgrading.md)
lists these changes, and those of 0.16, and what to do about each.

Behaviour changes in 0.14.0 that are **not** deprecations, because no name changed:

- **`Mode.f64` no longer folds `sin(np.pi)` to `0`.** It is exactly `0` in mathematics
  and `1.2246467991473532e-16` in f64, so the rewrite changes what the deployed
  evaluator computes. It moves to `Mode.real` and `Mode.permissive`, which still fold it.
  102 rules are affected, nearly all of the same symbolic-cancellation family. (0.15's
  `Mode.strict` writes `0` again: a fully numeric part may be written as its real value where
  float64's value agrees with it in kind.)
- **`f64` mode does not keep your evaluation order.** The canonical form flattens sums and
  products into bags and re-emits them, and IEEE-754 addition commutes but does not
  associate. The association is deterministic and well-conditioned expressions keep
  their value; ill-conditioned ones may not.

Python ≥ 3.12 is supported. New minor releases may raise the
floor to the oldest Python receiving full upstream support ("new but stable"
policy).

## Artifacts

An installed artifact is identified by its manifest `revision` (the pinned
upstream commit) and per-file `sha256` digests, enforced at install and at
cache resolution. The engine refuses artifacts from unsupported generations:
`simplipy.compat.SUPPORTED_ENGINE_GENERATIONS` is the machine-readable
statement of what this version loads, and `IncompatibleArtifactError` is the
exception a deployment catches to distinguish "wrong artifact generation"
from an I/O failure.

Retired operator tokens (`simplipy.compat.RETIRED_OPERATOR_TOKENS`) are
refused at config load. A config that loads today keeps loading within the
same minor version.

Mined-artifact reproducibility is **environment-qualified**: a mine's
provenance sidecar records the engine build, the numeric environment
(including the libm fingerprint), and every `SIMPLIPY_*` variable set during the
mine. Byte-identical re-mines are promised only on an environment matching that
record — see [environment qualification](method/environment-qualification.md).
Evaluation depends on the platform in the last bits through the system libm.
The complex products and quotients inside `besselj`, `bessely` and `besselk`
are the core's own, the same on every platform; where a platform's scipy
divides complex numbers with another routine (LLVM's on macOS), these functions
differ from that scipy in the last bits (the same page has the details).
`strict`'s rules are certified against float64 as the libm of the host that mined them computes
it (the sidecar records the host and its `libm_fingerprint`; `acj-4-llm_0.16`: solomon, glibc
2.39), so on a host whose libm rounds a function differently a rule can disagree with float64 at
isolated points, and `verify-mine` there refuses it
([the host's libm](guides/simplify.md#the-hosts-libm)). Run `verify-mine` on a host with the
recorded fingerprint. Loading a strict rule file whose sidecar records another fingerprint
than the host's warns (a `RuntimeWarning`, once per process and file; the engine loads), and
`verify-mine` prints both fingerprints and whether they match before its gate lines.

## Environment variables

No environment variable changes what the core mines, certifies or serves:
`simplipy.engine.ARTIFACT_ENV_SWITCHES`, the registry of such switches, is empty.
A mine still records every `SIMPLIPY_*` variable set while it runs (the inert
ones excepted) in its
provenance sidecar, and `simplipy verify-mine` requires that record to be empty.
`SIMPLIPY_TRUSTED_MODULES` extends the realization trust model as documented.
All other `SIMPLIPY_*` switches are observability/debug knobs: undocumented and
unstable. See [environment variables](environment.md).

