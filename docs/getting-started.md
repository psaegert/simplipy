# Getting started

## Install

```bash
pip install simplipy
```

Python ≥ 3.12. The package ships a required compiled Rust core
(`simplipy._core`); there is no pure-Python fallback. Rule mining and
verification are the only paths that use scipy and mpmath at runtime; plain
simplification touches only numpy (all three install as required dependencies).

## First simplification

```python
import simplipy as sp

engine = sp.SimpliPyEngine.load("acj-4-llm_0.16", install=True)   # the published default rule set

# Simplify infix expressions: a str in, a str out
engine.simplify('x3 * sin(<constant> + 1) / (x3 * x3)')
# -> '<constant>/x3'

# Pipelines carry expressions as prefix token lists; `simplify` answers in the
# form it was GIVEN
expr = ['/', '<constant>', '*', '/', '*', 'x3', '<constant>', 'x3', 'log', 'x3']

engine.simplify(expr)
# -> ['/', '<constant>', 'log', 'x3']            (explicit binary prefix: C/log(x3))

# To change the NOTATION, convert -- `to_infix` / `to_prefix` / `to_tagged` are pure
# syntactic conversions that never simplify -- and compose the two calls:
engine.simplify(engine.to_tagged(expr))
# -> ['<mul>', '<constant>', '<div>', 'log', 'x3', '</mul>']   (the native tagged form)

engine.to_infix(engine.simplify(expr))
# -> '<constant> / log(x3)'
```

`simplify`'s default `Mode.strict` is for expressions you will evaluate in float64. Each step it
takes either keeps float64's value within rounding (8 units in the last place) or is an identity
over the reals that keeps each value's kind (finite, the same infinity, or undefined); the
answer as a whole is not promised to evaluate like the input in float64. `log(exp(x0))` is
`x0`, where float64 gives `inf` past x0 = 709.78, and `floor(1 - exp(-200))` is `0`, where
float64 gives 1. Where only a step's answer overflows or
underflows, to an infinity, 0 or NaN that is not its true value, strict refuses the step. The
training-only `Mode.permissive` reads the reals' values and trades soundness for recall:
`atanh(tanh(t)) → t` is true for every real `t` yet returns `inf` in float64 once `tanh`
saturates to exactly `1.0` at large `|t|`, so strict does not serve it and permissive does.
Permissive does not promise float64's behaviour: `2*sin(x)*cos(x) → sin(2*x)` is in permissive
but not in strict, because `2*x` overflows for `|x| > 9e307`, where the answer is NaN while the
input is finite. Use strict when float64's range matters. The `real` mode is retired: naming it
raises. The
[simplification guide](guides/simplify.md) covers the modes, the search
budget, and the guarantee the engine actually makes.

`strict`'s rules are certified against float64 as the libm of the host that mined them computes
it; each rule file's provenance sidecar records that host and its libm (for `acj-4-llm_0.16`:
solomon, glibc 2.39, and `environment.libm_fingerprint`). A host whose libm rounds a function
differently can disagree with a rule at isolated points: glibc 2.43 gives `acosh(cosh(1.0))` =
0.9999999999999999, so float64's `floor(acosh(cosh(1)))` is 0 there, while the rule
`floor(acosh(cosh(x))) -> floor(abs(x))` gives 1 ([the host's libm](guides/simplify.md#the-hosts-libm)).
Loading such a file on a host whose libm has another fingerprint than the one its sidecar
records warns once (a `RuntimeWarning`), naming both fingerprints; the engine loads.

## Engine assets

Available engines can be browsed and downloaded from Hugging Face. The
asset manager handles listing, installing, and uninstalling (each asset is printed on one
line; the descriptions are wrapped here):

```python
sp.list_assets("engine")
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
```

`base_0.15` loads with a warning: an engine without rules parses, evaluates and
returns canonical forms, but no simplification rule ever fires. On 0.15 and 0.16, start a mine
of your own from `base_0.15`: `base` cannot read the thirteen operators 0.15 added.

Every published artifact is identity-pinned (a manifest revision plus
per-file sha256 digests, enforced at install and at cache resolution) — see
[Artifacts and assets](guides/artifacts.md). The default engine is pinned by the simplipy
release: `SimpliPyEngine.load()` with no engine reads the manifest at the commit
`simplipy.DEFAULT_ENGINE_REVISION` names (0.16: `d060100ed656cf0d3720745586fb0c96babeeab6`), so a later mine
published under the same name never replaces it, and an installed copy whose files differ
from that entry raises instead of loading. A name passed to `load` reads the current manifest.

## Where next

- [Upgrading to 0.16](upgrading.md) — for users of 0.15 and 0.14: what changes and what to do.
- [Simplifying expressions](guides/simplify.md) — modes, budget, the μ guarantee.
- [Masking](guides/masking.md) — literals → `<constant>` for models, done once, done right.
- [Mining rulesets](rules.md) — build your own artifact.
- [API reference](api.md) — the declared surface.
