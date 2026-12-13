# Artifacts and assets

Every published engine asset carries `config.yaml` (the operator table and engine
configuration), the rule sets that config names. A mine produces one file per mode, the strict
file (`rules.json` in `acj-4-llm_0.16`) and `rules_permissive.json`, and the asset carries its
mine kit:
`mine.yaml` (the exact mine configuration) and the proposal file it names
(`acj-4-llm_0.16`: `llm_and_manual_proposals.json`, the 415 proposals the mine read, in its
order; the sidecars record its sha256). Each artifact is byte-deterministically reproducible from the config and
its kit with one `simplipy find-rules` command at the recorded environment
(see [environment qualification](../method/environment-qualification.md)). The rule-free
`base_0.15` carries its `config.yaml` alone: the operator table and defined functions of
`acj-4-llm_0.15` and `acj-4-llm_0.16`, naming no rule files, the starting point for a mine of your
own.


## The rule files

| file (info only) | mode (info only) | contains (info only) |
|---|---|---|
| `rules.json` (`rules_strict.json` by the mining convention) | `Mode.strict` (the default) | the rules that hold in strict: float64 reproduces them within 8 units in the last place, or they are true in the reals and float64 keeps every value's kind |
| `rules_permissive.json` | `Mode.permissive` | every rule that holds in permissive: every rule that holds in strict (permissive includes strict) but those of tier `strict`, whose float64 truth rests on a division by an exact zero, and the rules that agree with the reals' values up to float resolution or give a value where the input has none |

`config.yaml` names its rule files explicitly (`rules:` the strict file, `rules_permissive:`
the permissive one) and the loader serves whatever the config declares, whatever the files
are called: `acj-4-llm_0.16` publishes its strict file as `rules.json`, the name artifacts
carried before 0.15, and a mine of your own writes it where `find-rules -o` says
(`rules_strict.json` by convention, which names its sibling `rules_permissive.json`). The
`rules_permissive:` config key is optional (the
key `rules_corpus:` of earlier artifacts is read as it), and a mode naming no set of its own
serves the default (strict) set. A config naming a `rules_real:` set is refused: the real mode
is retired.

From 0.15 the loader refuses a rule file mined before 0.15, by the simplipy version its
provenance sidecar records: 0.15 changed the canonical forms, the measure and the rule judge.
The error names the version that mined the file. A rule file without a sidecar is a hand-made
set and loads. 0.16 serves the rule sets mined for it (`acj-4-llm_0.16`, the default) and
refuses those published for 0.15 by their `requires_simplipy` (below).

Loading is per-mode on request: `SimpliPyEngine.load(..., modes=('strict',))` builds only the
named sets, each compiled before `load` returns — the profile an inference worker runs — and any
other config-named set builds on its mode's first use, once, announced with one log record. The
default `modes='all'` builds everything. The peak RSS of a fresh process with `acj-4-llm_0.16`
(the installed wheel, Linux x86_64, Python 3.13):

| profile (info only) | peak RSS ↓ |
|---|---|
| `load(..., modes='all')` | about 112 MB |
| `load(..., modes=('strict',))` | about 95 MB |
| then the first `permissive` call, which builds its set | about 99 MB |

`engine.unload_mode(mode)` is the paired operational RAM knob: it drops that mode's built
structures (about 18 MB for the permissive set of `acj-4-llm_0.16`) and the mode's next use
lazily reloads them; the default strict set is always present and refuses to unload.

**The two files are the unit of mining, pinning and distribution.** One mine run writes
both, each mined in its own mode (see [How mining works](../rules.md#how-mining-works)),
and the byte-identity promise covers both: a re-mine at the recorded environment
reproduces them. Each file's sidecar records its own mine: the mode, how it accepted
(`acceptance`), per length the judge loop's rounds and exclusions (`per_length`), the
sources the judge loop gave up on (`given_up`), and the
file gates (`gates`: the rows dropped as unlicensed in the mode or as already performed by
its constructor) — a rule the mine finds and the mode does not license is recorded there,
never silently absent.

Verify a shipped artifact with `simplipy.verify.verify_artifact`, which sweeps each file
against its own mode's contract, and a freshly mined file with `simplipy verify-mine <file>
--mode <m> -e <engine>`, which also checks the re-mine gates (twin-shadowed rows, engine-owned laws,
translation, the measure fingerprint, environment switches; see
[Verifying a mine](../rules.md#verifying-a-mine)); its verdict is the host's, so run it on a
host with the libm fingerprint the sidecar records ([the host's libm](simplify.md#the-hosts-libm)).
Cleanliness is per mode:
`atanh(tanh t) → t` is exactly what belongs in `rules_permissive.json` and would be a
defect in the strict file.

The provenance
sidecar records how the ruleset came to be: the mine parameters, the core build stamp
(`core_build`: the compiled core's version, with its git revision where the build recorded one)
and the digests of the code that
mined it (`code_digest`: the compiled core and the package's sources), the environment (python,
platform, libc, numpy/scipy/mpmath versions, and a `libm_fingerprint` — a digest of a
fixed probe battery evaluated through the deployed folding path, so two sidecars are
comparable-or-not by inspection), the soundness state at mine
time (every `SIMPLIPY_*` variable set during the mine, recorded verbatim — no
artifact-affecting switch is read since 0.15 — and the interval layer's fail-closed miss
counters), and the
measure fingerprint (the μ constants and the probe values, priced in the file's own mode,
with a digest) — so artifacts mined under different orderings are distinguishable from
provenance alone. Each rule file has its own sidecar. Loading reads every
sidecar present and warns, naming the probes, when a recorded probe now prices
differently; a probe added after the file was mined is not recorded and not a mismatch.

## Defined functions

A config may define functions beside its operators. Each has a name, an arity and a definition
written in infix over the config's operators, its arguments written `_0`, `_1`, ...:

```yaml
defined_functions:
  sqrt:
    arity: 1
    definition: "rootn(_0, 2)"
  cot:
    arity: 1
    definition: "inv(tan(_0))"
  acot:
    arity: 1
    definition: "atan(inv(_0))"   # SymPy's convention: range (-pi/2, pi/2], acot(-1) = -pi/4
  sec:
    arity: 1
    definition: "inv(cos(_0))"
  csc:
    arity: 1
    definition: "inv(sin(_0))"
  asec:
    arity: 1
    definition: "acos(inv(_0))"   # SymPy's convention
  acsc:
    arity: 1
    definition: "asin(inv(_0))"   # SymPy's convention
  logn:
    arity: 2
    definition: "div(log(_1), log(_0))"   # base first, as numpy's np.emath.logn(n, x)
```

The config is a floor for what the engine supports, not a ceiling: a defined function is
supported without being mined. `read_infix`, the conversions, `is_valid` and
`masking.literal_sites` read its head and keep it as written (`to_infix(['sqrt', 'x0'])` is
`sqrt(x0)`, and `literal_sites` reads each argument in the role the definition reads it in);
`simplify`, `complexity`, `prettify`, `mask` and every evaluation read its definition, so `simplify('cot(x0)')` answers `1/tan(x0)`,
`simplify('sqrt(x0)')` answers what `simplify('rootn(x0, 2)')` answers, the mined rules of the
operators a definition applies (`rootn`, `tan`, `cos`, `sin`, `atan`, `acos`, `asin`, `log`) apply, and a value is the definition's, bit for bit. `written_complexity` prices
the head as written. A defined function is not an operator: it is in neither `operator_arity`
nor the operator table the miner, the monitor and the rule files' fingerprints read, so a mine is
the same with or without the section. A definition may call only the config's operators (never
another defined function) and hold numbers, `np.pi`, `np.e` and its arguments, each at least
once; a name that is already an operator or an alias is refused, when the engine is built. A
defined function takes any number of arguments, each written in the call, `_0` first. Every
config this repository ships defines these eight, writing `inv(y)` (the same as `1/y`, bit for bit)
so that an expansion holds no literal 1 a mask could read as a fitted constant.

### The logarithm to a base: `logn(n, x)`

`logn(n, x)` is the logarithm of `x` to the base `n`, the BASE FIRST, as numpy's
`np.emath.logn(n, x)`: its definition is `log(x)/log(n)`, so `logn(2, 8)` is 3 and
`simplify('logn(2, x0)')` is `log(x0)/log(2)`. A two-argument `log` stays refused
(`log(8, 2)` raises `ValueError: log takes 1 argument, got 2`): SymPy writes `log(x, b)` with the
value first, and a base-first `log` would read it silently as the other logarithm. Read SymPy's
`log(u, b)` as `logn(b, u)`.

Its values are the definition's. In float64 (`as_callable`, `evaluate_constants`, the core's
evaluators, `strict`'s reading) that is numpy's `np.log(x)/np.log(n)`, in this order, with numpy's
NaN, infinities and signed zeros:

| where (info only) | value (info only) |
|---|---|
| `x < 0` or `n < 0` (or either NaN) | NaN |
| `x = 0` (either sign; `log(x)` is `-inf`) | `-inf` for `n > 1`, `+inf` for `0 < n < 1`, `-inf` at `n = 1`, NaN at `n = 0` |
| `n = 0` (either sign; `log(n)` is `-inf`) | `-0.0` for `x > 1`, `+0.0` for `0 < x < 1`, `-0.0` at `x = 1`, NaN at `x = 0` and `x = inf` |
| `n = 1` (`log(n)` is `+0.0`) | `+inf` for `x > 1`, `-inf` for `0 <= x < 1`, NaN at `x = 1` |

In the reals (`permissive`, and the rule judge's real reading) `logn(n, x)` has the definition's
real value: `log(x)/log(n)` for `x > 0`, `n > 0` and `n != 1` (`logn(10, 1000)` is exactly 3,
where float64 computes 2.9999999999999996). The reals read `log(0)` as `-inf` too, so
`logn(n, 0)` is `-inf` for `n > 1` and `+inf` for `0 < n < 1`, and `logn(0, x)` is 0 for `x > 0`;
there is no value at `x < 0`, at `n < 0`, at `n = 1` (a division by an exact zero) and at
`n = x = 0`. So `simplify('logn(1, x0)', mode='permissive')` is `nan`, where `strict` answers
float64's `inf*log(x0)`.

`written_complexity` prices `logn` as written, its head once at log's tier (6 bits) plus its two
arguments: `logn(2, x0)` costs 14.585 bits where `log(x0)/log(2)` costs 26.585, and `logn(x0, x1)`
18 where `log(x1)/log(x0)` costs 30. `complexity`, like every canonical entry, prices the
definition's canonical form: 26.585 and 30 bits.

## Identity

An installed artifact is identified by its manifest `revision` (the pinned
upstream commit) and per-file `sha256` digests, enforced at install **and at
cache resolution**: a corrupted or swapped cached file makes resolution raise
rather than silently serve, and a partially-installed asset is correctly
treated as not installed.

A name alone resolves by the manifest's current state, and a mine published again under the
same name changes what it resolves to. The default engine does not: `SimpliPyEngine.load()` with
no engine resolves `simplipy.DEFAULT_ENGINE` by the manifest at the commit
`simplipy.DEFAULT_ENGINE_REVISION` names, the one the release was tested against (0.16:
`d060100ed656cf0d3720745586fb0c96babeeab6`, whose `acj-4-llm_0.16` entry records its files at
`e217114d1209100f592f1acc346eb24e89eb7de9`). The manifest is
read at that commit (from its local copy once the cache holds one), the files are installed at
the revision its entry records and checked against its digests, and an installed copy whose
files differ from that entry, such as a later mine installed by name or by another simplipy
version sharing the cache, raises `RuntimeError` naming both copies; it is neither loaded nor
replaced. Load it by name to use it, or install the pinned copy into another `local_dir`.
`get_path(name, manifest_revision=commit)` resolves any asset this way. A release that sets
`DEFAULT_ENGINE_REVISION` to `None` resolves its default by name like any other asset.

## Managing assets

```python
import simplipy as sp

engine = sp.SimpliPyEngine.load("acj-4-llm_0.16", install=True)   # resolve, installing on demand
```

<!-- docs-example: skip: cache-mutating -- installs into and removes from the user's shared asset cache -->
```python
sp.install("acj-4-llm_0.16")   # explicit install (alias of asset_manager.install_asset)
sp.get_path("acj-4-llm_0.16")  # resolve an installed asset to its entrypoint path
sp.list_assets("engine")       # list available and installed engine assets
sp.uninstall("acj-4-llm_0.16") # remove (alias of asset_manager.uninstall_asset)
```

An installed asset resolves without the network: `get_path` (and so `load`) reads the
local copy of the manifest, checks that the asset's files are present and their digests
match, and goes online only for an asset that is not installed or when no local manifest
exists (for the pinned default: no local copy of the manifest at its commit). Only a cold
cache with no network fails, loudly. Progress and failures are records on the `simplipy`
logger, not printed output.

## Compatibility

Compatibility is enforced at load, not documented and hoped for (`simplipy.compat`):
artifacts carry an `engine_generation` pin in `config.yaml` (generation 2 is the AC
engine's clean vocabulary: 23 operators through 0.14, 36 from 0.15), the package carries the
allowlist of generations it serves, and the refusal is mutual and actionable — a generation-1
artifact raises with `pin the legacy package to load it: pip install
"simplipy<0.12"`, and a too-new artifact points at upgrading simplipy. Configs
without a pin are classified by vocabulary: any retired hyper-operator token means
generation 1, so already-published legacy artifacts refuse without republishing.

Within a generation, canonical forms change between minor releases, and a rule file
is minimal and correctly ordered only under the forms it was mined with. A config may
therefore carry `requires_simplipy`, a PEP 440 specifier such as `">=0.16,<0.17"`: a
version outside it refuses to load the artifact with `IncompatibleArtifactError` and
names the pin to install. The miner records the specifier for the version that ran
the mine (its minor series) in the provenance sidecar, and the published config
carries it: `acj-4-llm_0.16`'s is `">=0.16,<0.17"`, as both its sidecars record, and
`acj-4-llm_0.15`'s is `">=0.15,<0.16"`, so 0.16 refuses it and names
`pip install "simplipy>=0.15,<0.16"`. The
rule-free `base_0.15` names no rule file, so it has no mined rules to guard and carries
none: it is a starting point for mines of later versions too. A pre-release counts as the
release it precedes, and a config without the key loads as before.

For a fleet operator, `simplipy.compat.SUPPORTED_ENGINE_GENERATIONS` is the
machine-readable statement of what this package loads, and
`IncompatibleArtifactError` is the exception to catch to distinguish "wrong
artifact generation" from an I/O failure. The full rules live on the
[compatibility policy](../compatibility.md) page.
