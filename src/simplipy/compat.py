"""Artifact-generation compatibility: the load-time allowlist.

An engine ARTIFACT (a config + mined ruleset) belongs to a GENERATION:

* **Generation 1** -- the retired hyper-operator vocabulary era (``mult2..5``,
  ``div2..5``, ``pow2..5``, ``pow1_2``/``pow1_4``): the ``2-1``/``3-2``/``4-3``
  artifacts and the ``dev_7-*`` development engines, mined by simplipy <= 0.11.
  Their pattern rules predate the certificate sorts and the AC core's unified
  representation makes spellings reachable on which those rules are unsound --
  serving them on this engine is exactly the configuration the compatibility
  matrix forbids.
* **Generation 2** -- the AC-engine era (the clean vocabulary, 23 operators through
  0.14 and 36 from 0.15): the ``acj-*`` family, mined by simplipy >= 0.12, and the
  rule-free ``base`` and ``base_0.15`` configs.

The rule is MUTUAL: this package loads only the generations in
:data:`SUPPORTED_ENGINE_GENERATIONS`, and an artifact declaring a NEWER generation
than this package knows refuses too (a future generation-3 artifact must not serve
on generation-2 code). Artifacts declare their generation explicitly with an
``engine_generation`` key in ``config.yaml``; the DECLARATION IS AUTHORITATIVE.
Configs published before the key existed are classified by their operator
vocabulary instead (any retired token present = generation 1) -- which covers
every already-published legacy artifact without republishing, while custom
configs whose vocabularies legitimately reuse retired names (mining universes,
test tables) opt in by declaring ``engine_generation: 2``. The threat model is
ACCIDENTAL cross-generation use; hand-editing a legacy artifact's declaration is
deliberate tampering and out of scope.

Enforcement lives at the ARTIFACT-LOADING boundary (:meth:`SimpliPyEngine.from_config`,
:meth:`SimpliPyEngine.load`). In-memory construction from a raw operator dict is
deliberately NOT gated: custom vocabularies are a feature, and the conversion layer
legitimately hosts the retired vocabulary as an INPUT language (legacy spellings
parse as sugar; no projection emits them). Asset MANAGEMENT (``install``/``list``/
``get_path``) is not gated either -- mirroring or inspecting a legacy artifact is
fine; serving it is not.

Within a generation the canonical forms still change between minor releases, and a
rule file is minimal and correctly ordered only under the canonical forms it was
mined with. A config therefore may also carry ``requires_simplipy``, a PEP 440
specifier naming the simplipy versions that serve it. The miner derives it from the
version that ran the mine (:func:`requires_simplipy_specifier`: that version's minor
series, ``>=X.Y,<X.(Y+1)``) and records it in the provenance sidecar, and the
published config carries it (``acj-4-llm_0.15``: ``>=0.15,<0.16``). A config that names
no rule file has no mined rules to guard and carries none (``base_0.15``, a starting point
for mines of later versions too). A pre-release is judged as the release it precedes, so
the development builds of a release serve the artifacts mined for it. A config
without the key predates it, or names no rule file, and loads as before.

From 0.15 a rule FILE mined before :data:`RULES_MINED_SINCE` is refused at the same
boundary, by the version its provenance sidecar records (:func:`check_rule_file`): 0.15
changed the canonical forms, the measure and the rule judge, and serves only the rule sets
mined for it (``acj-4-llm_0.15``, the default; ``acj-5-4-llm_0.15`` follows in 0.15.1). A rule
file without a sidecar is a hand-made set and loads.
"""

from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

__all__ = [
    "ENGINE_GENERATION",
    "SUPPORTED_ENGINE_GENERATIONS",
    "RETIRED_OPERATOR_TOKENS",
    "GENERATION_1_ASSET_NAMES",
    "IncompatibleArtifactError",
    "infer_generation",
    "check_config",
    "check_asset_name",
    "requires_simplipy_specifier",
    "RULES_MINED_SINCE",
    "check_rule_file",
]

#: The generation of THIS package's engine.
ENGINE_GENERATION = 2

#: Generations this package agrees to load. A one-element set today; a future
#: engine generation extends it only if it genuinely serves older artifacts soundly.
SUPPORTED_ENGINE_GENERATIONS = frozenset({2})

#: The retired hyper-operator vocabulary (deleted from the engine in 0.12.0). The
#: real odd roots ``pow1_3``/``pow1_5`` are retired WITH the family: the built-in
#: ``rootn(x, n)`` is their generation-2 replacement (the same signed-root function),
#: and the legacy spellings survive only as input-side sugar the parser accepts --
#: no generation-2 config declares them as operators.
RETIRED_OPERATOR_TOKENS = frozenset({
    "mult2", "mult3", "mult4", "mult5",
    "div2", "div3", "div4", "div5",
    "pow2", "pow3", "pow4", "pow5",
    "pow1_2", "pow1_3", "pow1_4", "pow1_5",
    # The identity/reciprocal sugar spellings.
    # A config declaring them was ACCEPTED while the parser unconditionally
    # rewrote their tokens away on input -- one engine, two answers for
    # one expression. Refused at load like the rest of the family; the parser
    # contract (legacy INPUT rewriting) is untouched.
    "pow1", "pow_1",
})

#: Published asset names known to be generation 1 -- refused by name BEFORE any
#: download, with the actionable pin in the message. Names outside this table are
#: still classified after resolution via the config-level checks.
GENERATION_1_ASSET_NAMES = frozenset({
    "2-1", "3-2", "4-3",
    "dev_7-2", "dev_7-3", "dev_7-3_numeric",
})

_PIN_HINT = 'pin the legacy package to load it: pip install "simplipy<0.12"'


class IncompatibleArtifactError(ValueError):
    """An artifact and this simplipy generation refuse each other at load."""


def infer_generation(operators: dict[str, Any]) -> int:
    """Classify an operator vocabulary: any retired hyper-operator token present
    means generation 1; a clean vocabulary is generation 2."""
    return 1 if RETIRED_OPERATOR_TOKENS & set(operators) else 2


def check_config(config: dict[str, Any], source: str) -> None:
    """Refuse a config whose artifact generation this package does not serve.

    The explicit ``engine_generation`` declaration is authoritative when present;
    an un-declared config is classified by its operator vocabulary
    (:func:`infer_generation`). A generation outside
    :data:`SUPPORTED_ENGINE_GENERATIONS` refuses with the actionable direction.
    """
    operators = config.get("operators") or {}
    declared = config.get("engine_generation")
    # bool is excluded explicitly: isinstance(True, int) holds in Python, so a YAML
    # `engine_generation: true` would otherwise classify as generation 1 and produce a
    # nonsense "generation True" refusal message instead of naming the malformation.
    if declared is not None and (isinstance(declared, bool) or not isinstance(declared, int)):
        raise IncompatibleArtifactError(
            f"{source}: malformed engine_generation {declared!r} (expected an integer)")

    if declared is not None:
        generation, evidence = declared, "declares"
    else:
        generation, evidence = infer_generation(operators), "carries"
    if generation in SUPPORTED_ENGINE_GENERATIONS:
        _check_requires_simplipy(config, source)
        return
    if generation < ENGINE_GENERATION:
        retired = sorted(RETIRED_OPERATOR_TOKENS & set(operators))
        detail = f" (retired operators: {', '.join(retired)})" if retired else ""
        raise IncompatibleArtifactError(
            f"{source} {evidence} engine generation {generation}{detail}: this artifact "
            f"was mined for the retired hyper-operator vocabulary and is served only by "
            f"simplipy <= 0.11 -- {_PIN_HINT}. simplipy {_package_version()} serves "
            f"generation(s) {sorted(SUPPORTED_ENGINE_GENERATIONS)} "
            f"(the acj-* artifact family).")
    raise IncompatibleArtifactError(
        f"{source} {evidence} engine generation {generation}, newer than this package "
        f"(simplipy {_package_version()} serves generation(s) "
        f"{sorted(SUPPORTED_ENGINE_GENERATIONS)}): upgrade simplipy to load it.")


def requires_simplipy_specifier(version: str | None = None) -> str:
    """The ``requires_simplipy`` specifier for rules mined by simplipy ``version``.

    The minor series of that version, ``>=X.Y,<X.(Y+1)``; ``version`` defaults to the
    running package. ``0.15.0.dev2`` and ``0.15.3`` both give ``>=0.15,<0.16``.
    """
    release = Version(version if version is not None else _package_version()).release
    major, minor = release[0], (release[1] if len(release) > 1 else 0)
    return f">={major}.{minor},<{major}.{minor + 1}"


def _check_requires_simplipy(config: dict[str, Any], source: str) -> None:
    """Refuse a config whose ``requires_simplipy`` excludes this package's version.

    An absent key is a config published before the key existed and is not checked.
    A pre-release is judged as the release it precedes (``0.15.0.dev2`` as ``0.15.0``).
    """
    declared = config.get("requires_simplipy")
    if declared is None:
        return
    try:
        # An empty specifier admits every version, which no mine means: it is malformed.
        if not isinstance(declared, str) or not declared.strip():
            raise InvalidSpecifier(repr(declared))
        specifier = SpecifierSet(declared)
    except InvalidSpecifier:
        raise IncompatibleArtifactError(
            f"{source}: malformed requires_simplipy {declared!r} "
            f"(expected a PEP 440 specifier such as '>=0.15,<0.16')") from None
    running = _package_version()
    try:
        version: Version | None = Version(running)
    except InvalidVersion:
        version = None
    if version is not None and all(_admits(spec, version) for spec in specifier):
        return
    raise IncompatibleArtifactError(
        f"{source} requires simplipy {declared}, and this is simplipy {running}: its "
        f"rules were mined under another version's canonical forms. Install a version "
        f"that serves it: pip install \"simplipy{declared}\"")


#: The oldest simplipy whose rule files this package serves: the release that changed the
#: canonical forms, the measure and the rule judge (and mined the rule sets again).
RULES_MINED_SINCE = "0.15"


def _rules_successor() -> str:
    """The engine mined for :data:`RULES_MINED_SINCE` that the refusals name: the default
    engine, :data:`simplipy.engine.DEFAULT_ENGINE`, read here so that switching the default
    switches the name the refusals give (one constant)."""
    from .engine import DEFAULT_ENGINE
    return DEFAULT_ENGINE


def check_rule_file(rules_path: str, source: str) -> None:
    """Refuse a rule file mined before :data:`RULES_MINED_SINCE`, by the simplipy version
    its provenance sidecar (``<rules_path>.provenance.json``) records. A file without a
    sidecar, or a sidecar without a version, is a hand-made set and is not checked.

    0.15 changed the canonical forms, the measure and the rule judge, so a rule set mined
    before it is neither minimal nor correctly ordered here, and some of its rules do not
    hold under 0.15's criterion: 0.15 serves only the rule sets mined for it."""
    import json
    import os
    sidecar = rules_path + ".provenance.json"
    if not os.path.exists(sidecar):
        return
    with open(sidecar) as f:
        record = json.load(f)
    mined = record.get("simplipy_version") if isinstance(record, dict) else None
    if not isinstance(mined, str):
        return
    try:
        release = Version(mined).release
    except InvalidVersion:
        raise IncompatibleArtifactError(
            f"{source}: the rule file '{rules_path}' records the malformed simplipy version "
            f"{mined!r} in its provenance sidecar") from None
    if release >= Version(RULES_MINED_SINCE).release:
        return
    raise IncompatibleArtifactError(
        f"{source}: the rule file '{rules_path}' was mined by simplipy {mined}, and simplipy "
        f"{_package_version()} serves only rule files mined by simplipy {RULES_MINED_SINCE} or "
        f"later (0.15 changed the canonical forms, the measure and the rule judge). Load the "
        f"engine mined for {RULES_MINED_SINCE}, SimpliPyEngine.load('{_rules_successor()}'), or "
        f"install the version that mined this file: pip install \"simplipy=={mined}\"")


def _admits(spec: Any, version: Version) -> bool:
    """Does one specifier admit the running ``version``? A pre-release is judged as the
    release it precedes, except by an exact pin of a pre-release (``==0.15.0.dev2``), which
    names that pre-release and admits it alone."""
    try:
        pins_prerelease = spec.operator in ('==', '===') and Version(spec.version).is_prerelease
    except InvalidVersion:  # a wildcard pin (`==0.15.*`) is a range
        pins_prerelease = False
    if pins_prerelease:
        return bool(spec.contains(version, prereleases=True))
    return bool(spec.contains(Version(version.base_version)))


def check_asset_name(name: str) -> None:
    """Refuse a KNOWN generation-1 asset by name, before any download."""
    if name in GENERATION_1_ASSET_NAMES:
        raise IncompatibleArtifactError(
            f"asset '{name}' is a generation-1 artifact (retired hyper-operator "
            f"vocabulary), served only by simplipy <= 0.11 -- {_PIN_HINT}. On this "
            f"version load an engine mined for it: SimpliPyEngine.load('{_rules_successor()}').")


def _package_version() -> str:
    try:
        from importlib.metadata import version
        return version("simplipy")
    except Exception:
        return "(unknown version)"
