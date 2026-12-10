"""Shared test helpers.

`require_or_skip` is the ONE asset gate for python suites: a missing staged asset
skips locally but FAILS under SIMPLIPY_TEST_REQUIRE_ASSETS (CI sets it right after
staging) -- a suite that silently skips in CI reports green while running nothing,
so the only honest failure mode is a loud one (mirrored from the
cargo side).

`construct_legacy_table` builds an engine over the GENERATION-1 (retired
hyper-operator) vocabulary from the IN-REPO fixture (`tests/fixtures/
legacy_vocab_config.yaml`, the dev_7-3 operator table verbatim, no rules, no asset
dependence) through RAW construction, the sanctioned in-memory
path. The public artifact-loading boundary (`from_config`/`load`) refuses
generation-1 artifacts outright (`simplipy.compat`); the
suites that legitimately need the legacy TABLE -- the conversion layer's
input-language tests and the chain-combining caps -- go through here instead, so
the refusal stays total on the public surface and no test downloads a legacy asset.

`tests/fixtures/vocab32/config.yaml` is the 32-operator TEST VOCABULARY (acj-4's operators plus
the nine 0.15 heads floor, ceil, max, min, mod, erf, harmonic, atan2 and besselj: the operators of
the retired working config acj2-4, unchanged). The suites that need an operator table and no rules
read it, so their inputs stay where they were pinned when the shipped vocabulary grows; the tests
of the SHIPPED configs read `assets/engines/acj-4-llm_0.16/config.yaml` (the 36 operators of 0.15
and 0.16).
"""
import os
import tempfile

import pytest

from simplipy import SimpliPyEngine
from simplipy.io import load_config

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'fixtures', 'legacy_vocab_config.yaml')


# THE LEGACY acj-4 CELL, pinned in the suites. 0.15 serves only the rule sets mined for it
# (`simplipy.compat.check_rule_file`), so the acj-4 and acj-4-3 rule files left the package for
# `tests/fixtures/`, and the suites read them through `legacy_from_config`, the explicit opt-in
# the public API does not offer.
_ACJ_REPO_DIR = os.path.join(os.path.dirname(__file__), 'fixtures', 'acj-4')
_ACJ_CACHE_DIR = os.path.join(os.path.expanduser('~'), '.cache', 'simplipy', 'engines', 'acj-4')


def legacy_from_config(config_path, **kwargs) -> SimpliPyEngine:
    """`SimpliPyEngine.from_config` for a config whose rule files were mined before 0.15 (the
    pinned acj-4 cell, a cached pre-0.15 asset): the public loader refuses them, and the suites
    that pin their verdicts opt in here, explicitly. A pre-0.15 config may name a set of the
    retired real mode, which every loader refuses: such a config is read through a copy without
    that key (`_without_the_retired_set`)."""
    return SimpliPyEngine._from_config(_without_the_retired_set(str(config_path)), legacy=True,
                                       **kwargs)


def _without_the_retired_set(config_path: str) -> str:
    """`config_path`, or, where it names a `rules_real` set, a copy of it without that key in a
    temporary directory, every other rule file named by its absolute path (so its provenance
    sidecar is read beside it)."""
    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if 'rules_real' not in config:
        return config_path
    del config['rules_real']
    base = os.path.dirname(os.path.abspath(config_path))
    for key in ('rules', 'rules_permissive', 'rules_corpus'):
        if config.get(key) and not os.path.isabs(config[key]):
            config[key] = os.path.normpath(os.path.join(base, config[key]))
    path = os.path.join(tempfile.mkdtemp(prefix='legacy-config-'), 'config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return path


@pytest.fixture(autouse=True, scope='session')
def _temporary_files_stay_in_the_pytest_tree(tmp_path_factory):
    """Every temporary file a test makes -- itself or through library code and spawned
    workers (``tempfile``, ``TMPDIR``) -- lands in pytest's own tmp tree, never in the
    system temp dir, and is cleaned up with it."""
    scratch = str(tmp_path_factory.mktemp('tempfile'))
    old_env, old_tempdir = os.environ.get('TMPDIR'), tempfile.tempdir
    os.environ['TMPDIR'] = scratch
    tempfile.tempdir = scratch
    yield
    tempfile.tempdir = old_tempdir
    if old_env is None:
        os.environ.pop('TMPDIR', None)
    else:
        os.environ['TMPDIR'] = old_env


def acj_asset_dir() -> str:
    """Directory of the acj-4 asset the suites run on: the pinned copy under
    `tests/fixtures/` when present, else the STAGED cache copy -- the same local-then-cache
    order as the rust test loader. The two are byte-identical, so the suites test the same
    engine either way. Its rule files were mined before 0.15: load it through
    `legacy_from_config`."""
    return _ACJ_REPO_DIR if os.path.isdir(_ACJ_REPO_DIR) else _ACJ_CACHE_DIR


def acj_config_path() -> str:
    return os.path.join(acj_asset_dir(), 'config.yaml')


def acj_rules_path() -> str:
    return os.path.join(acj_asset_dir(), 'rules.json')


def acj_corpus_rules_path() -> str:
    # the published acj-4 artifact predates the 'permissive' rename and ships the
    # file under its historic name; a re-mined cell ships the new one
    for name in ('rules_permissive.json', 'rules_corpus.json'):
        path = os.path.join(acj_asset_dir(), name)
        if os.path.exists(path):
            return path
    return os.path.join(acj_asset_dir(), 'rules_permissive.json')


def require_or_skip(path: str, why: str) -> None:
    if not os.path.exists(path):
        if os.environ.get('SIMPLIPY_TEST_REQUIRE_ASSETS'):
            pytest.fail(f'SIMPLIPY_TEST_REQUIRE_ASSETS is set but {why}')
        pytest.skip(why)


def require_torch():
    """torch, for the operators' torch branches: skipped where torch is not installed (`.[dev]`
    does not install it), and a FAILURE under ``SIMPLIPY_TEST_REQUIRE_TORCH``, which the CI job
    that installs CPU torch sets, so the torch tests cannot skip there silently."""
    try:
        import torch
    except ImportError:
        if os.environ.get('SIMPLIPY_TEST_REQUIRE_TORCH'):
            pytest.fail('SIMPLIPY_TEST_REQUIRE_TORCH is set but torch is not installed')
        pytest.skip('torch is not installed')
    return torch


def require_mode_sets(why: str = 'the acj-4 rule files are not staged') -> None:
    """Both rule sets of the acj-4 cell (f64, permissive), gated like every other staged
    asset: a missing file skips locally and fails under SIMPLIPY_TEST_REQUIRE_ASSETS."""
    for path in (acj_rules_path(), acj_corpus_rules_path()):
        require_or_skip(path, f'{why} ({os.path.basename(path)} is missing)')


# INTERIM PINS, until the acj-4 re-mine, which resets both lists to empty. The sign
# key (fewest signs, then outermost) and the one-bit sign moved the canon and the measure past the
# staged acj-4 asset, which was mined under the earlier ones, and the f64 load refuses exactly
# these rows of it:
#   * SUBSUMED (gate G2): a sign moved at an odd function, which the canon now places itself, a
#     product of two powers of e, which the product constructor merges (`exp(2)/e` is `e`), and
#     an inverse pair the constructor now collapses at every argument in f64 (`sinh(asinh(x))`,
#     whose rounding keeps the kind), and the absolute value of a power of a non-integer
#     exponent, which the canon reads as `>= 0` (`abs(rootn(x, -2))`, the power -1/2), so both
#     sides are one canonical state;
#   * UPHILL (gate G7): two rows whose sides now climb in price. A sign costs one bit wherever it
#     sits, so a negation standing alone pays no `Mul` head: `-exp(-x)` is cheaper than
#     `-1/exp(x)` and `-log(acos(x))` than `log(1/acos(x))`, where the two sides cost the same
#     before. G7 refuses only a rule whose sides climb; the rules whose two spellings cost the same
#     and which the sign key orders the other way load, and the runtime gate fires them only where
#     an application descends.
# The suites pin the counts and these rows, so any other drift still fails.
ACJ4_INTERIM_SUBSUMED = (
    ('neg asin _0', 'asin neg _0'), ('neg asinh _0', 'asinh neg _0'),
    ('neg atan _0', 'atan neg _0'), ('neg atanh _0', 'atanh neg _0'),
    ('neg sin _0', 'sin neg _0'), ('neg sinh _0', 'sinh neg _0'),
    ('neg tan _0', 'tan neg _0'), ('neg tanh _0', 'tanh neg _0'),
    ('sinh asinh _0', '_0'),
    ('abs rootn _0 (-10)', 'rootn _0 (-10)'), ('abs rootn _0 (-2)', 'rootn _0 (-2)'),
    ('abs rootn _0 (-4)', 'rootn _0 (-4)'), ('abs rootn _0 (-6)', 'rootn _0 (-6)'),
    ('abs rootn _0 (-8)', 'rootn _0 (-8)'),
    ('inv neg asin _0', 'inv asin neg _0'), ('inv neg asinh _0', 'inv asinh neg _0'),
    ('inv neg atan _0', 'inv atan neg _0'), ('inv neg atanh _0', 'inv atanh neg _0'),
    ('neg rootn _0 3', 'rootn neg _0 3'), ('neg rootn _0 5', 'rootn neg _0 5'),
    ('neg rootn _0 7', 'rootn neg _0 7'), ('neg rootn _0 9', 'rootn neg _0 9'),
    ('/ exp 2 np.e', 'np.e'),
)
ACJ4_INTERIM_UPHILL = (
    ('neg exp neg !0', 'inv neg exp !0'), ('neg log acos _0', 'log inv acos _0'),
)


def acj4_refused_rows(engine: SimpliPyEngine) -> tuple[list, list]:
    """The rows of `engine`'s f64 set its load refuses, each as `(lhs, rhs)` strings: the rows no
    served rule answers for (`ac_served_rules_in_mode`'s provenance), split into the subsumed
    ones (one canonical state on both sides, in the canon the set was certified in) and the
    rest."""
    core = engine._core
    canon = engine._rule_canons.get('default')
    served = {src for _, _, src in core.ac_served_rules_in_mode(rule_mode='default')}
    subsumed, other = [], []
    for i, (lhs, rhs) in enumerate(engine.simplification_rules):
        if i in served:
            continue
        row = (' '.join(lhs), ' '.join(rhs))
        key_l, key_r = core.ac_canonical_keys([list(lhs), list(rhs)], rule_mode='default',
                                              canon=canon)
        (subsumed if key_l == key_r else other).append(row)
    return subsumed, other


# Known violations of the permissive-dominance sweep over the shipped corpus (rows where the
# permissive answer prices above f64's on f64's yardstick). None.
PERMISSIVE_DOMINANCE_KNOWN: tuple = ()


def construct_legacy_table() -> SimpliPyEngine:
    config = load_config(_FIXTURE)
    return SimpliPyEngine(operators=config['operators'], rules=[])
