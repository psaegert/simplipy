"""The artifact-generation allowlist: generation-1 artifacts
(the retired hyper-operator vocabulary: 2-1/3-2/4-3, dev_7-*) load only on
simplipy <= 0.11, and this package refuses them at every ARTIFACT-LOADING path with
the actionable pin in the message. Generation-2 artifacts (acj-*) load exactly as
before, and an artifact declaring a NEWER generation refuses too (mutual pinning).

The boundary is deliberate: asset MANAGEMENT (install/get_path) and raw IN-MEMORY
construction stay open -- mirroring a legacy artifact is fine, and the retired
vocabulary remains a supported INPUT language for the conversion layer.
"""
import os

import pytest
import yaml

from simplipy import SimpliPyEngine
from simplipy.compat import (GENERATION_1_ASSET_NAMES, IncompatibleArtifactError,
                             infer_generation)
from simplipy.io import load_config
from conftest import acj_config_path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACJ_CONFIG = acj_config_path()
LEGACY_CONFIG = os.path.expanduser('~/.cache/simplipy/engines/4-3/config.yaml')


def _require_or_skip(path: str, why: str) -> None:
    from conftest import require_or_skip
    require_or_skip(path, why)


class TestNameAllowlist:
    def test_known_generation1_names_refuse_before_download(self):
        # ...naming the pin, and the engine to load on this version instead (the default)
        import re
        import simplipy
        for name in sorted(GENERATION_1_ASSET_NAMES):
            with pytest.raises(IncompatibleArtifactError,
                               match=r'simplipy<0\.12.*' + re.escape(f"'{simplipy.DEFAULT_ENGINE}'")):
                SimpliPyEngine.load(name)

    def test_generation2_name_is_not_blocked_by_the_name_gate(self):
        # acj-4-3 must never trip the NAME gate; load itself is exercised by the
        # asset-manager suite (network), the config path below (local) suffices here.
        from simplipy.compat import check_asset_name
        check_asset_name('acj-4-3')
        check_asset_name('base')
        check_asset_name('base_0.15')
        check_asset_name('acj-4-llm_0.15')  # refused by its requires_simplipy, not by its name
        check_asset_name('acj-4-llm_0.16')
        check_asset_name('acj-5-4-llm_0.15')  # a name the manifest does not list; the gate lets it through


class TestConfigGate:
    def test_legacy_cached_config_refuses(self):
        _require_or_skip(LEGACY_CONFIG, 'legacy 4-3 asset not staged in ~/.cache')
        with pytest.raises(IncompatibleArtifactError, match='retired hyper-operator'):
            SimpliPyEngine.from_config(LEGACY_CONFIG)

    def test_a_rule_file_mined_before_0_15_refuses(self):
        # 0.15 serves only the rule sets mined for it: the pinned acj-4 cell (simplipy 0.14.0)
        # is refused by the public loader, naming the version and the engine to load instead
        # (the default engine)
        import re
        import simplipy
        _require_or_skip(ACJ_CONFIG, 'acj-4 config not staged')
        with pytest.raises(IncompatibleArtifactError,
                           match=r'0\.14\.0.*' + re.escape(simplipy.DEFAULT_ENGINE)):
            SimpliPyEngine.from_config(ACJ_CONFIG)

    def test_a_rule_file_mined_before_0_15_refuses_for_its_version_before_a_real_set(self, tmp_path):
        """A 0.14 config naming the retired real mode's set (acj-5-4-llm,
        the old DEFAULT_ENGINE, does) was refused with the real mode's message, which asks for a
        mode a `load` call cannot pick; its files' version is checked first now, and that refusal
        names the version and what to load instead."""
        _require_or_skip(ACJ_CONFIG, 'acj-4 config not staged')
        config = load_config(ACJ_CONFIG)
        here = os.path.dirname(os.path.abspath(ACJ_CONFIG))
        config.update({'rules': os.path.join(here, 'rules.json'),
                       'rules_real': os.path.join(here, 'rules.json')})
        config.pop('rules_corpus', None)
        (tmp_path / 'config.yaml').write_text(yaml.safe_dump(config))
        with pytest.raises(IncompatibleArtifactError, match=r'mined by simplipy 0\.14\.0'):
            SimpliPyEngine.from_config(str(tmp_path / 'config.yaml'))

    def test_the_legacy_opt_in_loads_it(self):
        # ...and the suites that pin its verdicts read it through the explicit opt-in
        from conftest import legacy_from_config
        _require_or_skip(ACJ_CONFIG, 'acj-4 config not staged')
        engine = legacy_from_config(ACJ_CONFIG)
        assert engine.simplify(engine.to_tagged(['+', 'x0', 'x0'])) \
            == ['<mul>', '2', 'x0', '</mul>']
        # the opt-in is no part of the public loaders
        import inspect
        for loader in (SimpliPyEngine.from_config, SimpliPyEngine.load):
            assert 'legacy' not in inspect.signature(loader).parameters

    @pytest.mark.parametrize('version, loads', [
        (None, True), ('0.15.0.dev2', True), ('0.15.3', True), ('0.16.0', True),
        ('0.14.7', False), ('0.12.0', False)])
    def test_the_sidecar_says_which_rule_file_loads(self, tmp_path, version, loads):
        # by the version a rule file's provenance sidecar records; a file without one is a
        # hand-made set and loads
        import json
        config = load_config(acj_config_path())
        config.update({'engine_generation': 2, 'rules': './rules.json'})
        for key in ('rules_corpus', 'rules_permissive'):
            config.pop(key, None)
        (tmp_path / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        (tmp_path / 'rules.json').write_text(json.dumps([[['-', '?0', '?0'], ['0']]]))
        if version is not None:
            (tmp_path / 'rules.json.provenance.json').write_text(
                json.dumps({'simplipy_version': version}))
        if loads:
            assert SimpliPyEngine.from_config(str(tmp_path / 'config.yaml')).simplification_rules
        else:
            with pytest.raises(IncompatibleArtifactError, match=version.replace('.', r'\.')):
                SimpliPyEngine.from_config(str(tmp_path / 'config.yaml'))

    def test_vocabulary_sniff_refuses_retired_tokens(self, tmp_path):
        # The sniff classifies UN-declared configs (the published legacy artifacts):
        # drop the declaration the pinned acj config now carries.
        _require_or_skip(ACJ_CONFIG, 'acj-4-3 config not staged')
        config = load_config(ACJ_CONFIG)
        config.pop('engine_generation', None)
        config['operators']['mult3'] = {
            # A realization is compiled into generated source, so the shape is
            # validated at load -- a dotted name, not an inline lambda.
            'realization': 'np.tan', 'alias': [], 'inverse': None,
            'arity': 1, 'precedence': None, 'commutative': False}
        config.pop('rules', None)
        p = tmp_path / 'config.yaml'
        p.write_text(yaml.safe_dump(config, sort_keys=False))
        with pytest.raises(IncompatibleArtifactError, match='mult3'):
            SimpliPyEngine.from_config(str(p))

    def test_newer_generation_refuses_with_upgrade_hint(self, tmp_path):
        _require_or_skip(ACJ_CONFIG, 'acj-4-3 config not staged')
        config = load_config(ACJ_CONFIG)
        config['engine_generation'] = 3
        config.pop('rules', None)
        p = tmp_path / 'config.yaml'
        p.write_text(yaml.safe_dump(config, sort_keys=False))
        with pytest.raises(IncompatibleArtifactError, match='upgrade simplipy'):
            SimpliPyEngine.from_config(str(p))

    def test_explicit_declaration_is_authoritative_for_custom_vocabularies(self, tmp_path):
        # A config DECLARING generation 2 may legitimately reuse retired names in a
        # CUSTOM vocabulary (mining universes, test tables): the declaration wins.
        # The sniff exists to classify the UN-declared, already-published legacy
        # artifacts; every new config opts in explicitly. (Hand-editing a legacy
        # artifact's declaration is deliberate tampering, outside the threat model.)
        _require_or_skip(ACJ_CONFIG, 'acj-4-3 config not staged')
        config = load_config(ACJ_CONFIG)
        config['engine_generation'] = 2
        config['operators']['pow2'] = {
            'realization': 'np.square', 'alias': [], 'inverse': None,
            'arity': 1, 'precedence': None, 'commutative': False}
        config.pop('rules', None)
        p = tmp_path / 'config.yaml'
        p.write_text(yaml.safe_dump(config, sort_keys=False))
        engine = SimpliPyEngine.from_config(str(p))
        assert engine.simplify(engine.to_tagged(['+', 'x0', 'x0'])) \
            == ['<mul>', '2', 'x0', '</mul>']

    def test_malformed_declaration_refuses(self, tmp_path):
        _require_or_skip(ACJ_CONFIG, 'acj-4-3 config not staged')
        config = load_config(ACJ_CONFIG)
        config['engine_generation'] = 'two'
        config.pop('rules', None)
        p = tmp_path / 'config.yaml'
        p.write_text(yaml.safe_dump(config, sort_keys=False))
        with pytest.raises(IncompatibleArtifactError, match='malformed'):
            SimpliPyEngine.from_config(str(p))

    def test_pinned_generation_2_loads(self, tmp_path):
        _require_or_skip(ACJ_CONFIG, 'acj-4-3 config not staged')
        config = load_config(ACJ_CONFIG)
        config['engine_generation'] = 2
        config.pop('rules', None)
        p = tmp_path / 'config.yaml'
        p.write_text(yaml.safe_dump(config, sort_keys=False))
        engine = SimpliPyEngine.from_config(str(p))
        assert engine.simplify(engine.to_tagged(['+', 'x0', 'x0'])) \
            == ['<mul>', '2', 'x0', '</mul>']


class TestDeliberateBoundaries:
    def test_raw_construction_stays_open_for_the_input_language(self):
        # The conversion layer hosts the retired vocabulary as an INPUT language;
        # building a TABLE for it from a raw dict is caller-owned and stays legal.
        _require_or_skip(LEGACY_CONFIG, 'legacy 4-3 asset not staged in ~/.cache')
        config = load_config(LEGACY_CONFIG)
        assert infer_generation(config['operators']) == 1
        engine = SimpliPyEngine(operators=config['operators'], rules=[])
        assert engine.convert_expression(['pow2', 'pow1_3', 'x1']) == ['pow2', 'pow1_3', 'x1']

    def test_asset_management_of_legacy_artifacts_stays_open(self):
        # get_path resolves a cached legacy asset without refusing: mirroring and
        # inspecting are legal, serving is not.
        _require_or_skip(LEGACY_CONFIG, 'legacy 4-3 asset not staged in ~/.cache')
        from simplipy.asset_manager import get_path
        assert get_path('4-3').endswith('config.yaml')


class TestTheCleanCut:
    """The clean cut: `pow1`/`pow_1` join
    RETIRED_OPERATOR_TOKENS (a config declaring them was accepted while the parser
    unconditionally rewrote their tokens away -- one engine, two answers for one
    expression); the `inverse` spec key is no longer REQUIRED (nothing reads it --
    parse-only ceremony that made every wild config fail construction)."""

    def test_pow1_config_refuses_at_load(self, tmp_path):
        # the refusal choke point is the ARTIFACT-LOADING path (from_config/load);
        # raw in-memory construction stays open by design (0.12.0 contract)
        import pytest as _pytest
        import yaml
        from simplipy import SimpliPyEngine
        ops = {'pow1': {'realization': 'simplipy.operators.pow1', 'alias': [],
                        'arity': 1, 'precedence': 3, 'commutative': False}}
        cfg = tmp_path / 'config.yaml'
        cfg.write_text(yaml.safe_dump({'operators': ops}))
        with _pytest.raises(Exception, match='pow1|[Gg]eneration|retired'):
            SimpliPyEngine.from_config(str(cfg))

    def test_inverse_key_is_optional(self):
        from simplipy import SimpliPyEngine
        ops = {'+': {'realization': '+', 'alias': [], 'arity': 2,
                     'precedence': 1, 'commutative': True}}
        eng = SimpliPyEngine(operators=ops)  # no 'inverse' anywhere: must load
        assert eng.simplify(['+', 'x0', '0']) == ['x0']

    def test_shipped_configs_carry_no_inverse_key(self):
        import os
        import yaml
        base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'engines')
        # ITERATE WHAT SHIPS, not a written list: the list went stale the moment two
        # cells were retired, and a `continue` on a missing path would have made this
        # test quietly vacuous for them rather than fail.
        cells = sorted(d for d in os.listdir(base)
                       if os.path.exists(os.path.join(base, d, 'config.yaml')))
        assert cells, 'no shipped engine carries a config.yaml'
        for cell in cells:
            path = os.path.join(base, cell, 'config.yaml')
            cfg = yaml.safe_load(open(path))
            for name, spec in cfg['operators'].items():
                assert 'inverse' not in spec, f'{cell}:{name} still carries inverse:'


class TestRequiresSimplipy:
    """`requires_simplipy`: a PEP 440 specifier in the config naming the simplipy
    versions whose canonical forms the rules were mined under, checked at load."""

    OPS = {'+': {'realization': '+', 'alias': [], 'arity': 2,
                 'precedence': 1, 'commutative': True}}

    def _write(self, tmp_path, **keys):
        cfg = tmp_path / 'config.yaml'
        cfg.write_text(yaml.safe_dump({'operators': self.OPS, 'engine_generation': 2, **keys}))
        return str(cfg)

    def _load(self, tmp_path, **keys):
        path = self._write(tmp_path, **keys)
        with pytest.warns(UserWarning, match='NO simplification rules'):
            return SimpliPyEngine.from_config(path)

    def test_the_derived_specifier_is_the_minor_series(self):
        from simplipy.compat import requires_simplipy_specifier
        assert requires_simplipy_specifier('0.15.0.dev2') == '>=0.15,<0.16'
        assert requires_simplipy_specifier('0.15.3') == '>=0.15,<0.16'
        assert requires_simplipy_specifier('1.9') == '>=1.9,<1.10'
        assert requires_simplipy_specifier('2') == '>=2.0,<2.1'

    def test_the_running_version_serves_its_own_specifier(self, tmp_path):
        from simplipy.compat import requires_simplipy_specifier
        engine = self._load(tmp_path, requires_simplipy=requires_simplipy_specifier())
        assert engine.simplify(['+', 'x0', 'x0']) == ['*', '2', 'x0']

    def test_an_absent_key_is_a_legacy_config_and_loads(self, tmp_path):
        engine = self._load(tmp_path)
        assert engine.simplify(['+', 'x0', 'x0']) == ['*', '2', 'x0']

    def test_an_excluded_version_refuses_with_the_pin(self, tmp_path):
        path = self._write(tmp_path, requires_simplipy='>=99.0,<99.1')
        with pytest.raises(IncompatibleArtifactError,
                           match=r'requires simplipy >=99\.0,<99\.1.*pip install "simplipy>=99\.0,<99\.1"'):
            SimpliPyEngine.from_config(path)

    def test_the_previous_series_refuses_with_its_pin(self, monkeypatch):
        """A rule set published for 0.15 (`acj-4-llm_0.15` declares `>=0.15,<0.16`) refuses
        on 0.16 and names the pin that serves it."""
        from simplipy import compat
        monkeypatch.setattr(compat, '_package_version', lambda: '0.16.0')
        config = {'operators': self.OPS, 'engine_generation': 2,
                  'requires_simplipy': '>=0.15,<0.16'}
        with pytest.raises(IncompatibleArtifactError,
                           match=r'requires simplipy >=0\.15,<0\.16, and this is simplipy 0\.16\.0'
                                 r'.*pip install "simplipy>=0\.15,<0\.16"'):
            compat.check_config(config, source='acj-4-llm_0.15')

    @pytest.mark.parametrize('declared', ['0.15', '>=0.15,<', 15, ['>=0.15'], '', '  '])
    def test_a_malformed_specifier_refuses(self, tmp_path, declared):
        path = self._write(tmp_path, requires_simplipy=declared)
        with pytest.raises(IncompatibleArtifactError, match='malformed requires_simplipy'):
            SimpliPyEngine.from_config(path)

    @pytest.mark.parametrize('running, served', [
        ('0.15.0.dev2', True), ('0.15.0rc1', True), ('0.15.4', True),
        ('0.14.7', False), ('0.16.0.dev1', False), ('0.16.0', False)])
    def test_a_prerelease_is_judged_as_the_release_it_precedes(self, monkeypatch, running, served):
        from simplipy import compat
        monkeypatch.setattr(compat, '_package_version', lambda: running)
        config = {'operators': self.OPS, 'engine_generation': 2,
                  'requires_simplipy': '>=0.15,<0.16'}
        if served:
            compat.check_config(config, source='cfg')
        else:
            with pytest.raises(IncompatibleArtifactError, match='requires simplipy'):
                compat.check_config(config, source='cfg')

    @pytest.mark.parametrize('running, declared, served', [
        ('0.15.0.dev2', '==0.15.0.dev2', True), ('0.15.0.dev2', '==0.15.0.dev1', False),
        ('0.15.0', '==0.15.0.dev2', False), ('0.15.0.dev2', '==0.15.0', True),
        ('0.15.0.dev2', '==0.15.*', True), ('0.15.0.dev2', '>=0.15.0.dev2,<0.16', True),
        ('0.15.0.dev2', '===0.15.0.dev2', True)])
    def test_an_exact_pin_of_a_prerelease_names_that_prerelease(self, monkeypatch, running,
                                                                declared, served):
        """`==0.15.0.dev2` is the pre-release itself; a range still judges a pre-release
        as the release it precedes."""
        from simplipy import compat
        monkeypatch.setattr(compat, '_package_version', lambda: running)
        config = {'operators': self.OPS, 'engine_generation': 2, 'requires_simplipy': declared}
        if served:
            compat.check_config(config, source='cfg')
        else:
            with pytest.raises(IncompatibleArtifactError, match='requires simplipy'):
                compat.check_config(config, source='cfg')
