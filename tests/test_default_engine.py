"""The DEFAULT engine: which artifact `load()` resolves when the caller names none.

Pinned IN THE PACKAGE (`simplipy.DEFAULT_ENGINE` / `DEFAULT_ENGINE_REVISION`) and not
in the hosted manifest, so that "what do I get by default" is answerable offline and
cannot change under a user without a simplipy release.

The revision is what disambiguates one NAME across simplipy versions: a name carries
the minor version it was mined for (`acj-4-llm_0.15`), but a patch release that mines
a set again keeps its name, and only (name, revision) picks one. The measure-fingerprint
check stays the safety net for an artifact loaded by name across a measure change; this pin is what
stops that happening on the path the user did not choose.

These tests never touch the network: the resolver is stubbed, because what is under
test is the ARGUMENT handling and the announcement, not the download.
"""

import logging

import pytest

import simplipy
from simplipy import SimpliPyEngine


@pytest.fixture
def resolved(monkeypatch):
    """Stub the resolver + config load; record what name reached the asset manager."""
    seen = {}

    def fake_get_path(asset, **kwargs):
        seen['asset'] = asset
        seen['kwargs'] = kwargs
        return '/nonexistent/config.yaml'

    monkeypatch.setattr('simplipy.engine.get_path', fake_get_path)
    monkeypatch.setattr(SimpliPyEngine, 'from_config',
                        classmethod(lambda cls, path, **kw: ('CONFIG', path)))
    return seen


class TestTheDefaultIsPinnedAndAnnounced:
    def test_no_argument_resolves_the_pinned_default(self, resolved):
        SimpliPyEngine.load()
        assert resolved['asset'] == simplipy.DEFAULT_ENGINE

    def test_the_implicit_default_is_announced(self, resolved, caplog):
        with caplog.at_level(logging.WARNING, logger='simplipy'):
            SimpliPyEngine.load()
        out = caplog.text
        # The NAME must appear -- a default the user did not choose is one they cannot
        # reproduce unless they are told which it was.
        assert simplipy.DEFAULT_ENGINE in out
        assert 'engine=' in out, 'the announcement must say how to choose another'

    def test_an_explicit_name_is_NOT_announced(self, resolved, caplog, capsys):
        with caplog.at_level(logging.WARNING, logger='simplipy'):
            SimpliPyEngine.load('acj-4-3')
        assert caplog.text == '', 'only the implicit path announces'
        assert capsys.readouterr().out == '', 'library code does not print'

    def test_an_explicit_name_reaches_the_resolver_unchanged(self, resolved):
        SimpliPyEngine.load('acj-4-3')
        assert resolved['asset'] == 'acj-4-3'

    def test_the_pin_is_exported_from_the_package(self):
        assert 'DEFAULT_ENGINE' in simplipy.__all__
        assert 'DEFAULT_ENGINE_REVISION' in simplipy.__all__

    def test_the_default_names_a_generation2_artifact(self):
        # The default must not be a name this package refuses to load (compat gate).
        from simplipy.compat import check_asset_name
        check_asset_name(simplipy.DEFAULT_ENGINE)

    def test_the_default_is_a_rule_set_the_repository_carries(self):
        # Its config and mine kit ship under assets/engines/ (its rule files on the manifest),
        # so switching the default to another 0.15 rule set is the one constant.
        import os
        root = os.path.join(os.path.dirname(__file__), '..', 'assets', 'engines',
                            simplipy.DEFAULT_ENGINE)
        assert os.path.isfile(os.path.join(root, 'config.yaml'))
        assert os.path.isfile(os.path.join(root, 'mine.yaml'))

    def test_the_default_config_names_its_rule_files(self):
        # A config is read for the rule files it names, and the published asset is this config
        # beside its two files: a config naming none loads every mode with no rules.
        import os
        import yaml
        path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'engines',
                            simplipy.DEFAULT_ENGINE, 'config.yaml')
        with open(path) as f:
            config = yaml.safe_load(f)
        assert config['rules'] == './rules.json'
        assert config['rules_permissive'] == './rules_permissive.json'

    def test_base_0_15_is_the_default_config_without_rule_files(self):
        # The rule-free engine of 0.15: the default's operator table and defined functions,
        # and no key that names a rule file, so a mine of one's own starts from what 0.15 reads.
        import os
        import yaml
        root = os.path.join(os.path.dirname(__file__), '..', 'assets', 'engines')
        configs = {}
        for name in ('base_0.15', simplipy.DEFAULT_ENGINE):
            with open(os.path.join(root, name, 'config.yaml')) as f:
                configs[name] = yaml.safe_load(f)
        assert not [key for key in configs['base_0.15'] if key.startswith('rules')]
        assert configs['base_0.15'] == {key: value for key, value in configs[simplipy.DEFAULT_ENGINE].items()
                                        if not key.startswith('rules')}
