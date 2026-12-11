"""The DEFAULT engine: which artifact `load()` resolves when the caller names none.

Pinned IN THE PACKAGE (`simplipy.DEFAULT_ENGINE` / `DEFAULT_ENGINE_REVISION`) and not
in the hosted manifest, so that "what do I get by default" is answerable offline and
cannot change under a user without a simplipy release.

The revision is what disambiguates one NAME across simplipy versions: a name carries
the minor version it was mined for (`acj-4-llm_0.16`), but a patch release that mines
a set again keeps its name, and only (name, revision) picks one. The measure-fingerprint
check stays the safety net for an artifact loaded by name across a measure change; this pin is what
stops that happening on the path the user did not choose.

These tests never touch the network: the resolver is stubbed where what is under test is the
ARGUMENT handling and the announcement, and the hub is faked where it is the pin's resolution.
"""

import hashlib
import json
import logging
from pathlib import Path

import huggingface_hub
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

    def test_the_release_pins_a_full_manifest_commit(self):
        # A release that ships its own default pins the manifest commit listing it, written out
        # in full: a short or symbolic revision ('main') would resolve to whatever it names later.
        revision = simplipy.DEFAULT_ENGINE_REVISION
        assert isinstance(revision, str) and len(revision) == 40
        assert all(c in '0123456789abcdef' for c in revision), revision

    def test_the_default_names_a_generation2_artifact(self):
        # The default must not be a name this package refuses to load (compat gate).
        from simplipy.compat import check_asset_name
        check_asset_name(simplipy.DEFAULT_ENGINE)

    def test_the_default_is_a_rule_set_the_repository_carries(self):
        # Its config and mine kit ship under assets/engines/ (its rule files on the manifest),
        # so switching the default to another rule set of this minor series is the one constant.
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

    def test_the_default_config_names_the_versions_that_serve_it(self):
        # Its rule files were mined under this minor series' canonical forms, and both sidecars
        # record the series; the published config carries the same specifier.
        import os
        import yaml
        from simplipy.compat import requires_simplipy_specifier
        path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'engines',
                            simplipy.DEFAULT_ENGINE, 'config.yaml')
        with open(path) as f:
            config = yaml.safe_load(f)
        assert config['requires_simplipy'] == requires_simplipy_specifier(simplipy.__version__)

    def test_base_0_15_is_the_default_config_without_rule_files(self):
        # The rule-free engine of 0.15: the default's operator table and defined functions,
        # and no key that names a rule file, so a mine of one's own starts from what 0.15 reads.
        # Nor does it name the versions that serve it: `requires_simplipy` guards rules mined
        # under one minor series' canonical forms, and base_0.15 holds none (it pairs with
        # simplipy >= 0.15).
        import os
        import yaml
        root = os.path.join(os.path.dirname(__file__), '..', 'assets', 'engines')
        configs = {}
        for name in ('base_0.15', simplipy.DEFAULT_ENGINE):
            with open(os.path.join(root, name, 'config.yaml')) as f:
                configs[name] = yaml.safe_load(f)
        assert not [key for key in configs['base_0.15'] if key.startswith('rules')]
        assert 'requires_simplipy' not in configs['base_0.15']
        assert configs['base_0.15'] == {key: value for key, value in configs[simplipy.DEFAULT_ENGINE].items()
                                        if not key.startswith('rules') and key != 'requires_simplipy'}


#: The manifest commit a release pins, the commit its entry records for the files, and the commit
#: of a later mine published under the same name (which the manifest's main then lists).
PIN = 'a' * 40
FILES_PINNED = 'b' * 40
FILES_LATER = 'c' * 40


class FakeHub:
    """A hub that holds two manifests: at ``PIN``, the release's entry of the default engine; at
    main, a later mine published under the same name. It serves each asset file at the revision
    the request names, keeps a local cache of the manifests it has served, and records every
    request. Offline, it answers only from that cache."""

    def __init__(self, tmp_path, online=True):
        self.online = online
        self.calls = []
        self.store = tmp_path / 'hub_cache'
        self.store.mkdir()
        self.cached = {}
        self.directory = f'engines/{simplipy.DEFAULT_ENGINE}'
        self.contents = {
            FILES_PINNED: {'config.yaml': 'operators: {}  # the release\n', 'rules.json': '[]'},
            FILES_LATER: {'config.yaml': 'operators: {}  # a later mine\n', 'rules.json': '[[]]'},
        }
        self.manifests = {
            revision: {simplipy.DEFAULT_ENGINE: {
                'type': 'engine', 'repo_id': 'x/y', 'directory': self.directory,
                'files': ['config.yaml', 'rules.json'], 'entrypoint': 'config.yaml',
                'revision': files,
                'sha256': {name: hashlib.sha256(text.encode()).hexdigest()
                           for name, text in self.contents[files].items()}}}
            for revision, files in ((PIN, FILES_PINNED), ('main', FILES_LATER))}

    def cache_manifest(self, revision):
        path = self.store / f'manifest_{revision}.json'
        path.write_text(json.dumps(self.manifests[revision]))
        self.cached[revision] = str(path)

    def stage(self, local_dir, files):
        """An installed copy of the files committed at ``files``."""
        root = Path(local_dir) / self.directory
        root.mkdir(parents=True)
        for name, text in self.contents[files].items():
            (root / name).write_text(text)

    def __call__(self, repo_id, filename, repo_type, revision=None, local_files_only=False,
                 local_dir=None, **kwargs):
        self.calls.append({'filename': filename, 'revision': revision,
                           'local_files_only': local_files_only})
        if filename == 'manifest.json':
            revision = revision or 'main'
            if local_files_only:
                if revision not in self.cached:
                    raise FileNotFoundError(f'no cached manifest at {revision}')
                return self.cached[revision]
            if not self.online:
                raise OSError('network is unreachable')
            self.cache_manifest(revision)
            return self.cached[revision]
        if local_files_only or not self.online:
            raise OSError('network is unreachable')
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.contents[revision][filename.rsplit('/', 1)[1]])
        return str(out)


@pytest.fixture
def loaded(monkeypatch):
    """`from_config` stubbed to record the text of the config it is handed."""
    seen = {}

    def fake_from_config(cls, path, **kwargs):
        seen['text'] = Path(path).read_text()
        return 'ENGINE'

    monkeypatch.setattr(SimpliPyEngine, 'from_config', classmethod(fake_from_config))
    return seen


class TestThePinnedRevisionIsWhatLoads:
    """`DEFAULT_ENGINE_REVISION` set: the implicit default is the entry the manifest at that
    commit records, whatever the manifest's main lists under the same name by then."""

    def test_a_pinned_default_reads_the_pinned_manifest(self, tmp_path, monkeypatch, loaded, caplog):
        hub = FakeHub(tmp_path)
        monkeypatch.setattr(huggingface_hub, 'hf_hub_download', hub)
        monkeypatch.setattr('simplipy.engine.DEFAULT_ENGINE_REVISION', PIN)
        with caplog.at_level(logging.WARNING, logger='simplipy'):
            assert SimpliPyEngine.load(install=True, local_dir=tmp_path / 'cache') == 'ENGINE'
        assert loaded['text'] == hub.contents[FILES_PINNED]['config.yaml']
        assert PIN in caplog.text, 'the announcement names the pinned revision'
        manifests = [c['revision'] for c in hub.calls if c['filename'] == 'manifest.json']
        assert manifests and set(manifests) == {PIN}, 'only the pinned manifest is read'
        files = [c['revision'] for c in hub.calls if c['filename'] != 'manifest.json']
        assert files == [FILES_PINNED, FILES_PINNED], 'the files come from the revision the entry records'

    def test_an_installed_copy_of_another_mine_is_not_served(self, tmp_path, monkeypatch, loaded):
        # A later mine under the same name, installed before by name (from the current manifest).
        hub = FakeHub(tmp_path)
        hub.cache_manifest('main')
        hub.stage(tmp_path / 'cache', FILES_LATER)
        monkeypatch.setattr(huggingface_hub, 'hf_hub_download', hub)
        monkeypatch.setattr('simplipy.engine.DEFAULT_ENGINE_REVISION', PIN)
        with pytest.raises(RuntimeError) as refusal:
            SimpliPyEngine.load(install=True, local_dir=tmp_path / 'cache')
        message = str(refusal.value)
        for named in (PIN, FILES_PINNED, FILES_LATER, simplipy.DEFAULT_ENGINE):
            assert named in message, f'the refusal names {named}'
        # A copy the current manifest records: all three ways on are named.
        for remedy in (f"SimpliPyEngine.load(engine='{simplipy.DEFAULT_ENGINE}')",
                       'another local_dir with install=True',
                       f"simplipy.uninstall('{simplipy.DEFAULT_ENGINE}')"):
            assert remedy in message, f'the refusal names the remedy {remedy}'
        assert loaded == {}, 'nothing is loaded'
        installed = tmp_path / 'cache' / hub.directory / 'config.yaml'
        assert installed.read_text() == hub.contents[FILES_LATER]['config.yaml'], 'nor replaced'
        assert not [c for c in hub.calls if c['filename'] != 'manifest.json'], 'no file is downloaded'

    def test_a_modified_installed_copy_is_not_served(self, tmp_path, monkeypatch, loaded):
        # The release's copy with one byte of a rule file changed: no manifest in the cache records
        # it, so a load by name refuses it too, and only removing it or installing elsewhere helps.
        hub = FakeHub(tmp_path)
        hub.cache_manifest(PIN)
        hub.cache_manifest('main')
        hub.stage(tmp_path / 'cache', FILES_PINNED)
        rules = tmp_path / 'cache' / hub.directory / 'rules.json'
        rules.write_text('[[' + rules.read_text()[2:])
        modified = rules.read_text()
        monkeypatch.setattr(huggingface_hub, 'hf_hub_download', hub)
        monkeypatch.setattr('simplipy.engine.DEFAULT_ENGINE_REVISION', PIN)
        with pytest.raises(RuntimeError) as refusal:
            SimpliPyEngine.load(install=True, local_dir=tmp_path / 'cache')
        message = str(refusal.value)
        for named in (PIN, FILES_PINNED, simplipy.DEFAULT_ENGINE, 'rules.json',
                      'one no manifest copy in the local cache records'):
            assert named in message, f'the refusal names {named}'
        for remedy in ('another local_dir with install=True',
                       f"simplipy.uninstall('{simplipy.DEFAULT_ENGINE}')"):
            assert remedy in message, f'the refusal names the remedy {remedy}'
        assert 'SimpliPyEngine.load(engine=' not in message, 'a load by name would refuse it too'
        assert loaded == {}, 'nothing is loaded'
        assert rules.read_text() == modified, 'nor replaced'
        assert not [c for c in hub.calls if c['filename'] != 'manifest.json'], 'no file is downloaded'

    def test_an_installed_matching_default_loads_offline(self, tmp_path, monkeypatch, loaded):
        hub = FakeHub(tmp_path, online=False)
        hub.cache_manifest(PIN)
        hub.stage(tmp_path / 'cache', FILES_PINNED)
        monkeypatch.setattr(huggingface_hub, 'hf_hub_download', hub)
        monkeypatch.setattr('simplipy.engine.DEFAULT_ENGINE_REVISION', PIN)
        assert SimpliPyEngine.load(local_dir=tmp_path / 'cache') == 'ENGINE'
        assert loaded['text'] == hub.contents[FILES_PINNED]['config.yaml']
        assert hub.calls and all(c['local_files_only'] for c in hub.calls), 'no request reaches the hub'

    def test_a_name_passed_reads_the_current_manifest(self, tmp_path, monkeypatch, loaded):
        # The pin is the implicit default's: a caller who names the engine gets what the current
        # manifest lists under that name.
        hub = FakeHub(tmp_path)
        hub.cache_manifest('main')
        hub.stage(tmp_path / 'cache', FILES_LATER)
        monkeypatch.setattr(huggingface_hub, 'hf_hub_download', hub)
        monkeypatch.setattr('simplipy.engine.DEFAULT_ENGINE_REVISION', PIN)
        assert SimpliPyEngine.load(simplipy.DEFAULT_ENGINE, local_dir=tmp_path / 'cache') == 'ENGINE'
        assert loaded['text'] == hub.contents[FILES_LATER]['config.yaml']
        assert all(c['revision'] is None for c in hub.calls), 'no revision is asked for'

    def test_no_pin_keeps_reading_the_current_manifest(self, tmp_path, monkeypatch, loaded):
        hub = FakeHub(tmp_path)
        hub.cache_manifest('main')
        hub.stage(tmp_path / 'cache', FILES_LATER)
        monkeypatch.setattr(huggingface_hub, 'hf_hub_download', hub)
        monkeypatch.setattr('simplipy.engine.DEFAULT_ENGINE_REVISION', None)
        assert SimpliPyEngine.load(local_dir=tmp_path / 'cache') == 'ENGINE'
        assert loaded['text'] == hub.contents[FILES_LATER]['config.yaml']
        assert all(c['revision'] is None for c in hub.calls), 'no revision is asked for'
