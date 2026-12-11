"""The libm fingerprint compared at load.

A strict rule file's rules are certified against float64 as the libm of the mining host computes
it, and the file's provenance sidecar records that libm's fingerprint
(`environment.libm_fingerprint`). Loading the file on a host whose libm gives another fingerprint
warns once per process and file, naming both, and the engine loads; a matching fingerprint, a
missing one and one a simplipy before 0.15 computed over another probe battery are silent.
"""
import json
import warnings

import pytest
import yaml

from simplipy import SimpliPyEngine
from simplipy import _evaluation
from simplipy._evaluation import libm_summary
from conftest import legacy_from_config

_OPERATORS = {
    "+": {"realization": "+", "alias": [], "inverse": "-", "arity": 2, "precedence": 1, "commutative": True},
    "*": {"realization": "*", "alias": [], "inverse": "/", "arity": 2, "precedence": 2, "commutative": True},
    "neg": {"realization": "simplipy.operators.neg", "alias": [], "inverse": "neg", "arity": 1,
            "precedence": 2.5, "commutative": False},
    "sin": {"realization": "np.sin", "alias": [], "inverse": "asin", "arity": 1, "precedence": 3,
            "commutative": False},
}
FOREIGN = 'f' * 64


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch):
    """Each test is a fresh process for the once-per-process announcement."""
    monkeypatch.setattr(_evaluation, '_LIBM_MISMATCH_WARNED', set())


@pytest.fixture(scope='module')
def host() -> str:
    return SimpliPyEngine(operators=_OPERATORS, rules=[], rules_permissive=[]).libm_fingerprint()


def _asset(directory, strict=None, permissive=None, version='0.15.2'):
    """An engine config with an empty rule file per mode; `strict` and `permissive` are the libm
    fingerprints their sidecars record (no sidecar where `None`; a sidecar without the field
    where `''`)."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, fingerprint in (('rules.json', strict), ('rules_permissive.json', permissive)):
        (directory / name).write_text('[]')
        if fingerprint is not None:
            environment = {'libc': 'glibc-2.00'}
            if fingerprint:
                environment['libm_fingerprint'] = fingerprint
            (directory / (name + '.provenance.json')).write_text(json.dumps(
                {'simplipy_version': version, 'host': 'minehost', 'environment': environment}))
    (directory / 'config.yaml').write_text(yaml.safe_dump({
        'engine_generation': 2, 'operators': _OPERATORS, 'rules': 'rules.json',
        'rules_permissive': 'rules_permissive.json'}))
    return str(directory / 'config.yaml')


def _libm_warnings(load):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        engine = load()
    return engine, [w for w in caught if 'libm' in str(w.message)]


def test_a_foreign_fingerprint_warns_once_and_the_engine_loads(tmp_path, host) -> None:
    config = _asset(tmp_path / 'asset', strict=FOREIGN)
    engine, warned = _libm_warnings(lambda: SimpliPyEngine.from_config(config))
    assert len(warned) == 1, [str(w.message) for w in warned]
    w = warned[0]
    assert w.category is RuntimeWarning
    # attributed to the caller, not to the package
    assert w.filename == __file__
    message = str(w.message)
    assert "certified against another libm's float64 values" in message
    assert 'ffffffff (minehost, glibc-2.00)' in message and host[:8] in message
    assert 'a few strict answers may differ' in message and 'The engine is loaded' in message
    assert engine.simplify('x0 + x0', mode='strict') == '2*x0'
    # once per process and file: a second load of the same file is silent
    _, again = _libm_warnings(lambda: SimpliPyEngine.from_config(config))
    assert again == []
    # another file with the same record announces itself
    other = _asset(tmp_path / 'other', strict=FOREIGN)
    _, warned = _libm_warnings(lambda: SimpliPyEngine.from_config(other))
    assert len(warned) == 1


def test_a_matching_fingerprint_is_silent(tmp_path, host) -> None:
    _, warned = _libm_warnings(lambda: SimpliPyEngine.from_config(_asset(tmp_path, strict=host)))
    assert warned == []


@pytest.mark.parametrize('strict', [None, ''], ids=['no sidecar', 'no fingerprint'])
def test_a_missing_fingerprint_is_silent(tmp_path, strict) -> None:
    _, warned = _libm_warnings(lambda: SimpliPyEngine.from_config(_asset(tmp_path, strict=strict)))
    assert warned == []


def test_only_the_strict_file_is_compared(tmp_path, host) -> None:
    """The fingerprint certifies float64's values, which only `strict` follows."""
    config = _asset(tmp_path, strict=host, permissive=FOREIGN)
    _, warned = _libm_warnings(lambda: SimpliPyEngine.from_config(config))
    assert warned == []


def test_a_fingerprint_over_an_earlier_probe_battery_is_silent(tmp_path) -> None:
    """A simplipy before 0.15 digested another probe battery, so its fingerprint compares with
    no host's: a pre-0.15 rule file (loaded through the suites' explicit opt-in) is silent."""
    config = _asset(tmp_path, strict=FOREIGN, version='0.14.0')
    _, warned = _libm_warnings(lambda: legacy_from_config(config))
    assert warned == []


def test_the_comparison_and_its_summary_line(host) -> None:
    engine = SimpliPyEngine(operators=_OPERATORS, rules=[], rules_permissive=[])
    record = {'simplipy_version': '0.15.2', 'host': 'minehost',
              'environment': {'libc': 'glibc-2.00', 'libm_fingerprint': FOREIGN}}
    foreign = engine._libm_comparison(record)
    assert foreign['recorded'] == FOREIGN and foreign['host'] == host and foreign['match'] is False
    assert foreign['recorded_on'] == 'minehost, glibc-2.00'
    line = libm_summary(foreign)
    assert line.startswith(f"libm: this host's fingerprint {host[:8]}")
    assert "differs from the sidecar's, ffffffff (minehost, glibc-2.00)" in line
    record['environment']['libm_fingerprint'] = host
    assert engine._libm_comparison(record)['match'] is True
    assert 'matches' in libm_summary(engine._libm_comparison(record))
    for missing in (None, {}, {'environment': {}}, {'environment': 'glibc'}):
        comparison = engine._libm_comparison(missing)
        assert comparison['recorded'] is None and comparison['match'] is None
        assert 'records no libm fingerprint' in libm_summary(comparison)
    older = engine._libm_comparison({'simplipy_version': '0.14.0',
                                     'environment': {'libm_fingerprint': FOREIGN}})
    assert older['match'] is None and 'another probe battery' in libm_summary(older)
