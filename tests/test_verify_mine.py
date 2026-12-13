"""`simplipy verify-mine`: the re-mine gates of one mined file in its own mode (miner.md 3).
A clean mine passes every gate; each gate fails on a planted violation of its own."""
import copy
import json

import pytest
import yaml

from simplipy import SimpliPyEngine
from simplipy.mining import verify_mine

_OPERATORS = {
    "+": {"realization": "+", "alias": [], "inverse": "-", "arity": 2, "precedence": 1, "commutative": True},
    "*": {"realization": "*", "alias": [], "inverse": "/", "arity": 2, "precedence": 2, "commutative": True},
    "neg": {"realization": "simplipy.operators.neg", "alias": [], "inverse": "neg", "arity": 1, "precedence": 2.5, "commutative": False},
    "exp": {"realization": "np.exp", "alias": [], "inverse": "log", "arity": 1, "precedence": 3, "commutative": False},
    "log": {"realization": "np.log", "alias": [], "inverse": "exp", "arity": 1, "precedence": 3, "commutative": False},
}
FILES = {'strict': 'mined.json', 'permissive': 'mined_permissive.json'}


def core_judge(pairs):
    return ['core'] * len(pairs)


@pytest.fixture(scope='module')
def mine(tmp_path_factory):
    d = tmp_path_factory.mktemp('verify_mine')
    (d / 'rules.json').write_text('[]')
    (d / 'config.yaml').write_text(yaml.safe_dump(
        {'engine_generation': 2, 'operators': _OPERATORS, 'rules': 'rules.json'}))
    engine = SimpliPyEngine.from_config(str(d / 'config.yaml'))
    engine.find_rules(max_source_pattern_length=3, max_target_pattern_length=3, dummy_variables=1,
                      extra_internal_terms=['0', '1', '2'], X=256, seed=7, verbose=False,
                      output_file=str(d / 'mined.json'), judge_processes=1)
    return d


def _plant(tmp_path, mine, mode, rules, sidecar_edit=None):
    """A copy of the clean file of `mode` with `rules` in place of its rows; its sidecar is
    the clean one, edited by `sidecar_edit`. A permissive file lies beside the clean f64
    file its sidecar pins (the `offered` gate)."""
    if mode == 'permissive':
        (tmp_path / FILES['strict']).write_bytes((mine / FILES['strict']).read_bytes())
    path = tmp_path / FILES[mode]
    # written as a mine writes a file, so a copy of the clean rules is byte-identical to it
    path.write_text(json.dumps([[list(lhs), list(rhs)] for lhs, rhs in rules], indent=4))
    side = json.load(open(mine / (FILES[mode] + '.provenance.json')))
    if sidecar_edit is not None:
        sidecar_edit(side)
    (tmp_path / (FILES[mode] + '.provenance.json')).write_text(json.dumps(side))
    return str(path)


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_a_clean_mine_passes_every_gate(mine, mode) -> None:
    report = verify_mine(str(mine / FILES[mode]), mode, _OPERATORS, judge_processes=1)
    assert report['ok'], report['gates']
    assert json.load(open(mine / FILES[mode])), 'vacuous: an empty file'


def _gate(report, name):
    return report['gates'][name]


def test_the_twin_shadow_gate(tmp_path, mine) -> None:
    from conftest import acj_config_path, require_or_skip
    require_or_skip(acj_config_path(), 'needs the acj vocabulary')
    ops = yaml.safe_load(open(acj_config_path()))['operators']
    sib = [(('-', 'acosh', 'atanh', '?0', '?1'), ('-', '?0', '?1')),
           (('-', '?1', 'acosh', 'atanh', '?0'), ('-', '?1', '?0'))]
    path = _plant(tmp_path, mine, 'strict', sib)
    gate = _gate(verify_mine(path, 'strict', ops, judge=core_judge), 'twin_shadow')
    assert not gate['ok'] and gate['examples'] == [[list(sib[1][0]), list(sib[1][1])]]
    path = _plant(tmp_path, mine, 'strict', sib[:1])
    assert _gate(verify_mine(path, 'strict', ops, judge=core_judge), 'twin_shadow')['ok']


def test_the_engine_owned_law_gate(tmp_path, mine) -> None:
    """The distributive law (factoring) and a canon-owned rule are the engine's."""
    factor = (('+', '*', '?0', '?1', '*', '?2', '?1'), ('*', '+', '?0', '?2', '?1'))
    canon = (('*', '?0', '1'), ('?0',))
    mined = (('*', 'exp', '?0', 'exp', '?0'), ('exp', '*', '2', '?0'))  # a rule of its own
    path = _plant(tmp_path, mine, 'strict', [factor, canon, mined])
    gate = _gate(verify_mine(path, 'strict', _OPERATORS, judge=core_judge), 'engine_owned_law')
    assert gate['examples'] == [[list(factor[0]), list(factor[1]), 'engine-owned-law'],
                                [list(canon[0]), list(canon[1]), 'canon']], gate


def test_the_engine_owned_law_gate_catches_the_sign_pull(tmp_path, mine) -> None:
    """A sign pull through an odd function is the sign orbit, which the engine owns: the core
    places that sign itself, so both sides are one canonical state and the gate flags the rule
    as the canon's."""
    ops = dict(_OPERATORS, asin={"realization": "np.arcsin", "alias": [], "inverse": "sin",
                                 "arity": 1, "precedence": 3, "commutative": False})
    pull = (('neg', 'asin', '_0'), ('asin', 'neg', '_0'))
    path = _plant(tmp_path, mine, 'strict', [pull])
    gate = _gate(verify_mine(path, 'strict', ops, judge=core_judge), 'engine_owned_law')
    assert not gate['ok'], gate


def test_the_unlicensed_gate(tmp_path, mine) -> None:
    """An f64 file holding a rule the judge files `permissive`."""
    rule = (('log', 'exp', '?0'), ('?0',))
    path = _plant(tmp_path, mine, 'strict', [rule])

    def judge(pairs):
        return ['permissive' if tuple(map(tuple, p)) == rule else 'core' for p in pairs]

    gate = _gate(verify_mine(path, 'strict', _OPERATORS, judge=judge), 'unlicensed')
    assert not gate['ok'] and gate['examples'] == [[list(rule[0]), list(rule[1]), 'permissive', []]]
    # the same file read as `permissive`, which licenses the tier
    path = _plant(tmp_path, mine, 'permissive', [rule])
    assert _gate(verify_mine(path, 'permissive', _OPERATORS, judge=judge), 'unlicensed')['ok']


def test_the_unlicensed_gate_reads_the_named_policies(tmp_path, mine) -> None:
    """A rule that holds in every mode and a named policy refuses: `2*log(3) -> log(9)` has a
    ground composite on its right (`verify.licensed`), so a file holding it fails the gate in
    every mode."""
    rule = (('*', '2', 'log', '3'), ('log', '9'))
    for mode in ('strict', 'permissive'):
        path = _plant(tmp_path, mine, mode, [rule])
        gate = _gate(verify_mine(path, mode, _OPERATORS, judge=core_judge), 'unlicensed')
        want = [list(rule[0]), list(rule[1]), 'core']
        assert not gate['ok'] and gate['examples'][0][:3] == want, (mode, gate)
        assert 'ground_composite' in gate['examples'][0][3], (mode, gate)


def test_the_preempted_gate(tmp_path, mine) -> None:
    """A ground rule f64's constructor performs (`exp 0 -> 1`)."""
    path = _plant(tmp_path, mine, 'strict', [(('exp', '0'), ('1',))])
    gate = _gate(verify_mine(path, 'strict', _OPERATORS, judge=core_judge), 'preempted')
    assert not gate['ok'] and gate['count'] == 1, gate


def test_the_dead_gate(tmp_path, mine) -> None:
    """A rule another rule takes from its own instance, ending dearer, never decides an answer:
    here two rows of one left side, the first ending at `2*x` where the second promises `x`."""
    first, second = (('exp', 'log', '_0'), ('*', '2', '_0')), (('exp', 'log', '_0'), ('_0',))
    path = _plant(tmp_path, mine, 'strict', [first, second])
    gate = _gate(verify_mine(path, 'strict', _OPERATORS, judge=core_judge), 'dead')
    assert not gate['ok'] and [e[:2] for e in gate['examples']] == [[list(second[0]),
                                                                     list(second[1])]], gate
    assert gate['examples'][0][2:] == [['exp', 'log', 'x0'], ['*', '2', 'x0']], gate


def test_a_longer_rule_is_live_beside_its_prefix(tmp_path, mine) -> None:
    """The most specific rule fires first: with `sin acos _0 -> cos asin _0` first in the file,
    `sin acos tanh _0 -> inv cosh _0` used to be dead (`sin(acos(tanh(x)))` ended at
    `cos(asin(tanh(x)))`)."""
    rules = [(('sin', 'acos', '_0'), ('cos', 'asin', '_0')),
             (('sin', 'acos', 'tanh', '_0'), ('inv', 'cosh', '_0'))]
    path = _plant(tmp_path, mine, 'permissive', rules)
    ops = _acj_operators()
    assert _gate(verify_mine(path, 'permissive', ops, judge=core_judge), 'dead')['ok']
    engine = SimpliPyEngine(operators=ops, rules=[], rules_permissive=rules)
    assert engine.simplify('sin acos tanh x0'.split(), mode='permissive') == ['inv', 'cosh', 'x0']
    assert engine.simplify('sin acos x0'.split(), mode='permissive') == ['cos', 'asin', 'x0']


def _length_4(side) -> None:
    side['params']['max_source_pattern_length'] = 4


def test_the_overlaps_gate(tmp_path, mine) -> None:
    """Two rules overlap on `sin(acos(tanh(x)))`: one takes it to `1/cosh(x)`, the other to
    `cos(asin(tanh(x)))`, and no rule joins the two. The completion the judge licenses,
    `cos asin tanh x0 -> inv cosh x0`, is missing from a file of sources to length 4, and the
    gate fails until it is there; a file of sources to length 3 does not reach its source, so
    there it lies beyond the cell and fails nothing."""
    rules = [(('sin', 'acos', '_0'), ('cos', 'asin', '_0')),
             (('sin', 'acos', 'tanh', '_0'), ('inv', 'cosh', '_0'))]
    ops = _acj_operators()
    path = _plant(tmp_path, mine, 'permissive', rules, _length_4)
    report = verify_mine(path, 'permissive', ops, judge=core_judge)
    gate = _gate(report, 'overlaps')
    # licensed, decided by the mint and accepted: missing for no named reason, so it fails
    assert not gate['ok'] and report['overlaps_undecided'] == [], gate
    assert {(' '.join(e['completion'][0]), ' '.join(e['completion'][1]))
            for e in gate['examples']} == {('cos asin tanh x0', 'inv cosh x0')}, gate
    completed = rules + [(('cos', 'asin', 'tanh', '_0'), ('inv', 'cosh', '_0'))]
    path = _plant(tmp_path, mine, 'permissive', completed, _length_4)
    assert _gate(verify_mine(path, 'permissive', ops, judge=core_judge), 'overlaps')['ok']

    def refuse(pairs):
        return ['reject'] * len(pairs)

    path = _plant(tmp_path, mine, 'permissive', rules, _length_4)
    report = verify_mine(path, 'permissive', ops, judge=refuse)
    assert _gate(report, 'overlaps')['ok'] and len(report['overlaps_refused']) == 1, report
    assert report['overlaps_refused_by'] == {'the judge': 1}, report['overlaps_refused_by']
    path = _plant(tmp_path, mine, 'permissive', rules)
    report = verify_mine(path, 'permissive', ops, judge=core_judge)
    assert _gate(report, 'overlaps')['ok'] and report['overlaps_beyond_cell'] == 1, report


def test_judge_fail_s_reaches_every_judge_the_gates_call(tmp_path, mine, monkeypatch) -> None:
    """`judge_fail_s` (the CLI's `--judge-fail-s`) is the watchdog's limit on every judgment the
    gates make, and it changes no verdict: with a longer limit the clean mine's report is the one
    the default limit gives, and the tiers of `unlicensed` and `overlaps` and the `basis` gate's
    judgment all ran under it; the overlap gate's verdicts (asked where a judge refuses a
    completion) run under it too, and a limit below the watchdog's warning brings the warning
    down with it."""
    from simplipy import mining
    path = str(mine / FILES['permissive'])
    default = verify_mine(path, 'permissive', _OPERATORS, judge_processes=1)
    watched: list[tuple[str, float, float]] = []
    judged = mining._judged

    def spy(pairs, read, processes, warn_s, fail_s):
        watched.append((getattr(read, 'func', read).__name__, warn_s, fail_s))
        return judged(pairs, read, processes, warn_s, fail_s)

    monkeypatch.setattr(mining, '_judged', spy)
    assert verify_mine(path, 'permissive', _OPERATORS, judge_processes=1, judge_fail_s=1234.5) == default
    assert {name for name, _, _ in watched} >= {'_read_tier', '_read_basis'}, watched
    assert {(warn, fail) for _, warn, fail in watched} == {(mining.JUDGE_WARN_S, 1234.5)}, watched

    def refuse(pairs):
        return ['reject'] * len(pairs)

    watched.clear()
    rules = [(('sin', 'acos', '_0'), ('cos', 'asin', '_0')),
             (('sin', 'acos', 'tanh', '_0'), ('inv', 'cosh', '_0'))]
    report = verify_mine(_plant(tmp_path, mine, 'permissive', rules, _length_4), 'permissive',
                         _acj_operators(), judge=refuse, judge_fail_s=30.0)
    assert len(report['overlaps_refused']) == 1, report
    assert ('_read_verdict', 30.0, 30.0) in watched, watched


def test_the_translation_gate(tmp_path, mine) -> None:
    """A rule the load subsumes by exact arithmetic (`* 1 ?0 -> ?0`)."""
    path = _plant(tmp_path, mine, 'strict', [(('*', '1', '?0'), ('?0',))])
    gate = _gate(verify_mine(path, 'strict', _OPERATORS, judge=core_judge), 'translation')
    assert not gate['ok'] and gate['examples'][0]['subsumed'] == 1, gate


def test_the_fingerprint_gate(tmp_path, mine) -> None:
    rules = json.load(open(mine / FILES['permissive']))

    def move_a_probe(side):
        probe = sorted(side['measure']['probes'])[0]
        side['measure']['probes'][probe] += 1

    path = _plant(tmp_path, mine, 'permissive', rules, move_a_probe)
    gate = _gate(verify_mine(path, 'permissive', _OPERATORS, judge=core_judge), 'fingerprint')
    assert not gate['ok'] and gate['count'] == 1, gate


def _unfinished(side):
    side['progress']['final'] = False


def _interrupted(side):
    side['progress']['interrupted'] = True


def _another_mode(side):
    side['mode'] = 'strict'


def _no_probes(side):
    side['measure'] = {'mode': 'permissive', 'probes': {}}


def _no_sidecar(side):
    side.clear()


@pytest.mark.parametrize('edit, gate', [
    (_unfinished, 'sidecar'), (_interrupted, 'sidecar'), (_another_mode, 'sidecar'),
    (_no_probes, 'fingerprint'), (_no_sidecar, 'sidecar')])
def test_a_vacuous_or_foreign_sidecar_fails(tmp_path, mine, edit, gate) -> None:
    """Verify-mine passes only a finished mine of the mode it is asked about."""
    rules = json.load(open(mine / FILES['permissive']))
    path = _plant(tmp_path, mine, 'permissive', rules, edit)
    if edit is _no_sidecar:
        (tmp_path / (FILES['permissive'] + '.provenance.json')).unlink()
    report = verify_mine(path, 'permissive', _OPERATORS, judge=core_judge)
    assert not report['ok'] and not report['gates'][gate]['ok'], report['gates'][gate]
    # the clean copy passes
    path = _plant(tmp_path, mine, 'permissive', rules)
    assert verify_mine(path, 'permissive', _OPERATORS, judge=core_judge)['ok']


def test_an_empty_file_fails(tmp_path, mine) -> None:
    path = _plant(tmp_path, mine, 'strict', [])
    report = verify_mine(path, 'strict', _OPERATORS, judge=core_judge)
    assert not report['ok'] and not report['gates']['rules']['ok'], report['gates']


def test_the_env_switch_gate(tmp_path, mine, monkeypatch) -> None:
    rules = json.load(open(mine / FILES['permissive']))

    def set_a_switch(side):
        side['soundness']['env_overrides'] = {'SIMPLIPY_IVL_NODE_BUDGET': '9'}

    path = _plant(tmp_path, mine, 'permissive', rules, set_a_switch)
    gate = _gate(verify_mine(path, 'permissive', _OPERATORS, judge=core_judge), 'env_switches')
    assert not gate['ok'] and gate['examples'] == [['SIMPLIPY_IVL_NODE_BUDGET', '9']]
    # ... and the check itself runs under no switch either
    path = _plant(tmp_path, mine, 'permissive', rules)
    assert _gate(verify_mine(path, 'permissive', _OPERATORS, judge=core_judge), 'env_switches')['ok']
    monkeypatch.setenv('SIMPLIPY_SOMETHING', '1')
    monkeypatch.setenv('SIMPLIPY_AC_TRACE', '1')  # a diagnostic is inert
    gate = _gate(verify_mine(path, 'permissive', _OPERATORS, judge=core_judge), 'env_switches')
    assert gate['examples'] == [['SIMPLIPY_SOMETHING', '1']]


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_the_basis_gate(tmp_path, mine, mode) -> None:
    """The sidecar records what every rule's verdict rests on in the mode, proved or on
    evidence alone, one entry per rule: a mine's own record passes, a missing, short or refused
    one fails."""
    rules = json.load(open(mine / FILES[mode]))
    report = verify_mine(_plant(tmp_path, mine, mode, rules), mode, _OPERATORS, judge=core_judge)
    assert _gate(report, 'basis')['ok'] and sum(report['basis'].values()) == len(rules), report

    def drop(side):
        side.pop('basis')

    def short(side):
        side['basis']['rules'] = side['basis']['rules'][:-1]

    def refused(side):
        side['basis']['rules'][0] = 'refused'

    for edit in (drop, short, refused):
        path = _plant(tmp_path, mine, mode, rules, edit)
        assert not _gate(verify_mine(path, mode, _OPERATORS, judge=core_judge), 'basis')['ok']


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_the_basis_gate_judges_the_record_again(tmp_path, mine, mode) -> None:
    """The gate judges each entry of the record again, not only the record's shape (a record
    with every label flipped to `proved` has the right shape): a flipped label fails, naming the
    rule, the recorded basis and the judged one."""
    rules = json.load(open(mine / FILES[mode]))
    labels = json.load(open(mine / (FILES[mode] + '.provenance.json')))['basis']['rules']
    assert 'evidence' in labels, 'vacuous: no rule held on evidence alone'

    def all_proved(side):
        side['basis']['rules'] = ['proved'] * len(side['basis']['rules'])

    gate = _gate(verify_mine(_plant(tmp_path, mine, mode, rules, all_proved), mode, _OPERATORS,
                             judge=core_judge), 'basis')
    assert not gate['ok'] and gate['count'] == labels.count('evidence'), gate
    assert all(e[2:] == ['proved', 'evidence'] for e in gate['examples']), gate


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_the_file_gate(tmp_path, mine, mode) -> None:
    """verify-mine refuses a rule file that is not the one its sidecar describes. The file's
    sha256, rule count and count per left-side length are the recorded
    ones: the clean copy passes; every slot demoted to `?` (`_0` or `$0` to `?0`), the rules
    reversed, a rule dropped or repeated, and a file written in another layout fail."""
    rules = json.load(open(mine / FILES[mode]))
    assert rules, 'vacuous: an empty file'
    assert _gate(verify_mine(_plant(tmp_path, mine, mode, rules), mode, _OPERATORS,
                             judge=core_judge), 'file')['ok']

    def demote(side):
        return ['?' + t[1:] if t[:1] in '_$!' and t[1:].isdigit() else t for t in side]

    demoted = [[demote(lhs), demote(rhs)] for lhs, rhs in rules]
    assert demoted != rules, 'vacuous: no slot to demote'
    planted_files = [(demoted, 'sha256'), (rules[:-1], 'rules_total'),
                     (rules + rules[:1], 'rules_total')]
    if len(rules) > 1:
        planted_files.append((rules[::-1], 'sha256'))
    for planted, why in planted_files:
        gate = _gate(verify_mine(_plant(tmp_path, mine, mode, planted), mode, _OPERATORS,
                                 judge=core_judge), 'file')
        assert not gate['ok'] and why in [e[0] for e in gate['examples']], (why, gate)
    path = _plant(tmp_path, mine, mode, rules)
    with open(path, 'w') as file:
        json.dump(rules, file)  # the same rules, another layout: not the bytes the mine wrote
    gate = _gate(verify_mine(path, mode, _OPERATORS, judge=core_judge), 'file')
    assert not gate['ok'] and [e[0] for e in gate['examples']] == ['sha256'], gate


def test_the_cli_exit_code(tmp_path, mine) -> None:
    from simplipy.__main__ import main
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'engine_generation': 2, 'operators': _OPERATORS,
                                      'rules': str(mine / 'rules.json')}))
    report = tmp_path / 'report.json'
    with pytest.raises(SystemExit) as done:
        main(['verify-mine', str(mine / FILES['permissive']), '--mode', 'permissive', '-e',
              str(config), '--judge-processes', '1', '--report', str(report)])
    assert done.value.code == 0 and json.load(open(report))['ok']
    planted = _plant(tmp_path, mine, 'permissive', [(('*', '1', '?0'), ('?0',))])
    with pytest.raises(SystemExit) as done:
        main(['verify-mine', planted, '--mode', 'permissive', '-e', str(config),
              '--judge-processes', '1'])
    assert done.value.code == 1
    # the retired mode is refused before any file is read
    with pytest.raises(SystemExit) as done:
        main(['verify-mine', planted, '--mode', 'real', '-e', str(config)])
    assert done.value.code != 0


def _another_libm(side):
    side['environment']['libm_fingerprint'] = 'f' * 64


def test_the_report_sets_the_hosts_libm_beside_the_mines(tmp_path, mine) -> None:
    """A mine's sidecar records the fingerprint of the libm it read, and the report compares it
    with this host's. A mismatch is no gate: a file whose gates hold still passes."""
    rules = json.load(open(mine / FILES['strict']))
    report = verify_mine(_plant(tmp_path, mine, 'strict', rules), 'strict', _OPERATORS,
                         judge=core_judge)
    assert report['libm']['match'] is True and report['libm']['recorded'] == report['libm']['host']
    report = verify_mine(_plant(tmp_path, mine, 'strict', rules, _another_libm), 'strict',
                         _OPERATORS, judge=core_judge)
    assert report['libm']['match'] is False and report['libm']['recorded'] == 'f' * 64
    assert report['ok'], report['gates']


def test_the_cli_names_both_fingerprints_before_the_gate_lines(tmp_path, mine, capsys) -> None:
    """A reader of a failing gate sees a host difference first."""
    from simplipy.__main__ import main
    rules = json.load(open(mine / FILES['strict']))
    path = _plant(tmp_path, mine, 'strict', rules, _another_libm)
    with pytest.raises(SystemExit) as done:
        main(['verify-mine', path, '--mode', 'strict', '-e', str(mine / 'config.yaml'),
              '--judge-processes', '1'])
    assert done.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    first_gate = next(i for i, line in enumerate(lines) if line.startswith(('ok  ', 'FAIL')))
    libm = [line for line in lines[:first_gate] if line.startswith('libm: ')]
    assert len(libm) == 1, lines[:first_gate + 1]
    assert "differs from the sidecar's, ffffffff" in libm[0], libm[0]


def test_a_sidecar_records_the_acceptance_and_the_code(mine) -> None:
    side = json.load(open(mine / (FILES['permissive'] + '.provenance.json')))
    assert side['acceptance']['rescue'] is True
    assert side['acceptance']['near_miss_frac'] == 0.5
    assert side['acceptance']['tiers'] == ['core', 'permissive']
    assert len(side['acceptance']['judge_digest']) == 64
    assert set(side['code_digest']) == {'core', 'python'}
    f64 = json.load(open(mine / (FILES['strict'] + '.provenance.json')))
    assert f64['acceptance']['rescue'] is False and f64['acceptance']['near_miss_frac'] is None
    assert f64['params']['interval_node_budget'] is None
    assert copy.deepcopy(f64['soundness']['env_overrides']) == {}


def test_the_offered_gate(tmp_path, mine) -> None:
    """The permissive sidecar pins the f64 file it was offered: it must lie beside it with
    the pinned bytes, and a sidecar that pins nothing fails."""
    import shutil
    for name in FILES.values():
        shutil.copy(mine / name, tmp_path / name)
        shutil.copy(mine / (name + '.provenance.json'), tmp_path / (name + '.provenance.json'))
    path = str(tmp_path / FILES['permissive'])

    def offered():
        return _gate(verify_mine(path, 'permissive', _OPERATORS, judge=core_judge), 'offered')

    assert offered()['ok'], offered()
    assert 'offered' not in verify_mine(str(tmp_path / FILES['strict']), 'strict', _OPERATORS,
                                        judge=core_judge)['gates']
    # the f64 file changes after the mine
    f64 = json.load(open(tmp_path / FILES['strict']))
    (tmp_path / FILES['strict']).write_text(json.dumps(f64[1:], indent=4))
    gate = offered()
    assert not gate['ok'] and gate['examples'] == [['strict', 'sha256', str(tmp_path / FILES['strict'])]]
    # the f64 file is gone
    (tmp_path / FILES['strict']).unlink()
    assert [e[:2] for e in offered()['examples']] == [['strict', 'missing']]
    # a permissive mine that was offered nothing
    side_path = tmp_path / (FILES['permissive'] + '.provenance.json')
    side = json.load(open(side_path))
    del side['offered']
    side_path.write_text(json.dumps(side))
    gate = offered()
    assert not gate['ok'] and gate['count'] == 1, gate


def test_the_covers_strict_gate(tmp_path, mine) -> None:
    """Permissive includes f64, so the permissive file covers the f64 file it was offered: on
    each f64 rule's generic instance, permissive's answer is no dearer than the rule's right
    side. A clean mine passes; an f64 file holding a rule whose instance the permissive file
    leaves dearer (its pin following it, so the offered gate holds) fails, naming the rule."""
    import hashlib
    import shutil
    for name in FILES.values():
        shutil.copy(mine / name, tmp_path / name)
        shutil.copy(mine / (name + '.provenance.json'), tmp_path / (name + '.provenance.json'))
    path = str(tmp_path / FILES['permissive'])

    def gates():
        return verify_mine(path, 'permissive', _OPERATORS, judge=core_judge)['gates']

    assert gates()['covers_strict']['ok'], gates()['covers_strict']
    assert 'covers_strict' not in verify_mine(str(tmp_path / FILES['strict']), 'strict', _OPERATORS,
                                              judge=core_judge)['gates']
    planted = [['exp', 'neg', 'log', '?0'], ['/', '1', '?0']]
    f64 = json.load(open(tmp_path / FILES['strict'])) + [planted]
    (tmp_path / FILES['strict']).write_text(json.dumps(f64, indent=4))
    side_path = tmp_path / (FILES['permissive'] + '.provenance.json')
    side = json.load(open(side_path))
    side['offered']['files']['strict']['sha256'] = hashlib.sha256(
        (tmp_path / FILES['strict']).read_bytes()).hexdigest()
    side_path.write_text(json.dumps(side))
    found = gates()
    assert found['offered']['ok'], found['offered']
    assert not found['covers_strict']['ok']
    assert [e[:2] for e in found['covers_strict']['examples']] == [planted]


def test_the_ground_exact_gate(tmp_path, mine) -> None:
    """A file's ground rule holds in its mode where the core's ground evaluator admits it, the one
    the engine's fold and the judge read. `exp(log(3)) -> 3` holds in f64 although float64 gives
    3.0000000000000004 against 3.0: the reals give both sides 3, and both doubles are finite;
    `log(exp(2)) -> 2` is one double; `exp(log(3)) -> 2` holds in no mode. In permissive the
    table decides, at float resolution."""
    held, same, false = ((('exp', 'log', '3'), ('3',)), (('log', 'exp', '2'), ('2',)),
                         (('exp', 'log', '3'), ('2',)))
    for mode in ('strict', 'permissive'):
        path = _plant(tmp_path, mine, mode, [held, same, false])
        gate = _gate(verify_mine(path, mode, _OPERATORS, judge=core_judge), 'ground_exact')
        assert not gate['ok'] and [e[:2] for e in gate['examples']] == [
            [list(false[0]), list(false[1])]], (mode, gate)
        clean = verify_mine(str(mine / FILES[mode]), mode, _OPERATORS, judge=core_judge)
        assert _gate(clean, 'ground_exact')['ok'], clean['gates']


def _acj_operators():
    from conftest import acj_config_path, require_or_skip
    require_or_skip(acj_config_path(), 'needs the acj vocabulary')
    return yaml.safe_load(open(acj_config_path()))['operators']


def test_a_ground_fact_the_engine_folds_is_no_rule(tmp_path, mine) -> None:
    """`preempted` is the census of ground facts: a ground rule whose left side the rule-less
    engine already takes to its right side's state. `log(-3)` folds to `nan` today."""
    fact = (('log', '(-3)'), ('float("nan")',))
    path = _plant(tmp_path, mine, 'strict', [fact])
    gate = _gate(verify_mine(path, 'strict', _acj_operators(), judge=core_judge), 'preempted')
    assert not gate['ok'] and gate['examples'] == [[list(fact[0]), list(fact[1])]], gate


def test_a_ground_nan_fact_of_a_non_integer_root_index_is_no_rule(tmp_path, mine) -> None:
    """The bulk of the published files: 106,093 of acj-5-4-llm's 138,651 f64 rules are ground
    facts with a `nan` right side, 105,085 of them `rootn` at a non-integer ground index. The
    core folds them itself, so the gate refuses every one, and a mine mints none (its mark is
    the fold)."""
    fact = (('rootn', '(-5)', 'asinh', 'tanh', '4'), ('float("nan")',))
    path = _plant(tmp_path, mine, 'strict', [fact])
    gate = _gate(verify_mine(path, 'strict', _acj_operators(), judge=core_judge), 'preempted')
    assert not gate['ok'] and gate['examples'] == [[list(fact[0]), list(fact[1])]], gate


def test_the_operators_gate(tmp_path, mine) -> None:
    """verify-mine does not trust the operator table it is given. The sidecar records the table's
    names and digest (family and slow included): the clean check passes, a table with an operator
    more, or one spec changed, fails; a sidecar recording names only (a mine before the digest) is
    checked by its names."""
    rules = json.load(open(mine / FILES['strict']))
    path = _plant(tmp_path, mine, 'strict', rules)
    side = json.load(open(mine / (FILES['strict'] + '.provenance.json')))
    assert len(side['operators_digest']) == 64
    assert _gate(verify_mine(path, 'strict', _OPERATORS, judge=core_judge), 'operators')['ok']
    more = dict(_OPERATORS, sin={"realization": "np.sin", "alias": [], "arity": 1, "precedence": 3,
                                 "commutative": False})
    gate = _gate(verify_mine(path, 'strict', more, judge=core_judge), 'operators')
    assert not gate['ok'] and [e[0] for e in gate['examples']] == ['operators', 'operators_digest']
    slow = copy.deepcopy(_OPERATORS)
    slow['exp']['slow'] = True
    gate = _gate(verify_mine(path, 'strict', slow, judge=core_judge), 'operators')
    assert not gate['ok'] and [e[0] for e in gate['examples']] == ['operators_digest'], gate

    def names_only(side):
        side.pop('operators_digest')

    path = _plant(tmp_path, mine, 'strict', rules, names_only)
    assert _gate(verify_mine(path, 'strict', slow, judge=core_judge), 'operators')['ok']
    assert not _gate(verify_mine(path, 'strict', more, judge=core_judge), 'operators')['ok']


def test_the_test_switches_record_no_override() -> None:
    """The test suite's own switches change no artifact, so a mine run where they are set records
    none of them (`env_switches` would otherwise fail on the mine's sidecar); any other
    `SIMPLIPY_*` variable is still recorded."""
    from simplipy.mining import env_overrides
    environ = {'SIMPLIPY_TEST_SPEED': '1', 'SIMPLIPY_TEST_REQUIRE_ASSETS': '1',
               'SIMPLIPY_TEST_REQUIRE_TORCH': '1', 'SIMPLIPY_IVL_NODE_BUDGET': '9', 'HOME': '/x'}
    assert env_overrides(environ) == {'SIMPLIPY_IVL_NODE_BUDGET': '9'}
