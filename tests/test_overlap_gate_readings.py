"""The overlap gate demands a completion exactly where the completion step would add it.

An overlap that does not join within the mine's cell is listed by the name of what keeps its
completion out of the file, each a named reason: the judge or a named policy (``verify.licensed``),
the mint's undecided source (a check that cannot decide refuses), in strict the mint's row agreement
(an identity float64 only rounds holds where float64's rows agree in kind), or a check of the mine's
acceptance (``RuleMiner._refusals``: liveness, a shipped rule must fire on its own generic
instance). Only a completion missing for no named reason fails. The examples are the two kinds of
overlap the 0.15 length-4 permissive mine left unjoined: 179 Bessel collapses the mint cannot decide
and one atan2 completion that never fired there; the gate demanded all 180 before it read the mint
and the acceptance. `permissive` now moves the sign of a number out of `atan2`, so that completion
fires and the gate demands it; the same completion with a variable in place of the number never
fires.
"""
import functools
import os

import numpy as np
import pytest
import yaml

import simplipy.mining as mining
from simplipy import SimpliPyEngine
from simplipy.verify import _contract, verify_rule

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE_MODE = {'strict': 'default', 'permissive': 'permissive'}
NAMES = ['x0', 'x1']


@functools.lru_cache(maxsize=1)
def shipped() -> SimpliPyEngine:
    """A rule-less engine over the shipped operators (`acj-4-llm_0.16`'s, the table of the 0.15
    and 0.16 mines: `bessely` is in it)."""
    path = os.path.join(REPO, 'assets', 'engines', 'acj-4-llm_0.16', 'config.yaml')
    return SimpliPyEngine(operators=yaml.safe_load(open(path))['operators'], rules=[],
                          rules_permissive=[])


@functools.lru_cache(maxsize=1)
def rows() -> np.ndarray:
    return np.array(_contract.judge_rows())


def holds(lhs: str, rhs: str, mode: str) -> bool:
    """The judge's reading of `lhs -> rhs` in `mode`."""
    return _contract.judged_reading(verify_rule(lhs.split(), rhs.split()), mode) is True


def mint_accepts(lhs: str, rhs: str, mode: str) -> bool:
    """The mint's pair judgment on the judge's rows, in the mode."""
    X = rows()
    ok, _ = shipped()._core.judge_pair(lhs.split(), rhs.split(), NAMES, X.flatten().tolist(),
                                       X.shape[0], rtol=1e-11, atol=1e-12,
                                       rule_mode=RULE_MODE[mode])
    return ok


def gate(monkeypatch, overlap: dict, mode: str, rules=(), read_the_mint: bool = True):
    """The gate on one overlap, the file's rules ``rules``, with the mint's readings a mine's
    gate takes (the undecided source in both modes, the row agreement in strict)."""
    monkeypatch.setattr(mining, '_unjoined_overlaps', lambda *a, **k: [overlap])
    readings = {} if not read_the_mint else {
        'undecided': mining._undecided_reading(shipped(), NAMES),
        'prefilter': (mining._prefilter_reading(shipped(), rows(), NAMES, 1e-11, 1e-12)
                      if mode == 'strict' else None)}
    return mining._overlap_gate(shipped(), RULE_MODE[mode], list(rules), mining.judge_tiers,
                                **readings)


#: The Bessel identity `(Y_{-v}(x) - Y_v(x) cos(v pi))/sin(v pi) -> J_v(x)` at v = <constant>,
#: x = acos(0), as the 0.15 permissive mine's gate recorded it: the rule's path ends at
#: `besselj(<constant>, acos(0))`, the other at `<constant>`, through the mined
#: `bessely(<constant>, acos(0)) -> <constant>` and the ground folds.
BESSEL = {
    'rule': [['/', '-', 'bessely', 'neg', '_0', '_1', '*', 'bessely', '_0', '_1', 'cos', '*',
              '_0', 'np.pi', 'sin', '*', '_0', 'np.pi'], ['besselj', '_0', '_1']],
    'instance': ['/', '-', 'bessely', 'neg', '<constant>', 'acos', '0', '*', 'bessely',
                 '<constant>', 'acos', '0', 'cos', '*', '<constant>', 'np.pi', 'sin', '*',
                 '<constant>', 'np.pi'],
    'other_path': ['<constant>'], 'rhs_path': ['besselj', '<constant>', 'acos', '0'],
    'completion': [['besselj', '<constant>', 'acos', '0'], ['<constant>']]}

#: `sin(atan2(x0, -1))`: `sin atan2 _0 -1 -> sin atan _0` takes it to `sin(atan(x0))`,
#: `sin atan2 _0 _1 -> cos atan2 _1 _0` to `cos(atan2(-1, x0))`.
ATAN2_RULES = [(('sin', 'atan2', '_0', '-1'), ('sin', 'atan', '_0')),
               (('sin', 'atan2', '_0', '_1'), ('cos', 'atan2', '_1', '_0'))]
ATAN2 = {'rule': [['sin', 'atan2', '_0', '-1'], ['sin', 'atan', '_0']],
         'instance': ['sin', 'atan2', 'x0', '-1'], 'other_path': ['cos', 'atan2', '-1', 'x0'],
         'rhs_path': ['sin', 'atan', 'x0'],
         'completion': [['cos', 'atan2', '-1', 'x0'], ['sin', 'atan', 'x0']]}

#: `sin(atan2(x0, -x1))`: `sin atan2 _0 neg _1 -> sin atan2 _0 _1` takes it to `sin(atan2(x0, x1))`,
#: `sin atan2 _0 _1 -> cos atan2 _1 _0` to `cos(atan2(-x1, x0))`.
ATAN2_VARIABLE_RULES = [(('sin', 'atan2', '_0', 'neg', '_1'), ('sin', 'atan2', '_0', '_1')),
                        (('sin', 'atan2', '_0', '_1'), ('cos', 'atan2', '_1', '_0'))]
ATAN2_VARIABLE = {'rule': [['sin', 'atan2', '_0', 'neg', '_1'], ['sin', 'atan2', '_0', '_1']],
                  'instance': ['sin', 'atan2', 'x0', 'neg', 'x1'],
                  'other_path': ['cos', 'atan2', 'neg', 'x1', 'x0'],
                  'rhs_path': ['sin', 'atan2', 'x0', 'x1'],
                  'completion': [['cos', 'atan2', 'neg', 'x1', 'x0'], ['sin', 'atan2', 'x0', 'x1']]}


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_a_completion_the_mint_cannot_decide_is_left_undecided(monkeypatch, mode) -> None:
    """A check that cannot decide refuses: a variable-free source holding a head the interval layer
    cannot enclose is not scanned, in either mode, and the refusal counts as undecided.
    `besselj(<constant>, acos(0)) -> <constant>` holds, and the judge licenses it, but the layer
    encloses `besselj` with a free order in neither reading, so the mint refuses it; `bessely`'s arm
    encloses it in float64's reading, and the mint mints `bessely(<constant>, acos(0)) ->
    <constant>` (a rule of both 0.15 files). The gate reads the mint's own predicate
    (`_core.mint_undecided`, `worker::variable_free_reading`) and lists the overlap as undecided,
    not missing; read without it, it demands the completion, so nothing else excuses it."""
    lhs, rhs = 'besselj <constant> acos 0', '<constant>'
    assert holds(lhs, rhs, mode) and not mint_accepts(lhs, rhs, mode)
    core = shipped()._core
    assert core.mint_undecided(lhs.split(), NAMES)
    assert not core.mint_undecided('bessely <constant> acos 0'.split(), NAMES)
    assert mint_accepts('bessely <constant> acos 0', '<constant>', mode)
    missing, refused, beyond, prefiltered, undecided = gate(monkeypatch, BESSEL, mode)
    assert (len(undecided), missing, refused, beyond, prefiltered) == (1, [], [], [], []), \
        (undecided, missing, refused)
    assert undecided[0]['instance'] == BESSEL['instance'] and undecided[0]['tier'] == 'core'
    assert {'rule', 'other_path', 'rhs_path', 'completion'} <= set(undecided[0])
    missing, _, _, _, undecided = gate(monkeypatch, BESSEL, mode, read_the_mint=False)
    assert len(missing) == 1 and undecided == [], missing


def test_a_completion_the_acceptance_refuses_is_refused_by_its_name(monkeypatch) -> None:
    """A shipped rule fires on its own generic instance (liveness). `cos(atan2(-x1, x0)) ->
    sin(atan2(x0, x1))` holds in permissive, and the mint certifies it, but permissive's load
    reads its left side as `cos(atan2(?1, ?0))` (atan2 odd in its first argument, which permissive
    takes for a nonzero number alone), a state permissive's walk never reaches from it: installed
    beside the two rules it completes, it never fires, and the mine's acceptance
    (`RuleMiner._refusals`) refuses it as dead. The gate lists the overlap as refused by that name,
    not as missing."""
    lhs, rhs = 'cos atan2 neg x1 x0', 'sin atan2 x0 x1'
    assert holds(lhs, rhs, 'permissive') and mint_accepts(lhs, rhs, 'permissive')
    served = shipped()._core.ac_translate_preview(
        [(['cos', 'atan2', 'neg', '?1', '?0'], ['sin', 'atan2', '?0', '?1'])], rule_mode='permissive')
    assert [list(lhs) for lhs, _, _ in served] == [['cos', 'atan2', '?1', '?0']]
    missing, refused, _, prefiltered, undecided = gate(monkeypatch, ATAN2_VARIABLE, 'permissive',
                                                       ATAN2_VARIABLE_RULES)
    assert (missing, prefiltered, undecided) == ([], [], []), missing
    assert [(o['tier'], o['refused_by']) for o in refused] == [('permissive', ['dead'])], refused
    assert refused[0]['instance'] == ATAN2_VARIABLE['instance']
    assert mining._overlap_refusal_counts(refused) == {'dead': 1}


def test_a_completion_through_a_negative_number_in_atan2_is_demanded(monkeypatch) -> None:
    """`cos(atan2(-1, x0)) -> sin(atan(x0))`: permissive's load reads its left side as
    `cos(atan2(1, ?0))`, and permissive's walk reaches that state, as strict's does (a nonzero
    number has no zero, so its sign leaves `atan2` in the reals too): installed beside the two rules
    it completes, it fires, and the gate demands it."""
    lhs, rhs = 'cos atan2 -1 x0', 'sin atan x0'
    assert holds(lhs, rhs, 'permissive') and mint_accepts(lhs, rhs, 'permissive')
    served = shipped()._core.ac_translate_preview(
        [(['cos', 'atan2', '-1', '?0'], ['sin', 'atan', '?0'])], rule_mode='permissive')
    assert [list(lhs) for lhs, _, _ in served] == [['cos', 'atan2', '1', '?0']]
    assert shipped().simplify(['cos', 'atan2', '-1', 'x0'], mode='permissive') == ['cos', 'atan2', '1', 'x0']
    missing, refused, _, prefiltered, undecided = gate(monkeypatch, ATAN2, 'permissive', ATAN2_RULES)
    assert (refused, prefiltered, undecided) == ([], [], []), refused
    assert [o['completion'] for o in missing] == [ATAN2['completion']], missing


@pytest.mark.parametrize('mode, overlap, rules', [
    # `sin(acos(_0)) -> cos(asin(_0))` and `sin(acos(tanh(_0))) -> 1/cosh(_0)` overlap on
    # `sin(acos(tanh(x0)))`: permissive holds the completion `cos(asin(tanh(x0))) -> 1/cosh(x0)`
    ('permissive',
     {'rule': [['sin', 'acos', 'tanh', '_0'], ['inv', 'cosh', '_0']],
      'instance': ['sin', 'acos', 'tanh', 'x0'], 'other_path': ['cos', 'asin', 'tanh', 'x0'],
      'rhs_path': ['inv', 'cosh', 'x0'],
      'completion': [['cos', 'asin', 'tanh', 'x0'], ['inv', 'cosh', 'x0']]},
     [(('sin', 'acos', '_0'), ('cos', 'asin', '_0')),
      (('sin', 'acos', 'tanh', '_0'), ('inv', 'cosh', '_0'))]),
    # strict holds `tanh(asinh(x0)) -> sin(atan(x0))`, and the mint's row agreement passes it
    ('strict',
     {'rule': [['acos', 'cos', 'atan', '_0'], ['abs', 'atan', '_0']],
      'instance': ['acos', 'cos', 'atan', 'sinh', 'x0'], 'other_path': ['sin', 'atan', 'x0'],
      'rhs_path': ['tanh', 'asinh', 'x0'],
      'completion': [['tanh', 'asinh', 'x0'], ['sin', 'atan', 'x0']]},
     []),
])
def test_the_gate_still_fails_on_a_completion_missing_for_no_named_reason(monkeypatch, mode,
                                                                          overlap, rules) -> None:
    """The gate excuses a completion only by a named reading. One the judge licenses,
    the mint decides and certifies (in strict on its own rows), and the acceptance takes, is
    demanded: the file lacks it, and the gate fails on it."""
    lhs, rhs = (' '.join(side) for side in overlap['completion'])
    assert holds(lhs, rhs, mode) and mint_accepts(lhs, rhs, mode)
    assert not shipped()._core.mint_undecided(lhs.split(), NAMES)
    missing, refused, _, prefiltered, undecided = gate(monkeypatch, overlap, mode, rules)
    assert (refused, prefiltered, undecided) == ([], [], []), (refused, prefiltered, undecided)
    assert [o['completion'] for o in missing] == [overlap['completion']]
