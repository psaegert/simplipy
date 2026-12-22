"""The public ``effort=`` API: the search budget on ``simplify()``.

The falsifier: ``x2*(x2 + (x1+1)/x2)`` is a mu-hill -- the
valley ``1 + x1 + x2**2`` is strictly below it in the serve ordering, but every
step toward it ascends at its node (distribute first, recollect after), so the
strict-descent chain can never reach it. With a budget the engine must land in
the valley; with ``effort=0`` the call must keep the chain's own answer.
"""
import json

import pytest
import yaml

from simplipy import UNBOUNDED, Mode, SimpliPyEngine, SimplifyStatus

# The pow-expand hill: the chain keeps the square, the search expands it and recollects.
HILL = '(x1 + 1)**2 - x1**2'
BUDGET = 64
# THE CALL'S WORK. A certificate-bound row: in strict, this prior-sampled input of the time ECDF
# spends nearly all of its work in zero-set certificates (domain-witness searches that run their
# cells out), which the allowance counts; its search does little else. A search-bound row: in
# permissive, this one spends its work in the search's candidates.
CERT_ROW = ('rootn + * x14 * * x5 + atanh tanh x5 + x14 - asin x14 + x14 + x14 acos x17 x14 tanh pow '
            'x5 3 -3').split()
SEARCH_ROW = ('- * - + x16 * x13 + x1 / + - x2 + - x10 + x12 x17 x5 + x6 + x11 + - -2 x16 x7 x8 x3 x7 / '
              'x13 x2').split()


@pytest.fixture(scope='module')
def engine(tmp_path_factory):
    # A bare acj-vocabulary engine with NO rules: the pow-expand valley is reachable
    # through the search's expansion and the constructors' recollection alone, so the
    # falsifier isolates the exploration phase from any mined ruleset.
    from conftest import acj_config_path, require_or_skip
    require_or_skip(acj_config_path(), 'needs the acj operator vocabulary')
    ops = yaml.safe_load(open(acj_config_path()))['operators']
    d = tmp_path_factory.mktemp('effort')
    (d / 'rules.json').write_text(json.dumps([]))
    (d / 'config.yaml').write_text(yaml.safe_dump({'operators': ops, 'rules': 'rules.json'}))
    with pytest.warns(UserWarning):  # the deliberate rules-less warning
        return SimpliPyEngine.from_config(str(d / 'config.yaml'))


class TestTheBudgetCrossesTheHill:
    def test_effort_zero_keeps_the_chain_answer(self, engine) -> None:
        out = engine.simplify(HILL, effort=0)
        assert engine.complexity(out) == engine.complexity(HILL), \
            'effort=0 must not enter the exploration phase'

    @pytest.mark.parametrize('mode', [Mode.strict, Mode.permissive])
    def test_the_valley_is_reached_and_is_idempotent(self, engine, mode) -> None:
        lo = engine.simplify(HILL, mode=mode, effort=0)
        hi = engine.simplify(HILL, mode=mode, effort=BUDGET)
        assert engine.complexity(hi) < engine.complexity(lo)
        assert engine.simplify(hi, mode=mode, effort=BUDGET) == hi

    def test_token_form_takes_the_budget_too(self, engine) -> None:
        tokens = engine.to_prefix(HILL)
        hi = engine.simplify(tokens, effort=BUDGET)
        assert isinstance(hi, list)
        assert engine.complexity(hi) < engine.complexity(tokens)

    def test_the_retired_mode_is_refused_whatever_the_effort(self, engine) -> None:
        with pytest.raises(ValueError, match='the real mode is retired'):
            engine.simplify(HILL, mode='real', effort=BUDGET)


class TestEffortValidation:
    def test_the_default_is_the_module_constant(self, engine) -> None:
        from simplipy.engine import DEFAULT_EFFORT
        assert engine.simplify(HILL) == engine.simplify(HILL, effort=DEFAULT_EFFORT)

    def test_effort_zero_is_byte_identical_to_the_plain_entry(self, engine) -> None:
        # The pre-effort core entry is the reference: the new dispatch at budget 0
        # must reproduce it byte-for-byte, tokens and rendering alike.
        tokens = engine.to_prefix(HILL)
        tagged = [str(t) for t in engine.to_tagged(tokens)]
        via_plain = engine._core.ac_simplify_explore(tagged, 48, "explicit", 0, rule_mode='default')
        assert via_plain == engine._core.ac_simplify_in_mode(tagged, 48, "explicit", 0, rule_mode="default")
        # The FFI's own default is the public one, so a direct `_core` caller that omits the
        # budget gets what `simplify` gives, not the chain alone.
        assert engine._core.ac_simplify_in_mode(tagged, 48, "explicit", rule_mode="default") \
            == engine._core.ac_simplify_in_mode(tagged, 48, "explicit", None, rule_mode="default")
        # The RULED default (once 4): None -- the default
        # call explores until a round finds nothing, and explicitly asking for the
        # chain alone differs on a mu-hill.
        from simplipy import DEFAULT_EFFORT
        assert DEFAULT_EFFORT is None
        assert engine.simplify(HILL) == engine.simplify(HILL, effort=None)
        assert engine.simplify(HILL) != engine.simplify(HILL, effort=0)

    @pytest.mark.parametrize('bad', [-1, -64])
    def test_negative_budgets_raise(self, engine, bad) -> None:
        with pytest.raises(ValueError, match='effort'):
            engine.simplify(HILL, effort=bad)

    @pytest.mark.parametrize('bad', [1.5, '8', True, False])
    def test_non_int_budgets_raise(self, engine, bad) -> None:
        with pytest.raises(TypeError, match='effort'):
            engine.simplify(HILL, effort=bad)

    def test_a_cap_beyond_the_index_range_is_no_cap(self, engine) -> None:
        # pyo3 cannot carry it as a usize; any such cap is the unbounded search.
        assert engine.simplify(HILL, effort=2 ** 70) == engine.simplify(HILL, effort=UNBOUNDED)

    def test_the_unbounded_search_has_one_spelling(self, engine) -> None:
        import math
        assert UNBOUNDED == math.inf
        assert engine.simplify(HILL, effort=float('inf')) == engine.simplify(HILL, effort=UNBOUNDED)
        with pytest.raises(TypeError, match='effort'):
            engine.simplify(HILL, effort=-math.inf)


class TestTheCallSaysWhenACapStoppedIt:
    """A call that a resource cap stops returns the state it reached and says so
    (``return_status=True``): the search's budget with candidates left, or ``max_passes`` before
    a pass confirmed the fixpoint."""

    TWO = 'x0*x1 + x0*x2 + x3*x4 + x3*x5'

    def test_a_call_that_ends_where_its_walk_ends_is_not_interrupted(self, engine) -> None:
        for effort in (0, None):
            answer, status = engine.simplify(HILL, effort=effort, return_status=True)
            assert answer == engine.simplify(HILL, effort=effort)
            assert status == SimplifyStatus(interrupted=False, caps=())

    def test_the_budget_stops_the_search_between_two_improvements(self, engine) -> None:
        answer, status = engine.simplify(self.TWO, effort=1, return_status=True)
        assert status == SimplifyStatus(interrupted=True, caps=('effort',))
        # a second call continues, and the uncapped search ends where nothing is left
        assert engine.simplify(answer, effort=1) != answer
        assert engine.simplify(self.TWO, return_status=True)[1].interrupted is False

    def test_the_status_comes_in_every_dialect(self, engine) -> None:
        tokens = engine.to_prefix(self.TWO)
        answer, status = engine.simplify(tokens, effort=1, return_status=True)
        assert answer == engine.simplify(tokens, effort=1)
        assert status.caps == ('effort',)

    def test_the_passes_stop_the_chain_before_its_fixpoint_is_confirmed(self) -> None:
        # One pass of a rule's step confirms nothing: the second pass would.
        from conftest import acj_config_path
        ops = yaml.safe_load(open(acj_config_path()))['operators']
        rules = [[['+', 'pow', 'sin', '_0', '2', 'pow', 'cos', '_0', '2'], ['1']]]
        e = SimpliPyEngine(operators=ops, rules=rules, rules_permissive=rules)
        expr = '+ x1 + pow sin x0 2 pow cos x0 2'.split()
        answer, status = e.simplify(expr, max_passes=1, effort=0, return_status=True)
        assert answer == ['+', 'x1', '1']
        assert status == SimplifyStatus(interrupted=True, caps=('max_passes',))
        assert e.simplify(expr, effort=0, return_status=True)[1].interrupted is False


# In strict, the root's landing releases a sum the constructors hold, and the search reads
# its answer back with that sum held again, so a landed answer and its read-back differ. The
# uncapped search used to end only where the two were equal: from such an answer it searched again
# from the same landed state until `max_passes` (48) stopped it, and reported that cap. Two of
# srbf's ground truths did under this rules-less engine; each pair is (input, the answer the capped
# call returned at 79c50f2). The uncapped search now ends at the first landed state it has already
# searched from.
RELEASED = {
    'exp-of-a-root': ('+ - * -2 rootn x1 2 / * 2 x1 log x1 exp rootn x1 2',
                      '- exp rootn x1 2 * 2 + rootn x1 2 / x1 log x1'),
    'quotient-of-nested-sums': ('/ + + + * * -1.17035 x1 + log x3 / + + x2 x3 / x3 x2 x2 x2 x3 / x3 x2 x1',
                                '- / + x2 * x3 + inv x2 1 x1 * 1.17035 + log x3 + / * x3 + inv x2 1 x2 1'),
}


class TestTheUncappedSearchEndsWhereItRepeats:
    """The uncapped search ends at the first landed state it has already searched from, and starts
    another round only from a new landed state."""

    @pytest.mark.parametrize('name', sorted(RELEASED))
    def test_a_released_answer_ends_without_the_passes_cap(self, engine, name) -> None:
        source, _ = RELEASED[name]
        _, status = engine.simplify(source.split(), mode=Mode.strict, return_status=True)
        assert status == SimplifyStatus(interrupted=False, caps=())

    @pytest.mark.parametrize('name', sorted(RELEASED))
    def test_its_answer_is_the_answer_the_capped_call_returned(self, engine, name) -> None:
        source, capped = RELEASED[name]
        answer = engine.simplify(source.split(), mode=Mode.strict)
        assert ' '.join(answer) == capped
        # one search from the chain's fixpoint (a finite budget ends after it) reaches it too
        assert answer == engine.simplify(source.split(), mode=Mode.strict, effort=2 ** 63 - 1)

    def test_a_friedman_sum_ends_after_one_search(self, engine) -> None:
        # srbf's friedman-random-100d-1pct: 37 products of shifted variables and linear forms. The
        # capped call took about 25 s; ending where it repeats, it takes under a second.
        answer, status = engine.simplify(_friedman()['input'], mode=Mode.strict, effort=UNBOUNDED,
                                         return_status=True)
        assert status == SimplifyStatus(interrupted=False, caps=())
        assert answer == _friedman()['answer']


def _friedman():
    import os
    with open(os.path.join(os.path.dirname(__file__), 'fixtures', 'friedman_100d_1pct.json')) as f:
        return json.load(f)


class TestTheDefaultCallHasAnAllowance:
    """The default call (``effort=None``) meters all of its work in one deterministic count (THE
    CALL'S WORK: constructor members, walk visits, rules tried, price walks, interval cells,
    zero-set questions, ground readings): its search spends at most ``A(n)`` of it and the whole call
    at most ``1.5 A(n)``, for an input of ``n`` nodes; where a limit binds, the call says so. The count
    is never timed, and no cache another call left moves it."""

    def test_a_certificate_bound_row_reports_the_allowance(self, engine) -> None:
        answer, status = engine.simplify(CERT_ROW, mode=Mode.strict, return_status=True)
        assert status == SimplifyStatus(interrupted=True, caps=('allowance',))
        # deterministic: the same answer and the same cap on every call
        assert engine.simplify(CERT_ROW, mode=Mode.strict, return_status=True) == (answer, status)

    def test_a_search_bound_row_reports_the_allowance(self, engine) -> None:
        answer, status = engine.simplify(SEARCH_ROW, mode=Mode.permissive, return_status=True)
        assert status == SimplifyStatus(interrupted=True, caps=('allowance',))
        assert engine.simplify(SEARCH_ROW, mode=Mode.permissive, return_status=True) == (answer, status)

    @pytest.mark.parametrize('mode', [Mode.strict, Mode.permissive])
    @pytest.mark.parametrize('row', [CERT_ROW, SEARCH_ROW])
    def test_an_unbounded_call_reads_no_allowance(self, engine, mode, row) -> None:
        _, status = engine.simplify(row, mode=mode, effort=UNBOUNDED, return_status=True)
        assert 'allowance' not in status.caps

    @pytest.mark.parametrize('effort', [2, 10 ** 6])
    @pytest.mark.parametrize('row', [CERT_ROW, SEARCH_ROW])
    def test_an_effort_cap_reads_no_allowance(self, engine, effort, row) -> None:
        # effort=k keeps its meaning: k descents, whatever work they take
        for mode in (Mode.strict, Mode.permissive):
            _, status = engine.simplify(row, mode=mode, effort=effort, return_status=True)
            assert 'allowance' not in status.caps

    @pytest.mark.parametrize('mode', [Mode.strict, Mode.permissive])
    def test_the_answer_and_its_work_are_a_function_of_the_input(self, engine, mode, tmp_path) -> None:
        # The same input with every cache cold (a fresh engine, built as the module's is, on a
        # fresh thread), warm (the module's engine again) and filled by an unbounded call (whose
        # certificates the engine keeps across calls): the same answer, the same status and the
        # same work, to the unit.
        import threading
        import warnings

        from conftest import acj_config_path

        def default(e):
            answer, status = e.simplify(CERT_ROW, mode=mode, return_status=True)
            return answer, status, e._core.ac_call_work()

        ops = yaml.safe_load(open(acj_config_path()))['operators']
        (tmp_path / 'rules.json').write_text(json.dumps([]))
        (tmp_path / 'config.yaml').write_text(yaml.safe_dump({'operators': ops, 'rules': 'rules.json'}))
        cold = {}

        def fresh():
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')  # the deliberate rules-less warning
                e = SimpliPyEngine.from_config(str(tmp_path / 'config.yaml'))
            cold['run'] = default(e)

        thread = threading.Thread(target=fresh)
        thread.start()
        thread.join()
        first = default(engine)
        assert first[2] > 0
        assert default(engine) == first
        engine.simplify(CERT_ROW, mode=mode, effort=UNBOUNDED)
        assert default(engine) == first
        assert cold['run'] == first

    @pytest.mark.parametrize('mode', [Mode.strict, Mode.permissive])
    def test_an_input_within_its_allowance_gets_the_unbounded_answer(self, engine, mode) -> None:
        # Four copies of PARTIAL take 13 descents, within the allowance their 127 nodes set, so
        # the default answer is the unbounded one.
        source = _copies(4)
        answer, status = engine.simplify(source, mode=mode, return_status=True)
        assert status == SimplifyStatus(interrupted=False, caps=())
        assert answer == engine.simplify(source, mode=mode, effort=UNBOUNDED)

    @pytest.mark.parametrize('mode', [Mode.strict, Mode.permissive])
    def test_a_search_that_finds_nothing_gets_the_unbounded_answer(self, engine, mode) -> None:
        # srbf's friedman-random-100d-1pct searches without finding anything. Each candidate is
        # charged the nodes of the state its move builds; its search of 500-odd nodes stays within
        # its allowance in both modes, and the answer is the unbounded one.
        source = _friedman()['input']
        answer, status = engine.simplify(source, mode=mode, return_status=True)
        assert status == SimplifyStatus(interrupted=False, caps=())
        assert answer == engine.simplify(source, mode=mode, effort=UNBOUNDED)


# An srbf model prediction (f64): exact folds let the search multiply the 17-digit
# coefficients out, which takes more than 4 candidate descents. Capped at 4, the first call
# stopped between two improvements and a second call continued (473.8 -> 275.8 bits).
PARTIAL = ('* - * 1.8426336222334249e-5 x_0 66.651398870432352 - + + * 0.0017852549531278935 x_0 '
           '* - * -3.7410441585838554e-6 x_0 29.336341980886485 - * 0.003721137246172343 x_0 '
           '1.4144809534136968 pow + * 0.00020869130391839415 x_0 0.46214648267002759 2 '
           '41.682127161183045').split()


def _copies(k):
    # PARTIAL over k distinct variables, summed: every copy needs its own descents, so no
    # fixed cap fits every size.
    out = list(PARTIAL)
    for j in range(1, k):
        out = ['+'] + out + [t.replace('x_0', f'x_{j}') for t in PARTIAL]
    return out


@pytest.fixture(scope='module')
def shipped():
    # The 0.14 hub artifact: mined before 0.15, so read through the legacy opt-in.
    from conftest import legacy_from_config
    from simplipy.asset_manager import get_path
    try:
        return legacy_from_config(get_path('acj-5-4-llm', install=True))
    except Exception:
        import os
        if os.environ.get('SIMPLIPY_TEST_REQUIRE_ASSETS'):
            raise
        pytest.skip('acj-5-4-llm not resolvable here')


class TestTheSearchRunsUntilItSettles:
    def test_the_default_answer_is_its_own_answer(self, shipped) -> None:
        once = shipped.simplify(PARTIAL)
        assert shipped.simplify(once) == once

    def test_a_cap_can_stop_between_two_improvements(self, shipped) -> None:
        # What the old default did: the cap is still available, and still a cap (two descents
        # stop short here; three reach the uncapped answer).
        once = shipped.simplify(PARTIAL, effort=2)
        twice = shipped.simplify(once, effort=2)
        assert twice != once
        assert shipped.complexity(twice) < shipped.complexity(once)
        assert shipped.complexity(shipped.simplify(PARTIAL)) <= shipped.complexity(twice)

    @pytest.mark.parametrize('k', [4, 5])
    def test_larger_expressions_need_more_than_any_small_cap(self, shipped, k) -> None:
        # What a search needs grows with the expression: the first copy takes five descents and
        # each further one three (its numbers group with the first copy's), so 2 copies reach
        # the uncapped answer within 6, 4 need 12 and 5 need 15, and a cap of 8 falls short here.
        # The uncapped answer is the unbounded call's: at 5 copies the default call's allowance
        # ends the search first.
        t = _copies(k)
        once = shipped.simplify(t, effort=UNBOUNDED)
        assert shipped.simplify(once) == once
        capped = shipped.simplify(t, effort=8)
        assert shipped.complexity(once) < shipped.complexity(capped)
        assert shipped.simplify(capped, effort=8) != capped

    def test_the_cheapest_candidate_is_tried_first(self, shipped) -> None:
        # Eight products whose expansion does not pay, then one that does: the candidates are
        # tried cheapest rebuilt state first, so the first descent is the ninth product's.
        terms = [f'(x{4 * i + 1} + x{4 * i + 2})*(x{4 * i + 3} + x{4 * i + 4})' for i in range(8)]
        t = shipped.infix_to_prefix(' + '.join(terms + ['(y + 1)*(y - 1)']))
        once = shipped.simplify(t)
        assert shipped.simplify(t, effort=0) != once
        assert shipped.simplify(t, effort=1) == once


# A benchmark law of 107 tokens, its constants fitted in full precision (a sum of 21 terms over 8
# variables). Its search takes more than its allowance.
FITTED = ('- - - - - - - + + + + + - - - - - + + + -0.9978000000000001 / 0.2105999999999997 x48 * '
          '0.7750000000000008 x19 * 0.7929999999999992 x43 / 0.021299999999999698 x25 * 0.5331000000000004 x18 / '
          '0.6583000000000002 x28 / 0.6766 x20 / 0.44209999999999944 x21 / * 0.058200000000000224 x25 x28 / * '
          '0.9960999999999999 x19 x18 * -0.9034907538479351 / / -0.5572829581881291 x18 x48 / * 0.6941 x43 x21 / * '
          '0.8683 x25 x43 / * 0.5548999999999998 x20 x25 / * 0.1693000000000002 x48 x19 / * 0.5669 x18 x43 / * '
          '0.9902000000000001 x19 x21 / * 0.06919999999999996 x43 x20 / * 0.795 x48 x20 * * 0.8744 x18 x28').split()


@pytest.mark.parametrize('mode, bits', [(Mode.strict, 1_236_795), (Mode.permissive, 1_179_167)])
def test_a_long_fitted_law_keeps_its_search(mode, bits) -> None:
    # `bits`: the price of the default call's answer in 0.16.2, in thousandths of a bit; its meter
    # charged a candidate by the members its constructors were handed. With each candidate charged by
    # its size (`meter::CANDIDATE_NODE`) and that version's allowance, 10,000,000 + 150,000 n units, the
    # search stopped sooner: 1,242,380 in strict, 1,194,752 in permissive.
    from conftest import acj_config_path, legacy_from_config, require_or_skip
    require_or_skip(acj_config_path(), 'needs the acj-4 asset')
    engine = legacy_from_config(acj_config_path())
    answer = engine.simplify(FITTED, mode=mode)
    assert engine.complexity(answer, certified=True, mode=mode) <= bits
