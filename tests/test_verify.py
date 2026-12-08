"""Regression wall for the verify package: the judges must SPEAK THE ENGINE'S LANGUAGE.

The 0.12 cutover changed the operator vocabulary (hyper-ops deleted, rootn added), the
boundary output format (n-ary bag tags), and the rule sorts ($-certified slots) -- and
because nothing in pytest imported simplipy.verify, both judges rotted silently: the
monitor judged every bag-tagged output 'OK' through a bare-except probe skip (fail-open),
and the gate crashed on rootn rules while its own poison self-test failed via silently
emptied DEP_OPS slots. Each test here pins one of those failure modes shut:

1. the monitor judge understands the full bag grammar (<add>/<sub>, <mul>/<div>,
   rational coefficients) and CONVICTS a wrong rewrite spelled in it,
2. unknown tokens and unevaluable pairs fail CLOSED (UNSCORED, never OK),
3. rootn is judged with the engine's five-surface semantics on both judges,
4. the gate + contract poison self-test passes (legacy AND live vocabulary,
   including the $-sort),
5. the shipping artifact's rootn/$ rules get verdicts (no crashes, no
   NO-WITNESS-by-SyntaxError),
6. tiny exists-witnesses survive fitting (the absolute-snap / zero-freeze regression
   that fabricated clause-(a) kills of sound constant-space rules),
7. the monitor's poison self-test runs ROUTINELY: every production poison is
   caught on a fast corpus and a sound rule is NOT -- the positive control that
   previously existed only for manual runs, now pinned into the wall.
"""
import json

from simplipy import SimpliPyEngine
import math
import os

import numpy as np
import pytest

import simplipy.verify as v
from simplipy.verify._contract import judge_rule
from simplipy.verify._monitor import judge_pair
from conftest import PERMISSIVE_DOMINANCE_KNOWN, acj_config_path, acj_rules_path, legacy_from_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACJ_RULES = acj_rules_path()
ACJ_CONFIG = acj_config_path()


def _staged_or_skip(path):
    """Asset gate, via the shared conftest helper (a missing
    asset under SIMPLIPY_TEST_REQUIRE_ASSETS is a FAILURE, never a silent skip)."""
    from conftest import require_or_skip
    require_or_skip(path, f'{path} not staged')


def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope='module')
def bag_engine():
    """An engine that reads the tagged form (`to_prefix`), as the sweep's engine does."""
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    return SimpliPyEngine(operators=ops, rules=[])


class TestMonitorSpeaksBagLanguage:
    """The monitor reads a tagged output through its engine (`to_prefix`) and judges the
    rewrite as the judge judges a rule."""

    def test_wrong_bag_rewrite_is_violation(self, bag_engine):
        # THE bag regression: this exact pair was once judged OK
        verdict, _ = judge_pair(['+', 'x0', 'x1'], ['<mul>', 'x0', 'x1', '</mul>'], rng(),
                                engine=bag_engine)
        assert verdict == 'VIOLATION'

    def test_correct_bag_rewrite_is_ok(self, bag_engine):
        verdict, _ = judge_pair(['+', 'x0', 'x1'], ['<add>', 'x0', 'x1', '</add>'], rng(),
                                engine=bag_engine)
        assert verdict == 'OK'

    def test_div_section_rewrite_is_ok(self, bag_engine):
        verdict, _ = judge_pair(
            ['/', 'rootn', 'x0', '2', 'rootn', 'x0', '2'],
            ['<mul>', 'pow', 'x0', '0.5', '<div>', 'pow', 'x0', '0.5', '</mul>'], rng(),
            mode='permissive', engine=bag_engine)
        assert verdict == 'OK'

    def test_a_tagged_side_without_an_engine_is_unscored(self):
        verdict, detail = judge_pair(['+', 'x0', 'x1'], ['<add>', 'x0', 'x1', '</add>'], rng())
        assert verdict == 'UNSCORED' and 'engine' in detail


class TestMonitorFailsClosed:
    def test_unknown_token_is_unscored(self):
        verdict, detail = judge_pair(['+', 'x0', 'x1'], ['frobnicate', 'x0'], rng())
        assert verdict == 'UNSCORED'
        assert 'frobnicate' in detail

    def test_legacy_hyperop_spellings_remain_judgeable(self):
        # the judge's alphabet KEEPS the deleted 0.11 vocabulary, so legacy-engine rewrites
        # stay judgeable -- and convicts this wrong one
        verdict, _ = judge_pair(['pow1_2', 'x0'], ['x0'], rng())
        assert verdict == 'VIOLATION'

    def test_a_ground_rewrite_is_judged_at_its_one_point(self):
        # atanh(1) is +inf in the table, exactly, and in float64: the rewrite holds; a wrong
        # infinity does not
        assert judge_pair(['atanh', '1'], ['float("inf")'], rng())[0] == 'OK'
        assert judge_pair(['atanh', '1'], ['float("-inf")'], rng())[0] == 'VIOLATION'


class TestRootnSemantics:
    def test_monitor_judges_rootn(self):
        # the cube root of a cube is exact in the reals; float64's kernels are 101 units in the
        # last place off at 1e-100, and its two sides finite at every point (the reals' value
        # past the cube's overflow, by the range standard), so as a rewrite it holds in both
        assert judge_pair(['rootn', 'pow', 'x0', '3', '3'], ['x0'], rng(),
                          mode='permissive')[0] == 'OK'
        assert judge_pair(['rootn', 'pow', 'x0', '3', '3'], ['x0'], rng())[0] == 'OK'
        assert judge_pair(['rootn', 'pow', 'x0', '2', '2'], ['x0'], rng())[0] == 'VIOLATION'

    def test_gate_judges_rootn(self):
        assert judge_rule(['rootn', 'exp', '?0', '(-1)'],
                          ['exp', 'neg', '?0'])['verdict'] == 'CERTIFIED'
        # a `_` slot is owed +-inf: at -inf the left side is rootn(0, -1) = 1/0, which has no
        # value (the limit rule), and the right side is +inf
        wild = judge_rule(['rootn', 'exp', '_0', '(-1)'], ['exp', 'neg', '_0'])
        assert (wild['verdict'], wild['points']) == ('KILL', [{'_0': -math.inf}]), wild
        assert judge_rule(['pow', 'rootn', '!0', '2', '2'], ['!0'])['verdict'] == 'KILL'

    def test_vacuous_index_rules_are_killed(self):
        # the artifact-defect class the repaired gate caught: a non-integer rootn index
        # is an invalid operation, so the LHS is NaN a.e. and the rewrite would invent a
        # function. The interval layer's reading in the reals encloses the expression-position index:
        # tanh stays inside (-1, 1), which holds no nonzero integer, so the left side is
        # undefined everywhere and the extension is measured
        r = judge_rule(['rootn', '(-1)', 'tanh', '?0'], ['(-1)'])
        assert r['verdict'] == 'KILL' and r['measure'] > 0, r
        assert r['tier'] not in v.MODE_TIERS['strict']


class TestZeroLanes:
    """The monitor reads a rewrite in its mode's values, through the judge: f64's IEEE 754
    signed zeros (`1/(x*0)` is +-inf by the sign of x), and permissive's values in the reals,
    where an inverted exact zero has no value (the limit rule), with nothing owed where the
    input has none."""

    #: Inputs whose exact zero is inverted, with the IEEE answer and the one-zero `+inf`.
    POLES = [
        ('inv * x1 0', '/ float("inf") x1', 'float("inf")'),
        ('inv neg * 0 x1', '/ float("-inf") x1', 'float("inf")'),
    ]

    @pytest.mark.parametrize('src,ieee,one_zero', POLES)
    def test_each_mode_reads_its_own_values(self, src, ieee, one_zero):
        def verdict(out, mode):
            return judge_pair(src.split(), out.split(), rng(), mode=mode)[0]
        assert verdict(ieee, 'strict') == 'OK' and verdict(one_zero, 'strict') == 'VIOLATION'
        assert verdict(ieee, 'permissive') == verdict(one_zero, 'permissive') == 'OK'
        with pytest.raises(ValueError, match='the real mode is retired'):
            verdict(ieee, 'real')

    def test_a_rewrite_is_labelled_by_its_modes_verdict(self):
        # each mode labels a rewrite by its own reading. `(x13 - x13)/(x13 - x13) -> 1`: the
        # interval layer does not see `x13 - x13` as an exact zero, so the reals' measure is
        # undecided (a diagnostic); f64 refuses it on its own values (0/0 against 1 at every
        # double), and permissive, which may give a value where the input has none, holds it.
        # (`1/(x11*(x13 - x13)) -> inf/x11`, undecided in the reals too, passes in f64, which
        # decides its measure in float64's values: the deployed zeros' signs make the two sides
        # agree.)
        src = '/ - x13 x13 - x13 x13'.split()
        assert judge_pair(src, ['1'], rng())[0] == 'VIOLATION'
        assert judge_pair(src, ['1'], rng(), mode='permissive')[0] == 'OK'
        assert judge_pair('/ 1 * x11 - x13 x13'.split(), '/ float("inf") x11'.split(),
                          rng())[0] == 'OK'

    def test_a_mode_without_an_answer_is_unscored(self):
        # `((x + 1e-3000) - x) * 1e3000 -> 0`: the reals' readings demand 6,000 digits, so
        # permissive's own criterion reaches no answer; float64 reads 1e-3000 as 0.0 and 1e3000
        # as inf, where the left side has no value at any double (0 * inf) and 0 does, so f64
        # refuses it. Permissive, which includes f64, is neither passed nor convicted
        src = '* - + x13 1e-3000 x13 1e3000'.split()
        verdict, detail = judge_pair(src, ['0'], rng(), mode='permissive')
        assert verdict == 'UNSCORED' and 'UNRESOLVED-COVERAGE' in detail, detail
        assert judge_pair(src, ['0'], rng())[0] == 'VIOLATION'
        # `x^2 + 1 + 1e-3000 -> x^2 + 1`: f64 reads 1e-3000 as 0.0 and the two sides are
        # bit-identical, and permissive includes f64
        src, out = '+ + pow x13 2 1 1e-3000'.split(), '+ pow x13 2 1'.split()
        assert judge_pair(src, out, rng(), mode='permissive')[0] == 'OK'
        assert judge_pair(src, out, rng())[0] == 'OK'

    def test_the_default_lane_is_the_engines_default_mode(self):
        src, ieee, one_zero = self.POLES[0]
        assert judge_pair(src.split(), ieee.split(), rng()) == \
            judge_pair(src.split(), ieee.split(), rng(), mode='strict')
        assert judge_pair(src.split(), one_zero.split(), rng())[0] == 'VIOLATION'

    def test_f64_reads_the_deployed_kernels_zero_signs(self):
        # the table's f64 values are the deployed kernels', IEEE 754's signed zeros among them
        # (`x**0.5` is a square root there, as in numpy: sqrt(-0) is -0)
        from simplipy.verify._contract import d_eval, parse
        env = {'?1': -2.0, '?2': 3.0}
        for tokens, ieee in [
                ('inv neg - x2 x2', -np.inf),          # -(+0) is -0
                ('inv * x1 - x2 x2', -np.inf),         # (-2)*(+0) is -0
                ('inv / 0 x1', -np.inf),               # 0/(-2) is -0
                ('inv / x2 float("-inf")', -np.inf),   # 3/(-inf) is -0
                ('inv + neg 0 neg 0', -np.inf),        # -0 + -0 is -0
                ('inv - neg 0 0', -np.inf),            # -0 - (+0) is -0
                ('inv - x2 x2', np.inf),               # x - x is +0
                ('inv abs neg 0', np.inf),             # |-0| is +0
                ('pow neg 0 -3', -np.inf), ('pow neg 0 -2', np.inf),
                ('rootn neg 0 -3', -np.inf), ('rootn neg 0 -2', np.inf),
                ('inv pow neg 0 3', -np.inf), ('inv pow neg 0 0.5', -np.inf),
                ('inv rootn float("-inf") -3', -np.inf),
                ('inv sin neg 0', -np.inf), ('inv tan neg 0', -np.inf),
                ('inv atan neg 0', -np.inf), ('inv tanh neg 0', -np.inf),
                ('inv asinh neg 0', -np.inf), ('inv sinh neg 0', -np.inf),
                ('inv asin neg 0', -np.inf), ('inv atanh neg 0', -np.inf),
                ('inv exp float("-inf")', np.inf),     # exp(-inf) is +0
                ('inv -0.0', -np.inf), ('inv -0', np.inf),   # a float spelling keeps its sign
                ('/ 0 0', np.nan)]:
            got = d_eval(parse(tokens.split()), env)
            assert (np.isnan(ieee) and got != got) or got == ieee, (tokens, got)

    def test_a_zero_valued_literal_span_keeps_its_sign(self):
        # `* -1 0` folds to an exact zero, whose sign IEEE reads as -0
        assert judge_pair(['inv', '*', '-1', '0'], ['float("-inf")'], rng(), mode='strict')[0] == 'OK'
        assert judge_pair(['inv', '*', '-1', '0'], ['float("inf")'], rng(),
                          mode='strict')[0] == 'VIOLATION'

    def test_an_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match='mode'):
            judge_pair(['x1'], ['x1'], rng(), mode='complex')


class TestGateSelftest:
    def test_gate_and_contract_selftest(self):
        assert v.selftest() is True


class TestDollarSort:
    def test_dollar_slots_are_judged(self):
        # undefined only at 0 and +-inf, the values the sort's certificate owes nothing
        assert judge_rule(['/', '$0', '$0'], ['1'])['verdict'] == 'CERTIFIED'
        assert judge_rule(['/', '$0', '$0'], ['0'])['verdict'] == 'KILL'


class TestTinyWitnesses:
    def test_tiny_witness_survives_fitting(self):
        # pow(exp(c), pi) at c = -5 is 1.5e-7: the old absolute integer-snap flattened
        # the fitted witness to 0 and the zero-freeze in mp_polish kept it, killing the
        # (sound) rule with a fabricated clause-(a) real change
        r = judge_rule(['pow', 'exp', '<constant>', 'np.pi'], ['<constant>'])
        assert r['verdict'] == 'CERTIFIED', r

    def test_f64_saturated_witness_survives(self):
        # acos(tanh(cosh(4))) = 2.2e-12 reads exactly 0.0 in f64 (tanh saturation);
        # the mp side must re-derive the true witness, the deployed side keeps its own
        r = judge_rule(['acos', 'tanh', 'cosh', '<constant>'], ['<constant>'])
        assert r['verdict'] == 'CERTIFIED', r


class TestMonitorPoisonSelftest:
    """The monitor's poison self-test is the proof its sweep CAN convict -- but
    nothing routine ever ran it (selftest defaults OFF; no pytest or CI step invoked
    it), so the positive control existed only for manual runs. This is the fast
    subset: the FULL production poison list against a rules-empty clean engine on the
    adversarial rows alone (the catches are driven by them), plus a NEGATIVE control: a
    sound rule presented as poison must NOT be 'caught' -- a selftest that cannot
    fail would launder a broken sweep as verified.

    The question is whether the sweep convicts, not how fast: the production sweep's
    per-expression alarm (`JUDGE_TIMEOUT_S`, 10 s) keeps one expression from eating a
    long sweep and records a timeout as unresolved, which a self-test can only read as a
    miss. So here the alarm is set far above any judgment's time, and the verdict no longer
    depends on the machine: `x0*(x1 + x2) -> x1 + x2` is judged in about 5 s on one core,
    and past 10 s on a hosted runner whose four cores the suite's workers share (missed
    there twice at cfc646e)."""

    # far above any single judgment of the poison rows; a hang still ends the test
    JUDGE_TIMEOUT_S = 600

    @pytest.fixture(scope='class')
    def setup(self):
        _staged_or_skip(ACJ_CONFIG)
        from simplipy.verify._monitor import build_engine, make_corpus
        baseline = build_engine([], ACJ_CONFIG)
        corpus = make_corpus(baseline, 0, np.random.default_rng(3))
        return baseline, corpus

    def test_all_production_poisons_caught(self, setup):
        from simplipy.verify._monitor import selftest
        baseline, corpus = setup
        assert selftest([], ACJ_CONFIG, corpus, baseline, seed=3,
                        judge_timeout_s=self.JUDGE_TIMEOUT_S) is True

    def test_sound_rule_is_not_laundered_as_caught(self, setup):
        from simplipy.verify._monitor import selftest
        baseline, corpus = setup
        sound = [(('+', '?0', '0'), ('?0',))]
        assert selftest([], ACJ_CONFIG, corpus, baseline, seed=3, poison=sound,
                        judge_timeout_s=self.JUDGE_TIMEOUT_S) is False


@pytest.mark.integration
class TestShippingArtifact:
    def test_artifact_rootn_and_dollar_rules_judgeable(self):
        _staged_or_skip(ACJ_RULES)
        rules = json.load(open(ACJ_RULES))
        census = {'CERTIFIED': 0, 'TOLERATED': 0, 'KILL': 0}
        for lhs, rhs in rules:
            toks = list(lhs) + list(rhs)
            if 'rootn' not in toks and not any(t.startswith('$') for t in toks):
                continue
            r = v.verify_rule(lhs, rhs)
            # every such rule gets a REAL verdict -- never a crash and never the
            # NO-WITNESS-by-judge-error that unjudgeable vocabulary produced. KILL is
            # NOT admitted: a shipped rule the judge
            # convicts is an alarm, not a tolerated outcome -- the old three-outcome
            # form would have waved it through.
            assert r['verdict'] in census, (lhs, rhs, r)
            # a KILL is admitted only as what this f64 file may hold: false over the reals and
            # bit-exact in float64 (below)
            assert r['verdict'] != 'KILL' or r['tier'] in v.MODE_TIERS['strict'], (lhs, rhs, r)
            census[r['verdict']] += 1
        # measured census of the shipped artifact. An artifact
        # refresh re-pins this, with evidence. The 4330 ->
        # 4325 step: `certainly_nonneg` gained its `rootn` arm, so the five
        # `abs rootn _0 {2,4,6,8,10}` rules moved into the constructors and the re-mine
        # no longer mints them. (A sixth rule dropped, `sin acos tanh _0`, carries
        # neither `rootn` nor `$` and so was never in this subset.)
        # 4325 -> 4322: `rootn(e,n) -> exp(1/n)` took the three
        # `log rootn np.e {2,4,8}` rules native as well (all three carry `rootn`).
        # 4322 -> 4301: `compose_e_power` + `exp(1) -> E`.
        # Single cause and fully enumerated: of the 140 rules the re-mine dropped, exactly
        # 21 carry `rootn` or `$`, and all 21 are `rootn <k> exp 1 -> nan` for
        # k in -10..10. Their index was the COMPOSITE `exp(1)`, which the constructor left
        # symbolic; folded to the LEAF `e` it meets the provably-non-integer-index arm and
        # the NaN is derived natively (`rootn 2 exp 1 -> nan` on a rules-free engine).
        # 4301 -> 4258: the reciprocal-base arms.
        # Single cause and fully enumerated: of the 90 rules that re-mine dropped, exactly 43
        # carry `rootn` or `$`, and all 43 are the `acosh rootn k (-m) -> nan` family for
        # k in {2,10} and m in -10..-2 -- a NEGATIVE root index, which the constructor now
        # reciprocates into a literal base and folds.
        # 4258 -> 4237: a ground source may DENOTE a special by value.
        # Single cause and fully enumerated, and it is the previous step's shape a
        # second time: of the 55 rules the re-mine dropped, exactly 21 carry `rootn` or `$`,
        # and all 21 are `rootn <k> acos (-1) -> nan` for k in -10..10. Their INDEX was the
        # composite `acos (-1)`, left symbolic; once the bare `acos (-1) -> np.pi` rule folds
        # it to the LEAF `np.pi` the index meets the provably-non-integer-index arm and the NaN
        # is derived (`rootn 2 np.pi -> nan` holds on a rules-free engine; `rootn 2 acos (-1)`
        # does NOT, because unlike `exp(1) -> E` the fold here is a rule, not a
        # constructor arm). None of the 14 ADDED rules carries `rootn` or `$`, so the excused
        # set below is untouched.
        # RE-PINNED for the 0.14.0 triple: 4237/4 -> 3815/0, on the f64 file (5,319 rules
        # against the 0.13 line's 6,594). Two causes, both intended. The judge is
        # stricter -- the contract tolerance became purely RELATIVE, so rules that
        # survived on an absolute 1e-25 floor no longer do -- and the file is now the
        # f64 file of an artifact, so every rule that is true but not f64-realised has
        # moved to the permissive file. TOLERATED reaching 0 follows from the same split:
        # a tolerated-but-unrealised rule is `permissive`-tier and is not in this file.
        # 3815 -> 3820 at THE acj-4 TRIPLE (f64 5,319 -> 5,338). Fully
        # enumerated, two families: +21 structural rootn admissions (neg-through-odd-root
        # commutation, abs/rootn orderings, rootn->pow(+-0.2) respellings at |index| 5)
        # under the widened judge; -16 `rootn {cosh,exp} <constant> k -> <constant>`
        # constant-binding folds retired by the canonical-source-class certification.
        # Net +5 in this subset, every one CERTIFIED; TOLERATED stays 0.
        # 3820/0 -> 3817/3 when the judge read THE TABLE (0.15): a root with a negative odd
        # index at a zero radicand is 1/0, which has no value under the limit rule, where the
        # rewrite gives pow(0, -0.2) = +inf -- an extension at one point (`abs rootn _0 (-5)
        # -> pow abs _0 -0.2` at 0, the `acos`/`acosh` siblings at 1). Fully enumerated.
        # 3817/3 -> 3817/0/3 under the guard rule (a null set excuses only where one slot guards
        # it): that one point is a null set no `_` slot guards (bound to a subexpression that is
        # 0 on an interval the extension has positive measure), so the three are KILLs -- held
        # in f64, since float64 reads both sides as +inf there, and so still this file's to
        # hold.
        # 3817/0/3 -> 3820/0/0: a negative power of zero has no value either (a division by
        # zero, however it is written), so at that point neither side has one, and the three
        # are CERTIFIED.
        assert census == {'CERTIFIED': 3820, 'TOLERATED': 0, 'KILL': 0}, census
        # The f64 file excuses NOTHING: the four excused rules of the one documented null-set
        # class (clause (b), undefined->defined on the null set {0} only) are TOLERATED
        # and not f64-realised, which is the `permissive` tier, so they live in the
        # permissive file and are asserted there by the next test. A new excused rule in either place is
        # a contract question, never a re-pin.

    def test_the_excused_rules_live_in_the_permissive_file(self):
        """The other half of the split, kept as its own test so that shipping the f64
        set WITHOUT its permissive sibling reports honestly: the census above still runs and
        passes, and this one skips for want of a subject rather than dragging the pair down."""
        from conftest import acj_corpus_rules_path, require_mode_sets
        require_mode_sets()
        permissive_rules = json.load(open(acj_corpus_rules_path()))
        permissive_keys = {(tuple(a), tuple(b)) for a, b in permissive_rules}
        assert (('/', '$0', '$0'), ('1',)) in permissive_keys      # x/x -> 1
        assert (('/', '0', '$0'), ('0',)) in permissive_keys       # 0/x -> 0
        # The two MULTIPLICATIVE spellings are AC-duplicates of `x/x -> 1` and the 0.14
        # mine dedups them, so the SPELLINGS are gone and the BEHAVIOUR is not. Asserting
        # spellings here would pin the mine's dedup rather than the contract question,
        # which is whether the excused rewrite still happens.
        from simplipy import Mode
        engine = legacy_from_config(ACJ_RULES.replace('rules.json', 'config.yaml'))
        for tokens in (['*', 'x0', 'inv', 'x0'], ['*', 'inv', 'x0', 'x0'],
                       ['/', 'x0', 'x0']):
            assert engine.simplify(list(tokens), mode=Mode.permissive) == ['1'], tokens
        assert engine.simplify(['/', '0', 'x0'], mode=Mode.permissive) == ['0']


class TestJudgeParityExactness:
    """The table reads an exponent's integrality and parity exactly, beyond 2^53 (a written
    integer is the integer it spells), so sound engine folds whose exponents are beyond-2^53
    integer literals are not convicted (extreme-lane smoke rows 32/301/796); past its
    precision budget it refuses rather than guess."""

    @staticmethod
    def _value(tokens):
        from mpmath import mp
        from simplipy.verify._contract import c_eval, parse
        with mp.workdps(50):
            return c_eval(parse(tokens.split()), {})

    def test_pow_parity_exact_beyond_2_53(self):
        from mpmath import mpf
        assert self._value('pow float("-inf") 9007199254740993') == mpf('-inf')   # odd
        assert self._value('pow float("-inf") 9007199254740992') == mpf('inf')    # even
        assert self._value('pow float("-inf") 1e40') == mpf('inf')                # even
        assert self._value('pow -1 10000000000000000001') == -1                   # odd

    def test_beyond_precision_magnitudes_stay_unresolvable(self):
        from mpmath import isnan
        from simplipy.verify._contract import Unresolved
        for tokens in ('pow float("-inf") 1e400', 'pow -2 1e400', 'pow -1 exp 214.6'):
            with pytest.raises(Unresolved):
                self._value(tokens)
        # a non-integer exponent of a negative base has no value
        assert isnan(self._value('pow float("-inf") 2.5'))

    def test_rootn_index_value_strict(self):
        from mpmath import isnan, mpf
        r = self._value('rootn 2 9007199254740993')        # huge odd index resolves
        assert abs(r - 1) < mpf('1e-14') and r > 1
        assert isnan(self._value('rootn 2 1e400'))          # past the index cap: no value


class TestRuleFilesAreDataNotCode:
    """`verify_ruleset` adjudicates rule sets it did NOT produce -- so a leaf
    token is untrusted DATA. It used to reach `eval(t, {'np': np, 'float': float})`,
    whose globals dict omits __builtins__, so CPython injects the real ones and a token
    becomes an arbitrary Python expression. Demonstrated end to end before the fix: a
    rules.json whose lhs token was an __import__ payload WROTE ITS MARKER FILE through
    the documented public entry point, and was then judged as if it were a rule."""

    def test_a_rules_file_cannot_execute_code(self, tmp_path):
        marker = tmp_path / 'PWNED'
        payload = f'__import__("pathlib").Path("{marker}").write_text("pwned")'
        path = tmp_path / 'hostile_rules.json'
        path.write_text(json.dumps([[[payload], ['0']]]))
        report = v.verify_ruleset(str(path))
        assert not marker.exists(), 'a rules.json token executed as Python'
        assert report['buckets']['UNSUPPORTED-SHAPE'] == [0], report['buckets']
        for bucket in ('CERTIFIED', 'TOLERATED', 'KILL'):
            assert report['buckets'][bucket] == [], f'payload reached the {bucket} path'

    def test_every_shipped_literal_spelling_is_accepted(self):
        """The acceptor must not refuse the corpus it exists to gate: `(-N)` alone is
        26.98% of literal occurrences in the shipped artifact (3,981 of 6,803 rules)."""
        from fractions import Fraction

        from simplipy.verify._contract import UnsupportedToken, literal_value
        assert literal_value('(-10)') == Fraction(-10)
        assert literal_value('.5') == Fraction(1, 2) and literal_value('2.125') == Fraction(17, 8)
        assert literal_value('np.pi') == math.pi and literal_value('np.e') == math.e
        assert literal_value('float("inf")') == math.inf
        assert literal_value('float("-inf")') == -math.inf
        assert math.isnan(literal_value('float("nan")'))
        # ONE GRAMMAR: the judge reads a literal exactly where the engine's evaluator does
        # (THE TABLE's reader), which spells the infinities with double quotes only
        with pytest.raises(UnsupportedToken):
            literal_value("float('-inf')")
        assert literal_value('1/3') == Fraction(1, 3)  # legal in a foreign ruleset

        # A decimal literal denotes the EXACT rational it spells, not the nearest
        # double. Asserted where the two differ, because that difference is the defect:
        # a mis-rendered literal is wrong by the same 5.5e-17 at every precision rung, so
        # the gap does not decay and the judge reads it as an analytic difference. It
        # convicted the exact identity `inv(-10/t) -> -0.1*t` as a clause-(a) REAL-CHANGE
        # at measure 1.0. The deployed lane still reads the double -- that is
        # what deployment computes -- so only the CONTRACT lane changed.
        assert literal_value('-1e-09') == Fraction(-1, 10 ** 9) != Fraction(-1e-09)
        assert literal_value('-0.1') == Fraction(-1, 10) != Fraction(float('-0.1'))

    @pytest.mark.parametrize('token', [
        '__import__("os").system("true")', 'open("/etc/passwd")', 'np.pi + 1',
        '(-1)*2', 'float("1/3")', 'x0.__class__', '1/0', '()', 'lambda: 1',
        '[1,2]', 'np.__loader__', 'eval("1")',
    ])
    def test_anything_outside_the_grammar_is_refused(self, token):
        from simplipy.verify._contract import UnsupportedToken, literal_value
        with pytest.raises(UnsupportedToken):
            literal_value(token)


class TestDiagonalBinding:
    """The opposite-polarity hole: `judge_rule` sampled wildcard slots
    INDEPENDENTLY, so the diagonal binding {_0 = _1} was a null event to it -- yet
    for a rewrite rule the diagonal is a real, engine-reachable instance family:
    with _0 = _1 = log(x0) the collector refuses t - t -> 0 (nan-capable), the
    pattern (a-b)/(b-a) matches, and the engine rewrote a nan-EVERYWHERE expression
    to -1. judge_pair (instance-level) convicts the same pair; the two authorities
    must not be disjointly blind. The judge now scans a diagonal lane."""

    def test_diagonal_nan_rule_is_killed(self):
        from simplipy.verify import verify_rule
        v = verify_rule(['/', '-', '_0', '_1', '-', '_1', '_0'], ['(-1)'])
        assert v['verdict'] == 'KILL', v

    def test_sound_multislot_rules_stay_certified(self):
        from simplipy.verify import verify_rule
        # diagonal-safe multi-slot rules must not be collateral: x*y -> y*x is exact
        # everywhere including the diagonal (nan*x and x*nan agree at the atom too).
        assert verify_rule(['*', '_0', '_1'], ['*', '_1', '_0'])['verdict'] == 'CERTIFIED'
        # (a-b)+(b-a) -> 0 at `_` dies under the nan-erasure rule: it erases nan whenever
        # EITHER subtree is nan-valued -- off the diagonal, not because of it. The
        # data-sort spelling keeps this test's question -- the DIAGONAL must not
        # convict -- alive without the nan question: at ?0 = ?1 the residual is 0.
        assert verify_rule(['+', '-', '_0', '_1', '-', '_1', '_0'], ['0'])['verdict'] == 'KILL'
        assert verify_rule(['+', '-', '?0', '?1', '-', '?1', '?0'], ['0'])['verdict'] == 'CERTIFIED'


class TestTheRealisationAxis:
    """The judge reports WHICH AUTHORITY a rule answers to, not just a verdict.

    The two notions of soundness are INCOMPARABLE -- a rule can be true and
    unrealised (`atanh(tanh t) -> t`: exactly t on R, `inf` in f64 past 19.06) or
    realised and untrue (`asin(1e-8) -> 1e-8`: bit-identical in f64, wrong by
    1.7e-17). So this is a second axis. Permissive includes f64: a realised rule holds in
    both modes, whatever the reals say, and the tier is the set of modes it holds in.
    """

    def test_the_tiers_are_reachable_and_correctly_assigned(self):
        from simplipy.verify._contract import judge_rule
        cases = [
            # true AND realised
            (['*', '(-1)', 'asin', '_0'], ['asin', 'neg', '_0'], 'core'),
            # realised, NOT true, but within float resolution of the true value: bit-identical
            # in f64, wrong by 1.7e-17 relatively, which permissive serves
            (['asin', 'pow', '10', '(-8)'], ['1e-08'], 'core'),
            # true, NOT realised: tanh attains exactly 1.0 from 19.061547465398498,
            # so the deployed engine answers inf where the rule answers the argument
            (['atanh', 'neg', 'tanh', '!0'], ['neg', '!0'], 'permissive'),
            # realised, NOT true beyond float resolution: float64's tanh(40) is 1.0, the
            # true one below 1. A fully numeric rule is read on each mode's own value: f64 holds
            # it, permissive (the table's 0) does not, and a rule strict alone holds is `reject`
            # (strict's fold writes the part itself, here the reals' 0)
            (['floor', 'tanh', '40'], ['1'], 'reject'),
            # NEITHER -- constructed, not drawn from the artifact. `sin t -> t` is false on R
            # and not reproduced by f64, unconditionally.
            (['sin', '_0'], ['_0'], 'reject'),
        ]
        for lhs, rhs, want in cases:
            got = judge_rule(list(lhs), list(rhs))
            assert got['tier'] == want, f'{" ".join(lhs)} -> {" ".join(rhs)}: {got}'

    def test_a_TOLERATED_rule_that_fills_f64_nan_holes_on_a_null_set_is_core(self) -> None:
        """One f64 standard: the f64 constructors fill a NaN hole on a null set (`x1/x1`
        is `1`), so the judge files a rule that does only that as realised in f64.

        `/ ?0 ?0 -> 1` is true off the null set {0}, which is what TOLERATED means; f64
        answers nan at 0, a hole the rewrite fills at exactly the event the contract
        tolerated. A disagreement of any other kind keeps a TOLERATED rule `permissive`
        (the table below)."""
        from simplipy.verify._contract import _tier, judge_rule
        got = judge_rule(['/', '?0', '?0'], ['1'])
        assert got['verdict'] == 'TOLERATED'
        assert got['realised'] is True
        assert got['tier'] == 'core'
        # the whole table, so a future edit has to move a documented cell on purpose: strict
        # holds where its reading holds (True), permissive where its reading holds -- the one that
        # includes the float64 permissive reads (`_settle`: one zero, and a division by an exact
        # zero as no value) -- and `None` (no answer reached) refuses as `False` does:
        # absent evidence supports no claim. A rule only strict holds is `strict`. The reals'
        # verdict is no input.
        readings = (True, False, None)
        assert [_tier(f, p) for f in readings for p in readings] == [
            'core', 'strict', 'strict', 'permissive', 'reject', 'reject',
            'permissive', 'reject', 'reject']

    def test_a_ground_rule_is_decided_on_each_modes_value(self):
        """A ground rule has one point. f64 holds it where float64 gives both sides one double,
        or where the reals give both one value and float64's two values are of one kind:
        float64's sin(exp(log(pi))) is 4.4e-16 and its sin(np.pi) 1.2246467991473532e-16, both
        finite as 0 is, and the reals give 0 (`exp(log(pi))` is pi there, a snap), so both
        hold in f64 and in permissive. Where float64's kind differs from the reals', only
        float64's own double holds: `tan(asin(1)) -> 0` is refused in f64 (1.6e16, the reals
        no value)."""
        from simplipy.verify._contract import judge_rule
        got = judge_rule(['sin', 'exp', 'log', 'np.pi'], ['0'])
        assert got['verdict'] == 'CERTIFIED'
        assert got['realised'] is True and got['basis']['strict'] == 'proved'
        exact = judge_rule(['sin', 'np.pi'], ['0'])
        assert (exact['verdict'], exact['realised'], exact['tier']) == ('CERTIFIED', True, 'core')
        assert judge_rule(['tan', 'asin', '1'], ['0'])['realised'] is False

    def test_the_axis_is_additive_engine_misalign_keeps_its_gate(self):
        """The realisation accumulator runs unconditionally; ENGINE-MISALIGN keeps its
        original gate (contract certifies AND deployment diverges AND all-real
        bindings). A rule the contract also rejects is a KILL, not a misalignment."""
        from simplipy.verify._contract import judge_rule
        got = judge_rule(['asin', 'pow', '10', '(-8)'], ['1e-08'])
        assert got['verdict'] == 'KILL' and got['realised'] is True


class TestUlpGapZeroCanonicalization:
    """view(-0.0) is int64-min: the raw view subtraction against a positive double
    wrapped (RuntimeWarning at the F-flag site, seen live in the acj-5-4 sweep) and
    convicted 1-ULP agreements as real changes. The fix: both
    zeros canonicalize to +0.0 on entry; everything else is pinned unchanged."""

    def test_negative_zero_pairs_like_positive_zero(self) -> None:
        import warnings
        from simplipy.verify._contract import _ulp_gap
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert _ulp_gap(-0.0, 5e-324) == 1
            assert _ulp_gap(-0.0, 1.0) == _ulp_gap(0.0, 1.0) != float('inf')
            assert _ulp_gap(-0.0, 0.0) == 0

    def test_the_unfixed_semantics_are_pinned(self) -> None:
        from simplipy.verify._contract import _ulp_gap
        assert _ulp_gap(-0.0, -5e-324) == float('inf')    # zero vs negative half-line
        assert _ulp_gap(-5e-324, 5e-324) == float('inf')  # a genuine sign change
        assert _ulp_gap(-1.0, -1.0000000000000002) == 1   # ordinary negative pair


class TestTheRealisationBound:
    """`realised` decides the f64 tiers and therefore what ships in `rules.json`. The
    bar it uses is derived (see `compare_deployed_realised`), and these pin the three
    properties that derivation rests on."""

    def test_the_old_1e_9_floor_would_admit_a_100_percent_error(self) -> None:
        """The retired bound's defect. `e**sinh(-5)` is 5.942307292381135e-33 and the
        rule says 0.0 -- two ordinary, different doubles. The retired bound was
        `1e-9 * max(1.0, |a|, |b|)`, an ABSOLUTE 1e-9 for anything below 1, so it read
        that as an f64 equality. Harmless while every KILL was deleted; an admission path
        into the default rule set once the gate began routing on the tier."""
        from simplipy.verify._contract import judge_rule
        got = judge_rule(['pow', 'np.e', 'sinh', '(-5)'], ['0'])
        assert got['verdict'] == 'KILL'
        assert got['realised'] is False
        assert got['tier'] == 'reject'

    def test_rounding_is_realised_but_divergence_is_not(self) -> None:
        """The bound (8 units in the last place, strict's first reading) has to separate two
        things bit-exactness cannot. `1/exp(x)` and `exp(-x)` differ by ONE ulp -- libm doing
        its job, and still what f64 computes. `acos(cos(cos x))` and `|cos x|` differ by 2377
        ULP at x=300, where cos's argument reduction genuinely falls apart; true in the reals,
        its two sides finite at every point, it holds in strict by the second reading."""
        from simplipy.verify._contract import judge_rule
        rounding = judge_rule(['/', '1', 'exp', '?0'], ['exp', 'neg', '?0'])
        assert rounding['realised_float64'] is True and rounding['tier'] == 'core'
        divergent = judge_rule(['acos', 'cos', 'cos', '_0'], ['abs', 'cos', '_0'])
        assert divergent['realised_float64'] is False and divergent['realised_kinds'] is True
        assert divergent['realised'] is True and divergent['tier'] == 'core'

    def test_the_bound_is_the_tables_and_sits_in_an_empty_region(self) -> None:
        """WHY 8 AND NOT 4 OR 16. Over the rules bit-exactness moves, the gap distribution
        is 310 at 1 ULP, a thin tail through 7, then NOTHING until 57: every bound in
        [8, 56] gives the identical partition; 4 splits the rounding cluster in half. The
        bound is THE TABLE's f64 agreement, defined once in the core
        (`_core.TABLE_REALISED_ULP`), and the judge's mirror is the same number.

        The 1-ULP rounding of `1/exp(x)` is within the bound, and the 2377-ULP divergence is not.
        (The 6-ULP straddler of the old probe set, `abs(sin(acos x)) -> cos(asin x)`, is past it for
        another reason: at x = 1 the table reads cos(pi/2) as exactly 0, no longer snapping, so
        the f64 lane compares 0 against float64's cos(fl(pi/2)) = 6.1e-17. And
        `pi - acos(x) -> acos(-x)`, whose worst gap on the judge's grid was 7 ULP, is past it
        since the f64 lane reads the mint's rows too: near x = -1 the subtraction cancels, 77
        ULP at x = -0.99971.) Each of the four is true in the reals with float64's two sides
        finite at every point, so strict holds it by its second reading."""
        from simplipy import _core
        from simplipy.verify import _contract as C
        assert C.REALISED_ULP == _core.TABLE_REALISED_ULP == 8
        eight = 1.0
        for _ in range(8):
            eight = float(np.nextafter(eight, np.inf))
        assert _core.table_f64_agree(1.0, eight) == 'eq'
        assert _core.table_f64_agree(1.0, float(np.nextafter(eight, np.inf))) == 'REAL-CHANGE'
        probes = [(['-', 'np.pi', 'acos', '_0'], ['acos', 'neg', '_0'], False, 'core'),  # 77 ULP
                  (['/', '1', 'exp', '?0'], ['exp', 'neg', '?0'], True, 'core'),             # 1 ULP
                  (['acos', 'cos', 'cos', '_0'], ['abs', 'cos', '_0'], False, 'core'),       # 2377
                  (['abs', 'sin', 'acos', '_0'], ['cos', 'asin', '_0'], False, 'core'),
                  (['pow', 'np.e', 'sinh', '(-5)'], ['0'], False, 'reject')]             # gross
        got = [C.judge_rule(a, b) for a, b, _, _ in probes]
        assert [(d['realised_float64'], d['tier']) for d in got] == [(f, t) for _, _, f, t in probes]


class TestTheF64MagnitudeLadder:
    """float64's lane probes every slot from the smallest normal double to the largest: a
    rounding harmless at moderate magnitudes is not harmless at every one."""

    @pytest.mark.parametrize('lhs, rhs', [
        ('sinh asinh _0', '_0'),                # 66 units in the last place at 1e100
        ('sinh asinh ?0', '?0'),
        # tan near pi/2 magnifies atan's rounding (at a `!` slot's +inf, 1.633123935319537e16
        # against +inf, a value read)
        ('tan atan asinh ?0', 'asinh ?0'),
    ])
    def test_a_rounding_at_a_large_magnitude_is_past_8_units_and_of_one_kind(self, lhs, rhs) -> None:
        """The bound of 8 units in the last place refuses the rounding the ladder finds; the two
        sides stay finite, so strict holds the rule by its second reading."""
        from simplipy.verify._contract import judge_rule
        got = judge_rule(lhs.split(), rhs.split())
        assert got['verdict'] in ('CERTIFIED', 'ENGINE-MISALIGN') and \
            got['realised_float64'] is False and got['tier'] == 'core', got

    def test_a_range_event_at_a_large_magnitude_takes_the_true_value(self) -> None:
        """`asinh(sinh(x)) -> x`: sinh overflows past 710.48, where the true value stands."""
        from simplipy.verify._contract import judge_rule
        assert judge_rule(['asinh', 'sinh', '?0'], ['?0'])['tier'] == 'core'


class TestTheF64RangeStandard:
    """f64 promises the evaluator's value wherever nothing overflows or underflows;
    overflows are a special case. The constructors give the true value where an
    intermediate leaves the range (`x1*x2/x2 -> x1`, `exp(x1)/exp(x1) -> 1`), so at a point
    where an operation of either side overflows or underflows the judge's deployed lane
    accepts the true value as well as the evaluator's, and it compares every other point
    with the same bar as before."""

    F64 = v.MODE_TIERS['strict']

    def test_a_rule_that_differs_only_out_of_range_is_f64(self) -> None:
        """`rootn(exp(x), 2) -> exp(x/2)` and `exp(x)/exp(x) -> 1` are true on R and
        computed by f64 at every point where exp stays in range; they differed only past
        exp's overflow (709.78) and underflow (-745.13), which made them ENGINE-MISALIGN,
        tier `permissive`, and kept them out of the f64 set."""
        for lhs, rhs in ((['rootn', 'exp', '?0', '2'], ['exp', '/', '?0', '2']),
                         (['rootn', 'exp', '?0', '2'], ['exp', '*', '0.5', '?0']),
                         (['/', 'exp', '?0', 'exp', '?0'], ['1'])):
            got = judge_rule(lhs, rhs)
            assert (got['verdict'], got['realised'], got['tier']) \
                == ('CERTIFIED', True, 'core'), (lhs, rhs, got)
            assert got['out_of_range'] > 0, got
        assert v.verify_ruleset([[['rootn', 'exp', 'x0', '2'], ['exp', '/', 'x0', '2']],
                                 [['/', '1', 'exp', 'x0'], ['exp', 'neg', 'x0']]],
                                mode='strict')['is_clean'] is True

    def test_a_ground_rule_takes_the_range_standard(self) -> None:
        """A ground rule's one point is read as a rule's points are: where the reals give both
        sides one value, float64's kinds are compared with the range standard, so at an overflow
        the true value stands beside float64's. `rootn(exp(800.5), 2) -> exp(1601/4)`,
        `exp(800)/exp(800) -> 1` and `log(exp(1000)) -> 1000` hold in the reals, change
        float64's value (inf, NaN and inf against a finite double) only through an overflow,
        and hold in both modes."""
        for lhs, rhs in ((['rootn', 'exp', '800.5', '2'], ['exp', '400.25']),
                         (['/', 'exp', '800', 'exp', '800'], ['1']),
                         (['log', 'exp', '1000'], ['1000'])):
            got = judge_rule(lhs, rhs)
            assert (got['realised'], got['tier']) == (True, 'core'), (lhs, rhs, got)

    def test_at_a_range_event_only_the_two_values_are_accepted(self) -> None:
        """The special case admits the true value beside the evaluator's, nothing else.
        `exp(1000) -> 5` gives neither and stays `reject`; the evaluator's own value stays
        realised, whether true (`exp(1000) -> inf` is the extended reading) or not
        (`exp(sinh(-10))` is 1e-4783, and f64 computes 0.0)."""
        got = judge_rule(['exp', '1000'], ['5'])
        assert (got['tier'], got['out_of_range']) == ('reject', 0), got
        # float64's own value holds in f64; permissive's own value of exp(1000) is finite, so
        # only strict holds it, and the tier of a rule strict alone holds is `reject`
        got = judge_rule(['exp', '1000'], ['float("inf")'])
        assert (got['realised'], got['permissive'], got['tier']) == (True, False, 'reject'), got
        got = judge_rule(['exp', 'sinh', '(-10)'], ['0'])
        assert (got['verdict'], got['realised'], got['tier']) == ('KILL', True, 'core'), got

    def test_saturation_inside_the_range_is_still_compared(self) -> None:
        """`tanh` attains exactly 1.0 from 19.06 without leaving the range, and
        `atanh(1.0)` is a pole, not an overflow: no point is a range event, and f64 still
        refuses `atanh(tanh(x)) -> x`."""
        got = judge_rule(['atanh', 'tanh', '?0'], ['?0'])
        assert (got['verdict'], got['tier'], got['out_of_range']) \
            == ('ENGINE-MISALIGN', 'permissive', 0), got
        assert got['tier'] not in self.F64

    def test_a_difference_at_an_ordinary_point_still_refuses(self) -> None:
        """Accepting the true value at a range event removes none of the bar elsewhere.
        `log(exp(x)) -> x` gives the true value past exp's overflow and underflow, and is
        still refused by the bound of 8 units in the last place: exp rounds a small argument
        into the neighbourhood of 1, so at the grid point 0.0137421 the deployed sides differ
        by 34 ULP, with nothing out of range. Its two sides are finite there, so strict holds
        it by its second reading."""
        from simplipy.verify import _contract as C
        got = judge_rule(['log', 'exp', '?0'], ['?0'])
        assert got['out_of_range'] > 0
        assert (got['verdict'], got['realised_float64'], got['realised_kinds'], got['tier']) == \
            ('CERTIFIED', False, True, 'core')
        x = C.F(0.0137421)
        in_range = [True]
        with np.errstate(all='ignore'):
            lhs = C.d_eval(C.parse(['log', 'exp', '?0']), {'?0': x}, in_range)
        assert in_range[0] and C._ulp_gap(float(lhs), float(x)) > C.REALISED_ULP
        assert judge_rule(['sin', '?0'], ['?0'])['tier'] == 'reject'

    def test_permissive_reads_the_contract_alone(self) -> None:
        """The contract lane is untouched: every rule above is true on R, so each stays
        licensed in `permissive`, and a false one stays out."""
        for lhs, rhs in ((['rootn', 'exp', '?0', '2'], ['exp', '/', '?0', '2']),
                         (['log', 'exp', '?0'], ['?0']), (['atanh', 'tanh', '?0'], ['?0'])):
            assert judge_rule(lhs, rhs)['tier'] in v.MODE_TIERS['permissive']
        assert judge_rule(['sin', '?0'], ['?0'])['tier'] not in v.MODE_TIERS['permissive']

    @pytest.mark.parametrize('op, args, out', [
        ('exp', (800.0,), True), ('exp', (-800.0,), True), ('exp', (-740.0,), True),
        ('*', (1e200, 1e200), True), ('*', (1e-200, 1e-200), True),
        ('+', (1e308, 1e308), True), ('pow', (10.0, 400.0), True),
        ('inv', (1e308,), True), ('cosh', (800.0,), True), ('rootn', (5e-324, -1.0), True),
        # poles: an exact infinity is what the operator computes
        ('atanh', (1.0,), False), ('log', (0.0,), False), ('/', (1.0, 0.0), False),
        ('pow', (0.0, -1.0), False), ('rootn', (0.0, -2.0), False), ('inv', (0.0,), False),
        # exact zeros are not underflows
        ('-', (0.5, 0.5), False), ('log', (1.0,), False), ('acos', (1.0,), False),
        ('*', (0.0, 1e-200), False),
        # saturation inside the range, and non-finite operands
        ('tanh', (20.0,), False), ('exp', (math.inf,), False), ('exp', (700.0,), False),
    ])
    def test_the_operation_classifier(self, op, args, out) -> None:
        """THE TABLE's f64 reading marks exactly the operations that overflow or underflow."""
        from simplipy.verify import _contract as C
        names = ['?0', '?1'][:len(args)]
        in_range = [True]
        value = C.d_eval(C.parse([op] + names), dict(zip(names, map(C.F, args))), in_range)
        assert (not in_range[0]) is out, (op, args, value)

    def test_the_classifier_covers_the_whole_vocabulary(self) -> None:
        """The event is the core's one definition, which the miner's scan reads too. An
        operator outside its table is never read as out of range, so every operator the
        judge speaks must be in it on purpose."""
        from simplipy import _core
        from simplipy.verify import _contract as C
        unknown = [op for op, arity in C.ARITY.items()
                   if _core.range_event(op, [1.0] * arity, 1.0) is None]
        assert unknown == []
        assert _core.range_event('no-such-operator', [1.0], math.inf) is None


class TestCleanlinessIsPerMode:
    """With one rule set per mode, "clean" cannot mean "no fatal bucket": that is wrong in
    both directions, and the soundness claim makes the per-mode gate load-bearing rather
    than optional."""

    # `1/exp(x) -> exp(-x)`: true, realised in f64, and admitted by the load's policies
    CORE = [['/', '1', 'exp', 'x0'], ['exp', 'neg', 'x0']]
    PERMISSIVE = [['atanh', 'tanh', 'x0'], ['x0']]
    REJECT = [['sin', 'x0'], ['x0']]

    def test_the_same_rule_is_clean_for_one_file_and_dirty_for_another(self) -> None:
        """`atanh(tanh t) -> t` is true on R and not f64-realised. In the permissive file it
        is exactly what belongs there; in rules.json it would be a rewrite the deployed
        evaluator contradicts. One rule, two answers -- which a bucket count cannot say."""
        from simplipy.verify import verify_ruleset
        assert verify_ruleset([self.PERMISSIVE], mode='permissive')['is_clean'] is True
        assert verify_ruleset([self.PERMISSIVE], mode='strict')['is_clean'] is False
        with pytest.raises(ValueError, match='the real mode is retired'):
            verify_ruleset([self.PERMISSIVE], mode='real')

    def test_no_mode_may_carry_a_reject(self) -> None:
        from simplipy.verify import verify_ruleset
        for mode in ('strict', 'permissive'):
            rep = verify_ruleset([self.CORE, self.REJECT], mode=mode)
            assert rep['is_clean'] is False, mode
            assert [o['tier'] for o in rep['offenders']] == ['reject'], mode

    def test_the_mode_less_meaning_survives(self) -> None:
        """`mode=None` keeps "only CERTIFIED/TOLERATED are clean", because that is what
        every caller written before the per-mode split means by the word."""
        from simplipy.verify import verify_ruleset
        assert verify_ruleset([self.CORE])['is_clean'] is True
        assert verify_ruleset([self.PERMISSIVE])['is_clean'] is False

    def test_an_unknown_mode_raises_rather_than_silently_gating_nothing(self) -> None:
        from simplipy.verify import verify_ruleset
        with pytest.raises(ValueError, match='unknown mode'):
            verify_ruleset([self.CORE], mode='banana')

    def test_an_artifact_is_verified_as_ONE_artifact(self) -> None:
        """Two per-file sweeps, and no set identity between the files: each file omits what
        its own constructor performs, so set overlap measures spelling."""
        from simplipy.verify import verify_artifact
        good = verify_artifact([self.CORE], [self.CORE, self.PERMISSIVE])
        assert good['is_clean'] is True and good['relationships'] == []
        # a permissive file without the f64 file's rules is legitimate, not a defect
        pruned = verify_artifact([self.CORE], [self.PERMISSIVE])
        assert pruned['is_clean'] is True, pruned['relationships']
        assert pruned['relationships'] == []
        # a genuine defect is still caught, per file
        dirty = verify_artifact([self.CORE, self.REJECT], [self.CORE])
        assert dirty['is_clean'] is False
        assert dirty['modes']['strict']['is_clean'] is False

    def test_the_three_file_gate_is_refused(self) -> None:
        from simplipy.verify import verify_triple
        with pytest.raises(ValueError, match='the real mode is retired'):
            verify_triple([self.CORE], [self.CORE], [self.CORE])

    def test_the_shipped_artifact_passes_its_own_public_gate(self) -> None:
        """The documented artifact gate on the shipped files: every per-file sweep, and
        permissive dominance over the corpus."""
        from conftest import acj_config_path, acj_corpus_rules_path, require_mode_sets
        from simplipy.verify import verify_artifact
        base = acj_config_path().replace('config.yaml', '')
        # the artifact is the subject, so guard on both files and not merely on the config
        require_mode_sets('needs the shipped acj-4-3 artifact')
        # the permissive file keeps its published name on pre-rename artifacts; the
        # conftest helper resolves whichever spelling the cell actually ships
        report = verify_artifact(base + 'rules.json', acj_corpus_rules_path(),
                                 engine_config=acj_config_path())
        # THE ARTIFACT WAS MINED UNDER THE JUDGE BEFORE THE TABLE, and 0.15 mines it again.
        # Read in THE TABLE's values and by the one criterion, its files hold rules that do
        # not hold in their mode, each for a named reason, and exactly
        # these counts: f64 6 (`sin acos _0 -> cos asin _0` and kin: at 1, float64 gives 0
        # on one side and cos(fl(pi/2)) = 6.1e-17 on the other, which the judge read past
        # while it snapped cos(pi/2)); permissive 24 (the first family at its points in the
        # reals). Under the readings of isolated infinities and guards: permissive 23 (-1 now
        # holding by the excuse of an isolated infinity, `neg log log ?0 -> log inv log ?0`).
        # Permissive serving the reals' values up to float resolution, except at
        # isolated points, no longer float64's values: permissive 34 (+12 that hold in f64
        # only -- 7 `neg log acos _0 -> log inv acos _0` and kin, an infinity of the left side
        # at a point a `_` slot does not guard; 4 `pow 0 atan _0 -> pow 0 _0` and kin at
        # `_0 = -inf`; `tanh sinh atanh _0 -> tanh tan asin _0` at `_0 = +-1`, unguarded -- and
        # -1, `exp * float("-inf") ?0 -> pow 0 ?0`, now an extension within the criterion).
        # With the f64 lane reading the mint's rows too: f64 25 (+19, float64 losing the rule at
        # the rows' small and near-1 magnitudes: `pi - acos(_0) -> acos(-_0)` cancels near -1,
        # `exp(log(asin(_0))) -> asin(exp(log(_0)))` and kin, `pow(_0, log(4)) -> pow(4,
        # log(_0))` and kin, `sinh(atanh(atan(_0))) -> tan(asin(atan(_0)))` and kin), and in
        # every mode +2 false in the reals at the rows near 1, `sin(abs(atanh(_0))) ->
        # abs(sin(atanh(_0)))` and its twin, where atanh passes pi and sin turns negative.
        # Permissive judged at the `_` its matcher binds: permissive 38 (+2, a disagreement
        # or an infinity of the left side at an isolated point, no longer excused).
        # the offenders by mode, shown on a failure (captured output is printed in full)
        for m, r in report['modes'].items():
            print(m, sorted((o['idx'], o['lhs'], o['rhs'], o['verdict']) for o in r['offenders']))
        # f64 follows the platform's math library, and one rule sits on its rounding: row
        # 126, `asin(sinh(atanh(_0))) -> asin(tan(asin(_0)))`, both sides x/sqrt(1-x^2) under
        # asin, offends on the CI runners and not on the development host, where the two sides
        # leave asin's domain at the same double. Every other verdict is the same everywhere.
        # A negative power of zero has no value: permissive 39 (-4 `pow 0 asinh _0 -> pow 0 _0`
        # and kin, whose sides now agree at every binding, none having a value below 0; +5
        # `/ log _0 (-2k) -> log rootn _0 (-2k)`, whose right side has no value at 0, where the
        # left side is +inf).
        # The gate reads the load's policies too, each file in the canon its sidecar records
        # (here the one before per-mode mines), so the rows the load refuses are offenders:
        # f64 +18 (17 the engine does itself, `neg asin _0 -> asin neg _0` and kin; 1 not
        # ordered below its left side), permissive +27 (21 and 6).
        # A rule without variables has no tolerance in permissive either: permissive 45 (+6,
        # `pow((-1), +-inf) -> 1`, `exp(tan(asin(-1))) -> 0` and three `tanh(tan(...))` at a pole
        # of tan, whose left side has no value).
        # float64's lane probes magnitudes up to the largest double: f64 28 (+3 false in float64
        # at large magnitudes, `sinh asinh _0 -> _0`, `pow _0 log 2 -> pow 2 log _0` and
        # `tan atan acosh !0 -> acosh !0`).
        # Permissive includes f64: permissive 31 (-14 that hold in f64: `pow abs _0 inf -> pow _0
        # inf` and kin at `_0 = +-1`, `tanh sinh atanh _0 -> tanh tan asin _0`, `exp(-inf * ?0)
        # -> pow 0 ?0` and its `!0` twin, `pow(-1, +-inf) -> 1` and four ground rules at a pole
        # of tan, `tanh tan asin 1 -> 1` and kin, where float64 reads a finite value).
        # A fully numeric rewrite is bit-exact in f64: f64 128 (+100 ground rules that change
        # the double, 80 the sign of a zero, `* 0 asin (-1) -> 0` and kin, whose left side is
        # -0.0, and 20 a rounding of 1 to 6 units in the last place, `tan atan np.e -> np.e` and
        # kin; one of them, `exp(2)/np.e -> np.e`, the load refuses as well: policy alone 17).
        # Strict holds a rule true in the reals whose float64 sides are of one kind at every point:
        # f64 103 (-25 past 8 units in the last place alone: `sin acos _0 -> cos asin _0` and kin,
        # `sinh asinh _0 -> _0`, `pi - acos(_0) -> acos(-_0)` and kin, `exp(log(asin(_0))) ->
        # asin(exp(log(_0)))` and kin, `pow(_0, log(2)) -> pow(2, log(_0))` and kin,
        # `sinh(atanh(atan(_0))) -> tan(asin(atan(_0)))` and kin, `tan atan acosh !0 -> acosh !0`).
        # A fully numeric rule is read on each mode's own value, and one only f64 holds is
        # `reject`: f64 115 (-16 that f64 now holds, the reals' value with float64's kind kept,
        # `tan atan np.e -> np.e` and kin; +28 that only f64 holds: `pow (-1) +-inf -> 1`, which
        # has no value in the reals, and 26 underflows past what the table reads,
        # `exp sinh sinh (-10) -> 0` and kin), policy alone 18 (+1, `exp(2)/np.e -> np.e`, now
        # held by its tier); permissive 65 (+34: those 28, two more such underflows, and four
        # rules whose left side has a value only in float64, `exp tan asin (-1) -> 0` and
        # `tanh tan asin 1 -> 1` and kin, at a pole of tan).
        # Strict reads a zero's sign where it changes a value on a region: f64 119 (+4 whose
        # sides float64 makes zeros of opposite sign there, `0*asin(_0) -> 0*acos(_0)` for
        # _0 < 0, `abs(log(tanh(_0))) -> -log(tanh(_0))` past 19.06, and at a value a `_` slot
        # takes on a region, `acos(_0) - pi -> -acos(-_0)` at -1 and `abs(log(sin(_0))) ->
        # -log(sin(_0))` at pi/2).
        # Strict asks the reals to hold only where they give both sides a value, and float64
        # decides where they give one side none: f64 118 (-1, `neg log acos _0 -> log inv acos
        # _0`, whose right side has no real value at _0 = 1 (1/0), where float64 gives +inf on
        # both sides; the load refuses it as well: policy alone 19); permissive 46 (-19, now held
        # through f64: twelve leave the offenders, `/ log _0 (-2k) -> log rootn _0 (-2k)` and kin,
        # `abs log cos _0 -> log inv cos _0`, `inv pow _0 _0 -> pow inv _0 _0`, `cosh sinh
        # atanh !0 -> cosh tan asin !0` and kin, and seven the load refuses: policy alone 34).
        # A value at a `!` slot's +-inf is read: f64 119 (+1, `tan atan acosh !0 -> acosh !0`,
        # 1.633123935319537e16 against +inf at +inf).
        # The constructors take `sinh(asinh(t))` at every argument, so the load refuses one more
        # row as the engine's own in each file, `sinh asinh _0 -> _0`: f64's policy alone 20,
        # permissive's 35.
        # A power of a non-integer exponent is `>= 0` wherever it has a value, so the load
        # refuses five more rows as the engine's own in each file, `abs rootn _0 (-2k) ->
        # rootn _0 (-2k)`: f64's policy alone 25, permissive's 40.
        # A zero factor absorbs the product in permissive on every instance, so the load refuses
        # one more row of the permissive file as the engine's own, `/ 0 $0 -> 0`: permissive's
        # policy alone 41.
        # An answer's own range event excuses nothing in strict: f64 122 (+3, `* k log _0 -> log
        # pow _0 k` for k = 5, 7, 9, -inf against -3722.2 and kin at 5e-324, where x^k underflows
        # to 0 in the answer alone); permissive unchanged, the rule being strict's alone.
        # A composite argument read at the double beside its singular point: f64 126 (+4,
        # `sinh(atanh(u)) -> tan(asin(u))` for u = asin(_0), asinh(_0), sinh(_0) and
        # `atanh(sinh(atanh(_0))) -> atanh(tan(asin(_0)))`: at the double where atanh's argument
        # rounds to +-1 (_0 = sin(1), sinh(1), asinh(1), 1/sqrt(2)), float64 gives the left side
        # +-inf against a finite right side, a change of kind).
        # The float64 permissive includes reads a division by an exact zero as no value:
        # permissive 61 (+15 whose float64 agreement rests on one: 9 new offenders, `/ log _0
        # (-2k) -> log rootn _0 (-2k)` x5 at 0, `asin cos atan _0 -> abs atan inv _0` at 0,
        # `pow float("inf") neg _0 -> pow 0 _0`, `exp * float("-inf") ?0 -> pow 0 ?0` and
        # `exp / float("-inf") !0 -> pow 0 inv !0` below 0; and 6 the load refuses already, now
        # by their tier as well), policy alone 35.
        tier = {m: {o['idx'] for o in r['offenders'] if (o['tier'] or 'reject') not in v.MODE_TIERS[m]}
                for m, r in report['modes'].items()}
        policy_only = {m: {o['idx'] for o in r['offenders']} - tier[m]
                       for m, r in report['modes'].items()}
        assert len(tier['strict'] - {126}) == 126 and len(policy_only['strict']) == 25
        assert len(tier['permissive']) == 61 and len(policy_only['permissive']) == 35
        # the package ships the corpus, so the sweep runs in any install. Exactly the known
        # violations (conftest).
        assert report['permissive_dominance'] == {
            'checked': True, 'violations': list(PERMISSIVE_DOMINANCE_KNOWN)}
        assert report['is_clean'] is False, report['relationships']
        assert len(report['relationships']) == (1 if PERMISSIVE_DOMINANCE_KNOWN else 0)

    def test_an_empty_corpus_reports_UNCHECKED_never_a_clean_pass(self) -> None:
        """An explicitly empty `corpus_rows` sweeps nothing. An empty violation list
        would read as a genuine zero-violation sweep, so unchecked must SAY unchecked,
        loudly, and must neither pass nor fail `is_clean`."""
        import simplipy.verify as V
        with pytest.warns(UserWarning, match='NOT checked'):
            report = V.verify_artifact([self.CORE], [self.CORE],
                                       engine_config='<never dereferenced on 0 rows>',
                                       corpus_rows=[])
        dom = report['permissive_dominance']
        assert not isinstance(dom, list), 'an empty list would read as a pass'
        assert dom == {'checked': False, 'reason': 'corpus_rows was given but is empty'}
        # unchecked is unknown: it must not dirty an otherwise clean artifact
        assert report['is_clean'] is True and report['relationships'] == []

    def test_the_default_corpus_ships_with_the_package(self) -> None:
        """The gate's corpus is package data, so the default sweep runs wherever the
        package is installed: 400 prefix-token rows, read from inside the package."""
        import os
        import simplipy.verify as V
        rows = V.default_corpus()
        assert len(rows) == 400
        assert all(isinstance(r, list) and r and all(isinstance(t, str) for t in r) for r in rows)
        data = os.path.join(os.path.dirname(V.__file__), 'data', 'raw_skeletons_nv.json')
        assert os.path.isfile(data)

    def test_rows_actually_swept_report_checked_True(self) -> None:
        """The positive half of the contract: with rows given, the report says the sweep
        ran (`checked: True`) and carries the violation list -- empty on a dominating
        artifact, so a real pass is now spelled differently from a skipped check."""
        from conftest import acj_config_path, require_mode_sets
        require_mode_sets('the dominance sweep simplifies in both modes')
        from simplipy.verify import verify_artifact
        report = verify_artifact([self.CORE], [self.CORE],
                                 engine_config=acj_config_path(),
                                 corpus_rows=[['sin', 'x1'], ['+', 'x1', '1']])
        assert report['permissive_dominance'] == {'checked': True, 'violations': []}
        assert report['is_clean'] is True

    def test_dominance_is_checked_on_the_files_given(self) -> None:
        """The subject is the two rule sets passed in, not the files the config names:
        the config contributes its operators and nothing else. An f64 set holding a rule
        the permissive set lacks (`sin x0 -> x0`, judged unsound, but dominance is about
        capability) out-simplifies permissive on `sin(x0)`, and the check must see it --
        the config's own files never carry that rule."""
        from conftest import acj_config_path, require_or_skip
        require_or_skip(acj_config_path(), 'needs the acj-4 config for its operators')
        from simplipy.verify import verify_artifact
        report = verify_artifact([self.REJECT], [self.CORE],
                                 engine_config=acj_config_path(),
                                 corpus_rows=[['sin', 'x0'], ['+', 'x1', '1']])
        assert report['permissive_dominance'] == {'checked': True, 'violations': [
            {'expression': ['sin', 'x0'],
             'mu': {'strict': 6000, 'permissive': 12000, 'strict_as_permissive': 6000}}]}
        assert report['is_clean'] is False


class TestOperandScaledPrecision:
    """Rung 2 was a fixed dps 120, which confirms nothing when the intermediates are
    10^217: both rungs are swamped alike, agree on a manufactured verdict, and the class
    comparison reads that agreement as evidence."""

    def test_a_true_identity_swamped_by_cancellation_is_no_longer_killed(self) -> None:
        """`log(cosh(25t) + sinh(25t)) = log(e^{25t}) = 25t` for every real t -- exactly
        true, no domain holes. It was KILLed at bc-positive-measure (measure 0.1198)
        because the cancellation drives the sum to a computed ZERO, so the left side read
        `log(0) = -inf` at BOTH rungs. It is `permissive`: true on R, and not f64-realised
        because exp overflows at 709.782713."""
        from simplipy.verify._contract import judge_rule
        got = judge_rule('log + cosh * 25 ?0 sinh * 25 ?0'.split(),
                         '* 25 ?0'.split())
        assert got['verdict'] != 'KILL'
        assert got['tier'] == 'permissive'

    def test_the_shipped_identities_are_no_longer_near_the_bar(self) -> None:
        """Three EXACT identities on the shipped artifact sat at 6 of 167 grid points
        against a kill bar of 9 -- three points from being wrongly convicted at the next
        mine. `cos(asin(tanh t)) = sech t` and siblings. There is no grid bar any more: a
        grid point convicts alone (clause (a)), so every point must read 'eq', and the
        measure is a certified cell's, which these have none of."""
        from simplipy.verify._contract import judge_rule
        for lhs, rhs in ((['cos', 'asin', 'tanh', '_0'], ['inv', 'cosh', '_0']),
                         (['sin', 'acos', 'tanh', '!0'], ['inv', 'cosh', '!0'])):
            got = judge_rule(list(lhs), list(rhs))
            assert got['verdict'] != 'KILL', (lhs, got)
            assert got['measure'] == 0.0, (lhs, got['measure'])

    def test_the_precision_is_derived_from_the_operands_actually_seen(self) -> None:
        """Not a formula guessed from the expression: `c_eval` reports the largest finite
        intermediate it produced, and the requirement follows from it. Adding two numbers
        of magnitude 10^k whose true sum is 10^-k destroys about 2k significant digits."""
        from mpmath import mpf
        from simplipy.verify._contract import BASE_DPS, MAX_DPS, _required_dps
        assert _required_dps(mpf(1)) == BASE_DPS
        assert _required_dps(None) == BASE_DPS
        assert _required_dps(mpf('1e217')) == BASE_DPS + 2 * 218
        # and it is CAPPED: past the ceiling the point is Unresolved, never convicted
        assert _required_dps(mpf('1e100000')) == MAX_DPS


class TestTheBatterySweepIsExhaustiveWhereItClaimsToBe:
    """The slot-product cap was the literal 500, under a comment asserting that "500
    covers every <=2-slot rule exhaustively (23^2 = 529 ~ capped edge)". 529 > 500, so
    the comment described the one thing the number could not do."""

    def test_the_cap_is_the_full_two_slot_product(self) -> None:
        from simplipy.verify._contract import BATTERY_CAP, battery_for
        widest = max(len(battery_for(s)) for s in '?_!$')
        assert BATTERY_CAP == widest ** 2, (BATTERY_CAP, widest)

    def test_a_two_slot_rule_is_never_sampled(self) -> None:
        """The real assertion is behavioural: the sampling branch must not fire. Under
        the old cap it fired for EVERY 2-slot rule and dropped 29 of the 529 pairs --
        and since the cap applies once per slot as the product is built, no combo
        extending one of those 29 could reach a 3-slot sample either."""
        import simplipy.verify._contract as C
        drawn = []
        real_rng = C.np.random.default_rng

        def spy(*a, **k):
            drawn.append(a)
            return real_rng(*a, **k)

        C.np.random.default_rng = spy
        try:
            got = C.judge_rule(['+', '_0', '_1'], ['+', '_1', '_0'])
            assert got['verdict'] == 'CERTIFIED', got
            assert drawn == [], 'the two-slot sweep was sampled, not exhaustive'
            # and the guard is load-bearing: at the old cap the same rule IS sampled
            C.BATTERY_CAP = 500
            C.judge_rule(['+', '_0', '_1'], ['+', '_1', '_0'])
            assert drawn, 'the spy never observed the branch it is guarding'
        finally:
            C.np.random.default_rng = real_rng
            C.BATTERY_CAP = max(len(C.battery_for(s)) for s in '?_!$') ** 2


class TestTheExistsWitnessIsActuallySearchedFor:
    """`forall c_s exists c_t` was decided by a search that stopped at 1e12, and the
    failures it produced were filed in `skipped_cl` -- a key every verdict returns and
    nothing reads."""

    def test_the_search_reaches_the_f64_ceiling(self) -> None:
        """`pow(exp(9), 5) = 3.5e19` is an unremarkable constant-fold whose witness is
        the value itself. The old grid could not BRACKET it, so 15 rules of the shipped
        rule files were reported witness-less on a search artifact."""
        import math

        from simplipy.verify._contract import _XS, fit_witness, parse
        assert max(_XS) >= 1e300 and min(_XS) <= -1e300
        tl = parse(['pow', 'exp', '9', '<constant>'], '<C_L>')
        tr = parse(['<constant>'], '<C_R>')
        want = math.exp(9) ** 5
        got = fit_witness(tl, tr, set(), 5.0)
        assert got is not None, 'no witness for a plain constant-fold'
        assert got == want, (got, want)

    def test_a_defined_lhs_with_no_witness_is_convicted_not_swallowed(self) -> None:
        """The rule holds at every constant that fits, so the verdict used to be
        CERTIFIED. A cl where the LHS is finite owes a witness, and one the search does not
        find refuses the rule with uncertainty, whether or not that cl is one of the core
        CONSTS -- never "nothing owed". `x + e^c` is finite at every constant, so none is
        skipped: float64 overflows past c = 709.78, and the search goes on in the reals. (The
        right side is spelled as a difference, `x - d` with d = -e^c, so that it is no collapse,
        whose witness the judge takes as the part's own value, without a search; a sum's
        operands in another order still align as one.)"""
        import math

        import simplipy.verify._contract as C
        assert C.collapse_parts(['+', '?0', 'exp', '<constant>'], ['+', '<constant>', '?0'])
        lhs, rhs = ['+', '?0', 'exp', '<constant>'], ['-', '?0', '<constant>']
        assert C.collapse_parts(lhs, rhs) is None
        assert C.judge_rule(list(lhs), list(rhs))['verdict'] == 'CERTIFIED'

        real_fit, real_mp = C.fit_witness, C._fit_multi_mp

        def blind_at_pi(tl, tr, shared, cl_val=None, env_out=None, rname='<C_R>'):
            if cl_val and abs(cl_val['<C_L0>'] - math.pi) < 1e-12:
                return None
            return real_fit(tl, tr, shared, cl_val, env_out, rname)

        def blind_mp_at_pi(tl, tr, generic, cl_env, rnames, strict=False):
            if abs(float(cl_env['<C_L0>']) - math.pi) < 1e-12:
                return None
            return real_mp(tl, tr, generic, cl_env, rnames, strict)

        C.fit_witness, C._fit_multi_mp = blind_at_pi, blind_mp_at_pi
        try:
            got = C.judge_rule(list(lhs), list(rhs))
        finally:
            C.fit_witness, C._fit_multi_mp = real_fit, real_mp
        assert got['verdict'] == 'NO-WITNESS', got
        assert 'cl=' in got['detail'], got
        # pi is the cl the search was BLINDED at, so pi is what refuses.
        assert str(math.pi) in got['detail'], got
        assert got['skipped_cl'] == [], got

    def test_an_undefined_lhs_is_still_a_legitimate_skip(self) -> None:
        """The other half of the split must not move: where the LHS has NO value the
        rule is vacuous at that constant, and skipping is correct. `log(cosh(tan(c)))`
        at c = +-pi/2 is infinite in f64, and stays a skip rather than a conviction."""
        import simplipy.verify._contract as C
        got = C.judge_rule(['log', 'cosh', 'tan', '<constant>'], ['<constant>'])
        assert got['verdict'] != 'NO-WITNESS', got
        assert got.get('skipped_cl'), 'the degenerate skip stopped being recorded'


class TestTheWitnessOutResolvesTheLadder:
    """`mp_polish` says it in its own docstring -- "THE WITNESS MUST OUT-RESOLVE THE
    LADDER" -- and then polished to a FIXED `GAP_RUNGS[-1] + 50`. The ladder's
    depth is operand-scaled, so that constant stopped naming its deepest rung."""

    def test_the_polish_depth_follows_the_operands(self) -> None:
        """`cosh(710) ~ 1.1e308` puts rung 2 at dps 668 and rung 3 at dps 1336. A witness
        frozen at 300 leaves the SAME ~1e-300 residue at both rungs: it does not decay,
        so the decay test reads it as an analytic gap. A value `log` reads sizes
        no reading (`table::MAGNITUDE_READERS`), in the ladder and in the polish alike:
        `log(cosh(C))`'s rungs stay at `GAP_RUNGS` (rung 3 at 250), and its witness, polished
        to 300, still out-resolves them."""
        from mpmath import cosh, log, mp, mpf

        from simplipy.verify._contract import GAP_RUNGS, mp_polish, parse
        tr = parse(['<constant>'], '<C_R>')
        for tokens, f, c0, deepest in (
                (['cosh', '<constant>'], cosh, 1.1169973830808557e308, 1336),
                (['log', 'cosh', '<constant>'], lambda c: log(cosh(c)), 709.3068528194401,
                 GAP_RUNGS[-1])):
            got = mp_polish(parse(tokens, '<C_L>'), tr, {}, lambda: mpf(710), c0)
            old = mp.dps
            try:
                mp.dps = 1500
                want = f(mpf(710))
                digits = -mp.log10(abs(got - want) / abs(want))
            finally:
                mp.dps = old
            # the witness must be deeper than the deepest rung, not at a fixed 300
            assert digits > deepest, f'{tokens}: witness good to only {digits} digits'

    def test_a_rule_true_by_construction_is_not_killed_at_the_overflow_edge(self) -> None:
        """`log(cosh(C)) -> c_t` holds for every C with c_t = log(cosh(C)). At C = 710 --
        the last constant where f64 `cosh` is still finite -- the shallow witness made it
        a clause-(a) KILL."""
        from mpmath import mpf

        import simplipy.verify._contract as C
        base = C.judge_cl_battery
        C.judge_cl_battery = lambda **kw: base(**kw) + [lambda: mpf(710)]
        try:
            got = C.judge_rule(['log', 'cosh', '<constant>'], ['<constant>'])
        finally:
            C.judge_cl_battery = base
        assert got['verdict'] != 'KILL', got

    def test_a_witness_under_the_old_absolute_floor_is_not_flattened_to_zero(self) -> None:
        """The witness ACCEPTANCE test kept the shape removed from the contract:
        `|residual| <= _WIT_RESID * max(1, |target|)` is a pure absolute floor for every
        target below 1. `asin(inv(cosh(710))) = 8.95e-309` is under 1e-270 absolutely, so
        0 was accepted as its witness though it is 100% wrong; the contract then judged by
        relative decay, saw a frozen gap and KILLed a rule true by construction."""
        from mpmath import asin, cosh, mp, mpf

        from simplipy.verify._contract import mp_polish, parse
        tl = parse(['asin', 'inv', 'cosh', '<constant>'], '<C_L>')
        tr = parse(['<constant>'], '<C_R>')
        got = mp_polish(tl, tr, {}, lambda: mpf(710), 0.0)   # 0.0 is what f64 fits
        assert got != 0, 'the subnormal witness was flattened to an exact zero'
        old = mp.dps
        try:
            mp.dps = 1500
            assert abs(got - asin(1 / cosh(mpf(710)))) < mpf(10) ** -1000
        finally:
            mp.dps = old

    def test_a_cancellation_zero_is_still_accepted_as_zero(self) -> None:
        """The other side of the same bar. A relative-only test would reject 0 for a
        target that is zero mathematically but reads as precision residue, and send the
        secant chasing that noise. The floor is the largest intermediate scaled by the
        working precision -- below it, a value is not distinguishable from zero."""
        from mpmath import mpf

        from simplipy.verify._contract import mp_polish, parse
        tl = parse(['sin', '*', '<constant>', 'np.pi'], '<C_L>')
        tr = parse(['<constant>'], '<C_R>')
        got = mp_polish(tl, tr, {}, lambda: mpf(2), 0.0)
        assert got == 0, f'a cancellation zero was chased to {got}'


class TestAnExactZeroIsNotAnUndecayableGap:
    """The decay test compares ONE reading at TWO rungs, so any normaliser that is
    the same at both cancels out of the ratio and cannot change a verdict. The old
    `max(|l|, |r|)` was not the same at both: against an exact zero the scale IS the
    residue, so the quotient was 1.0 at EVERY precision. A gap that cannot move by
    construction is read as an analytic one, and clause (a) convicted it."""

    #: True on the reals, with one side EXACTLY zero -- so the judge is comparing pure
    #: precision residue against an exact zero, the shape that could never decay.
    #: Spelled `?` (the nan-erasure rule): every row drops its slot into a constant
    #: RHS, which erases nan at a `_` binding and correctly dies `a-nonfinite-binding` there
    #: -- the exact-zero question this class pins is sort-independent.
    TRUE_ZERO_SIDE = [
        (['log', '*', 'exp', '?0', 'exp', 'neg', '?0'], ['0']),
        (['-', 'atanh', 'tanh', '?0', '?0'], ['0']),
        (['-', 'asinh', 'sinh', '?0', '?0'], ['0']),
        (['-', 'log', '+', 'cosh', '?0', 'sinh', '?0', '?0'], ['0']),
        (['-', '*', 'tanh', '?0', 'cosh', '?0', 'sinh', '?0'], ['0']),
        (['-', 'log', 'exp', '?0', '?0'], ['0']),
    ]

    def test_a_true_identity_against_an_exact_zero_is_not_killed(self) -> None:
        """Every row here is zero by construction on the reals. All six were clause-(a)
        KILLs at `tier=reject` -- convicted for a gap that was arithmetic residue and
        nothing else."""
        from simplipy.verify._contract import judge_rule
        bad = []
        for lhs, rhs in self.TRUE_ZERO_SIDE:
            got = judge_rule(lhs, rhs)
            if got.get('verdict') == 'KILL' or got.get('tier') == 'reject':
                bad.append((' '.join(lhs), got.get('verdict'), got.get('clause')))
        assert not bad, f'true zero-side identities convicted: {bad}'

    def test_the_wildcard_spelling_of_a_slot_dropper_dies_at_the_nan_atom(self) -> None:
        """The same identities at `_` claim soundness for nan-valued subtrees they
        cannot deliver -- `atanh(tanh(log x0)) - log x0` is nan on x0 < 0 and the
        rewrite defines it. The nan-erasure rule routes that to `a-nonfinite-binding`, and the honest sort
        for a slot-dropping rule is `?` (above), never `_`."""
        from simplipy.verify._contract import judge_rule
        got = judge_rule(['-', 'atanh', 'tanh', '_0', '_0'], ['0'])
        assert got['verdict'] == 'KILL', got
        assert got['clause'] == 'a-nonfinite-binding', got

    def test_the_saturation_family_is_still_convicted(self) -> None:
        """The other direction, and the reason the floor cannot simply be widened to
        cover the rows above. `exp(sinh(-10))` is exactly 1.03e-4783 at EVERY working
        precision -- tiny, but FIXED, and false. Flooring a nonzero separation at an
        absolute `10^-dps` swamps it and manufactures a decay it does not have, so
        nothing nonzero is floored. These must stay kills in the reals, never true; held in
        f64 where float64's value is the right side's double (`tanh(20)` is 1.0), and within
        float resolution in permissive (`tanh(-19)` is -0.9999999999999999 in float64, another
        double, and the reals' value is not -1, so f64 refuses it)."""
        from simplipy.verify._contract import judge_rule
        for lhs, rhs, tier in ((['exp', 'sinh', '(-10)'], ['0'], 'core'),
                               (['exp', 'sinh', '(-8)'], ['0'], 'core'),
                               (['tanh', '(-19)'], ['(-1)'], 'permissive'),
                               (['tanh', '20'], ['1'], 'core')):
            got = judge_rule(lhs, rhs)
            assert got.get('verdict') == 'KILL', (lhs, got)
            assert got.get('clause') == 'a-real-change', (lhs, got)
            assert got.get('tier') == tier, (lhs, got)

    def test_the_reading_is_absolute_so_no_scale_can_normalise_it_away(self) -> None:
        """The unit underneath. A separation reported as a QUOTIENT of its own scale is
        1.0 whatever the residue is, which is what made the decay test blind."""
        from mpmath import mpf

        from simplipy.verify._contract import gap_reading
        for residue in ('1e-51', '1e-121', '1e-4783'):
            d, scale = gap_reading(('fin', mpf(0)), ('fin', mpf(residue)))
            assert d == mpf(residue), f'{residue}: separation normalised away -> {d}'
            assert scale == mpf(residue), f'{residue}: scale {scale}'
        # and it still reports exact agreement as an exact zero
        assert gap_reading(('fin', mpf(3)), ('fin', mpf(3)))[0] == 0


class TestABoundedFunctionNeverAttainsItsLimit:
    """The gap ladder cannot reach the saturation family and no affordable depth
    can: `tanh(cosh(10))` differs from 1 by 2e-9566 and `tanh(exp(10))` by 1e-19132, both
    inside the boundary band at every rung, so the honest numeric verdict is Unresolved
    forever. The question does not need a precision -- a bounded function never attains its
    limit at a finite argument -- and 174 rows of the shipped artifact were judged by
    nobody for want of asking it."""

    def test_deep_saturation_is_convicted_and_routed_to_f64(self) -> None:
        """These are rows of the shipped sets. They are f64-REALISED (the deployed
        `tanh(cosh(-10))` is exactly 1.0) and within float resolution of the true value, so
        conviction keeps them in a tier f64 licenses -- the file they ship in. The gate
        confirms them instead of abstaining. Permissive reads each on its own value: the
        bounded roots at their bound, within float resolution; `exp(sinh(-50))` (e^-2.6e21)
        and `1/cosh(exp(10))` (e^-22026) are past what the table reads, so permissive reaches
        no answer and only strict holds them: `reject` (strict's fold writes both as 0)."""
        from simplipy.verify._contract import judge_rule
        for lhs, rhs, tier in ((['tanh', 'cosh', '(-10)'], ['1'], 'core'),
                               (['tanh', 'cosh', 'cosh', '(-3)'], ['1'], 'core'),
                               (['tanh', 'exp', '10'], ['1'], 'core'),
                               (['tanh', '400'], ['1'], 'core'),
                               (['exp', 'sinh', '(-50)'], ['0'], 'reject'),
                               (['inv', 'cosh', 'exp', '10'], ['0'], 'reject')):
            got = judge_rule(lhs, rhs)
            assert got.get('verdict') == 'KILL', (lhs, got)
            assert got.get('realised') is True, (lhs, got)
            assert got.get('tier') == tier, (lhs, got)

    def test_an_infinite_argument_does_attain_the_limit(self) -> None:
        """The condition that keeps this sound. `tanh(inf)` IS exactly 1 and `exp(-inf)`
        IS exactly 0, so the same shape is TRUE there and must stay certified."""
        from simplipy.verify._contract import judge_rule
        for lhs, rhs in ((['tanh', 'float("inf")'], ['1']),
                         (['tanh', 'float("-inf")'], ['(-1)']),
                         (['exp', 'float("-inf")'], ['0'])):
            got = judge_rule(lhs, rhs)
            assert got.get('verdict') == 'CERTIFIED', (lhs, got)
            assert got.get('tier') == 'core', (lhs, got)

    def test_a_computed_bound_is_not_a_written_one(self) -> None:
        """The other condition, and the subtle one. `1 - 2*exp(-2*cosh(10))` IS
        `tanh(cosh(10))` exactly, and it rounds to exactly 1.0 at every affordable
        precision -- so a test that accepted a COMPUTED side would convict an identity.
        Only a bound the rule WRITES counts, which is the literal-provenance doctrine
        `c_eval` already states for atanh/acosh."""
        from mpmath import mp, mpf

        from simplipy.verify._contract import parse, saturation_verdict
        tl = parse(['tanh', 'cosh', '10'])
        tr = parse(['-', '1', '*', '2', 'exp', '*', '(-2)', 'cosh', '10'])
        old = mp.dps
        try:
            mp.dps = 50
            assert mp.mpf(1) - mpf(2) * mp.exp(-2 * mp.cosh(mpf(10))) == 1, \
                'the premise of this test died: the computed side no longer rounds to 1'
            assert saturation_verdict(tl, tr, dict) is None, \
                'a computed bound was taken for a written one'
        finally:
            mp.dps = old

    def test_the_ladder_still_owns_every_verdict_it_can_reach(self) -> None:
        """This is consulted ONLY where the ladder refused, so it can add a verdict and
        never change one. Shallow saturation stays the ladder's call, and the true
        identities that live at the same asymptote stay untouched."""
        from simplipy.verify._contract import judge_rule
        assert judge_rule(['tanh', '30'], ['1'])['clause'] == 'a-real-change'
        # the slot-dropping identity is spelled `?`: its `_` spelling
        # correctly dies `a-nonfinite-binding`, which is sort doctrine, not the ladder's.
        # true in the reals, float64's two sides finite at every point (past 8 units in the last
        # place where tanh saturates, and where exp overflows, the reals' value by the range
        # standard): strict holds `log(exp(x) * exp(-x)) -> 0` by its second reading
        got = judge_rule(['log', '*', 'exp', '?0', 'exp', 'neg', '?0'], ['0'])
        assert got.get('verdict') != 'KILL', got
        assert got.get('tier') == 'core' and got['realised_float64'] is False, got
        # `cos(asin(tanh(x))) -> 1/cosh(x)` is true in the reals too, but from |x| = 710.5 cosh
        # overflows and float64 gives 6.1e-17 (cos of the double nearest pi/2) against 0. Where
        # no rung reads the true values (about 2e-4343 at 1e4: tanh's distance to 1 asks for
        # 8,700 digits), the range standard's per-side letter reads the left side's double
        # against the right side's true value, and they differ (`range_reading`). Strict's
        # second reading (true in the reals, float64's kinds kept) would excuse the difference
        # where the reals give both sides one value, which no rung reads there: float64's
        # reading with the two zeros one value reaches no answer (an undecided check refuses).
        # Strict refuses it besides (an answer's own range event excuses nothing): from 710.5 to
        # 745.1 the answer is 0, cosh overflowing, against its true subnormal value (3.3e-309 at
        # 711). The rule keeps permissive's tier by permissive's own criterion
        got = judge_rule(['cos', 'asin', 'tanh', '_0'], ['inv', 'cosh', '_0'])
        assert got.get('verdict') != 'KILL' and got['reals_valued_holds'] is True, got
        assert (got['realised_float64'], got['realised_one_zero'], got['realised'],
                got['permissive_own'], got['tier']) == (False, None, False, True, 'permissive'), got
        assert got['answer_range_refused'] is True, got


class TestTheQuantifierWidensWithoutConvictingTheTrue:
    """The judging battery for a source constant reaches |c| <= 5 (plus pi, e) for
    generic values, while the miner draws log-uniform over [1e-3, 1e3]; the gate cannot
    check what the miner explores. Widening it to +-1e4 convicted 97 of 343 shipped
    constant rows, and every one diagnosed was an artifact of the instrument at magnitudes
    it could not resolve. Six of them, each measurable on its own."""

    #: `(lhs, rhs, c)` -- the rule, and the source constant that convicted it.
    #: (lhs, rhs, source constant, (verdict, tier)) -- the verdict and tier measured for
    #: each row: certified in the tier its truth earns, or the documented abstention.
    WAS_CONVICTED = [
        # the noise floor swallowed an honestly tiny target and took 0 as the witness
        (['pow', 'acos', '0', '<constant>'], ['<constant>'], -3000.0, ('CERTIFIED', 'core')),
        (['pow', 'acosh', '2', '<constant>'], ['<constant>'], -3000.0, ('CERTIFIED', 'core')),
        (['asin', 'tanh', 'exp', '<constant>'], ['<constant>'], -1000.0, ('CERTIFIED', 'core')),
        # the floor was scaled by a magnitude that had already cancelled away
        (['asin', 'inv', 'cosh', '<constant>'], ['<constant>'], 1000.0, ('CERTIFIED', 'core')),
        (['log', 'atan', 'cosh', '<constant>'], ['<constant>'], 100.0, ('CERTIFIED', 'core')),
        # rung 1 lost a side entirely and the drop was measured from the rail
        (['acos', 'cos', 'exp', '<constant>'], ['<constant>'], -100.0, ('CERTIFIED', 'core')),
        (['log', 'cosh', 'exp', '<constant>'], ['<constant>'], -100.0, ('CERTIFIED', 'core')),
        # an absolute snap band inside the evaluator; realised since the fit keeps its own
        # witness (5.1e-131), which the band used to snap to 0
        (['asin', 'sin', 'exp', '<constant>'], ['<constant>'], -300.0, ('CERTIFIED', 'core')),
        (['atanh', 'sin', 'exp', '<constant>'], ['<constant>'], -300.0, ('CERTIFIED', 'core')),
        # past MAX_DPS, where the battery abstains and used to convict: the left side's own
        # value is the witness, a proof
        (['acos', 'cos', 'exp', '<constant>'], ['<constant>'], -3000.0, ('CERTIFIED', 'core')),
        # the witness search stopped eight decades short of the f64 ceiling
        (['pow', 'cosh', '(-3)', '<constant>'], ['<constant>'], 300.0, ('CERTIFIED', 'core')),
        (['pow', 'sinh', '3', '<constant>'], ['<constant>'], 300.0, ('CERTIFIED', 'core')),
    ]

    @staticmethod
    def _judge_at(lhs, rhs, c):
        """judge `lhs -> rhs` with the source-constant battery replaced by `c` alone."""
        from mpmath import mpf
        from simplipy.verify import _contract as C
        base = C.judge_cl_battery
        try:
            C.judge_cl_battery = lambda saturation=True: [lambda: mpf(c)]
            return C.judge_rule(list(lhs), list(rhs))
        finally:
            C.judge_cl_battery = base

    def test_no_true_rule_is_convicted_at_a_widened_constant(self) -> None:
        """Each row is true for EVERY source constant by construction -- the RHS constant
        is the fitted witness, so there is nothing for the quantifier to falsify. Each row's
        verdict and tier are pinned: certified, or -- past `MAX_DPS` -- the abstention the
        contract documents."""
        verdicts = [self._judge_at(lhs, rhs, c) for lhs, rhs, c, _ in self.WAS_CONVICTED]
        got = [(v.get('verdict'), v.get('tier')) for v in verdicts]
        assert got == [want for *_, want in self.WAS_CONVICTED]

    def test_the_noise_floor_still_refuses_a_cancellation_zero(self) -> None:
        """The other direction. The floor exists to stop `sin(pi)` -- which reads ~1e-300
        at dps 300 and ~1e-600 at dps 600 -- from being chased as a witness, and asking
        whether the target DECAYS is what tells that apart from an honestly tiny value."""
        from mpmath import mpf
        from simplipy.verify._contract import mp_polish, parse
        tl = parse(['sin', 'np.pi'], '<C_L>')
        tr = parse(['<constant>'], '<C_R>')
        assert mp_polish(tl, tr, {}, lambda: mpf(2), 0.0) == 0

    def test_an_honestly_tiny_target_gets_a_real_witness(self) -> None:
        """`pow(acos(0), -3000)` is 4.37e-589 out of one power and no subtraction at all.
        It is far below the noise floor and is not noise, and 0 is 100% wrong for it."""
        from mpmath import mp, mpf
        from simplipy.verify._contract import mp_polish, parse
        tl = parse(['pow', 'acos', '0', '<constant>'], '<C_L>')
        tr = parse(['<constant>'], '<C_R>')
        got = mp_polish(tl, tr, {}, lambda: mpf(-3000), 0.0)
        assert got != 0, 'the noise floor took 0 as the witness for 4.4e-589'
        old = mp.dps
        try:
            mp.dps = 800
            assert abs(got / (mp.pi / 2) ** mpf(-3000) - 1) < mpf('1e-100')
        finally:
            mp.dps = old

    def test_the_snap_band_is_relative_to_the_argument(self) -> None:
        """`sin(exp(-300)) = 5.1e-131` is exactly the size its own argument predicts --
        nothing cancelled. Under an absolute band it read 0 at dps 50, 0 at dps 120 and
        5.1e-131 at dps 250: a value that MOVES with the working precision."""
        from mpmath import mp, mpf
        from simplipy.verify._contract import c_eval, parse
        tree = parse(['sin', 'exp', '(-300)'], '<C_L>')
        old = mp.dps
        try:
            seen = []
            for dps in (50, 120, 250):
                mp.dps = dps
                seen.append(c_eval(tree, {}))
            assert all(v != 0 for v in seen), f'a well-resolved value snapped to 0: {seen}'
            mp.dps = 250
            # rung 1 read it at dps 50, so it is exp(-300) to about that many digits
            assert abs(seen[0] / mp.e ** mpf(-300) - 1) < mpf('1e-45')
        finally:
            mp.dps = old

    def test_a_cancellation_still_snaps(self) -> None:
        """The band still fires for every cancellation it was written for: there the
        argument is at or above 1, the predicted scale is 1, and the floor is unchanged."""
        from mpmath import mp
        from simplipy.verify._contract import c_eval, parse
        old = mp.dps
        try:
            mp.dps = 50
            assert c_eval(parse(['sin', 'np.pi'], '<C_L>'), {}) == 0
        finally:
            mp.dps = old

    def test_a_small_intermediate_sizes_the_rung_like_a_large_one(self) -> None:
        """`cos x = 1 - x^2/2 + ...` at x = exp(-300) puts the answer 261 digits below the
        1 it sits next to, so dps 50, 120 and 250 all read exactly 1.0. A magnitude of
        10^-k costs the same 2k digits as one of 10^k."""
        from mpmath import mpf
        from simplipy.verify._contract import _required_dps
        assert _required_dps(mpf(1), mpf('5.1482e-131')) == 312
        assert _required_dps(mpf('1.344e43'), None) == 138
        assert _required_dps(mpf(1), mpf(1)) == 50

    def test_a_sum_does_not_size_its_own_rung(self) -> None:
        """A `+`/`-` output may BE the cancellation residue, whose size is a fact about
        the precision and not about the expression. Sizing the next rung from it is
        circular -- the seam that rung exists to expose would confirm itself."""
        from mpmath import mp, mpf
        from simplipy.verify import _contract as C
        tree = C.parse(['-', 'cosh', '_0', 'sinh', '_0'], '<C_L>')
        old = mp.dps
        try:
            mp.dps = 50
            C._LOCAL.mag_sink.append([mpf(0), mpf(0)])
            try:
                C.c_eval(tree, {'_0': mpf(30)})
            finally:
                _mag, _small = C._LOCAL.mag_sink.pop()
            assert _small >= 1, f'a difference was taken for a small operand: {_small}'
        finally:
            mp.dps = old

    def test_past_the_ceiling_the_point_is_unresolved_not_convicted(self) -> None:
        """`MAX_DPS` documents "past the ceiling a point is UNRESOLVED -- never convicted".
        At c = -3000 `exp(c) = 1e-1303` needs dps 2656 before `cos` of it is anything but
        exactly 1.0, and the ladder read its clamped rung as the rung it asked for."""
        from mpmath import mpf
        from simplipy.verify._contract import _demanded_dps, _required_dps, MAX_DPS
        assert _demanded_dps(mpf(1), mpf('1e-1303')) > MAX_DPS
        assert _required_dps(mpf(1), mpf('1e-1303')) == MAX_DPS
        got = self._judge_at(['acos', 'cos', 'exp', '<constant>'], ['<constant>'], -3000.0)
        assert got.get('verdict') != 'KILL', got

    def test_a_written_side_is_still_convicted_past_the_ceiling(self) -> None:
        """The exemption, and the reason it is needed. A side the rule SPELLS is exact at
        every rung, so a gap against it is not one more precision could close:
        `10^sinh(-10)` is 5.8e-11014 and no closer to the written 0 than at dps 50.
        Withholding there would abstain on 26 shipped rows the judge convicts correctly."""
        from simplipy.verify._contract import judge_rule
        for lhs in (['pow', '10', 'sinh', '(-10)'], ['pow', '2', 'sinh', '(-9)'],
                    ['pow', '7', 'sinh', '(-8)']):
            got = judge_rule(lhs, ['0'])
            assert got.get('verdict') == 'KILL', (lhs, got)
            assert got.get('tier') == 'core', (lhs, got)

    def test_the_witness_search_reaches_the_f64_ceiling(self) -> None:
        """A search that stops at a round 1e300 has no bracket for `cosh(-3)^300 =
        7.6e300`, and a rule whose witness cannot be bracketed is reported NO-WITNESS --
        a conviction, for a row true by construction."""
        import numpy as np
        from simplipy.verify._contract import _XS
        assert _XS.max() > 1e307 and _XS.min() < -1e307
        assert np.isfinite(_XS).all()


class TestTheWidenedQuantifierDoesNotConvictWhatItCannotResolve:
    """The constant battery reaches |c| = 1e4 because the miner draws from that span.
    Getting there needed two fixes in the exists-witness machinery, and both are the
    same shape as every other false conviction in this lane: the judge answered a
    question at a point where it could not read the answer.
    """

    LHS = ['pow', 'abs', '?0', '<constant>']

    def test_an_identity_survives_the_widened_battery(self) -> None:
        """The reproducer. At cl = 10000 the deployed LHS is inf at ?0 = 1.7 and at
        -1.3, and underflows to exactly 0.0 at -0.8 -- the one finite env, and the one
        the fit used to commit to. `0.8^c - 0.0` is then zero for EVERY c past ~3339, so
        the fit returned 3339.25 against a true 10000 and the judge convicted an
        IDENTITY on the difference."""
        import simplipy.verify._contract as C
        r = C.judge_rule(list(self.LHS), list(self.LHS))
        assert r['verdict'] == 'CERTIFIED', r

    def test_a_saturated_env_determines_nothing_and_is_skipped(self) -> None:
        """An equation that holds on an INTERVAL names no constant. The env is refused,
        every other env is tried, and a cl with no determinate env is a SKIP -- not a
        conviction. `skipped_cl` is exactly the tally that fact belongs in."""
        import simplipy.verify._contract as C
        tl = C.parse(self.LHS, '<C_L>')
        tr = C.parse(self.LHS, '<C_R>')
        assert C._fit_target_env(tl, tr, {'?0'}, 10000.0) is None
        # ...and the neighbouring magnitude, where one env is NOT saturated, still fits.
        assert C._fit_target_env(tl, tr, {'?0'}, -3000.0) is not None

    def test_the_search_reaches_the_constant_it_is_asked_about(self) -> None:
        """`_XS` is a fixed grid and its density collapses where the deployed algebra
        saturates: at ?0 = -0.8 the RHS overflows below c ~ -3178, so every finite grid
        point near the true witness -3000 sits on ONE side of it and the bracketing
        finds no sign change at all. The source constant is tried as a seed, which is
        the answer for every identity and costs one residual evaluation."""
        import simplipy.verify._contract as C
        tl = C.parse(self.LHS, '<C_L>')
        tr = C.parse(self.LHS, '<C_R>')
        w = C.fit_witness(tl, tr, {'?0'}, -3000.0)
        assert w == -3000.0, w

    def test_the_battery_spans_what_the_miner_draws(self) -> None:
        """The point of the widening: `POLE_GRID` runs to 500 and fitted constants are
        drawn log-uniform over [1e-3, 1e3]. A battery that stops at |c| <= 5 checks a
        quantifier the search does not obey."""
        import simplipy.verify._contract as C
        mags = sorted({abs(float(b())) for b in C.judge_cl_battery(saturation=False)}
                      - {0.0})
        assert min(mags) <= 1e-3 and max(mags) >= 1e4, mags
        assert {-1e4, -1e3, -0.001, 1e-3, 1e3, 1e4} <= {float(c) for c in C.WIDE_CONSTS}


class TestAtanGetsTheBoundaryBandTanhAlreadyHad:
    """The boundary band refuses at `tanh`/`atanh`/`acosh` where a value is inside the working
    precision's band of a boundary. `atan` never got the same treatment, and its pi/2 is
    the same kind of boundary: an ASYMPTOTE, not an ordinary point. (That distinction is
    why `asin`/`acos` deliberately do NOT get a band -- their +-1 has a finite value and
    banding it cost 67 rules.)
    """

    GUDERMANNIAN = (['cos', 'atan', 'sinh', '_0'], ['inv', 'cosh', '_0'])

    def test_the_band_refuses_where_the_information_is_gone(self) -> None:
        """At |x| = 1e4, `atan(sinh x)` rounds to pi/2 at any affordable precision -- the
        true gap is 2.2e-4343 -- and `cos` of that returns -5.05e-52: the residue of
        pi/2's own rounding, with the WRONG SIGN against a true `sech(1e4)` that is
        positive. Refuse where the information is lost, rather than propagate it."""
        from mpmath import mp, mpf
        import simplipy.verify._contract as C
        old = mp.dps
        try:
            mp.dps = 50
            with pytest.raises(C.Unresolved):
                C.c_eval(('atan', ('lit', mpf(10) ** 4400)), {})
        finally:
            mp.dps = old

    def test_the_identity_is_still_certified_and_nothing_is_convicted(self) -> None:
        """The Gudermannian `cos(atan(sinh x)) = sech(x)` is exact. The band must make
        the two extreme points ABSTAIN, never convict, and must not cost the rule its
        coverage."""
        import simplipy.verify._contract as C
        r = C.judge_rule(list(self.GUDERMANNIAN[0]), list(self.GUDERMANNIAN[1]))
        assert r['verdict'] == 'CERTIFIED', r
        assert r['measure'] == 0.0, r

    def test_the_band_narrows_with_precision_and_spares_the_shallow(self) -> None:
        """At dps 50 the band refuses only |a| > 1e40, so ordinary magnitudes are still
        judged. A band that swallowed those would trade one false conviction class for a
        coverage collapse."""
        from mpmath import mp, mpf
        import simplipy.verify._contract as C
        old = mp.dps
        try:
            mp.dps = 50
            for a in ('1', '30', '1e12', '1e30'):
                v = C.c_eval(('atan', ('lit', mpf(a))), {})
                assert abs(abs(v) - mp.pi / 2) >= mpf(10) ** (-mp.dps + 10), a
        finally:
            mp.dps = old


class TestNanIsInTheWidestSortsQuantifier:
    """`_` binds an ARBITRARY subtree, and a subtree can
    evaluate to nan on a positive-measure set of its own inputs -- `log x0` on the whole
    negative half-line. The `_` battery therefore carries a nan atom, and any
    disagreement at that binding is the fatal clause `a-nonfinite-binding`, not a tolerated
    extension: EXT there is nan-ERASURE, SHRINK is nan-introduction. The other sorts
    keep their own licences -- `?` is the data sort (nan outside the quantifier), and
    whether `!`/`$` owe nan the same treatment is a separate, unruled question.
    """

    def test_nan_erasure_at_a_wildcard_binding_is_fatal(self) -> None:
        """`- _0 _0 -> 0` erases nan for every nan-valued subtree; without the nan-erasure rule
        it judged TOLERATED and `verify_ruleset` called it clean."""
        r = judge_rule('- _0 _0'.split(), ['0'])
        assert r['verdict'] == 'KILL', r
        assert r['clause'] == 'a-nonfinite-binding', r
        assert r['kinds'] == ['EXT'], r

    def test_nan_arising_at_a_real_binding_is_judged_by_its_guard(self) -> None:
        """`atan tan asin ?0 -> asin ?0`: the nan lives on the singular manifold of a REAL
        binding (?0 = +-1), a null set a `?` slot guards -- TOLERATED, because the interception
        keys on the nan ATOM binding, never on nan appearing during evaluation. Spelled with a
        `_` slot the same null set is unguarded (bound to floor(x) + 1 the slot is 1 on all of
        [0, 1)): refused."""
        r = judge_rule('atan tan asin ?0'.split(), 'asin ?0'.split())
        assert r['verdict'] == 'TOLERATED', r
        assert r['classes'] == ['EXT'], r
        r = judge_rule('atan tan asin _0'.split(), 'asin _0'.split())
        assert (r['verdict'], r['clause']) == ('KILL', 'b-unguarded'), r

    def test_strict_wildcard_identities_are_unmoved(self) -> None:
        """nan propagates through strict identities: both sides read nan at the atom,
        compare 'eq', and the verdict cannot move."""
        for lhs, rhs in (('/ 1 abs _0', 'abs inv _0'),
                         ('rootn pow _0 3 3', '_0'),
                         ('inv abs abs _0', 'inv abs _0')):
            r = judge_rule(lhs.split(), rhs.split())
            assert r['verdict'] == 'CERTIFIED', (lhs, r)

    def test_the_data_sorts_keep_their_own_licences(self) -> None:
        """`- ?0 ?0 -> 0` stays CERTIFIED (data slots never carry nan) and so does
        `- !0 !0 -> 0`: its +-inf atoms are the null set its certificate leaves to the slot,
        where the left side's lack of a value is owed nothing, and the nan-erasure rule
        deliberately does not extend to `!`."""
        r = judge_rule('- ?0 ?0'.split(), ['0'])
        assert r['verdict'] == 'CERTIFIED', r
        r = judge_rule('- !0 !0'.split(), ['0'])
        assert r['verdict'] == 'CERTIFIED', r


class TestTheGateAgreesWithTheRouterAndTheClock:
    """Two ways the gate's verdict could depend on something other than the rules. (a) A
    rule with more than one `<constant>` on its left side was one the judge could not
    decide; it is decided now, by `verify_ruleset` as by every other gate. (b) JUDGE-TIMEOUT
    is fatal and was decided by a single 30 s wall-clock
    alarm -- a fact about the box's load, not the rule -- so the artifact was
    non-reproducible under load; timed-out rules are now retried serially at 4x after the
    sweep."""

    def test_a_rule_with_two_left_constants_is_judged(self) -> None:
        """Each `<constant>` is its own symbol, so a rule with two
        on its left side is decided like any other: `x/(C1*C2) -> d*x` holds with
        d = 1/(C1*C2), and `pow(rootn(x, C1), C2) -> pow(x, C3)` fails at C1 = 3, C2 = 1
        on x < 0. (The mine and the load take such rules where `licensed` does.)"""
        from simplipy.verify import effective_tier, verify_rule, verify_ruleset
        true = [['/', 'x0', '*', '<constant>', '<constant>'], ['*', '<constant>', 'x0']]
        false = [['pow', 'rootn', '?0', '<constant>', '<constant>'], ['pow', '?0', '<constant>']]
        r = verify_rule(*true)
        assert (r['verdict'], effective_tier(r)) == ('CERTIFIED', 'core'), r
        r = verify_rule(*false)
        assert (r['verdict'], effective_tier(r)) == ('KILL', 'reject'), r
        for mode in (None, 'strict', 'permissive'):
            assert verify_ruleset([true], mode=mode)['is_clean'] is True, mode
            assert verify_ruleset([false], mode=mode)['is_clean'] is False, mode
        # a false rule stays dirty everywhere too
        bad = [[['rootn', 'pow', '?0', '2', '2'], ['?0']]]
        for mode in (None, 'strict'):
            assert verify_ruleset(bad, mode=mode)['is_clean'] is False, mode

    def test_a_timed_out_rule_is_retried_serially(self, monkeypatch) -> None:
        from simplipy.verify import _gate
        calls = {'n': 0}
        real_judge = _gate.judge_rule

        def flaky(lhs, rhs):
            calls['n'] += 1
            if calls['n'] == 1:
                raise _gate._JudgeTimeout()   # the load spike, deterministically
            return real_judge(lhs, rhs)

        monkeypatch.setattr(_gate, 'judge_rule', flaky)
        code = _gate.sweep([(['neg', 'neg', '?0'], ['?0'])])
        assert calls['n'] == 2, "the timed-out rule must be re-judged"
        assert code == 0, "and the retry's CERTIFIED verdict must replace the timeout"

    def test_a_double_timeout_stays_fatal(self, monkeypatch) -> None:
        from simplipy.verify import _gate

        def hung(lhs, rhs):
            raise _gate._JudgeTimeout()

        monkeypatch.setattr(_gate, 'judge_rule', hung)
        code = _gate.sweep([(['neg', 'neg', '?0'], ['?0'])])
        assert code != 0, "fail-closed: a rule that times out twice is held out"


def test_the_self_tests_speak_the_live_vocabulary() -> None:
    # The touchstones and the gate's poisons exercise the spelling a 0.15 artifact uses
    # (`pow`, `rootn`, `*`), not the retired hyper-operators.
    from simplipy.verify._contract import TOUCHSTONES
    from simplipy.verify._gate import POISONS, PHANTOMS
    retired = {f'{f}{k}' for f in ('pow', 'mult', 'div', 'pow1_') for k in range(2, 6)}
    for lhs, rhs, *_ in [*TOUCHSTONES, *POISONS, *PHANTOMS]:
        tokens = [*(lhs.split() if isinstance(lhs, str) else lhs),
                  *(rhs.split() if isinstance(rhs, str) else rhs)]
        assert not retired & set(tokens), (lhs, rhs)


def test_the_legacy_odd_roots_judge_like_rootn() -> None:
    # The deployed lane's retired `pow1_3`/`pow1_5` are the odd roots `rootn(x, 3)`/`rootn(x, 5)`, the sign of zero
    # included (IEEE-754 rootn: the root of -0 is -0), so a legacy rule is judged on the semantics `rootn` has
    # (THE TABLE's f64 values: the engine's own kernels).
    from simplipy.verify import _contract as C

    def f64(tokens, x):
        return float(C.d_eval(C.parse(tokens), {'?0': x}))

    for legacy, index in (('pow1_3', '3'), ('pow1_5', '5')):
        for x in (-8.0, -0.0, 0.0, 32.0, -math.inf, math.inf):
            got, want = f64([legacy, '?0'], x), f64(['rootn', '?0', index], x)
            assert math.isclose(got, want, rel_tol=1e-15) or got == want, (legacy, x, got, want)
            assert math.copysign(1.0, got) == math.copysign(1.0, want), (legacy, x, got, want)
        assert math.isnan(f64([legacy, '?0'], math.nan))
        assert math.copysign(1.0, f64([legacy, '?0'], -0.0)) == -1.0, legacy


# ------------------------------------------------------------------------------------------
# A verdict does not depend on the machine: the multi-constant witness fit reads no BLAS.
# ------------------------------------------------------------------------------------------
_MULTI_FIT = '''
from simplipy.verify import _contract as C
tl = C.parse('pow + ?0 <constant> 2'.split(), '<C_L>', number=True)
tr = C.parse('+ + pow ?0 2 * <constant> ?0 <constant>'.split(), '<C_R>', number=True)
for c in (0.0, -1.5, 3.0, 4.0, 10.0, -100.0, 1000.0):
    print(repr(C.fit_witness_multi(tl, tr, {'?0'}, {'<C_L0>': c}, ['<C_R0>', '<C_R1>'])))
'''


@pytest.mark.parametrize('lhs, rhs', [
    ('pow + ?0 <constant> 2', '+ + pow ?0 2 * <constant> ?0 <constant>'),
    ('pow - ?0 <constant> 2', '+ - pow ?0 2 * <constant> ?0 <constant>'),
    ('/ + ?0 <constant> <constant>', '+ * <constant> ?0 <constant>'),
])
def test_a_multi_constant_identity_is_certified(lhs, rhs) -> None:
    # The fit at <C_L0> = 0 returned the noise -2.5e-17 for an exact 0 (a coordinate snap built
    # from the unsnapped fit undid the joint snap on a tie), and the polish took it to ~1e-557:
    # a nonzero right side at x = 0, where the left side is exactly 0, convicted the identity.
    # Its two sides are finite at every point, so strict holds it by its second reading.
    got = v.verify_rule(lhs.split(), rhs.split())
    assert got['verdict'] == 'CERTIFIED' and v.effective_tier(got) == 'core', got


def test_the_multi_constant_fit_is_the_same_on_every_blas_kernel() -> None:
    # The CI's py3.12 and py3.13 jobs disagreed on `(x + c)^2 -> x^2 + c x + c` because the two
    # runners dispatched different OpenBLAS kernels: `@`, `np.linalg.norm` and `np.linalg.solve`
    # sum in the kernel's order, and the fit's last bits followed. Forcing the kernel reproduces
    # it on one machine; the fit's own arithmetic (exactly rounded sums, a plain-float solve)
    # gives the same bits under every kernel.
    import platform
    import subprocess
    import sys
    if platform.machine() not in ('x86_64', 'AMD64'):
        pytest.skip('the forced OpenBLAS kernels are x86 kernels')
    outs = set()
    for core in ('Haswell', 'Sandybridge', 'Prescott'):
        env = {**os.environ, 'OPENBLAS_CORETYPE': core}
        out = subprocess.run([sys.executable, '-c', _MULTI_FIT], env=env, capture_output=True,
                             text=True, check=True).stdout
        outs.add(out)
    assert len(outs) == 1, outs
    assert '[0.0, 0.0]' in outs.pop()


# ------------------------------------------------------------------------------------------
# The monitor reads strict's promise for a whole answer: each rule step in the mode, the engine's
# own algebra exact in the reals.
# ------------------------------------------------------------------------------------------
def test_the_monitor_holds_each_rule_step_to_the_mode() -> None:
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    eng = SimpliPyEngine(operators=ops, rules=[(('atanh', 'tanh', '?0'), ('?0',))])
    out, fires = eng._core.ac_simplify_fires(['atanh', 'tanh', 'x0'], rule_mode='default')
    assert fires == [(['atanh', 'tanh', 'x0'], ['x0'])], fires
    # true in the reals, and not in f64 (past 19.06 float64's left side is +inf against x): the
    # step
    verdict, detail = judge_pair(['atanh', 'tanh', 'x0'], out, engine=eng)
    assert verdict == 'VIOLATION' and 'the step' in detail, detail
    assert judge_pair(['atanh', 'tanh', 'x0'], out, engine=eng, mode='permissive')[0] == 'OK'


def test_the_trace_records_each_fold_as_a_ground_rule() -> None:
    # Beside the rule steps, every fold of the call: `op(operands) -> written`, the operands in the
    # order the fold combines them. `x0*0.30000000000000004*0.30000000000000004` writes float64's
    # product of the two doubles, `0.09000000000000002` (the exact product has 34 digits). The
    # trace changes no answer.
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    eng = SimpliPyEngine(operators=ops, rules=[])
    src = ['*', '*', 'x0', '0.30000000000000004', '0.30000000000000004']
    out, fires, folds = eng._core.ac_simplify_trace(list(src), rule_mode='default')
    assert (out, fires) == eng._core.ac_simplify_fires(list(src), rule_mode='default')
    assert out == ['*', '0.09000000000000002', 'x0'], out
    assert ('*', [['0.30000000000000004'], ['0.30000000000000004']], ['0.09000000000000002']) in folds, folds


def test_the_monitor_reads_a_fold_as_a_step() -> None:
    # The answer distributes 27.94*(x1 + 0.2857*x2) and folds the two literals into float64's product
    # of their doubles, 7.981907865777503: refuted in the reals as written, it reads as the engine's
    # exact algebra once the folded number is read as one number, the exact product of the numbers
    # it was folded from, and the fold is the ground rule `27.94*0.2857 -> 7.981907865777503`, which
    # f64 holds
    from fractions import Fraction

    from simplipy.verify import _contract, _monitor

    def held(rules):
        return [_contract.judged_reading(judge_rule(lhs, rhs), 'strict') for lhs, rhs in rules]

    def exactly(v):
        return f'{v.numerator}/{v.denominator}'

    lhs = '* 27.940055475362794 + ?1 * 0.2856797429345068 ?2'.split()
    rhs = '+ * 27.940055475362794 ?1 * 7.981907865777503 ?2'.split()
    fold = ('*', [['0.2856797429345068'], ['27.940055475362794']], ['7.981907865777503'])
    [read] = _monitor._unfolded(lhs, rhs, [fold])
    # each side as written, and as the reals read it
    assert read.spelled(read.lhs, 'lhs') == lhs and read.spelled(read.rhs, 'rhs') == rhs
    reals = read.spelled(read.rhs, 'reals')
    product = Fraction('0.2856797429345068') * Fraction('27.940055475362794')
    assert reals == ['+', '*', '27.940055475362794', '?1', '*', exactly(product), '?2'], reals
    assert len(read.used) == 1, read.used
    assert judge_rule(lhs, rhs)['verdict'] == 'KILL'
    assert judge_rule(lhs, reals)['verdict'] in ('CERTIFIED', 'ENGINE-MISALIGN')
    assert True in held(_monitor._fold_rules(read.used[0]))
    # a number the fold did not write is no fold's
    assert True not in held(_monitor._fold_rules(('*', fold[1], ['7.981907865777504'])))
    # a literal the engine read at its double is read so on the input's side too: one number on
    # both sides
    long = ('literal', [['5.8620137538424231e-5']], ['5.862013753842423e-5'])
    [read] = _monitor._unfolded(['*', '5.8620137538424231e-5', '?0'],
                                ['*', '5.862013753842423e-5', '?0'], [long])
    assert read.lhs == read.rhs, (read.lhs, read.rhs)
    assert read.spelled(read.lhs, 'reals') == ['*', '5.862013753842423e-5', '?0']
    assert read.spelled(read.lhs, 'lhs') == ['*', '5.8620137538424231e-5', '?0']
    # a number the engine held exactly between two folds (the square's folded coefficient times
    # 0.6483799169849713, written at its double by a fold of its own) is read as the product it is,
    # one number
    lhs = '* 0.6483799169849713 pow * 0.003403449125649549 ?0 2'.split()
    rhs = '* 7.51048669163285e-6 pow ?0 2'.split()
    folds = [('*', [['0.003403449125649549'], ['0.003403449125649549']], ['1.158346595088468e-5']),
             ('literal', [['7.510486691632850460235499409684e-6']], ['7.51048669163285e-6'])]
    [read] = _monitor._unfolded(lhs, rhs, folds)
    coefficient = Fraction('0.6483799169849713') * Fraction('0.003403449125649549') ** 2
    assert read.spelled(read.rhs, 'reals') == ['*', exactly(coefficient), 'pow', '?0', '2']
    assert len(read.used) == 2 and all(True in held(_monitor._fold_rules(f)) for f in read.used)
    assert judge_rule(lhs, read.spelled(read.rhs, 'reals'))['verdict'] in ('CERTIFIED', 'ENGINE-MISALIGN')
    # The reading is the same whatever the fold log spells. The same answer, its coefficient
    # logged as the fold of the two numbers it multiplies (`*`), reads as the same one number
    folds = [folds[0], ('*', [['0.6483799169849713'], ['1.158346595088468e-5']], ['7.51048669163285e-6'])]
    [spelled_apart] = _monitor._unfolded(lhs, rhs, folds)
    assert spelled_apart.spelled(spelled_apart.rhs, 'reals') == read.spelled(read.rhs, 'reals')
    # an expansion's coefficient: the engine holds the signed sum of five products the folds wrote
    # exactly, then writes it at its double; the coefficient reads as those five folds, one number,
    # the exact sum of the exact products (no product, and not the sum, is a double)
    from decimal import Decimal, localcontext
    pairs = [('0.1234567891234567', '1.123456789012345'), ('0.2345678912345678', '2.234567890123456'),
             ('0.3456789123456789', '3.345678901234567'), ('0.4567891234567891', '4.456789012345678'),
             ('0.5678912345678912', '5.567890123456789')]
    signs = [1, 1, -1, 1, 1]
    written = [repr(float(Fraction(float(a)) * Fraction(float(b)))) for a, b in pairs]
    with localcontext() as ctx:
        ctx.prec = 200
        exact = sum(Decimal(s) * Decimal(w) for s, w in zip(signs, written))
    term = ['*', pairs[0][0], pairs[0][1]]
    for s, (a, b) in zip(signs[1:], pairs[1:]):
        term = ['+' if s > 0 else '-'] + term + ['*', a, b]
    lhs, rhs = ['*'] + term + ['?0'], ['*', repr(float(exact)), '?0']
    folds = [('*', [[a], [b]], [w]) for (a, b), w in zip(pairs, written)]
    folds.append(('literal', [[format(exact, 'f')]], [repr(float(exact))]))
    [read] = _monitor._unfolded(lhs, rhs, folds)
    assert len(read.used) == 6 and all(True in held(_monitor._fold_rules(f)) for f in read.used), read.used
    reals = read.spelled(read.rhs, 'reals')
    exact_sum = sum(s * Fraction(a) * Fraction(b) for s, (a, b) in zip(signs, pairs))
    assert reals == ['*', exactly(exact_sum), '?0'], reals
    assert judge_rule(lhs, rhs)['verdict'] == 'KILL'
    assert judge_rule(lhs, reals)['verdict'] in ('CERTIFIED', 'ENGINE-MISALIGN'), reals


def test_the_monitor_keeps_a_number_no_literal_holds_as_written() -> None:
    # Strict raises 0.8516954007329246 to the 5th, 5th, 3rd and 4th powers, inverts it and
    # multiplies by 8.363219267555319e-07, each a fold. The exact value of the answer's coefficient,
    # 8.363219267555319e-07/0.8516954007329246^300, has about 4,800 digits: no literal the judge
    # reads holds it, and Python spells no integer that long (`sys.get_int_max_str_digits`). The
    # reading keeps it as written, never spelling it, and the fold rules read the operands at their
    # doubles without spelling a number that long either
    from fractions import Fraction

    from simplipy.verify import _monitor
    folds = [('ground', [['pow', '0.8516954007329246', '5']], ['0.4481480489469973']),
             ('ground', [['pow', '0.4481480489469973', '5']], ['0.018076217159772742']),
             ('ground', [['pow', '0.018076217159772742', '3']], ['5.906397211042779e-6']),
             ('ground', [['pow', '5.906397211042779e-6', '4']], ['1.2170000648584121e-21']),
             ('ground', [['pow', '1.2170000648584121e-21', '-1']], ['8.21692643144059e20']),
             ('*', [['8.363219267555319e-7'], ['8.21692643144059e20']], ['687199574515085.1'])]
    lhs = '* ?0 * 8.363219267555319e-07 inv pow pow pow pow 0.8516954007329246 5 5 3 4'.split()
    rhs = '* 687199574515085.1 ?0'.split()
    exact = Fraction('8.363219267555319e-7') / Fraction('0.8516954007329246') ** 300
    assert not _monitor._one_literal(exact)
    assert _monitor._one_literal(Fraction('0.8516954007329246') ** 5)
    assert _monitor._unfolded(lhs, rhs, folds) is None
    for fold in folds:
        assert _monitor._fold_rules(fold)


def test_the_monitor_reads_a_quotient_fold_as_float64_divides() -> None:
    # Strict writes a fully numeric part as numpy's double or its exact value, the cheaper: the
    # coefficient of x1*a/b as float64's quotient a/b and the constant of a spread c*(x1 + t) as
    # float64's product c*t. The monitor holds those folds, a reciprocal operand `/ 1 b` read as
    # the division by b's double, and refuses the exact quotient's and the exact product's nearest
    # doubles (the exact value rounded once, which strict does not write).
    from simplipy.verify import _contract, _monitor

    def held(rules):
        return [_contract.judged_reading(judge_rule(lhs, rhs), 'strict') for lhs, rhs in rules]

    a, b = '0.6161904304948905', '2.010813809437'
    quotient = ['/', '1', b], [a]
    assert True in held(_monitor._fold_rules(('*', quotient, ['0.30643833238215895'])))
    assert True not in held(_monitor._fold_rules(('*', quotient, ['0.3064383323821589'])))
    c, t = '0.9998480063522432', '4.068682089059823'
    product = [c], [t]
    assert True in held(_monitor._fold_rules(('*', product, ['4.0680636752275445'])))
    assert True not in held(_monitor._fold_rules(('*', product, ['4.068063675227544'])))
    # a reciprocal in a sum is float64's quotient, then the sum
    total = repr(1 / float(b) + float(a))
    assert True in held(_monitor._fold_rules(('+', quotient, [total])))
    # a reciprocal landed alone (`literal`) is float64's quotient 1/c, not the exact reciprocal's
    # nearest double
    landed = ['/', '1', '23.680413415693128']
    assert repr(1 / 23.680413415693128) == '0.04222899247769446'
    assert True in held(_monitor._fold_rules(('literal', [landed], ['0.04222899247769446'])))
    assert True not in held(_monitor._fold_rules(('literal', [landed], ['0.04222899247769445'])))
    # The log writes a reciprocal as its one token, `1/b`: in a product the division by b's
    # double, as the engine writes such a coefficient (`x/b`)
    from fractions import Fraction
    token = ['1/' + b], [a]
    assert True in held(_monitor._fold_rules(('*', token, ['0.30643833238215895'])))
    assert True not in held(_monitor._fold_rules(('*', token, ['0.3064383323821589'])))
    # in a sum the one number at its double, or float64's quotient where the input wrote one
    nearest = repr(float(Fraction(1) / Fraction(b)) + float(a))
    assert True in held(_monitor._fold_rules(('+', token, [nearest])))
    assert True in held(_monitor._fold_rules(('+', token, [total])))
    # landed alone: the exact reciprocal's nearest double, or float64's quotient
    alone = [['1/23.680413415693128']]
    assert True in held(_monitor._fold_rules(('literal', alone, ['0.04222899247769446'])))
    assert True in held(_monitor._fold_rules(('literal', alone, ['0.04222899247769445'])))
    beyond = repr(math.nextafter(0.04222899247769446, 1))
    assert True not in held(_monitor._fold_rules(('literal', alone, [beyond])))


def test_the_monitor_reads_a_number_by_the_folds_before_it() -> None:
    # Strict raises 4.465558571422166 to -3 (float64's pow, logged as the call on the base's
    # magnitude), inverts that number and inverts it back, and writes it negative. The second
    # inversion writes the number again and is logged (its operation rounds); the monitor reads each
    # fold's operands by the folds before it, so the number reads back through the first power,
    # never in a cycle, and the reading takes the sign from the answer's number: the monitor holds
    # the answer. Exact integer arithmetic (`1 + 1 + 1`) is still no fold
    engine = legacy_from_config(acj_config_path())
    x = ('+ / x2 / x2 + pow 3.437396846912752 -2 tan / x16 / - x4 + x6 atan x7 pow / 4.465558571422166 + x10 x15 -3 '
         '- abs x17 x11').split()
    answer = engine.simplify(list(x), mode='strict')
    assert '-0.011229815725878597' in answer, answer
    _, _, folds = engine._core.ac_simplify_trace(list(x), rule_mode='strict')
    written = [f[2][0].lstrip('-') for f in folds if len(f[2]) == 1]
    assert written.count('0.011229815725878597') == 2, folds
    assert not any(f[0] in ('*', '+') and f[2][0].lstrip('-').isdigit() for f in folds), folds
    assert judge_pair(list(x), list(answer), mode='strict', engine=engine)[0] == 'OK'


def test_the_monitor_reads_a_number_written_again_with_what_was_added() -> None:
    # Strict writes 0.5120379106968524*150612322.46298198^2 as 11615104667943704, then adds
    # -0.5229420101197773, below that number's last place, and writes 11615104667943704 again. The
    # second fold is logged (its operation rounds), and the answer's number reads as the last fold
    # that wrote it, its operand by the fold before: the exact
    # 0.5120379106968524*150612322.46298198^2 - 0.5229420101197773, the addend included
    from fractions import Fraction

    from simplipy.verify import _monitor
    folds = [('*', [['-150612322.46298198'], ['-150612322.46298198']], ['22684071677693264']),
             ('*', [['22684071677693264'], ['-0.5120379106968524']], ['-11615104667943704']),
             ('+', [['-11615104667943704'], ['0.5229420101197773']], ['-11615104667943704'])]
    lhs = '* ?0 - * 0.5120379106968524 pow 150612322.46298198 2 0.5229420101197773'.split()
    rhs = '* 11615104667943704 ?0'.split()
    [read] = _monitor._unfolded(lhs, rhs, folds)
    exact = Fraction('0.5120379106968524') * Fraction('150612322.46298198') ** 2 - Fraction('0.5229420101197773')
    assert read.spelled(read.rhs, 'reals') == ['*', f'{exact.numerator}/{exact.denominator}', '?0']
    assert len(read.used) == 3, read.used
    assert judge_rule(lhs, read.spelled(read.rhs, 'reals'))['verdict'] in ('CERTIFIED', 'ENGINE-MISALIGN')
    # read by the first fold alone, the addend is missing and the reals refute the answer so read
    [first] = _monitor._unfolded(lhs, rhs, folds[:2])
    assert judge_rule(lhs, first.spelled(first.rhs, 'reals'))['verdict'] == 'KILL'


def test_the_monitor_reads_a_folds_addend(legacy_engine) -> None:
    # The whole input that shape comes from: the legacy engine's log holds the sum that writes
    # 11615104667943704 again, and the answer, read with its addend, is no longer refuted in the
    # reals (they reach no answer on its measure)
    from simplipy.verify import _monitor
    x, answer = _legacy_answer(
        legacy_engine,
        '* + -23.59052996893887 / 0.7078580680102569 * - * 157775831.32180669 x_2 409936488.2187906 - + * '
        '969453.0204945107 x_1 * 8.428110441868457 cos + + * -14869558.39178192 x_1 * - 5.941247165238648 * '
        '3.0034560630147387 sin - * 0.8302389185495049 pow + 8.048788058299573 / 9.267940344982788 - * '
        '0.16718817103697092 pow - * 383186.82626832885 x_2 995595.10839088529 2 65.29487800996982 2 '
        '74.10308032007923 - * 0.5120379106968524 pow - * 19248831.358922445 x_1 150612322.46298198 2 '
        '0.5229420101197773 116346738.26040744 7585477.4301026797 - -1.0639096547216733 / 1.33836399782927 - * '
        '5.438572144480956 cos - 1.3479698627325907 / 0.04141254787254836 - * 71.05792233817903 x_0 '
        '320.3860580776841 2.519358885276882',
        '* + * 0.7078580680102569 * inv - 409936488.2187906 * 157775831.3218067 x_2 inv - + * 969453.0204945107 '
        'x_1 * 8.428110441868457 cos - + * - + * 189719011023279.13 pow x_1 2 11615104667943704 * '
        '5937819358025843/2 x_1 + * 3.0034560630147387 sin - 74.10308032007923 * 0.8302389185495049 pow + / '
        '9.267940344982788 - + * 24548597575.6386 pow x_2 2 165718523391.9886 * 127564216662.54025 x_2 '
        '8.048788058299573 2 5.941247165238648 116346738.26040744 * 14869558.39178192 x_1 7585477.43010268 '
        '23.59052996893887 + / 1.33836399782927 - * 5.438572144480956 cos + / 0.04141254787254836 - '
        '320.3860580776841 * 71.05792233817903 x_0 1.3479698627325907 2.519358885276882 1.0639096547216733')
    _, folds = _monitor._trace(x, 'strict', legacy_engine)
    assert ('+', (('-11615104667943704',), ('0.5229420101197773',)), ('-11615104667943704',)) in \
        [(op, tuple(map(tuple, ops)), tuple(w)) for op, ops, w in folds], folds
    verdict, detail = judge_pair(x, answer, mode='strict', engine=legacy_engine)
    assert verdict == 'UNSCORED' and 'KILL' not in detail, detail
    # the coefficient 5937819358025843/2 is made of twice the fold's fraction 5798222391331173/2,
    # the integer its divisor cancelled to, read with that divisor; the answer spelled with its
    # divisor merged into a quotient reads alike
    assert ('*', (('-5798222391331173',), ('-0.5120379106968524',)), ('5937819358025843/2',)) in \
        [(op, tuple(map(tuple, ops)), tuple(w)) for op, ops, w in folds], folds
    merged = ' '.join(answer).replace('* 5937819358025843/2 x_1', '/ * 5937819358025843 x_1 2').split()
    assert legacy_engine.simplify(list(merged), mode='strict') == answer
    verdict, detail = judge_pair(x, merged, mode='strict', engine=legacy_engine)
    assert verdict == 'UNSCORED' and 'KILL' not in detail, detail


@pytest.fixture(scope='module')
def legacy_engine():
    """The legacy engine (acj-5-4-llm), whose strict answers the tests below read."""
    from simplipy.asset_manager import get_path
    return legacy_from_config(get_path('acj-5-4-llm', install=True))


def _legacy_answer(engine, x, expected):
    x = x.split()
    answer = engine.simplify(list(x), mode='strict')
    assert answer == expected.split(), answer
    return x, answer


def test_the_monitor_reads_a_number_an_input_literal_and_a_fold_both_wrote(legacy_engine) -> None:
    # The fold 0.555392023459759*3.2419082809 writes 1.80053, which is also the input's literal. The
    # answer's inner 1.80053 is the fold's and its outer one the input's; each occurrence is read
    # either way, and the answer holds where one reading does. Read as the input's alone, the reals
    # refute it (its inner number is no input literal there).
    x, answer = _legacy_answer(
        legacy_engine,
        '/ + + / * 0.555392023459759 + * 1.80053 x1 3.2419082809 log x1 * 1.0 sin x1 1.80053 x1',
        '/ + sin x1 + / + * 0.9999999999999999 x1 1.80053 log x1 1.80053 x1')
    assert judge_pair(x, answer, mode='strict', engine=legacy_engine)[0] == 'OK'


def test_the_monitor_reads_a_fraction_with_the_divisor_the_answer_merged(legacy_engine) -> None:
    # The fold `pow 8.130606883358005e-16 -1` writes the fraction 2459840979513677/2, which the
    # answer writes as one number, read as the exact reciprocal. An answer that merges its divisor
    # 2 into a quotient around the product its numerator multiplies has the numerator read with
    # that divisor, the exact reciprocal times 2. Either way the reals no longer refute the answer
    # (they reach no answer on its measure, so the monitor leaves it unscored rather than refused)
    from fractions import Fraction

    from simplipy.verify import _contract, _monitor
    x, answer = _legacy_answer(
        legacy_engine,
        '* * 0.6461797148963758 neg rootn v2 4 pow log / / + v1 v2 pow * 9.333423834874512e-06 * v2 - v2 '
        '-267.08498843343745 3 / pow * v1 pow * atan v1 pow atan v2 2 2 3 + -0.17488667330247237 v2 4',
        '* -0.6461797148963758 * pow log * 2459840979513677/2 * + v1 v2 * - v2 0.17488667330247237 * inv '
        'pow v1 3 * inv pow v2 3 * inv pow atan v1 6 * inv pow atan v2 12 inv pow + v2 267.08498843343745 3 '
        '4 rootn v2 4')
    merged = ('* -0.6461797148963758 * pow log / * 2459840979513677 * + v1 v2 * - v2 0.17488667330247237 * '
              'inv pow v1 3 * inv pow v2 3 * inv pow atan v1 6 * inv pow atan v2 12 inv pow + v2 '
              '267.08498843343745 3 2 4 rootn v2 4').split()
    assert legacy_engine.simplify(list(merged), mode='strict') == answer
    _, folds = _monitor._trace(x, 'strict', legacy_engine)
    reciprocal = 1 / Fraction('9.333423834874512e-6') ** 3
    for written, number in ((answer, reciprocal), (merged, reciprocal * 2)):
        lhs, rhs = _monitor._as_rule(x, written, legacy_engine)
        [read] = _monitor._unfolded(lhs, rhs, folds)
        assert f'{number.numerator}/{number.denominator}' in read.spelled(read.rhs, 'reals')
        with _contract.limits_off():
            assert judge_rule(read.spelled(read.lhs, 'reals'),
                              read.spelled(read.rhs, 'reals'))['verdict'] != 'KILL'
        assert judge_pair(x, written, mode='strict', engine=legacy_engine)[0] == 'UNSCORED'


def test_the_monitor_finds_an_answers_parts_whatever_its_folds_spell(legacy_engine) -> None:
    # The coefficient 0.03040136944083501, logged by one engine as one long literal and by another
    # as the fold of two literals, is one number either way, so the changed part that holds as a
    # step is found alike: the answer is OK
    x, answer = _legacy_answer(
        legacy_engine,
        '- + * -1.1392491720785511 x_1 / * 0.00536693177087456 - * 15.314313688945921 x_0 5.6645716283963499 '
        '* - * 0.10863073424275958 x_1 3.355760915186863e-5 + + * -0.82403611173488419 x_1 * 0.8109348752801244 '
        'x_2 0.005141612049957872 0.56197287571477456',
        '- - * - 0.03040136944083501 * 0.08219087668634305 x_0 * inv - + * 0.8109348752801244 x_2 '
        '0.005141612049957872 * 0.8240361117348842 x_1 inv - 3.355760915186863e-5 * 0.10863073424275958 x_1 '
        '* 1.1392491720785511 x_1 0.5619728757147746')
    verdict, detail = judge_pair(x, answer, mode='strict', engine=legacy_engine)
    assert verdict == 'OK' and 'the changed part' in detail, detail


def test_the_monitor_holds_a_steps_rule_where_its_instance_is_undecided(legacy_engine) -> None:
    # The step `inv exp A -> exp neg A` is refused as an instance (an undecided measure of float64's
    # extension inside A) and holds as `inv exp _0 -> exp neg _0`, so the answer is no longer
    # refused at the step: so read, the reals reach no answer on its measure
    x, answer = _legacy_answer(
        legacy_engine,
        '/ * 0.002232634402094967 * * 0.04396188036343081 v1 * neg v1 pow v2 2 - / v2 exp neg * '
        '-2.039584698817369 abs / + v1 / v2 pow * -4822.320738494476 pow v1 2 5 v2 v1',
        '/ * -9.815080648017881e-5 * pow v1 2 pow v2 2 - * v2 exp * -2.039584698817369 abs - / inv pow v1 '
        '10 2607837117150583000 / v1 v2 v1')
    verdict, detail = judge_pair(x, answer, mode='strict', engine=legacy_engine)
    assert verdict == 'UNSCORED' and 'the step' not in detail, detail


def test_the_monitor_holds_an_answer_by_the_per_step_guarantee(legacy_engine) -> None:
    # Held under strict's per-step guarantee. Where the input's float64 divisor is exactly 0, on the
    # run v1 = -8.564643120481014 ... -8.564643120481010, the input is +inf and the answer -inf:
    # strict does not promise an infinity's sign at an isolated pole. At the neighbouring double
    # -8.564643120481016 the input is finite (2.78e13) and the answer -inf: the folded constant
    # 2.045988038522488 (1 + 1/0.956033877225357) moves the answer's pole by a double, a held step's
    # rounding that the operation around the changed part turns into a change of kind. That is the
    # answer's context, not a step's own points, so the changed part that holds as a step decides: OK
    x, answer = _legacy_answer(
        legacy_engine,
        '/ + v1 / sin pow v1 2 / - rootn rootn pow v1 2 3 2 / + v1 / v1 0.956033877225357 v1 * '
        '-0.013871801022398812 v1 v1',
        '+ / * sin pow v1 2 inv - 2.045988038522488 abs rootn v1 3 72.08869262075623 1')
    verdict, detail = judge_pair(x, answer, mode='strict', engine=legacy_engine)
    assert verdict == 'OK' and 'the changed part' in detail, detail


def test_the_monitor_gives_one_verdict_whatever_the_log_spells(legacy_engine) -> None:
    # An engine that rounds the exact value once writes 0.8522999005978709^3 as its nearest double,
    # 0.619123535045346 (a `literal` fold of the 48-digit value), one that writes numpy's double as
    # float64's pow, 0.6191235350453459 (a `ground` fold). One double next to the answer's pole, v1
    # = 1.270899893520316, tells the two answers apart: the first is +4.66e14 against the input's
    # -2.96e14 (a sign, which float64's rounding near a pole may give), the second +inf (a change of
    # kind). Both read as the same exact number, and the second answer's +inf is no event the
    # reading shares: one verdict, OK.
    from simplipy.verify import _contract, _monitor
    x = ('- * * 0.9999993313283403 exp v1 / + v1 / * -0.040201062539725815 rootn + v1 / v1 + v1 atan v1 4 + v1 '
         'pow * -0.8522999005978709 v1 3 v1 cos * 77.48648765872737 * 181.84933613736328 v1')
    shared = ('- * exp v1 + * 0.040201035658414604 * rootn * v1 + inv + v1 atan v1 1 4 * inv pow v1 2 inv - * '
              '{} pow v1 2 1 0.9999993313283403 cos * 14090.866340355566 v1')
    x, tip = _legacy_answer(legacy_engine, x, shared.format('0.6191235350453459'))
    assert judge_pair(x, tip, mode='strict', engine=legacy_engine)[0] == 'OK'
    base = shared.format('0.619123535045346').split()
    product = ('*', [['77.48648765872737'], ['181.84933613736328']], ['14090.866340355566'])
    coefficient = ('*', [['0.040201062539725815'], ['0.9999993313283403']], ['0.040201035658414604'])
    base_folds = [('literal', [['-0.619123535045345953791942902756351290825905454829']], ['-0.619123535045346']),
                  product, coefficient,
                  ('literal', [['0.0402010356584146048580421010148445']], ['0.040201035658414604'])]
    _, tip_folds = _monitor._trace(x, 'strict', legacy_engine)
    assert ('ground', (('pow', '0.8522999005978709', '3'),), ('0.6191235350453459',)) in \
        [(op, tuple(map(tuple, ops)), tuple(w)) for op, ops, w in tip_folds], tip_folds
    lhs, rhs_tip = _monitor._as_rule(x, tip, legacy_engine)
    _, rhs_base = _monitor._as_rule(x, base, legacy_engine)
    [read_tip] = _monitor._unfolded(lhs, rhs_tip, tip_folds)
    [read_base] = _monitor._unfolded(lhs, rhs_base, base_folds)
    assert read_tip.spelled(read_tip.rhs, 'reals') == read_base.spelled(read_base.rhs, 'reals')
    with _contract.limits_off():
        written = _contract.judge_rule(lhs, rhs_base)
    assert _monitor._with_folds(lhs, rhs_base, written, base_folds, 'strict', legacy_engine, True,
                                'VIOLATION', '')[0] == 'OK'


def test_the_monitor_refuses_a_rule_step_whose_answer_alone_leaves_the_range() -> None:
    # The monitor can still fail: a step that is not arithmetic (not a rearrangement by the laws of
    # arithmetic and of exponents) and whose answer alone leaves float64's range is refused, since
    # an answer's own range event excuses nothing in strict. The poisoned rule `exp(-0.1*x0) ->
    # rootn(exp(x0), -10)`, which the engine writes `1/exp(x0)^0.1`, is +inf at x0 = -800 where the
    # input is 5.5e34: the judge refuses the instance in strict on that ground, the rule it
    # instantiates (`_0` for x0) is refused too, and the answer is a VIOLATION
    import yaml

    from simplipy.verify import _contract, _monitor
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    eng = SimpliPyEngine(operators=ops, rules=[(('exp', '*', '-0.1', '?0'), ('rootn', 'exp', '?0', '-10'))])
    src = ['exp', '*', '-0.1', 'x0']
    answer = eng.simplify(list(src), mode='strict')
    assert answer == ['inv', 'pow', 'exp', 'x0', '0.1'], answer
    [(step_lhs, step_rhs)] = _monitor._trace(src, 'strict', eng)[0]
    instance = judge_rule(list(step_lhs), list(step_rhs))
    assert _contract.judged_reading(instance, 'strict') is not True, instance.get('tier')
    assert instance.get('answer_range_refused') and 'ANSWER-RANGE' in instance['f64_kinds'], instance
    assert _monitor._step_as_rule(step_lhs, step_rhs) == ('exp * -0.1 _0'.split(), 'inv pow exp _0 0.1'.split())
    assert _monitor._rule_held(step_lhs, step_rhs, 'strict') is None
    verdict, detail = judge_pair(src, answer, mode='strict', engine=eng)
    assert verdict == 'VIOLATION' and 'the step' in detail, detail


def test_the_monitor_refuses_a_pole_moved_across_a_domain_edge(legacy_engine) -> None:
    # A pole moved across a domain edge by the engine's algebra, refused by the input's limit. The
    # input divides by `rootn(D, 2)`; at v1 = 5.40471312213105 the reals give D = -2.3e-16, so the
    # divisor has no real value, float64 rounds D to 0 and the input is -inf. The answer expands D,
    # which float64 evaluates there to 2.66e-15, and is finite. This is no rounding pole of an
    # arithmetic step (a divisor float64 rounds to 0 where the reals give it a nonzero value), and
    # where the reals give the input no value its real limit decides: the input's limit is -inf,
    # one-signed, and the answer loses it. Both readings of the answer lose it
    x, answer = _legacy_answer(
        legacy_engine,
        '/ -0.2170766603098499 rootn - * -1.744205141580129 v1 * 1.6190714543502345 + 4.2023486319922805 * '
        '-1.105191636082968 + v1 pow atan + v1 pow v1 2 3 2',
        '/ -0.2170766603098499 pow - + * 0.0451790879884372 v1 * 1.7893842295685662 pow atan + v1 pow v1 2 3 '
        '6.80390271128646 1/2')
    verdict, detail = judge_pair(x, answer, mode='strict', engine=legacy_engine)
    assert verdict == 'VIOLATION' and 'an infinity the left side has at a pole of the reals' in detail, detail


@pytest.mark.xfail(strict=True, reason="an arithmetic step's range point, where strict promises nothing; "
                                       "the monitor reads it in 0.15.1")
def test_the_monitor_admits_an_arithmetic_steps_range_point(legacy_engine) -> None:
    # An arithmetic step may move where float64 leaves its range: this answer distributes
    # (1.997942621985803e-05*(x3 + 1325.97...))^4 to 1.593426542119883e-19*(x3 + 1325.97...)^4,
    # which leaves float64's range past |x3| ~ 1.3e77 where the input stays finite to ~6.5e81: a
    # range point of an arithmetic step, where strict promises nothing of float64's value. The 0.15
    # monitor does not tell an arithmetic step apart and refuses it (stricter than the semantics);
    # this flips when the judge reads the arithmetic step (coming soon)
    x, answer = _legacy_answer(
        legacy_engine,
        '* pow * 1.997942621985803e-05 - v3 -1325.9736634037247 4 * + -124.60935842111694 abs + '
        '124.8139876254717 * -0.07875218061002014 - * -0.8202373048044367 v1 cos v1 - * v2 * v3 - - v1 '
        '-6015.702601322397 v2 + 24514626310.076347 v3',
        '* 1.593426542119883e-19 * pow + v3 1325.9736634037247 4 * - 124.60935842111694 abs + * '
        '0.06459547637103513 v1 + * 0.07875218061002014 cos v1 124.8139876254717 + * v3 - + pow v2 2 1 * '
        'v2 + v1 6015.702601322397 24514626310.076347')
    assert judge_pair(x, answer, mode='strict', engine=legacy_engine)[0] == 'OK'


def test_a_step_is_held_as_the_rule_it_instantiates() -> None:
    # The instance `inv exp A -> exp neg A`, A spelled with a divisor `2607837117150583000`, is
    # refused as an instance (float64's extension measure is undecided at the coincidence v1 = v2,
    # inside A, which both sides share), and holds as the rule it instantiates, `inv exp _0 -> exp
    # neg _0`: a slot ranges over every value, so a rule the judge holds holds at every instance.
    # Only subterms with a variable that both sides share become slots; a number stays as written.
    # Where the rule is not held, the instance's verdict stands.
    from simplipy.verify import _contract, _monitor
    a = '* 2.039584698817369 abs / - ?1 / * ?2 inv pow ?1 10 2607837117150583000 ?2'.split()
    step = (['inv', 'exp'] + a, ['exp', 'neg'] + a)
    instance = judge_rule(*step)
    assert _contract.judged_reading(instance, 'strict') is not True, instance.get('tier')
    assert _monitor._step_as_rule(*step) == (['inv', 'exp', '_0'], ['exp', 'neg', '_0'])
    ruled = _monitor._rule_held(*step, 'strict')
    assert ruled is not None and ruled['tier'] == 'core', ruled
    assert _monitor._step_as_rule('pow * 2 ?0 3'.split(), '* 8 pow ?0 3'.split()) == \
        ('pow * 2 _0 3'.split(), '* 8 pow _0 3'.split())
    assert _monitor._step_as_rule('sin 2'.split(), 'cos 2'.split()) is None
    # a rule the judge does not hold adds no hold: `sqrt((x0 + 1)^2) -> x0 + 1` is
    # `rootn(_0^2, 2) -> _0`, false for _0 < 0
    assert _monitor._rule_held('rootn pow + ?0 1 2 2'.split(), '+ ?0 1'.split(), 'strict') is None


def test_the_monitor_passes_exact_algebra_float64_rounds_apart() -> None:
    # Strict promises no 8 units in the last place for a whole answer, only the engine's algebra
    # exact in the reals; a zero's sign is float64's own event and is held where an operation
    # reads it
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    eng = SimpliPyEngine(operators=ops, rules=[])
    for src in ('/ x0 / x0 - pow x0 2 x0', 'tan + x0 np.pi'):
        out = eng.simplify(src.split())
        assert judge_pair(src.split(), out, engine=eng)[0] == 'OK', (src, out)
    # +inf against -inf at x0 = +-0 alone (x0^4 underflows around it, where the true value stands):
    # strict does not promise an infinity's sign at an isolated pole
    src = 'inv + 0 neg pow x0 4'.split()
    assert eng.simplify(src) == ['neg', 'inv', 'pow', 'x0', '4']
    assert judge_pair(src, eng.simplify(src), engine=eng) == ('OK', 'CERTIFIED (core)')


def test_the_monitor_reads_a_step_in_its_context_only_for_a_zeros_sign() -> None:
    # each step is held at its own points; around the part of the input the answer changed, a
    # change of kind is float64's rounding of the step's input magnified by an operation there,
    # unless a value turns on a zero's sign
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    eng = SimpliPyEngine(operators=ops, rules=[(('log', 'exp', '?0'), ('?0',))])
    # float64's 1/log(exp(x0)) is +inf against 1/x0 at x0 = 1e-17, and log(log(exp(x0))) -inf
    # against log(x0)
    for src, out in (('inv log exp x0', ['inv', 'x0']), ('log log exp x0', ['log', 'x0'])):
        assert eng.simplify(src.split()) == out, src
        verdict, detail = judge_pair(src.split(), out, engine=eng)
        assert verdict == 'OK' and 'the changed part log exp ?0 -> ?0' in detail, detail
    bare = SimpliPyEngine(operators=ops, rules=[])
    # the engine keeps 1/(0*x0)'s infinity, signed as x0 is
    assert bare.simplify('/ 1 * 0 x0'.split()) == ['/', 'float("inf")', 'x0']
    assert judge_pair('/ 1 * 0 x0'.split(), ['/', 'float("inf")', 'x0'], engine=bare)[0] == 'OK'
    assert judge_pair('asin - + x0 1 x0'.split(), ['asin', '1'], engine=bare)[0] == 'OK'
    # a zero's sign under an operation that reads it: -inf against +inf for x0 < 0
    verdict, detail = judge_pair('inv + 0 * 0 x0'.split(), 'inv * 0 x0'.split(), engine=bare)
    assert verdict == 'VIOLATION' and "zero's sign" in detail, detail
    # the changed part is held at its own points: atanh(tanh(x0)) is +inf against x0 past 19.06
    verdict, detail = judge_pair('inv inv atanh tanh x0'.split(), 'inv inv x0'.split(),
                                 engine=bare)
    assert verdict == 'VIOLATION' and 'the changed part atanh tanh ?0 -> ?0' in detail, detail


def test_the_monitor_reads_the_smallest_changed_part_that_holds_as_a_step() -> None:
    # the step `sin(np.pi - x0) -> sin(x0)` gives 0 against 1.2e-16 at x0 = np.pi, both finite;
    # under `1/` that is +inf against 8.2e15, float64's rounding of the step's input magnified
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    bare = SimpliPyEngine(operators=ops, rules=[])
    for src, part in (('/ 1 sin - np.pi x0', 'sin - np.pi ?0 -> sin ?0'),
                      ('/ 1 sin - x0 np.pi', 'sin - ?0 np.pi -> neg sin ?0'),
                      ('/ 1 sin + x0 np.pi', 'sin + ?0 np.pi -> neg sin ?0')):
        out = bare.simplify(src.split())
        verdict, detail = judge_pair(src.split(), out, engine=bare)
        assert verdict == 'OK' and f'the changed part {part} holds' in detail, (src, out, detail)
        # the whole, read as a rule, holds too: at x0 = np.pi float64's left side is +inf, the
        # reals' 8.2e15 the answer's value
        assert judge_rule(src.split(), out)['tier'] == 'core', (src, out)
    # no part of a false answer holds
    verdict, _ = judge_pair('/ 1 sin - np.pi x0'.split(), 'inv sin + x0 1'.split(), engine=bare)
    assert verdict == 'VIOLATION'


def test_the_monitor_reads_a_products_changed_factors_as_a_step() -> None:
    # x/(a*x^2 + b*x) -> 1/(a*x + b): float64's divisor of the answer is 0 at x = -0.48357881371968436,
    # where the input's is not (+inf against 8.7e15). The changed factors, (a*x^2 + b*x)/x -> a*x + b,
    # hold as a step (0 against a rounding there), and the reciprocal around them magnifies it
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    bare = SimpliPyEngine(operators=ops, rules=[])
    src = '/ x0 + * 1.84813996308601 pow x0 2 * 0.893721330937074 x0'.split()
    out = 'inv + * 1.84813996308601 x0 0.893721330937074'.split()
    assert judge_rule(src, out)['tier'] == 'permissive'
    verdict, detail = judge_pair(src, out, engine=bare)
    part = '/ + * 1.84813996308601 pow ?0 2 * 0.893721330937074 ?0 ?0 -> + * 1.84813996308601 ?0 0.893721330937074'
    assert verdict == 'OK' and f'the changed part {part} holds' in detail, detail
    # a factor's sign read out: -1/(x1*S) -> inv(T)/x1 changes S to -T
    verdict, detail = judge_pair('/ -1 * x1 + log / 1 x1 / + neg x2 / 1 x1 x2'.split(),
                                 '/ inv - + log x1 1 inv * x1 x2 x1'.split(), engine=bare)
    assert verdict == 'OK', detail
    # no changed factor of a false answer holds
    verdict, _ = judge_pair(src, 'inv + * 1.84813996308601 x0 0.9'.split(), engine=bare)
    assert verdict == 'VIOLATION'


def test_the_monitor_reads_a_sums_changed_term() -> None:
    # (x1 - 1/sin(pi - x0)) + x2 -> (x2 + x1) - 1/sin(x0): the terms the two sides share, in another
    # order, leave one changed term, read as a part with its own parts
    from simplipy.verify import _monitor
    parts = _monitor._changed_parts('+ - ?1 inv sin - np.pi ?0 ?2'.split(),
                                    '- + ?2 ?1 inv sin ?0'.split())
    assert ('inv sin - np.pi ?0'.split(), 'inv sin ?0'.split()) in parts, parts
    assert ('- np.pi ?0'.split(), ['?0']) in parts, parts
    # several terms changed are paired one to one, a pair's signs read on the pair
    pairings = _monitor._factor_pairings('+ sin - np.pi ?0 cos + ?1 np.pi'.split(),
                                         '- sin ?0 cos ?1'.split())
    assert [('sin - np.pi ?0'.split(), 'sin ?0'.split()),
            ('cos + ?1 np.pi'.split(), 'neg cos ?1'.split())] in pairings, pairings


def test_the_monitor_pairs_changed_factors_one_to_one() -> None:
    # sin(x1)/sin(x0) -> -sin(x1 - pi)/-sin(x0 - pi): float64's sin(x0 - pi) is 0 at x0 = np.pi,
    # where sin(x0) is 1.2e-16 (-inf against 8.2e15 under the reciprocal). Both factors changed;
    # read as one part they take in the reciprocal, paired one to one each holds as a step
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    bare = SimpliPyEngine(operators=ops, rules=[])
    src = '* inv sin x0 sin x1'.split()
    out = '* inv neg sin - x0 np.pi neg sin - x1 np.pi'.split()
    assert judge_rule(src, out)['tier'] == 'permissive'
    verdict, detail = judge_pair(src, out, engine=bare)
    assert verdict == 'OK' and 'the changed factors sin ?0 -> neg sin - ?0 np.pi; ' \
        'sin ?1 -> neg sin - ?1 np.pi holds' in detail, detail
    # a factor of a false answer
    verdict, _ = judge_pair(src, '* inv neg sin - x0 np.pi neg sin - x1 3'.split(), engine=bare)
    assert verdict == 'VIOLATION'


def test_the_judge_names_the_strict_mode_and_reads_its_old_names_with_a_warning() -> None:
    import warnings
    import yaml
    from simplipy.verify import _contract
    assert _contract.MODES == ('strict', 'permissive') and v.TIERS['core'] == ('strict', 'permissive')
    d = judge_rule('* 0 asin ?0'.split(), '* 0 acos ?0'.split())
    assert set(d['basis']) == {'strict', 'permissive'} and d['basis']['strict'] == 'refused', d
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert _contract.judge_mode('Strict') == 'strict'
        assert _contract.judge_mode('permissive') == 'permissive'
        assert v.MODE_TIERS['strict'] == frozenset({'core', 'strict'}) and d['basis'].get('permissive')
    # the strict mode's pre-0.15 names: the same entries, with a DeprecationWarning until 0.16
    for old in ('f64', 'default', 'F64'):
        with pytest.warns(DeprecationWarning, match="the mode is named 'strict'"):
            assert v.MODE_TIERS[old] == v.MODE_TIERS['strict']
        with pytest.warns(DeprecationWarning, match="the mode is named 'strict'"):
            assert d['basis'][old] == d['basis']['strict'] == d['basis'].get(old)
        with pytest.warns(DeprecationWarning, match="the mode is named 'strict'"):
            assert _contract.judged_reading(d, old) is _contract.judged_reading(d, 'strict')
    with pytest.raises(ValueError):
        _contract.judge_mode('real')
    # the monitor's strict branches read a zero's sign under every spelling of the mode
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    bare = SimpliPyEngine(operators=ops, rules=[])
    pair = ('atan2 * 0 x0 -1'.split(), ['np.pi'])
    assert judge_pair(*pair, engine=bare)[0] == 'VIOLATION'
    assert judge_pair(*pair, mode='strict', engine=bare)[0] == 'VIOLATION'
    with pytest.warns(DeprecationWarning):
        assert judge_pair(*pair, mode='f64', engine=bare)[0] == 'VIOLATION'
    assert judge_pair(*pair, mode='permissive', engine=bare)[0] == 'OK'


def test_the_monitor_refuses_a_whole_answer_that_turns_on_a_zeros_sign() -> None:
    # true in the reals and float64's kinds kept (-pi against pi), but -pi for every x0 < 0, where
    # `0*x0` is -0 and atan2 reads it
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    bare = SimpliPyEngine(operators=ops, rules=[])
    verdict, detail = judge_pair('atan2 * 0 x0 -1'.split(), ['np.pi'], engine=bare)
    assert verdict == 'VIOLATION' and "turns on a zero's sign" in detail, detail
    # and under a reader: 1/(-0) against 1/(+0) for x0 < 0
    verdict, _ = judge_pair('inv * 0 asin x0'.split(), 'inv * 0 acos x0'.split(), engine=bare)
    assert verdict == 'VIOLATION'


def test_around_a_held_step_the_monitor_keeps_poles_and_a_regions_zero_sign() -> None:
    # sin(x0) -> sin(x0 + 2*pi) holds as a step (0 against -2.4e-16 at x0 = 0); around it the answer
    # gains the reals' infinity at x0 = 0 in one direction, and loses it in the other, where the
    # left side's pole is one-signed and keeps its infinity
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    bare = SimpliPyEngine(operators=ops, rules=[])
    gains = judge_pair('inv pow sin + x0 * 2 np.pi 2'.split(), 'inv pow sin x0 2'.split(), engine=bare)
    assert gains[0] == 'OK', gains
    verdict, detail = judge_pair('inv pow sin x0 2'.split(), 'inv pow sin + x0 * 2 np.pi 2'.split(),
                                 engine=bare)
    assert verdict == 'VIOLATION' and 'pole of the reals' in detail, detail
    # tanh(x0) - 1 is +0 for every x0 past 19.06 and -(1 - tanh(x0)) is -0: a part is no root, and
    # under 1/ the two infinities part on a region
    verdict, detail = judge_pair('inv - tanh x0 1'.split(), 'neg inv - 1 tanh x0'.split(), engine=bare)
    assert verdict == 'VIOLATION', detail


def test_the_monitor_reads_no_zeros_sign_at_the_root_or_at_isolated_points() -> None:
    # (x1*log(x3)/sin(x2) - x1)*sin(x2) -> x1*(log(x3) - sin(x2)): the two zeros differ where
    # float64's log(x3) and sin(x2) are equal (+0 against -0 at (-1, 1.5707963267948966, e)), at the
    # answer's root, which no operation reads; the f64 lane names the kind, and it is no refusal
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    bare = SimpliPyEngine(operators=ops, rules=[])
    src = '* - / * x1 log x3 sin x2 x1 sin x2'.split()
    out = '* x1 - log x3 sin x2'.split()
    assert 'ZERO-SIGN' in judge_rule(src, out)['f64_kinds']
    verdict, detail = judge_pair(src, out, engine=bare)
    assert verdict == 'OK', detail
    # a rule stays held to the region's zero sign: it may be applied under a reader
    for lhs, rhs in (('* 0 asin x0', '* 0 acos x0'), ('ceil mod x0 -1', '0'),
                     ('atan2 * 0 x0 -1', 'np.pi')):
        assert judge_rule(lhs.split(), rhs.split())['tier'] != 'core', (lhs, rhs)


def test_the_monitor_does_not_hold_an_infinitys_sign_at_an_isolated_pole() -> None:
    import yaml
    ops = yaml.safe_load(open(os.path.join(REPO, 'tests', 'fixtures', 'vocab32',
                                           'config.yaml')))['operators']
    bare = SimpliPyEngine(operators=ops, rules=[])
    # +inf against -inf at x0 = -3 alone
    src = '/ 1 - neg x0 3'.split()
    assert bare.simplify(src) == ['neg', 'inv', '+', 'x0', '3']
    assert judge_pair(src, bare.simplify(src), engine=bare) == ('OK', 'CERTIFIED (core)')
    # +inf against -inf for every x0 > 0: an infinity's sign on a region
    assert judge_pair('/ 1 * 0 x0'.split(), '/ float("-inf") x0'.split(),
                      engine=bare)[0] == 'VIOLATION'


# ------------------------------------------------------------------------------------------
# The tier registry is one table: the modes' licences are read off it (the guide renders it:
# test_doc_examples.py).
# ------------------------------------------------------------------------------------------
def test_the_tiers_are_one_registry() -> None:
    assert v.MODE_TIERS == {mode: frozenset(tier for tier, modes in v.TIERS.items() if mode in modes)
                            for mode in ('strict', 'permissive')}
    assert v.TIERS['core'] == ('strict', 'permissive')


class TestTheJudgeKeepsItsStateToItself:
    """Precision and scratch state are local to each judgment: concurrent calls give the serial
    verdicts, and the caller's `mpmath.mp` is untouched."""

    RULES = [('/ ?0 ?0', '1'), ('rootn pow ?0 2 2', '?0'), ('rootn pow ?0 2 2', 'abs ?0'),
             ('atanh tanh ?0', '?0'), ('exp log ?0', '?0'), ('+ ?0 pow sin ?0 float("inf")', '?0'),
             ('* <constant> + ?0 <constant>', '+ * <constant> ?0 <constant>'),
             ('ceil inv cosh ?0', '1'), ('- tanh ?0 tanh ?0', '0'), ('asin sin ?0', '?0'),
             ('pow exp <constant> ?0', 'exp * <constant> ?0'), ('abs neg ?0', 'abs ?0')]

    @staticmethod
    def reading(r: dict) -> tuple:
        return r['verdict'], r.get('tier'), json.dumps(r.get('basis'), sort_keys=True)

    def test_the_callers_precision_is_untouched(self) -> None:
        import mpmath
        old = mpmath.mp.dps
        try:
            mpmath.mp.dps = 7
            judged = judge_rule('atanh tanh ?0'.split(), '?0'.split())
            assert mpmath.mp.dps == 7
        finally:
            mpmath.mp.dps = old
        assert self.reading(judged) == self.reading(judge_rule('atanh tanh ?0'.split(),
                                                               '?0'.split()))

    def test_concurrent_calls_give_the_serial_verdicts(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        serial = {rule: self.reading(judge_rule(rule[0].split(), rule[1].split()))
                  for rule in self.RULES}
        work = [self.RULES[k % len(self.RULES)] for k in range(96)]
        with ThreadPoolExecutor(max_workers=96) as pool:
            got = list(pool.map(lambda rule: self.reading(judge_rule(rule[0].split(),
                                                                     rule[1].split())), work))
        assert got == [serial[rule] for rule in work]


class TestTheCallersTimerIsKept:
    """The ruleset check and the monitor install their per-rule timeout for their own duration
    and re-arm a timer the caller has pending, less the time they took."""

    def test_the_ruleset_check_keeps_a_pending_timer(self) -> None:
        import signal
        import time
        fired = []
        previous = signal.signal(signal.SIGALRM, lambda *_: fired.append(True))
        try:
            signal.setitimer(signal.ITIMER_REAL, 100.0)
            start = time.monotonic()
            v.verify_ruleset([[['/', '?0', '?0'], ['1']]], judge_timeout_s=30)
            took = time.monotonic() - start
            left, _ = signal.getitimer(signal.ITIMER_REAL)
            assert 0 < left <= 100.0 - took + 0.05, (left, took)
            assert left >= 100.0 - took - 1.0, (left, took)
            assert signal.getsignal(signal.SIGALRM) is not signal.SIG_DFL and not fired
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def test_the_monitor_attributes_to_the_baseline_engines_own_answer() -> None:
    """A poisoned rule rewrites past an answer the rules-empty engine gives itself: the
    baseline's answer is judged with the baseline's own steps, and the violation is the rule
    set's, not the native algebra's."""
    from simplipy.verify import _monitor
    poison = [(['*', '?0', '+', '?1', '?2'], ['+', '?1', '?2'])]
    expr = ['*', 'x0', '+', 'x1', '+', 'x2', '0']
    baseline = _monitor.build_engine([], ACJ_CONFIG)
    assert baseline.simplify(list(expr)) not in (list(expr),), 'the baseline must rewrite it'
    # a rewrite over three variables is judged with its coincidences, about 9 s, beside the
    # sweep's 10 s default: the attribution is the subject here, not the timeout
    viol, native, _, changed = _monitor.sweep(poison, [expr], np.random.default_rng(0),
                                              baseline, ACJ_CONFIG, judge_timeout_s=120)
    assert changed == 1 and len(viol) == 1 and not native, (viol, native)


def test_the_ruleset_check_reads_the_artifacts_own_operators(tmp_path) -> None:
    """A rule file whose provenance sidecar records its operators is read with an engine over
    those operators: a rule spelled with one the artifact does not have is refused by the
    load's well-formedness, as the load of that artifact would refuse it."""
    rule = [['floor', 'floor', '_0'], ['floor', '_0']]
    path = tmp_path / 'rules.json'
    path.write_text(json.dumps([rule]))
    sidecar = tmp_path / 'rules.json.provenance.json'
    from simplipy.verify._contract import ARITY
    everything = sorted(ARITY)
    sidecar.write_text(json.dumps({'mode': 'strict', 'operators': everything}))
    assert v.verify_ruleset(str(path), mode='strict')['is_clean']
    sidecar.write_text(json.dumps({'mode': 'strict',
                                   'operators': [n for n in everything if n != 'floor']}))
    report = v.verify_ruleset(str(path), mode='strict')
    assert not report['is_clean'], report
    assert report['offenders'][0]['refused_by'] == ['well_formed'], report['offenders']
