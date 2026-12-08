"""Exact numbers beyond 128 bits.

A literal is an exact rational whose numerator and denominator have at most 1,100 bits each;
before, a number left the exact form at 128 bits and stayed an opaque symbol. Every mode holds
a number only when its numerator and denominator are both at most 2^1022, so the number and its
reciprocal are normal float64s; other literals stay leaves as written. An integer beyond 2^53
has unknown parity, and a literal the evaluator reads as inf (or as 0) is neither certainly
finite nor certainly nonzero. A bag of literals folds until no two of its members fold, which
re-reads to itself in any order.
"""
from fractions import Fraction

import numpy as np
import pytest

from simplipy import SimpliPyEngine
from conftest import acj_config_path
from conftest import legacy_from_config  # noqa: E402

A, B = 7 ** 190, 3 ** 280      # A/B is admissible, (A/B)^2 has a numerator beyond DBL_MAX
MODES = ('strict', 'permissive')


@pytest.fixture(scope='module')
def engine() -> SimpliPyEngine:
    return legacy_from_config(acj_config_path())


def simplify(engine: SimpliPyEngine, prefix: str, mode: str) -> list[str]:
    return list(engine.simplify(prefix.split(), mode=mode))


def constant(engine: SimpliPyEngine, tokens: list[str]) -> float:
    """The compiled value of a variable-free expression."""
    return float(np.asarray(engine.as_callable(tokens, ['x0'])(np.array([1.0]))).ravel()[0])


def numbers(tokens: list[str]) -> list[Fraction]:
    """The exact values of the numeric tokens, sorted."""
    out = []
    for t in tokens:
        try:
            out.append(Fraction(t))
        except ValueError:
            pass
    return sorted(out)


class TestPlanConsequences:
    @pytest.mark.parametrize('mode', MODES)
    def test_a_small_literal_times_a_tiny_one_folds(self, engine: SimpliPyEngine, mode: str) -> None:
        out = simplify(engine, '* x1 * 1e-40 3', mode)
        assert len(out) == 3 and 'x1' in out
        assert numbers(out) == [Fraction(3, 10 ** 40)]

    @pytest.mark.parametrize('mode', MODES)
    def test_two_spellings_of_one_coefficient_cancel(self, engine: SimpliPyEngine, mode: str) -> None:
        assert simplify(engine, '- * 3e-40 x1 * x1 * 1e-40 3', mode) == ['0']

    # f64 alone: permissive writes a literal as its float (its own simplification)
    @pytest.mark.parametrize('mode', ('strict',))
    def test_the_larmor_denominator_is_one_number(self, engine: SimpliPyEngine, mode: str) -> None:
        # the denominator is one number, its exact value; as a coefficient its reciprocal is
        # written as its double, float64's value of it, which is cheaper than the exact fraction
        out = simplify(
            engine, '/ * pow x1 2 pow x2 2 * 6 * 3.1415926535897 * 8.854e-12 pow 2.99792458e8 3', mode)
        exact = 6 * Fraction('3.1415926535897') * Fraction('8.854e-12') * Fraction('2.99792458e8') ** 3
        assert numbers(out) == [Fraction(repr(float(1 / exact))), Fraction(2), Fraction(2)]

    def test_a_sum_beyond_float64_is_a_range_event(self, engine: SimpliPyEngine) -> None:
        # 1e308 + 1e308 is past the doubles' range: float64's value is +inf, which strict writes
        # (the range standard accepts it beside the true value, and it is cheaper), and x1 + inf
        # is inf (as in main). Permissive has no float for 2e308 and collects it like a symbol.
        assert simplify(engine, '+ x1 + 1e308 1e308', 'strict') == ['float("inf")']
        assert simplify(engine, '+ x1 + 1e308 1e308', 'permissive') == ['+', '*', '2', '1e308', 'x1']

    @pytest.mark.parametrize('mode', MODES)
    def test_a_product_beyond_the_cap_keeps_its_members(self, engine: SimpliPyEngine, mode: str) -> None:
        assert numbers(simplify(engine, '* x1 * 1e200 1e200', mode)) == [10 ** 200, 10 ** 200]


class TestAdmissibleInF64Mode:
    @pytest.mark.parametrize('mode', MODES)
    def test_a_literal_beyond_the_cap_stays_as_written(self, engine: SimpliPyEngine, mode: str) -> None:
        assert simplify(engine, '* x1 1e400', mode) == ['*', '1e400', 'x1']

    def test_a_subnormal_stays_as_written(self, engine: SimpliPyEngine) -> None:
        # a subnormal is no number of the f64 domain: it is printed as written and not folded
        assert simplify(engine, '* x1 5e-324', 'strict') == ['*', '5e-324', 'x1']
        assert simplify(engine, '* x1 * 2 5e-324', 'strict') == ['*', '2', '*', '5e-324', 'x1']

    def test_a_numerator_beyond_dbl_max_does_not_fold_in_f64_mode(self, engine: SimpliPyEngine) -> None:
        prefix = f'* x1 * / {A} {B} / {A} {B}'
        assert simplify(engine, prefix, 'strict') == ['*', f'{A}/{B}', '*', f'{A}/{B}', 'x1']


class TestF64SeesWhatTheEvaluatorSees:
    def test_a_literal_read_as_inf_is_a_range_event(self, engine: SimpliPyEngine) -> None:
        # float64 reads 1e400 as inf, so its 0*1e400 is NaN; the literal is past the doubles'
        # range, where the range standard accepts its true value too, and 0*10^400 is 0
        assert simplify(engine, '* 0 1e400', 'strict') == ['0']
        assert np.isnan(constant(engine, ['*', '0', '1e400']))
        # the reals' value of exp(10^400) is past what the table reads, so only float64's value
        # of the difference, inf - inf, is certain: NaN
        assert simplify(engine, '- exp 1e400 exp 1e400', 'strict') == ['float("nan")']

    def test_parity_beyond_2_53_is_unknown(self, engine: SimpliPyEngine) -> None:
        odd = 'pow -1 9007199254740993'
        # no parity fold in f64; the walk folds the ground node to the evaluator's float
        assert simplify(engine, odd, 'strict') == ['1']
        # the evaluator reads the exponent as the even float 2^53
        assert constant(engine, odd.split()) == 1.0
        for mode in MODES:
            assert simplify(engine, 'pow -1 9007199254740992', mode) == ['1']


class TestCap:
    # f64 alone: permissive writes a literal as its float (its own simplification)
    @pytest.mark.parametrize('mode', ('strict',))
    def test_a_power_within_the_cap_folds(self, engine: SimpliPyEngine, mode: str) -> None:
        assert numbers(simplify(engine, '* pow 2 1000 x1', mode)) == [2 ** 1000]

    def test_a_power_beyond_the_doubles_is_a_range_event(self, engine: SimpliPyEngine) -> None:
        # 2^1100 is past the doubles' range: strict writes float64's +inf, the cheaper of the two
        # values the range standard accepts; permissive has no float for it and keeps the power
        assert simplify(engine, '* pow 2 1100 x1', 'strict') == ['*', 'float("inf")', 'x1']
        assert simplify(engine, '* pow 2 1100 x1', 'permissive') == ['*', 'pow', '2', '1100', 'x1']

    @pytest.mark.parametrize('mode', MODES)
    def test_a_power_past_2_1022_stays_a_power(self, engine: SimpliPyEngine, mode: str) -> None:
        # no mode holds a number past 2^1022, so a power of two numbers whose value lies there
        # stays a power, and is its own answer
        answer = simplify(engine, '* pow 2 1023 x1', mode)
        assert answer == ['*', 'pow', '2', '1023', 'x1']
        assert simplify(engine, ' '.join(answer), mode) == answer

    @pytest.mark.parametrize('mode', MODES)
    def test_the_smallest_subnormal_stays_a_power(self, engine: SimpliPyEngine, mode: str) -> None:
        # `2^-1074`, float64's smallest subnormal, has a denominator past 2^1022: it stays a power
        # in both forms, its own answer, which float64 reads as 5e-324 (as one fraction, its
        # infix print `1/2024...` read 1 over a denominator float64 rounds to inf: 0)
        assert simplify(engine, 'pow 2 -1074', mode) == ['pow', '1/2', '1074']
        answer = engine.simplify('2^(-1074)*x0', mode=mode)
        assert answer == '(1/2)^1074*x0'
        assert engine.simplify(answer, mode=mode) == answer
        assert np.asarray(engine.as_callable(answer, ['x0'])(np.array([1.0]))).ravel()[0] == 5e-324

    def test_permissive_keeps_a_power_past_2_1022_that_float64_overflows(self, engine: SimpliPyEngine) -> None:
        # 3^650 is past 2^1022 and below the cap: permissive keeps the power, as it keeps 2^1100
        assert simplify(engine, '* pow 3 650 x1', 'permissive') == ['*', 'pow', '3', '650', 'x1']


IDEMPOTENCE_ROWS = [
    # three rows (0.14.7 too): the first pass kept pieces the second merged
    '/ 10 / / 250000000 1571 / * 3.141592653589793 3.141592653589793 x3',
    '/ 12.5 / / 808000000 1571 / * 3.141592653589793 3.141592653589793 x2',
    '/ / 12625000 11 / 299792458 / * 3.141592653589793 3.141592653589793 x1',
    # a row of nested quotients, and a bag whose prefix folds where the whole bag does not
    f'* x1 * / {A} {B} / {A} {B}',
    '* x1 * * 1e300 1e10 1e-100',
    '* * 1e200 1e100 * 1e100 x1',
    '* 1e200 * 1e100 * 1e100 x1',
]


class TestFixedPoint:
    @pytest.mark.parametrize('mode', MODES)
    @pytest.mark.parametrize('prefix', IDEMPOTENCE_ROWS)
    def test_simplify_is_idempotent(self, engine: SimpliPyEngine, prefix: str, mode: str) -> None:
        once = simplify(engine, prefix, mode)
        assert list(engine.simplify(once, mode=mode)) == once

    @pytest.mark.parametrize('prefix', IDEMPOTENCE_ROWS[:3])
    def test_the_three_quotient_rows_keep_their_values(self, engine: SimpliPyEngine, prefix: str) -> None:
        names = [t for t in prefix.split() if t.startswith('x')]
        x = np.linspace(0.5, 2.0, 9)
        before = engine.as_callable(prefix.split(), names)(x)
        after = engine.as_callable(simplify(engine, prefix, 'strict'), names)(x)
        np.testing.assert_allclose(after, before, rtol=4e-16)

    @pytest.mark.parametrize('mode', MODES)
    def test_a_bag_folds_as_far_as_it_can(self, engine: SimpliPyEngine, mode: str) -> None:
        # sorted ascending, 1e-100 * 1e10 * 1e300 folds in every prefix
        assert numbers(simplify(engine, '* x1 * * 1e300 1e10 1e-100', mode)) == [10 ** 210]

    @pytest.mark.parametrize('mode', MODES)
    def test_the_grouping_does_not_decide_a_refused_bag(self, engine: SimpliPyEngine, mode: str) -> None:
        # A product is parsed as one bag of all its members, so at a refusal every grouping
        # partitions the same multiset of coefficients.
        for prefix in ('* * 1e200 1e100 * 1e100 x1', '* 1e200 * 1e100 * 1e100 x1', '* * * 1e200 1e100 1e100 x1'):
            assert numbers(simplify(engine, prefix, mode)) == [10 ** 200, 10 ** 200]

    def test_a_tagged_fraction_in_a_refused_bag_is_one_member(self, engine: SimpliPyEngine) -> None:
        # `<mul> p <div> q </mul>` spells one number, as `/ p q` does: an answer whose refused
        # bag holds a fraction (`2.7e34/9e28 * (2e300 - 5)/2 * x1^2`) reads back as itself
        src = ('<mul> <add> <mul> x1 <add> <mul> 2.5 x1 </mul> 7.8073246475749528e-4 </add> </mul> <sub> <mul> 1e300 '
               'pow x1 2 </mul> </add> <add> <mul> <add> x2 5.5037064977545249e2 </add> <add> x2 <sub> '
               '5.5037064977545249e2 </add> </mul> <mul> <add> x1 1/3 </add> <add> x1 <sub> 1/3 </add> </mul> <sub> '
               'pow x2 2 pow x1 2 </add> </mul>')
        answer = list(engine.simplify(src.split()))
        assert list(engine.simplify(answer)) == answer


# 1e300*1e300 leaves the domain in every mode (10^600 is beyond 1,100 bits): the product keeps
# both members, and the term's coefficient is that partition, both members together.
MODES3 = ('strict', 'permissive')
REFUSED_ROWS = [
    # each changed on a second call before (boundary-literal fuzz)
    '-1e300*1e300*x1 - 1e300*1e300*x2',
    'x1*(1e160*4.5e250*x1 + x3*x3*1e300*x1 + 1e160*x3*x1*4.5e250)',
    'x2*(x2*x2*1/3*1e200 - x1*1e300*x3 - 1e308*1e300*1e300*x3)',
    '1e160*1e170*x3*x1*x2 - x3*3.7*1e-200*x2 - x1*1e200*2*x1*1e-200 + x2*1e160',
    'x2*x2*1e154 + 1e300*x3*1e300*x2 - 1e160*1e200*1e308*x3 + 1e154*1e160*x3*x1*x1',
    '1e170*7*1e160*x3 - x2*0.5*1e154 + 2.5e307*1e160*x3*7 + 1e308*x1*x3*1/3',
]


def boundary_fuzz(n: int, seed: int) -> list[str]:
    """Sums of products of literals whose folds the cap or the f64 domain refuse."""
    import random
    rng = random.Random(seed)
    lits = ['1e300', '1e200', '1e154', '2.5e307', '1e-200', '7', '1/3', '3', '2', '0.5', '1e-300',
            '4.5e250', '1e170', '1e160', '3.7', '1e308', '1e-308']
    xs = ['x1', 'x2', 'x3']

    def term() -> str:
        fs = [rng.choice(lits) for _ in range(rng.randint(1, 3))] + [rng.choice(xs) for _ in range(rng.randint(1, 3))]
        rng.shuffle(fs)
        return '*'.join(fs)

    out = []
    for _ in range(n):
        s = term()
        for _ in range(rng.randint(1, 3)):
            s += rng.choice([' + ', ' - ']) + term()
        out.append(f'{rng.choice(xs)}*({s})' if rng.random() < 0.3 else s)
    return out


class TestRefusedCoefficient:
    @pytest.mark.parametrize('mode', MODES3)
    def test_like_terms_of_a_refused_coefficient_cancel(self, engine: SimpliPyEngine, mode: str) -> None:
        # the negated term kept its own key before (`-1*1e300*1e300*x1` beside `1e300*1e300*x1`)
        assert engine.simplify('1e300*1e300*x1 - 1e300*1e300*x1', mode=mode) == '0'
        assert engine.simplify('-1e300*1e300*x1 + 1e300*x1*1e300', mode=mode) == '0'

    @pytest.mark.parametrize('mode', MODES3)
    def test_refused_coefficients_add_over_their_shared_members(self, engine: SimpliPyEngine, mode: str) -> None:
        # {2e300, 1e300} - {1e300, 1e300} = 1e300 * (2e300 - 1e300)
        once = engine.simplify('2*1e300*1e300*x1 - 1e300*1e300*x1', mode=mode)
        assert once == engine.simplify('1e300*1e300*x1', mode=mode)

    @pytest.mark.parametrize('mode', MODES3)
    def test_the_grouping_does_not_decide_the_terms(self, engine: SimpliPyEngine, mode: str) -> None:
        # a refused partition scales into a sum like one literal, and a member it holds is not
        # content it shares with a one-member coefficient
        spellings = ('1e300*1e300*x1 + 1e300*1e300*x2 + x3', 'x3 + 1e300*1e300*x1 + 1e300*1e300*x2',
                     '1e300*1e300*(x1 + x2) + x3')
        assert len({engine.simplify(s, mode=mode) for s in spellings}) == 1
        spellings = ('x3 + 1e300*x2 + 1e300*1e300*x1', 'x3 + 1e300*(x2 + 1e300*x1)')
        assert len({engine.simplify(s, mode=mode) for s in spellings}) == 1

    @pytest.mark.parametrize('mode', MODES3)
    def test_a_negative_partition_writes_its_sign_on_a_literal(self, engine: SimpliPyEngine, mode: str) -> None:
        # on its smallest member, as a ground constant carries its sign (`-3e300*x1`), in every
        # dialect; it was a separate `-1` (`neg` in the explicit list, `-1` in the tagged one)
        assert engine.simplify('-1*1e300*1e300*x1', mode=mode) == '-1e300*1e300*x1'
        assert engine.simplify('-1e300*1e300*x1 - 1e300*1e300*x2', mode=mode) == '-1e300*1e300*(x1 + x2)'
        assert simplify(engine, '- 0 * 1e300 * 1e300 x1', mode) == ['*', '-1e300', '*', '1e300', 'x1']
        tagged = engine.to_tagged('- 0 * 1e300 * 1e300 x1'.split())
        assert list(engine.simplify(list(tagged), mode=mode)) == ['<mul>', '-1e300', '1e300', 'x1', '</mul>']

    @pytest.mark.parametrize('effort', [0, None])
    @pytest.mark.parametrize('mode', MODES3)
    @pytest.mark.parametrize('src', REFUSED_ROWS)
    def test_simplify_is_idempotent(self, engine: SimpliPyEngine, src: str, mode: str, effort: int | None) -> None:
        kw = {} if effort is None else {'effort': effort}
        once = engine.simplify(src, mode=mode, **kw)
        assert engine.simplify(once, mode=mode, **kw) == once

    @pytest.mark.parametrize('mode', MODES3)
    def test_the_boundary_fuzz_is_a_fixed_point(self, engine: SimpliPyEngine, mode: str) -> None:
        # 0.14.7 and 0.15 before the whole-partition coefficient: 0.2% to 0.5% of such inputs
        # changed on a second call
        moved = []
        for src in boundary_fuzz(1000, 7):
            once = engine.simplify(src, mode=mode, effort=0)
            if engine.simplify(once, mode=mode, effort=0) != once:
                moved.append(src)
        assert moved == []


class TestLeftovers:
    @pytest.mark.parametrize('mode', MODES)
    def test_leading_zeros_are_normalised(self, engine: SimpliPyEngine, mode: str) -> None:
        assert simplify(engine, '* 007 x1', mode) == ['*', '7', 'x1']

    @pytest.mark.parametrize('mode', MODES)
    def test_a_signed_zero_fraction_is_zero(self, engine: SimpliPyEngine, mode: str) -> None:
        assert simplify(engine, '/ -0 5', mode) == ['0']
        assert simplify(engine, '* x1 / -0 5', mode) == ['0']

    @pytest.mark.parametrize('mode', MODES)
    def test_association_invariance(self, engine: SimpliPyEngine, mode: str) -> None:
        assert simplify(engine, '* / / x0 7 3 21', mode) == simplify(engine, '/ / * x0 21 7 3', mode) == ['x0']


class TestPythonReaders:
    """The judge reads literals within the engine's limits."""

    def test_the_contract_reads_a_zero_padded_exponent(self) -> None:
        from simplipy.verify._contract import literal_value
        assert literal_value('1e' + '0' * 4400 + '1') == 10


class TestReviewFindings:
    """Review reproducers: each misbehaved before the fix."""

    def test_a_number_and_its_reciprocal_cancel_in_f64_mode(self, engine: SimpliPyEngine) -> None:
        assert simplify(engine, '/ 5e307 5e307', 'strict') == ['1']
        assert simplify(engine, '* x1 / 1e308 1e308', 'strict') == ['x1']
        for prefix in ('/ 0.5 * 5e307 x1', '/ 1/3 * 5e307 x1'):
            once = simplify(engine, prefix, 'strict')
            assert list(engine.simplify(once, mode='strict')) == once

    def test_exponent_pools_merge_in_one_pass(self, engine: SimpliPyEngine) -> None:
        prefix = '* * pow x1 1e-306 pow x1 1000 pow x1 1001'
        once = simplify(engine, prefix, 'strict')
        assert list(engine.simplify(once, mode='strict')) == once
        assert '2001' in once, once

    def test_a_leaf_past_the_doubles_is_the_rational_it_spells(self, engine: SimpliPyEngine) -> None:
        # A decimal is the rational it spells, so 10^400/10^400 is exactly 1. Float64 reads the
        # leaves as inf and 0 and the quotient as NaN, a range event, beside which the range
        # standard admits the true value; f64 writes the cheaper.
        for prefix in ('/ 1e400 1e400', '/ 1e-400 1e-400'):
            assert simplify(engine, prefix, 'strict') == ['1'], prefix
            assert np.isnan(constant(engine, prefix.split()))

    def test_exponents_do_not_merge_beyond_2_53(self, engine: SimpliPyEngine) -> None:
        prefix = '* pow x1 9007199254740992 x1'
        assert simplify(engine, prefix, 'strict') == ['*', 'x1', 'pow', 'x1', '9007199254740992']

    def test_a_big_fraction_coefficient_evaluates_without_overflow(self, engine: SimpliPyEngine) -> None:
        p, q = 7 ** 360, 3 ** 630      # about 1,011 and 999 bits; p/q is about 4.5e3
        out = simplify(engine, f'* x1 / {p} {q}', 'strict')
        value = engine.as_callable(out, ['x1'])(np.array([10.0]))[0]
        assert np.isfinite(value) and value == pytest.approx(10 * p / q, rel=1e-15)

    @pytest.mark.parametrize('prefix', [
        'pow rootn x1 9007199254740993 -1/2',
        'pow rootn x1 9007199254740993 -1/4',
        '* x2 pow rootn x1 9007199254740993 -1/2',
    ])
    def test_a_root_of_unknown_parity_settles_in_one_call(self, engine: SimpliPyEngine, prefix: str) -> None:
        for mode in MODES:
            once = simplify(engine, prefix, mode)
            assert list(engine.simplify(once, mode=mode)) == once, (mode, once)

    def test_a_bag_of_refused_literals_is_quadratic(self, engine: SimpliPyEngine) -> None:
        import time
        toks = ['x1']
        for k in range(256):
            toks = ['*', f'{k % 9 + 1}e2{k % 10}0'] + toks       # pairwise products beyond the cap
        t0 = time.perf_counter()
        for mode in MODES:
            simplify(engine, ' '.join(toks), mode)
        assert time.perf_counter() - t0 < 5.0                     # 29.7 s with the cubic partition
