"""The judge's decay test where both sides cancel: a side whose value falls away between two rungs as
residue does was residue at the coarse rung, as one that vanished there is, and the intermediates
set the scale. So a step is judged alike alone and inside an expression that cancels it:
`x0/|x1| -> x0*|1/x1|` holds, and so does `atan2(x0, |x1|) - atan(x0/|x1|)` rewritten by it, in
the reals and in permissive (strict refuses the context besides: an answer's own range event
excuses nothing). A fixed gap is still read: the value does not fall away there."""
import pytest

from simplipy.verify import verify_rule


@pytest.mark.parametrize('lhs, rhs, strict', [
    ('/ x0 abs x1', '* x0 abs inv x1', True),
    # strict refuses the context besides (an answer's own range event excuses nothing): at
    # x0 = 0, x1 = 5e-324, a probe of the f64 bar atan2 brings, 1/x1 overflows in the answer alone
    # and 0*inf is NaN against the true 0, while x0/|x1| is 0
    ('- atan2 x0 abs x1 atan / x0 abs x1', '- atan2 x0 abs x1 atan * x0 abs inv x1', False),
])
def test_a_step_holds_alone_and_in_a_cancelling_context(lhs, rhs, strict) -> None:
    r = verify_rule(lhs.split(), rhs.split())
    assert r['verdict'] == 'CERTIFIED' and r['permissive'] is True, r
    assert r['realised'] is strict and r['tier'] == ('core' if strict else 'permissive'), r
    assert r.get('answer_range_refused') is (None if strict else True), r


@pytest.mark.parametrize('lhs, rhs', [
    # a fixed gap of 3.5e-65 beside pi/2, under an intermediate of 2.85e64
    ('acos inv exp exp 5', 'div2 np.pi'),
    # 1.03e-4783, tiny and fixed
    ('pow np.e sinh -10', '0'),
])
def test_a_fixed_gap_stays_a_counterexample(lhs, rhs) -> None:
    assert verify_rule(lhs.split(), rhs.split())['verdict'] == 'KILL'


@pytest.mark.parametrize('lhs, rhs', [
    # log(erf(15.01)) is -5.34e-100: log of a value within 1e-99 of 1, read at the scale of its
    # argument; at dps 120 the two sides read alike, at dps 250 they part by residue
    ('log atanh tanh erf _0', 'log erf _0'),
    ('log - erfc _0 1', 'log erf neg _0'),
])
def test_a_rung_that_saw_no_separation_does_not_date_a_decay(lhs, rhs) -> None:
    """Where the coarse rung reads the two sides as one value, the decay is measured between the
    two finer rungs that both saw a separation: the residue falls there, and the rule holds in the
    reals and in permissive."""
    r = verify_rule(lhs.split(), rhs.split())
    assert r['verdict'] in ('CERTIFIED', 'TOLERATED', 'ENGINE-MISALIGN'), r
    assert r['permissive'] is True, r
