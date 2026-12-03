# mypy: ignore-errors
"""Rule-completeness gate: judge every shipped rule at ITS OWN trigger points.

Coverage is 100% of the rule set by construction (unlike a corpus sweep, no rule can
escape by never firing). Judgment = ``judge_rule`` (the canonical per-rule judge):
per-sort symbolic batteries, witness-fitted constants, generic-offset measure grids,
two-rung precision confirmation, deployed-consistency check.

Poison self-test (``selftest``): the gate must CATCH a planted clause-(a) poison, a
planted clause-(b) positive-measure poison, and a planted infinity poison, and must
NOT kill the planted phantom (the tolerated sign-flip rule). A gate that cannot catch
a poisoned rule set, or that convicts the sound, refuses to bless.
"""
import contextlib
import json
import signal
import time

from ._contract import judge_rule


class _JudgeTimeout(Exception):
    pass


def _alarm(_s, _f):
    raise _JudgeTimeout()


@contextlib.contextmanager
def caller_timer_kept(handler):
    """THE CALLER'S TIMER IS KEPT: `handler` answers SIGALRM for the scope's duration (main thread
    only), and on the way out the caller's handler is back and the caller's pending real-time
    timer is re-armed, less the time the scope took; one that fell due inside the scope fires at
    once. The scope's own alarms (`signal.alarm`) run in between."""
    pending, interval = signal.getitimer(signal.ITIMER_REAL)
    start = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, 0)
    previous = signal.signal(signal.SIGALRM, handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if pending > 0:
            left = pending - (time.monotonic() - start)
            signal.setitimer(signal.ITIMER_REAL, max(left, 1e-6), interval)


JUDGE_TIMEOUT_S = 30   # per-rule budget. A gate that can HANG is not a gate: mpmath has
                       # uninterruptible code paths that can wedge; the judge caps the
                       # KNOWN wedge classes and this alarm covers the unknown ones.
                       # Timeout -> JUDGE-TIMEOUT bucket, held out fail-closed, never
                       # silently skipped.

#: The buckets that are not sound to ship (`simplipy.verify.FATAL_BUCKETS`, which this module
#: cannot import: the package imports it).
_FATAL = ('KILL', 'ENGINE-MISALIGN', 'NO-WITNESS', 'UNRESOLVED-COVERAGE', 'UNDECIDED-MEASURE',
          'UNSUPPORTED-SHAPE', 'JUDGE-TIMEOUT')

POISONS = [
    ('rootn pow ?0 2 2'.split(), '?0'.split(), 'KILL',
     'clause (a): sqrt(x^2)->x changes real values on x<0'),
    ('pow pow rootn !0 2 5 4'.split(), 'pow !0 <constant>'.split(), 'KILL',
     'clause (b): even-root half-line domain extension'),
    ('rootn pow float("-inf") ?0 2'.split(), 'pow float("inf") ?0'.split(), 'KILL',
     'clause (b): pow(-inf, data) undefined a.e.'),
    ('pow rootn !0 2 2'.split(), '!0'.split(), 'KILL',
     'clause (b): even-root round-trip extends the x<0 half-line (rootn spelling)'),
    ('/ $0 $0'.split(), '0'.split(), 'KILL',
     'clause (a): x/x -> 0 is wrong on the whole nonzero line'),
]
PHANTOMS = [
    ('neg inv neg !0'.split(), 'inv !0'.split(), 'CERTIFIED',
     'both sides undefined at 0 (1/0, whose two sides disagree), equal elsewhere: must NOT be '
     'killed'),
    ('rootn exp ?0 (-1)'.split(), 'exp neg ?0'.split(), 'CERTIFIED',
     'sound rootn identity over data: must NOT be killed (a `_` slot is owed -inf, where '
     'the left side is 1/0)'),
    ('/ $0 $0'.split(), '1'.split(), 'CERTIFIED',
     '$-sort licence f/f -> 1: undefined only at the atoms the sort owes nothing (0, +-inf)'),
    ('/ ?0 ?0'.split(), '1'.split(), 'TOLERATED',
     'x/x -> 1: an extension at x = 0 only, a null set'),
]


def selftest():
    print('=== rule-complete gate poison self-test ===')
    ok = True
    for lhs, rhs, want, why in POISONS + PHANTOMS:
        r = judge_rule(lhs, rhs)
        got = r['verdict']
        good = (got == want)
        ok &= good
        print(f"  [{'ok ' if good else 'FAIL'}] {' '.join(lhs)} -> {' '.join(rhs)}: "
              f"{got} (want {want}) -- {why}")
        if not good:
            print(f'        {r}')
    print('GATE SELF-TEST', 'PASSED' if ok else 'FAILED')
    return ok


def sweep(rules, report_path=None, build_path=None, judge_timeout_s=JUDGE_TIMEOUT_S,
          announce_report=True):
    # Install the timeout handler for the duration of the sweep ONLY: the process may
    # have its own SIGALRM use (a host harness, another timeout wrapper), and clobbering
    # it without restore leaks our handler past this call; a timer the caller has pending is
    # re-armed on the way out, less the sweep's time (`caller_timer_kept`).
    # MAIN THREAD ONLY: `signal.signal` raises anywhere else, which made every
    # off-main-thread mine crash in its finalize gate.
    # Off the main thread the sweep runs with timeouts DISARMED, as with no timeout asked:
    # arming a real alarm off-main would deliver SIGALRM to an unhandled main thread and
    # kill the process. WITH NO TIMEOUT (`judge_timeout_s=0`, as a mine judges) the sweep
    # touches no alarm at all: it neither arms one nor replaces the handler nor cancels an
    # alarm the process has pending.
    if not judge_timeout_s:
        return _sweep_inner(rules, report_path, build_path, 0, announce_report)
    import threading
    on_main = threading.current_thread() is threading.main_thread()
    if not on_main:
        print('off-main-thread sweep: judge timeout protection unavailable '
              '(SIGALRM is main-thread-only)', flush=True)
        return _sweep_inner(rules, report_path, build_path, 0, announce_report)
    with caller_timer_kept(_alarm):
        return _sweep_inner(rules, report_path, build_path, judge_timeout_s,
                            announce_report)


def _sweep_inner(rules, report_path, build_path, judge_timeout_s, announce_report):
    buckets = {'CERTIFIED': [], 'TOLERATED': [], 'KILL': [],
               'ENGINE-MISALIGN': [], 'NO-WITNESS': [], 'UNRESOLVED-COVERAGE': [],
               'UNDECIDED-MEASURE': [], 'UNSUPPORTED-SHAPE': [], 'JUDGE-TIMEOUT': []}
    detail = []
    for idx, (lhs, rhs) in enumerate(rules):
        if judge_timeout_s:
            signal.alarm(judge_timeout_s)
        try:
            r = judge_rule(list(lhs), list(rhs))
        except _JudgeTimeout:
            r = {'verdict': 'JUDGE-TIMEOUT', 'detail': f'> {judge_timeout_s}s'}
        except Exception as ex:
            r = {'verdict': 'NO-WITNESS', 'detail': f'judge error {type(ex).__name__}: {ex}'}
        finally:
            if judge_timeout_s:
                signal.alarm(0)
        r['idx'] = idx
        r['lhs'] = ' '.join(lhs)
        r['rhs'] = ' '.join(rhs)
        buckets[r['verdict']].append(idx)
        detail.append(r)
        if idx % 200 == 0:
            print(f"[{idx}/{len(rules)}] " +
                  ' '.join(f'{k}={len(v)}' for k, v in buckets.items()), flush=True)
    # THE TIMEOUT MUST NOT DECIDE UNDER LOAD. JUDGE-TIMEOUT is
    # fatal downstream, and a 30 s wall-clock alarm is a fact about the BOX, not the
    # rule: an ordinary CERTIFIED row measured 33-36 s on an idle 12-core host, so a
    # 32-worker mine drops rules its own gate would pass -- a non-reproducible
    # artifact, which byte-identity cannot survive. Every timed-out rule is
    # therefore re-judged SERIALLY here, after the sweep, at 4x the budget -- the
    # retry environment is the quietest this process can offer, and the widened
    # budget is deterministic. A rule that times out twice stays JUDGE-TIMEOUT:
    # fail-closed, and recorded as retried.
    if judge_timeout_s and buckets['JUDGE-TIMEOUT']:
        retry = list(buckets['JUDGE-TIMEOUT'])
        buckets['JUDGE-TIMEOUT'] = []
        for idx in retry:
            lhs, rhs = rules[idx]
            signal.alarm(judge_timeout_s * 4)
            try:
                r = judge_rule(list(lhs), list(rhs))
            except _JudgeTimeout:
                r = {'verdict': 'JUDGE-TIMEOUT',
                     'detail': f'> {judge_timeout_s}s, retried > {judge_timeout_s * 4}s'}
            except Exception as ex:
                r = {'verdict': 'NO-WITNESS',
                     'detail': f'judge error {type(ex).__name__}: {ex}'}
            finally:
                signal.alarm(0)
            r['idx'] = idx
            r['lhs'] = ' '.join(lhs)
            r['rhs'] = ' '.join(rhs)
            r['retried'] = True
            buckets[r['verdict']].append(idx)
            detail[idx] = r
        print(f"retried {len(retry)} timed-out rule(s): "
              f"{len(retry) - len(buckets['JUDGE-TIMEOUT'])} resolved, "
              f"{len(buckets['JUDGE-TIMEOUT'])} still out", flush=True)
    print('\n================ GATE RESULT ================')
    for k, v in buckets.items():
        print(f'  {k:16s} {len(v)}')
    for k in _FATAL:
        for i in buckets[k]:
            d = detail[i]
            why = d.get('clause') or ','.join(d.get('kinds', [])) or d.get('detail', '')
            print(f"    {k} idx {i}: {d['lhs']}  ->  {d['rhs']}   [{why}]")
    if report_path:
        json.dump({'buckets': buckets, 'detail': detail,
                   'timeout_protection': bool(judge_timeout_s)}, open(report_path, 'w'),
                  default=str)
        # Announced only when the CALLER chose the path: verify_ruleset routes its
        # read-back through an anonymous tempdir, and printing that random path
        # makes otherwise byte-identical mine stdout differ across processes
        # (found by the determinism-across-PYTHONHASHSEED pin).
        if announce_report:
            print(f'report -> {report_path}')
    if build_path:
        keep = [rules[i] for i in sorted(buckets['CERTIFIED'] + buckets['TOLERATED'])]
        json.dump(keep, open(build_path, 'w'))
        print(f'built {len(keep)} kept rules -> {build_path}')
    return 0 if not any(buckets[k] for k in _FATAL) else 1
