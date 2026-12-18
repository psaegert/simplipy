"""The search's memory stays bounded over a long search on a large quotient, whatever the call's
effort.

THE INPUT, built of units `C/(xa/xb + (C*xc + xd)/xb)` (`C` the placeholder `<constant>`, no two units
alike), each of which the search can factor (`C*xb/(xa + C*xc + xd)`): `k` units in two sums of `k/2`,
one over the other. The search factors one unit per round, so it runs about `k` rounds over a state
of about `50 k` nodes.

The search rebuilds every move at every place into a whole state, and every candidate passes through
the constructors of the products around the move, whose sign decisions are remembered for the call,
keyed by the factors as they arrived: whole states or whole terms. An `effort=k` call reads no
allowance: it runs its rounds whatever they cost. The call's sign decisions are kept in two
generations bounded by the nodes they hold (`CallMemo`), so its memory stays flat over the rounds;
before, it grew by about the state's size for every candidate of every round (547 MB on the quotient
of `k = 64` units at `effort=40`).

The work runs in a child process that reports the growth of its peak resident memory (Linux's
`VmHWM`), so a regression fails the test instead of the test run."""
import json
import os
import subprocess
import sys

import pytest

from conftest import acj_config_path, require_or_skip

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason="reads Linux's /proc/self/status")

CHILD = r'''
import json, sys, time, warnings
warnings.filterwarnings('ignore')
k, mode, effort, tests = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
sys.path.insert(0, tests)
from conftest import acj_config_path, legacy_from_config

def status(field):
    for line in open('/proc/self/status'):
        if line.startswith(field):
            return int(line.split()[1]) // 1024

def unit(i):
    a, b, c, d = [(4 * i + j) % 24 + 1 for j in range(4)]
    power = f'^{i // 6 + 1}' if i >= 6 else ''
    return f'<constant>/(x{a}/x{b} + (<constant>*x{c}{power} + x{d})/x{b})'

def units(first, n):
    return '(' + ' + '.join(unit(first + i) for i in range(n)) + ')'

x = f'{units(0, k // 2)}/{units(k // 2, k // 2)}'
engine = legacy_from_config(acj_config_path())
engine.simplify('x1 + x2', mode=mode)
start = status('VmRSS')
t0 = time.perf_counter()
answer, st = engine.simplify(x, mode=mode, effort=effort, return_status=True)
print(json.dumps({'grew_mb': status('VmHWM') - start, 'seconds': time.perf_counter() - t0,
                  'caps': list(st.caps), 'shorter': len(answer) < len(x)}))
'''


def _run(k: int, mode: str, effort) -> dict:
    require_or_skip(acj_config_path(), 'needs the acj-4 asset')
    tests = os.path.dirname(os.path.abspath(__file__))
    done = subprocess.run([sys.executable, '-c', CHILD, str(k), mode, json.dumps(effort), tests],
                          capture_output=True, text=True)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_an_effort_capped_call_holds_its_memory_flat_on_a_large_quotient() -> None:
    out = _run(64, 'strict', 40)
    assert out['caps'] == ['effort'], out
    assert out['shorter'], out
    assert out['grew_mb'] < 250, out
