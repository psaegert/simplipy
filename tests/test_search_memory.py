"""The search's memory and work stay bounded on large inputs holding large products, whatever the call's
effort.

THE INPUTS, built of units `C/(xa/xb + (C*xc + xd)/xb)` (`C` the placeholder `<constant>`, no two units
alike), each of which the search can factor (`C*xb/(xa + C*xc + xd)`):
* THE QUOTIENT: `k` units in two sums of `k/2`, one over the other. The search factors one unit per
  round, so it runs about `k` rounds over a state of about `50 k` nodes.
* THE SUM OF NESTED QUOTIENTS: `x1*Q + x2*Q + x3*Q`, `Q = U/(V + W/(Z + U/V))`, `U`, ..., `Z` sums of
  six units: near-copies of one quotient whose denominator nests quotients, the shape of the large
  inputs that ran out of memory.

The search rebuilds every move at every place into a whole state, and every candidate passes through
the constructors of the products around the move, whose sign decisions are remembered for the call,
keyed by the factors as they arrived: whole states or whole terms.

* The default call (`effort=None`) charges each candidate by the nodes of its state
  (`meter::CANDIDATE_NODE`), so its search stops within the allowance its input's size sets. Before,
  the candidates were charged about a sixth of their work on the quotient of `k = 64` units and a
  fifteenth on the sum of nested quotients, a share that falls as the input grows: the call ran its
  search out on the quotient, 3 s, and held 618 MB; on the sum of nested quotients it ran 15 to 18 s
  and held 380 MB.
* An `effort=k` call reads no allowance: it runs its rounds whatever they cost. The call's sign
  decisions are kept in two generations bounded by the nodes they hold (`CallMemo`), so its memory
  stays flat over the rounds; before, it grew by about the state's size for every candidate of every
  round (547 MB on the quotient at `effort=40`).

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
shape, k, mode, effort, tests = sys.argv[1], int(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]), sys.argv[5]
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

if shape == 'quotient':
    x = f'{units(0, k // 2)}/{units(k // 2, k // 2)}'
else:
    u, v, w, z = (units(j * k, k) for j in range(4))
    x = ' + '.join(f'x{b}*{u}/({v} + {w}/({z} + {u}/{v}))' for b in (1, 2, 3))
engine = legacy_from_config(acj_config_path())
engine.simplify('x1 + x2', mode=mode)
start = status('VmRSS')
t0 = time.perf_counter()
answer, st = engine.simplify(x, mode=mode, effort=effort, return_status=True)
print(json.dumps({'grew_mb': status('VmHWM') - start, 'seconds': time.perf_counter() - t0,
                  'caps': list(st.caps), 'shorter': len(answer) < len(x)}))
'''


def _run(shape: str, k: int, mode: str, effort) -> dict:
    require_or_skip(acj_config_path(), 'needs the acj-4 asset')
    tests = os.path.dirname(os.path.abspath(__file__))
    done = subprocess.run([sys.executable, '-c', CHILD, shape, str(k), mode, json.dumps(effort), tests],
                          capture_output=True, text=True)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_default_call_stops_within_its_allowance_on_a_large_quotient() -> None:
    out = _run('quotient', 64, 'strict', None)
    assert out['caps'] == ['allowance'], out
    assert out['shorter'], out
    assert out['grew_mb'] < 250, out


@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_the_default_call_stops_within_its_allowance_on_a_sum_of_nested_quotients(mode) -> None:
    out = _run('nested', 6, mode, None)
    assert out['caps'] == ['allowance'], out
    assert out['shorter'], out
    assert out['grew_mb'] < 250, out


def test_an_effort_capped_call_holds_its_memory_flat_on_a_large_quotient() -> None:
    out = _run('quotient', 64, 'strict', 40)
    assert out['caps'] == ['effort'], out
    assert out['shorter'], out
    assert out['grew_mb'] < 250, out
