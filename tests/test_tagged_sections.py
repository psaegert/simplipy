"""A tagged bag reads its own section marker, at most once: `<sub>` in an `<add>` bag and `<div>` in
a `<mul>` bag. Any other marker leaves the sequence malformed: `is_valid` answers False and
`simplify` raises `ValueError` in every mode.

A marker of the other kind inside a bag (`<mul> x1 <sub> x2 </mul>`) once overflowed the stack
instead and killed the process: the reading of the bags' members took the marker for a member and
stepped back to the sequence's first token; where that token reads as a bag of the marker's kind
(a product: `<mul>`, `*`, `/`, `neg`, `inv`, a power of a product to a negative number; a sum:
`<add>`, `+`, `-`), it went round that bag again without end. A sampled sequence of a model reached it through `is_valid`. Every row
runs in its own child process, so a regression fails its test instead of the test run.
"""
import json
import os
import subprocess
import sys

import pytest
import yaml

from simplipy import SimpliPyEngine
from test_new_heads import VOCAB32

CHILD = r'''
import json, sys, warnings
warnings.filterwarnings('ignore')
from simplipy import SimpliPyEngine
spec = json.load(open(sys.argv[1]))
engine = SimpliPyEngine(operators=spec['operators'], rules=[], rules_permissive=[])
tokens = spec['tokens']
out = {'is_valid': engine.is_valid(tokens)}
for mode in ('default', 'strict', 'permissive'):
    try:
        engine.simplify(tokens) if mode == 'default' else engine.simplify(tokens, mode=mode)
        out[mode] = 'returned'
    except ValueError:
        out[mode] = 'ValueError'
print(json.dumps(out))
'''

# A marker of the other bag's kind, wherever it stands: alone, between members, last, before an
# empty bag, beside a marker of the right kind, in a bag inside a bag of its kind, under a product
# or a sum spelling. Each of these overflowed the stack before.
OTHER_KIND = [
    '<mul> <sub> </mul>',
    '<mul> x1 <sub> x2 </mul>',
    '<mul> x1 x2 <sub> </mul>',
    '<mul> <sub> <mul> </mul> </mul>',
    '<mul> x1 <div> x2 <sub> x3 </mul>',
    '<add> <div> </add>',
    '<add> x1 <div> x2 </add>',
    '<add> x1 x2 <div> </add>',
    '<add> x1 <sub> x2 <div> x3 </add>',
    '<mul> x1 <mul> x2 <sub> x3 </mul> </mul>',
    '<add> x1 <add> x2 <div> x3 </add> </add>',
    '<mul> <mul> <mul> x1 <sub> x2 </mul> </mul> </mul>',
    '* x1 <mul> x2 <sub> x3 </mul>',
    '/ <mul> x1 <sub> x2 </mul> x3',
    'neg <mul> x1 <sub> x2 </mul>',
    'inv <mul> x1 <sub> x2 </mul>',
    'pow <mul> x1 <sub> x2 </mul> -1',
    'pow <mul> x1 <sub> x2 </mul> -2',
    '/ x3 <mul> x1 <sub> x2 </mul>',
    '+ x1 <add> x2 <div> x3 </add>',
    '- x1 <add> x2 <div> x3 </add>',
    '- <add> x1 <div> x2 </add> x3',
]

# The sequence a model sampled, as it reached `is_valid`.
SAMPLED = ('<mul> <add> pow x2 2 <mul> pow x2 3 <div> acosh <mul> 2 x1 </mul> </mul> </add> <div> <sub> '
           '<mul> x3 <add> x2 1 </add> </mul> </add> </mul>')

# Malformed already before, and refused the same way: a marker of the other kind where the
# sequence's first token is no bag of that kind, a marker repeated, a marker in a lattice bag, a
# marker or a closer outside any bag, a closer of another bag's kind inside a bag.
REFUSED = [
    '<add> x1 <mul> x2 <sub> x3 </mul> </add>',
    '<mul> x1 <add> x2 <div> x3 </add> </mul>',
    'sin <mul> x1 <sub> x2 </mul>',
    'pow <mul> x1 <sub> x2 </mul> 2',
    'neg <add> x1 <div> x2 </add>',
    '- x1 <mul> x2 <sub> x3 </mul>',
    '<mul> x1 <div> x2 <div> x3 </mul>',
    '<add> x1 <sub> x2 <sub> x3 </add>',
    '<max> x1 <sub> x2 </max>',
    '<min> x1 <div> x2 </min>',
    '<sub> x1 x2',
    '<mul> x1 x2 </add>',
    '<mul> x1 </add> x2 </mul>',
    '<add> x1 </mul> </add>',
    '<max> x1 </min> </max>',
    '<mul> </max> </mul>',
]


def _child(tmp_path, tokens: list[str]) -> dict:
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({'operators': yaml.safe_load(open(VOCAB32))['operators'],
                                'tokens': tokens}))
    done = subprocess.run([sys.executable, '-c', CHILD, str(spec)], capture_output=True, text=True,
                          env={**os.environ, 'PYTHONWARNINGS': 'ignore'}, timeout=300)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


MALFORMED = {'is_valid': False, 'default': 'ValueError', 'strict': 'ValueError', 'permissive': 'ValueError'}


@pytest.mark.parametrize('spelling', OTHER_KIND + [SAMPLED])
def test_a_section_marker_of_the_other_kind_is_malformed(tmp_path, spelling: str) -> None:
    assert _child(tmp_path, spelling.split()) == MALFORMED


@pytest.mark.parametrize('spelling', REFUSED)
def test_a_marker_out_of_its_place_is_malformed(tmp_path, spelling: str) -> None:
    assert _child(tmp_path, spelling.split()) == MALFORMED


@pytest.mark.parametrize('spelling', [
    '<mul> x1 <div> x2 </mul>',
    '<mul> <div> x1 x2 </mul>',
    '<add> x1 <sub> x2 </add>',
    '<add> <sub> x1 x2 </add>',
    '<add> x1 <mul> x2 <div> x3 </mul> </add>',
    '<mul> x1 <add> x2 <sub> x3 </add> </mul>',
])
def test_a_bag_reads_its_own_marker(spelling: str) -> None:
    engine = SimpliPyEngine(operators=yaml.safe_load(open(VOCAB32))['operators'], rules=[],
                            rules_permissive=[])
    tokens = spelling.split()
    assert engine.is_valid(tokens)
    for mode in ('strict', 'permissive'):
        assert engine.simplify(tokens, mode=mode)
