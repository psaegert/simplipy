"""THE IDENTIFIERS OF COMPILED CODE: ``as_code`` writes every variable and every name leaf into Python
source, and Python reads an identifier in its NFKC form (PEP 3131). Two names SimpliPy tells apart
but Python reads as one identifier are refused, naming both; the locals of the single-assignment
form are named apart from every identifier as Python reads it."""
import math
import unicodedata

import pytest

from simplipy import SimpliPyEngine


@pytest.fixture(scope='module')
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load('acj-4-llm_0.16', install=True)


def test_two_names_one_identifier_are_refused(engine) -> None:
    # `ｘ1` (fullwidth) is `x1` to Python: the compiled function computed x1 - x1 = 0, while
    # simplify keeps the two names apart
    assert engine.simplify(['-', 'x1', 'ｘ1']) == ['-', 'x1', 'ｘ1']
    with pytest.raises(ValueError, match="the names 'x1' and 'ｘ1' are one Python identifier, 'x1'"):
        engine.as_callable(['-', 'x1', 'ｘ1'], variables=['x1'])
    # two parameters with one identifier compiled to a duplicate argument (SyntaxError)
    with pytest.raises(ValueError, match="the names 'x' and 'ｘ' are one Python identifier, 'x'"):
        engine.as_callable(['+', 'x', 'ｘ'], variables=['x', 'ｘ'])
    with pytest.raises(ValueError, match='one Python identifier'):
        engine.as_code(['-', 'x1', 'ｘ1'])


def test_the_locals_are_named_apart_from_every_identifier_as_python_reads_it(engine) -> None:
    # `_𝐭30` and `_ｔ30` are `_t30` to Python, the 31st local of the single-assignment form
    for name in ('_𝐭30', '_ｔ30'):
        assert unicodedata.normalize('NFKC', name) == '_t30'
        f = engine.as_callable(['-'] + ['sin'] * 40 + ['x1', name], variables=['x1', name])
        reference = 0.5
        for _ in range(40):
            reference = math.sin(reference)
        assert f(0.5, 10.0) == reference - 10.0


def test_one_name_in_any_spelling_compiles_as_before(engine) -> None:
    # a name with no other name of its identifier is compiled as written, Python reading it as
    # its NFKC form
    f = engine.as_callable(['*', 'ｘ1', 'x2'], variables=['ｘ1', 'x2'])
    assert f(3.0, 2.0) == 6.0
