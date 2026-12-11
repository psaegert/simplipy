"""DEFINED FUNCTIONS: a config is a floor for what the engine supports, not a ceiling. The engine
supports every operator the config writes, and may support more, such as operators no mined rule
mentions.

A config's ``defined_functions:`` section gives ``sqrt(u) = rootn(u, 2)``, the reciprocal
trigonometric family: ``cot(u) = 1/tan(u)``, ``sec(u) = 1/cos(u)``,
``csc(u) = 1/sin(u)``, ``acot(u) = atan(1/u)``, ``asec(u) = acos(1/u)`` and
``acsc(u) = asin(1/u)``, SymPy's conventions (``acot(-1) = -pi/4``, ``asec(-1) = pi``), and the
two-argument logarithm: ``logn(n, x) = log(x)/log(n)``, the base first,
as numpy's ``np.emath.logn(n, x)``. The readers keep the head as written; every canonical entry
and every evaluation reads the definition, so the answer, the price and the value are the
definition's; the miner never sees them. Any other undeclared head is still refused, and so is a
two-argument ``log``."""

import math
import os
import pickle
import warnings

import numpy as np
import pytest
import yaml

from simplipy import SimpliPyEngine, masking
from simplipy.masking import Role
from conftest import acj_config_path, legacy_from_config

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFINED = {
    'sqrt': {'arity': 1, 'definition': 'rootn(_0, 2)'},
    'cot': {'arity': 1, 'definition': 'inv(tan(_0))'},
    'acot': {'arity': 1, 'definition': 'atan(inv(_0))'},
    'sec': {'arity': 1, 'definition': 'inv(cos(_0))'},
    'csc': {'arity': 1, 'definition': 'inv(sin(_0))'},
    'asec': {'arity': 1, 'definition': 'acos(inv(_0))'},
    'acsc': {'arity': 1, 'definition': 'asin(inv(_0))'},
    'logn': {'arity': 2, 'definition': 'div(log(_1), log(_0))'},
}
_NAMES = list(_DEFINED)
_UNARY = [name for name, spec in _DEFINED.items() if spec['arity'] == 1]
# (written, its definition written out: the expansion, token for token)
_PAIRS = [
    ('sqrt(x0)', 'rootn(x0, 2)'),
    ('cot(x0)', 'inv(tan(x0))'),
    ('acot(x0)', 'atan(inv(x0))'),
    ('sqrt(x0**2 + x1**2)', 'rootn(x0**2 + x1**2, 2)'),
    ('2*cot(3*x0) + acot(x1/x0)', '2*inv(tan(3*x0)) + atan(inv(x1/x0))'),
    ('sqrt(cot(acot(x0)))', 'rootn(inv(tan(atan(inv(x0)))), 2)'),
    ('x0*sqrt(x0)', 'x0*rootn(x0, 2)'),
    ('sec(x0)', 'inv(cos(x0))'),
    ('csc(x0)', 'inv(sin(x0))'),
    ('asec(x0)', 'acos(inv(x0))'),
    ('acsc(x0)', 'asin(inv(x0))'),
    ('sec(x0)**2 - x1*csc(2*x0)', 'inv(cos(x0))**2 - x1*inv(sin(2*x0))'),
    ('asec(x0 + 1) + acsc(x1/2)', 'acos(inv(x0 + 1)) + asin(inv(x1/2))'),
    ('csc(sec(asec(acsc(x0))))', 'inv(sin(inv(cos(acos(inv(asin(inv(x0))))))))'),
    ('logn(2, x0)', 'div(log(x0), log(2))'),
    ('logn(x0, x1)', 'log(x1)/log(x0)'),
    ('logn(10, x0*x1)', 'log(x0*x1)/log(10)'),
    ('x1*logn(3, x0) + logn(x0, 2)', 'x1*(log(x0)/log(3)) + log(2)/log(x0)'),
    ('logn(logn(2, x0), sqrt(x1))', 'log(rootn(x1, 2))/log(log(x0)/log(2))'),
]


def _engines() -> dict[str, SimpliPyEngine]:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return {'acj-4': legacy_from_config(acj_config_path()),
                'acj-4-llm_0.16': SimpliPyEngine.from_config(
                    os.path.join(_ROOT, 'assets', 'engines', 'acj-4-llm_0.16', 'config.yaml'))}


_ENGINES: dict[str, SimpliPyEngine] = {}


@pytest.fixture(scope='module', params=['acj-4', 'acj-4-llm_0.16'])
def engine(request) -> SimpliPyEngine:
    if not _ENGINES:
        _ENGINES.update(_engines())
    return _ENGINES[request.param]


def test_the_shipped_configs_define_the_eight(engine: SimpliPyEngine) -> None:
    assert engine.defined_functions == _DEFINED


class TestReading:
    @pytest.mark.parametrize('name', _UNARY)
    def test_the_head_is_kept_as_written(self, engine: SimpliPyEngine, name: str) -> None:
        assert engine.read_infix(f'{name}(x0)') == [name, 'x0']
        assert engine.read_infix(f'{name} x0^2') == [name, 'pow', 'x0', '2']
        assert engine.to_prefix(f'{name}(x0) + 1') == ['+', name, 'x0', '1']
        assert engine.to_infix([name, '+', 'x0', '1']) == f'{name}(x0 + 1)'
        assert engine.to_tagged(['*', name, 'x0', 'x1']) == ['<mul>', name, 'x0', 'x1', '</mul>']
        assert engine.is_valid([name, 'x0'])
        assert engine.is_valid(f'{name}(x0)')
        assert not engine.is_valid([name, 'x0', 'x1'])
        with pytest.raises(ValueError, match=f'{name} takes 1 argument, got 2'):
            engine.read_infix(f'{name}(x0, x1)')

    def test_a_defined_head_is_not_an_operator(self, engine: SimpliPyEngine) -> None:
        for name in _DEFINED:
            assert name not in engine.operator_arity
            assert name not in engine._operators_config
            assert name not in engine.operator_aliases

    @pytest.mark.parametrize('name', _NAMES)
    def test_the_expansion_is_the_definition_token_for_token(self, engine: SimpliPyEngine, name: str) -> None:
        arguments = [f'x{k}' for k in range(_DEFINED[name]['arity'])]
        definition = _DEFINED[name]['definition']
        for k, argument in enumerate(arguments):
            definition = definition.replace(f'_{k}', argument)
        assert engine._expand_defined([name] + arguments) == engine.read_infix(definition)

    def test_variables_and_realizations(self, engine: SimpliPyEngine) -> None:
        assert engine.expression_variables('sqrt(x1) + cot(x0)') == ['x1', 'x0']
        assert engine.to_realization(['sqrt', 'x0']) == engine.to_realization(['rootn', 'x0', '2'])


class TestUnknownHeadsAreStillRefused:
    def test_the_tolerant_reader_passes_it_through(self, engine: SimpliPyEngine) -> None:
        assert engine.read_infix('zeta(x0)') == ['zeta', 'x0']

    @pytest.mark.parametrize('entry', ['to_prefix', 'to_infix', 'to_tagged', 'simplify', 'complexity',
                                       'prettify', 'mask', 'evaluate_constants'])
    def test_every_strict_entry_refuses_it(self, engine: SimpliPyEngine, entry: str) -> None:
        with pytest.raises(ValueError, match=r"unknown function 'zeta'"):
            getattr(engine, entry)('zeta(x0) + sqrt(x1)')

    def test_is_valid_says_no(self, engine: SimpliPyEngine) -> None:
        assert engine.is_valid('zeta(x0)') is False
        assert engine.is_valid(['zeta', 'x0']) is False


class TestTheCanonicalEntriesReadTheDefinition:
    @pytest.mark.parametrize('written, expanded', _PAIRS)
    @pytest.mark.parametrize('mode', ['strict', 'permissive'])
    def test_simplify_complexity_prettify_mask(self, engine: SimpliPyEngine, written: str,
                                               expanded: str, mode: str) -> None:
        assert engine.simplify(written, mode=mode) == engine.simplify(expanded, mode=mode)
        prefix, prefix_expanded = engine.to_prefix(written), engine.read_infix(expanded)
        assert engine.simplify(prefix, mode=mode) == engine.simplify(prefix_expanded, mode=mode)
        # a tagged sequence (one that carries a bag)
        tagged = engine.to_tagged(['*', 'x5'] + prefix)
        assert tagged[0] == '<mul>'
        assert engine.simplify(tagged, mode=mode) == engine.simplify(
            engine.to_tagged(['*', 'x5'] + prefix_expanded), mode=mode)
        for certified in (True, False):
            assert engine.complexity(written, certified=certified, mode=mode) == \
                engine.complexity(expanded, certified=certified, mode=mode)
        assert engine.prettify(written, mode=mode) == engine.prettify(expanded, mode=mode)
        assert engine.mask(written) == engine.mask(expanded)
        assert engine.mask(prefix) == engine.mask(prefix_expanded)

    @pytest.mark.parametrize('written', ['cot(x0)', 'x1*cot(x0)', 'x1*csc(2*x0) + sec(x0)', 'acot(x0)',
                                         'x1*asec(x0) - acsc(x1)', 'logn(x0, x1)', 'x1*logn(x0, 3)'])
    def test_a_defined_function_adds_no_fitted_constant_to_a_mask(self, engine: SimpliPyEngine,
                                                                  written: str) -> None:
        # the definitions write `inv`, not `1/`: a written 1 is a literal masking may fit
        literals = [t for t in engine.read_infix(written) if t[0].isdigit()]
        for policy in ('all', 'fittable'):
            assert engine.mask(written, policy).count('<constant>') <= len(literals)

    def test_the_answers_the_brief_names(self, engine: SimpliPyEngine) -> None:
        assert engine.simplify('cot(x0)') == '1/tan(x0)'
        assert engine.simplify('sqrt(x0)') == engine.simplify('rootn(x0, 2)')
        assert engine.simplify(['sqrt', 'x0']) == engine.simplify(['rootn', 'x0', '2'])
        assert engine.simplify('sec(x0)') == '1/cos(x0)'
        assert engine.simplify('csc(x0)') == '1/sin(x0)'
        assert engine.simplify('asec(x0)') == engine.simplify('acos(1/x0)')
        assert engine.simplify('acsc(x0)') == engine.simplify('asin(1/x0)')

    def test_the_mined_rules_apply_through_the_definition(self, engine: SimpliPyEngine) -> None:
        # whatever the rule set does to the definition, it does to the head
        for written, expanded in [('sqrt(x0)**2', 'rootn(x0, 2)**2'), ('cot(x0)*tan(x0)', 'tan(x0)/tan(x0)'),
                                  ('acot(1/x0)', 'atan(x0)'), ('sec(x0)*cos(x0)', 'cos(x0)/cos(x0)'),
                                  ('csc(-x0)', '1/sin(-x0)'), ('asec(1/x0)', 'acos(x0)'),
                                  ('acsc(1/x0)', 'asin(x0)')]:
            for mode in ('strict', 'permissive'):
                assert engine.simplify(written, mode=mode) == engine.simplify(expanded, mode=mode)


# Around a head: the tokens before and after it, one context per role a literal can be read in
_CONTEXTS = {'top': ([], []), 'value': (['sin'], []), 'coefficient': (['*', 'x2'], []),
             'addend': (['+', 'x2'], []), 'exponent': (['pow', 'x2'], []),
             'root_index': (['rootn', 'x2'], []), 'bag': (['<mul>', 'x2'], ['</mul>'])}
_SMALL_OPERATORS = {
    '+': {'realization': '+', 'alias': [], 'arity': 2, 'precedence': 1, 'commutative': True},
    '*': {'realization': '*', 'alias': [], 'arity': 2, 'precedence': 2, 'commutative': True},
    'tan': {'realization': 'simplipy.operators.tan', 'alias': [], 'arity': 1, 'precedence': 5,
            'commutative': False}}


def _value_roles(sites: list) -> list[tuple[str, str]]:
    return sorted((value, role.value) for _, value, role in sites)


class TestLiteralSitesReadsTheHeadAsWritten:
    """``masking.literal_sites`` (and ``masking.mask``, which calls it) reads a formula as written,
    a defined head included: each argument in the role its definition reads it in, so a literal
    has the role it has in the expansion. 0.15.0 read the head as a leaf and refused the formula."""

    @pytest.mark.parametrize('name', _NAMES)
    @pytest.mark.parametrize('context', list(_CONTEXTS))
    def test_a_literal_has_the_role_it_has_in_the_expansion(self, engine: SimpliPyEngine, name: str,
                                                            context: str) -> None:
        before, after = _CONTEXTS[context]
        args = ['7', '11'][:_DEFINED[name]['arity']]  # numbers no definition writes
        written = before + [name, *args] + after
        sites = masking.literal_sites(written, engine)
        assert [written[i] for i, _, _ in sites] == [v for _, v, _ in sites]
        expansion = engine._expand_defined(written)
        assert _value_roles(sites) == _value_roles(
            [s for s in masking.literal_sites(expansion, engine) if s[1] in args])

    @pytest.mark.parametrize('written', [w for w, _ in _PAIRS])
    def test_every_written_literal_is_a_site(self, engine: SimpliPyEngine, written: str) -> None:
        prefix = engine.to_prefix(written)
        for tokens in (prefix, engine.to_tagged(['*', 'x5'] + prefix)):
            sites = masking.literal_sites(tokens, engine)
            assert [i for i, _, _ in sites] == [i for i, t in enumerate(tokens) if t[0].isdigit()]

    def test_the_formulas_that_were_refused(self, engine: SimpliPyEngine) -> None:
        assert masking.literal_sites(['sqrt', 'x1'], engine) == []
        assert masking.literal_sites(['*', '<constant>', 'sqrt', 'x1'], engine) == []
        assert masking.literal_sites(['*', '3', 'sqrt', 'x1'], engine) == [(1, '3', Role.COEFFICIENT)]
        assert masking.literal_sites(['logn', '2', 'x1'], engine) == [(1, '2', Role.VALUE)]
        assert masking.literal_sites(['pow', 'x1', 'sqrt', '3'], engine) == [(3, '3', Role.EXPONENT)]
        assert masking.mask(['*', '3', 'sqrt', 'x1'], engine, masking.mask_fittable, collect=False) == \
            ['*', '<constant>', 'sqrt', 'x1']

    def test_the_definition_decides_the_roles(self) -> None:
        # not "a defined head's arguments are values": what its definition reads them as
        e = SimpliPyEngine(_SMALL_OPERATORS, [], defined_functions={
            'recip': {'arity': 1, 'definition': 'inv(_0)'},
            'expo': {'arity': 1, 'definition': 'pow(2, _0)'},
            'shift': {'arity': 2, 'definition': 'tan(_0) + _1'}})
        assert masking.literal_sites(['*', 'x1', 'recip', '7'], e) == [(3, '7', Role.COEFFICIENT)]
        assert masking.literal_sites(['+', 'x1', 'recip', '7'], e) == [(3, '7', Role.ADDEND)]
        assert masking.literal_sites(['*', 'x1', 'expo', '7'], e) == [(3, '7', Role.EXPONENT)]
        assert masking.literal_sites(['shift', '7', '11'], e) == [(1, '7', Role.VALUE), (2, '11', Role.ADDEND)]

    def test_a_literal_in_an_argument_read_in_two_roles_is_refused(self) -> None:
        # x^x: its argument is a base and an exponent
        e = SimpliPyEngine(_SMALL_OPERATORS, [], defined_functions={
            'selfpow': {'arity': 1, 'definition': 'pow(_0, _0)'}})
        assert masking.literal_sites(['selfpow', 'x1'], e) == []
        assert masking.literal_sites(['*', '3', 'selfpow', 'x1'], e) == [(1, '3', Role.COEFFICIENT)]
        assert masking.literal_sites(['pow', 'x1', 'selfpow', '7'], e) == [(3, '7', Role.EXPONENT)]
        for tokens in (['selfpow', '7'], ['selfpow', '*', '7', 'x1'],
                       ['<mul>', '3', 'selfpow', '<add>', 'x1', '7', '</add>', '</mul>']):
            with pytest.raises(ValueError, match="argument 0 in more than one role"):
                masking.literal_sites(tokens, e)


# x values over the regions each definition branches on: signed zeros, the poles of cot,
# negatives (rootn's NaN), large and tiny magnitudes, infinities and NaN
_GRID = np.array([0.0, -0.0, 1e-310, -1e-310, 1e-8, -1e-8, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0,
                  math.pi / 2, -math.pi / 2, math.pi, 3.0, -3.0, 10.0, 1e8, -1e8, 1e300, -1e300,
                  math.inf, -math.inf, math.nan])


class TestEvaluation:
    @pytest.mark.parametrize('written, expanded', _PAIRS)
    def test_bit_for_bit_the_definition_on_a_grid(self, engine: SimpliPyEngine, written: str,
                                                  expanded: str) -> None:
        f = engine.as_callable(written, variables=['x0', 'x1'])
        g = engine.as_callable(expanded, variables=['x0', 'x1'])
        x0, x1 = np.meshgrid(_GRID, _GRID)
        with np.errstate(all='ignore'):
            a = np.asarray(f(x0.ravel(), x1.ravel()), dtype=float)
            b = np.asarray(g(x0.ravel(), x1.ravel()), dtype=float)
        assert np.array_equal(a.view(np.uint64), b.view(np.uint64))

    @pytest.mark.parametrize('name, definition', [('sqrt', 'rootn({}, 2)'), ('cot', 'inv(tan({}))'),
                                                  ('acot', 'atan(inv({}))'), ('sec', 'inv(cos({}))'),
                                                  ('csc', 'inv(sin({}))'), ('asec', 'acos(inv({}))'),
                                                  ('acsc', 'asin(inv({}))')])
    @pytest.mark.parametrize('x', ['2', '-2', '0.5', '3', '1e-8', '100'])
    def test_constants_fold_to_the_definitions_value(self, engine: SimpliPyEngine, name: str,
                                                     definition: str, x: str) -> None:
        written, expanded = f'{name}({x}) + x0', definition.format(x) + ' + x0'
        value = engine.evaluate_constants(engine.read_infix(definition.format(x)))
        if len(value) != 1:
            # the definition's value is not finite, so it is never substituted: the head stays as
            # written (the expanded spelling may still fold a finite part inside, `1/0.5`)
            assert engine.evaluate_constants(written) == engine.to_infix(written)
        else:
            assert engine.evaluate_constants(written) == engine.evaluate_constants(expanded)
            assert engine.evaluate_constants([name, x]) == value

    def test_the_inverses_take_sympys_convention(self, engine: SimpliPyEngine) -> None:
        assert engine.evaluate_constants('acot(-1)') == repr(-math.pi / 4)
        assert engine.evaluate_constants('acot(1)') == repr(math.pi / 4)
        assert engine.evaluate_constants('asec(-1)') == repr(math.pi)
        assert engine.evaluate_constants('asec(2)') == repr(math.acos(0.5))
        assert engine.evaluate_constants('acsc(-1)') == repr(-math.pi / 2)
        assert engine.evaluate_constants('acsc(2)') == repr(math.asin(0.5))


class TestTheRecipe:
    def test_a_pickle_keeps_the_section(self, engine: SimpliPyEngine) -> None:
        clone = pickle.loads(pickle.dumps(engine))
        assert clone.defined_functions == _DEFINED
        assert clone.simplify('cot(x0)') == engine.simplify('cot(x0)')

    def test_direct_construction(self) -> None:
        operators = {'+': {'realization': '+', 'alias': [], 'arity': 2, 'precedence': 1, 'commutative': True},
                     'tan': {'realization': 'simplipy.operators.tan', 'alias': [], 'arity': 1, 'precedence': 2,
                             'commutative': False}}
        e = SimpliPyEngine(operators=operators, rules=[], defined_functions={'cot': _DEFINED['cot']})
        assert e.simplify('cot(x0) + x1') == e.simplify('1/tan(x0) + x1')
        bare = SimpliPyEngine(operators=operators, rules=[])
        assert bare.defined_functions == {}
        with pytest.raises(ValueError, match="unknown function 'cot'"):
            bare.simplify('cot(x0)')

    @pytest.mark.parametrize('section, message', [
        ({'tan': {'arity': 1, 'definition': '_0'}}, 'already an operator'),
        ({'f': {'arity': 1, 'definition': 'zeta(_0)'}}, "unknown function 'zeta'"),
        ({'f': {'arity': 1, 'definition': '_0 + x1'}}, "'x1'|\"x1\""),
        ({'f': {'arity': 1}}, "exactly an integer 'arity' and a 'definition'"),
        ({'f': {'arity': True, 'definition': '_0'}}, "exactly an integer 'arity'"),
        ('sqrt', 'must be a mapping'),
        ({'f': {'arity': 2, 'definition': 'tan(_0)'}}, 'never uses the argument _1'),
        ({'f': {'arity': 2, 'definition': '_0 + _2'}}, 'uses the argument _2'),
    ])
    def test_a_bad_section_is_refused_when_the_engine_is_built(self, section, message) -> None:
        operators = {'+': {'realization': '+', 'alias': [], 'arity': 2, 'precedence': 1, 'commutative': True},
                     'tan': {'realization': 'simplipy.operators.tan', 'alias': [], 'arity': 1, 'precedence': 2,
                             'commutative': False}}
        with pytest.raises(ValueError, match=message):
            SimpliPyEngine(operators=operators, rules=[], defined_functions=section)

    @pytest.mark.parametrize('asset', ['acj-4', 'acj-4-3', 'acj-4-llm_0.16', 'base_0.15'])
    def test_the_section_is_outside_the_mines_identity(self, asset: str) -> None:
        """A mine is identified by its operator table (`_operators_digest`, which a sidecar records
        and verify-mine compares); the defined functions are not in it, so a shipped config with or
        without logn has one digest and one operator table."""
        from simplipy.mining import _operators_digest
        config = yaml.safe_load(open(os.path.join(_ROOT, 'assets', 'engines', asset, 'config.yaml')))
        assert config['defined_functions'] == _DEFINED
        without = {name: spec for name, spec in _DEFINED.items() if name != 'logn'}
        engines = [SimpliPyEngine(config['operators'], [], defined_functions=section)
                   for section in (config['defined_functions'], without)]
        assert _operators_digest(engines[0]._operators_config) == _operators_digest(engines[1]._operators_config)
        assert engines[0].operator_arity == engines[1].operator_arity
        assert 'logn' not in engines[0].operator_arity and 'logn' not in engines[0]._operators_config


# (written, its prefix tokens)
_LOGN_READINGS = [
    ('logn(2, 8)', ['logn', '2', '8']),
    ('logn(x0, x1)', ['logn', 'x0', 'x1']),
    ('logn(10, x0*x1)', ['logn', '10', '*', 'x0', 'x1']),
]
# float64 values over the regions log(x)/log(n) branches on: signed zeros, negatives, the doubles
# beside 1, subnormals, large magnitudes, infinities and NaN
_LOGN_GRID = [0.0, -0.0, -1.0, -2.0, 1e-310, 0.5, 1.0, 1.0000000000000002, 0.9999999999999999, 2.0, math.e,
              8.0, 10.0, 1000.0, 1e300, math.inf, -math.inf, math.nan]


class TestLogn:
    """``logn(n, x)``: the logarithm of ``x`` to the base ``n``, the BASE FIRST, as numpy's
    ``np.emath.logn(n, x)``. A defined function of arity 2 whose definition
    is ``log(x)/log(n)``: read, evaluated, priced and simplified as that, never mined. A two-argument
    ``log`` stays refused: SymPy's ``log(x, b)`` puts the value first, and a base-first ``log``
    would misread it silently."""

    @pytest.mark.parametrize('written, prefix', _LOGN_READINGS)
    def test_reading_in_infix_and_prefix(self, engine: SimpliPyEngine, written: str, prefix: list) -> None:
        assert engine.read_infix(written) == prefix
        assert engine.to_prefix(written) == prefix
        assert engine.to_prefix(prefix) == prefix
        assert engine.read_infix(engine.to_infix(prefix)) == prefix
        assert engine.to_prefix(engine.to_tagged(prefix)) == prefix
        assert engine.is_valid(written) and engine.is_valid(prefix)
        # the base is the first argument: the expansion divides by its log
        n, x = written[len('logn('):-1].split(', ')
        assert engine._expand_defined(prefix) == engine.read_infix(f'log({x})/log({n})')

    def test_the_infix_print_is_a_call(self, engine: SimpliPyEngine) -> None:
        assert engine.to_infix(['logn', '2', '8']) == 'logn(2, 8)'
        assert engine.to_infix(['logn', 'x0', 'x1']) == 'logn(x0, x1)'
        assert engine.to_infix(['*', '2', 'logn', '10', '*', 'x0', 'x1']) == '2 * logn(10, x0 * x1)'

    @pytest.mark.parametrize('written, given', [('logn(x0)', 1), ('logn(2, x0, x1)', 3), ('logn()', 0)])
    def test_the_call_takes_two_arguments(self, engine: SimpliPyEngine, written: str, given: int) -> None:
        with pytest.raises(ValueError, match=f'^logn takes 2 arguments, got {given}$'):
            engine.read_infix(written)
        assert engine.is_valid(['logn', 'x0']) is False
        assert engine.is_valid(['logn', 'x0', 'x1', 'x2']) is False

    @pytest.mark.parametrize('written', ['log(8, 2)', 'log(x0, x1)'])
    @pytest.mark.parametrize('entry', ['read_infix', 'to_prefix', 'to_infix', 'to_tagged', 'simplify', 'complexity',
                                       'written_complexity', 'prettify', 'mask', 'evaluate_constants',
                                       'expression_variables', 'as_callable'])
    def test_a_two_argument_log_stays_refused(self, engine: SimpliPyEngine, written: str, entry: str) -> None:
        # the error every infix entry raised for it before logn existed, word for word
        with pytest.raises(ValueError, match=r'^log takes 1 argument, got 2$'):
            getattr(engine, entry)(written)
        assert engine.is_valid(written) is False

    def test_the_value(self, engine: SimpliPyEngine) -> None:
        assert engine.evaluate_constants('logn(2, 8)') == '3.0'
        assert engine.evaluate_constants(['logn', '2', '8']) == ['3.0']
        assert engine.as_callable('logn(2, 8)', variables=[])() == 3.0
        assert engine.as_callable('logn(x0, x1)')(2.0, 8.0) == 3.0
        # float64's log(1000)/log(10) is 2.9999999999999996, within one unit in the last place of 3
        value = float(engine.evaluate_constants('logn(10, 1000)'))
        assert abs(value - 3.0) <= np.spacing(3.0)
        assert engine.as_callable('logn(x0, x1)')(10.0, 1000.0) == value == math.log(1000) / math.log(10)
        for mode in ('strict', 'permissive'):
            assert engine.simplify('logn(2, 8)', mode=mode) == '3'

    def test_float64_is_numpys_log_x_over_log_n_in_written_order(self, engine: SimpliPyEngine) -> None:
        n, x = (a.ravel() for a in np.meshgrid(_LOGN_GRID, _LOGN_GRID))
        f = engine.as_callable('logn(x0, x1)', variables=['x0', 'x1'])
        with np.errstate(all='ignore'):
            want = np.log(x) / np.log(n)
            got = np.asarray(f(n, x), dtype=float)
            # the core's batch evaluator, the one evaluate_constants folds with
            batch = np.asarray(engine._core.evaluate_batch(
                engine._expand_defined(['logn', 'x0', 'x1']), ['x0', 'x1'],
                [v for pair in zip(n, x) for v in pair], len(n), []), dtype=float)
        nan = np.isnan(want)
        for values in (got, batch):
            assert np.array_equal(np.isnan(values), nan)
            # every other value bit for bit: the infinities and the zeros with their signs
            assert np.array_equal(values[~nan].view(np.uint64), want[~nan].view(np.uint64))

    @pytest.mark.parametrize('n, x, value', [
        (2.0, 0.0, -math.inf), (2.0, -0.0, -math.inf), (0.5, 0.0, math.inf), (1.0, 0.0, -math.inf),
        (0.0, 0.0, math.nan), (0.0, 2.0, -0.0), (-0.0, 2.0, -0.0), (0.0, 0.5, 0.0), (0.0, 1.0, -0.0),
        (0.0, math.inf, math.nan), (1.0, 2.0, math.inf), (1.0, 0.5, -math.inf), (1.0, 1.0, math.nan),
        (-2.0, 8.0, math.nan), (2.0, -8.0, math.nan), (math.inf, 2.0, 0.0), (2.0, math.inf, math.inf)])
    def test_the_documented_float64_values(self, engine: SimpliPyEngine, n: float, x: float, value: float) -> None:
        with np.errstate(all='ignore'):
            got = float(engine.as_callable('logn(x0, x1)', variables=['x0', 'x1'])(np.float64(n), np.float64(x)))
        if math.isnan(value):
            assert math.isnan(got)
        else:
            assert got == value and math.copysign(1.0, got) == math.copysign(1.0, value)

    @pytest.mark.parametrize('n, x, value', [
        ('2', '8', 3), ('10', '1000', 3), ('3', '81', 4), ('2', '0', -math.inf), ('1/2', '0', math.inf),
        ('0', '2', 0), ('0', '1', 0), ('1', '2', math.nan), ('1', '0', math.nan), ('1', '1', math.nan),
        ('0', '0', math.nan), ('-2', '8', math.nan), ('2', '-8', math.nan)])
    def test_the_reals_value_is_the_definitions(self, engine: SimpliPyEngine, n: str, x: str, value: float) -> None:
        """The table's real reading (permissive's values, the rule judge's), at 60 digits: exactly 3
        at (10, 1000), where float64 computes 2.9999999999999996; log(0) is -inf there too, and a
        division by an exact zero (n = 1) has no value."""
        from mpmath import mp

        from simplipy import _core
        from simplipy.verify import _contract
        tokens = engine._expand_defined(['logn', n, x])
        spec, unresolved, *_ = _core.TableExpr(tokens, [], dict(_contract.ARITY)).eval_real([], 60)
        assert not unresolved
        with mp.workdps(60):
            got = _contract._from_spec(spec)
            if math.isnan(value):
                assert mp.isnan(got)
            else:
                assert got == value

    def test_strict_keeps_float64s_value_where_permissive_reads_none(self, engine: SimpliPyEngine) -> None:
        assert engine.simplify('logn(1, x0)', mode='strict') == 'inf*log(x0)'
        assert engine.simplify('logn(1, x0)', mode='permissive') == 'nan'

    def test_the_written_price(self, engine: SimpliPyEngine) -> None:
        w = engine.written_complexity
        # its own head once, at log's tier (6 bits), plus its two arguments
        assert w('logn(2, x0)') == w('log(x0)') + w('2') == 14_585
        assert w('logn(x0, x1)') == w('log(x1)') + w('x0') == 18_000
        assert w(['logn', '2', 'x0']) == w(('logn', '2', 'x0')) == 14_585
        # the definition written out pays two heads, a product head and a reciprocal
        assert w('log(x0)/log(2)') == w('div(log(x0), log(2))') == 26_585
        assert w('log(x1)/log(x0)') == 30_000

    @pytest.mark.parametrize('mode', ['strict', 'permissive'])
    def test_complexity_prices_the_definitions_canonical_form(self, engine: SimpliPyEngine, mode: str) -> None:
        for certified in (True, False):
            assert engine.complexity('logn(2, x0)', mode=mode, certified=certified) == \
                engine.complexity('log(x0)/log(2)', mode=mode, certified=certified)
        assert engine.complexity('logn(2, x0)', mode=mode) == 26_585
        assert engine.complexity('logn(x0, x1)', mode=mode) == 30_000

    @pytest.mark.parametrize('mode', ['strict', 'permissive'])
    @pytest.mark.parametrize('written, answer', [
        ('logn(2, x0)', 'log(x0)/log(2)'), ('logn(x0, x1)', 'log(x1)/log(x0)'),
        ('logn(10, x0*x1)', 'log(x0*x1)/log(10)'), ('x1*logn(3, x0) + 1', 'x1*log(x0)/log(3) + 1')])
    def test_a_round_trip_through_simplify(self, engine: SimpliPyEngine, written: str, answer: str,
                                           mode: str) -> None:
        # the definition is expanded: the answer prints log/log, never the head
        assert engine.simplify(written, mode=mode) == answer
        assert engine.simplify(answer, mode=mode) == answer
        prefix = engine.simplify(engine.to_prefix(written), mode=mode)
        assert 'logn' not in prefix
        assert engine.simplify(prefix, mode=mode) == prefix
        assert engine.to_prefix(answer) == prefix

    def test_masking(self, engine: SimpliPyEngine) -> None:
        # a fitted base: one constant, the definition's mask
        for policy in ('all', 'fittable'):
            assert engine.mask('logn(<constant>, x0)', policy) == 'log(x0) / log(<constant>)'
            assert engine.mask(['logn', '<constant>', 'x0'], policy) == ['/', 'log', 'x0', 'log', '<constant>']
        assert engine.mask('logn(2, x0)') == engine.mask('log(x0)/log(2)') == '<constant> * log(x0)'

    def test_a_variable_named_logn_is_the_function_now(self, engine: SimpliPyEngine) -> None:
        """The one reading logn changes: a symbol spelled `logn`, which was a variable, is the head
        of a call, as `sec` became one with the trigonometric family."""
        with pytest.raises(ValueError):
            engine.simplify('logn*x0')
        assert engine.is_valid(['*', 'logn', 'x0']) is False
