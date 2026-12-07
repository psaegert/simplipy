"""Acceptance tests for the normalization rename + all-forms intake.

Renamed: `normalize_skeleton` -> `to_skeleton`,
`normalize_expression` -> `to_expression`. The name must state the OUTPUT form,
matching the engine's `to_infix`/`to_prefix`/`to_tagged`; the old names hid a
load-bearing behaviour (a skeleton masks EVERY numeric literal, `pow` exponents
and `rootn` indices included). `normalize_variable_token` keeps its name: it is a
single-TOKEN helper returning `(token, is_variable)`, not a form producer.

Both take all three external forms (infix `str`, explicit binary prefix, tagged) and
RETURN THE CALLER'S DIALECT -- masking names an abstraction level, not an output
dialect, so it must not silently re-spell.

And the correction that decides the mechanism:
skeleton-ness is NOT a free axis over dialect. Positional masking of the caller's
own spelling gives a DIFFERENT NUMBER of `<constant>` slots depending on which
dialect the same expression arrived in, in both directions --

    -x0*x1   explicit `neg * x0 x1`          -> 0 <constant>  (the sign is structure)
             tagged   `<mul> -1 x0 x1 </mul>` -> 1 <constant>  (the bag folds the sign
                                                                into a -1 member)
    -1/x0    explicit `/ -1 x0`               -> 1 <constant>
             tagged   `neg inv x0`            -> 0 <constant>

-- measured at 35/400 rows (8.8%) of the repo corpus for the pre-rename
positional pass. Since `to_skeleton` output is what symbolic-data's holdout and
decontamination key on, a dialect-dependent answer means a tagged-era pipeline
silently fails to match explicit-era keys. So the CONTENT must be
dialect-invariant: every input is canonicalised into the ONE internal AC state,
masked there, and only then rendered back into the caller's dialect.
"""
import os

import numpy as np
import pytest

from simplipy import SimpliPyEngine
from simplipy.verify import default_corpus
from simplipy.normalization import to_expression, to_skeleton
from conftest import acj_config_path
from conftest import legacy_from_config  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return legacy_from_config(acj_config_path())


# One value, spelled in each of the three external forms (the conversion API's
# own fixture, so the two surfaces are pinned against the same bytes).
INFIX = '2*atan(x0)/3'
PREFIX = ['/', '*', '2', 'atan', 'x0', '3']
TAGGED = ['<mul>', '2', 'atan', 'x0', '<div>', '3', '</mul>']

# The sign/reciprocal families where the two token dialects disagree about how many
# literals the expression even HAS.
DIVERGENT_SHAPES = ['-x0*x1', '-1/x0']

BATTERY = DIVERGENT_SHAPES + [
    'x0 + x0',
    '(x0 + 1)**2',
    'x1 - sin(x0)',
    '2*atan(x0)/3',
    'rootn(x0, 3)',
    '<constant>*x0',
    '-x0/3',
]


class TestAllThreeInputForms:
    """Three forms in; the SAME dialect out (str->str, prefix->prefix,
    tagged->tagged). Detection is the conversion API's: type first,
    then a liberal read of the token sequence."""

    @pytest.mark.parametrize("fn", [to_skeleton, to_expression])
    def test_infix_in_infix_out(self, engine: SimpliPyEngine, fn) -> None:
        out = fn(INFIX, engine)
        assert isinstance(out, str)

    @pytest.mark.parametrize("fn", [to_skeleton, to_expression])
    def test_prefix_in_prefix_out(self, engine: SimpliPyEngine, fn) -> None:
        out = fn(PREFIX, engine)
        assert isinstance(out, list)
        assert not any(t in ('<mul>', '<add>', '<div>', '<sub>') for t in out)

    @pytest.mark.parametrize("fn", [to_skeleton, to_expression])
    def test_tagged_in_tagged_out(self, engine: SimpliPyEngine, fn) -> None:
        out = fn(TAGGED, engine)
        assert isinstance(out, list)
        assert any(t in ('<mul>', '<add>') for t in out)

    def test_the_nine_combinations_are_the_diagonal(self, engine: SimpliPyEngine) -> None:
        """The dialect is never re-spelled: each input form yields its own form,
        and the off-diagonal is one conversion call away."""
        assert to_skeleton(INFIX, engine) == engine.to_infix(to_skeleton(PREFIX, engine))
        assert to_skeleton(TAGGED, engine) == engine.to_tagged(to_skeleton(PREFIX, engine))
        assert to_skeleton(PREFIX, engine) == engine.to_prefix(to_skeleton(TAGGED, engine))

    def test_tuple_input_returns_a_list(self, engine: SimpliPyEngine) -> None:
        assert to_skeleton(tuple(PREFIX), engine) == to_skeleton(PREFIX, engine)
        assert isinstance(to_skeleton(tuple(PREFIX), engine), list)

    def test_ndarray_input_returns_a_list(self, engine: SimpliPyEngine) -> None:
        out = to_skeleton(np.array(PREFIX), engine)
        assert isinstance(out, list)
        assert out == to_skeleton(PREFIX, engine)

    def test_variables_are_canonicalised_in_every_form(self, engine: SimpliPyEngine) -> None:
        assert to_expression(['+', 'V1', '2.5'], engine) == to_expression(['+', 'x1', '2.5'], engine)
        assert to_expression('sin(v2)', engine) == to_expression('sin(x2)', engine)

    def test_a_rename_that_moves_the_canonical_order_is_re_sorted(self, engine: SimpliPyEngine) -> None:
        """`* v9 x1` renames to `* x9 x1`, which the state orders as `* x1 x9`: the
        names are read first and the state is built from them."""
        assert to_expression(['*', 'v9', 'x1'], engine) == ['*', 'x1', 'x9']

    def test_names_are_resolved_before_any_algebra(self, engine: SimpliPyEngine) -> None:
        """`v1` and `x1` are one variable, so `(v1 - x1)/(v1 - x1)` is `0/0` at every binding,
        as `(x1 - x1)/(x1 - x1)` is; and every `<c>` is a constant of its own, so
        `x0*(<c> - <c>)` is a constant times `x0`, as with `<constant>`, never 0."""
        same = ['/', '-', 'x1', 'x1', '-', 'x1', 'x1']
        assert to_expression(['/', '-', 'v1', 'x1', '-', 'v1', 'x1'], engine) == to_expression(same, engine)
        assert to_expression(same, engine) == ['float("nan")']
        spelled = ['*', 'x0', '-', '<constant>', '<constant>']
        assert to_expression(['*', 'x0', '-', '<c>', '<c>'], engine) == to_expression(spelled, engine)
        assert to_expression(spelled, engine) == ['*', '<constant>', 'x0']
        assert to_skeleton(['*', 'x0', '-', '<c>', '<c>'], engine) == to_skeleton(spelled, engine)


class TestDialectInvariance:
    """THE rule: the same expression yields the same skeleton no matter which
    dialect it arrived in. Compared in one common dialect, the infix text, because
    the renderings of one state legitimately SPELL it differently: the token forms
    write a number as one token (`2/3`, `neg inv x0`), which the infix text, read
    back, holds as a division (`/ 2 3`, `neg / 1 x0`)."""

    @pytest.mark.parametrize("expr", BATTERY)
    def test_skeleton_content_does_not_depend_on_the_input_dialect(
            self, engine: SimpliPyEngine, expr: str) -> None:
        prefix, tagged = engine.to_prefix(expr), engine.to_tagged(expr)
        from_infix = to_skeleton(expr, engine)
        from_prefix = engine.to_infix(to_skeleton(prefix, engine))
        from_tagged = engine.to_infix(to_skeleton(tagged, engine))
        assert from_infix == from_prefix == from_tagged
        # the two token forms agree token for token
        assert engine.to_prefix(to_skeleton(prefix, engine)) == engine.to_prefix(to_skeleton(tagged, engine))

    @pytest.mark.parametrize("expr", BATTERY)
    def test_expression_content_does_not_depend_on_the_input_dialect(
            self, engine: SimpliPyEngine, expr: str) -> None:
        prefix, tagged = engine.to_prefix(expr), engine.to_tagged(expr)
        assert (to_expression(expr, engine)
                == engine.to_infix(to_expression(prefix, engine))
                == engine.to_infix(to_expression(tagged, engine)))
        assert engine.to_prefix(to_expression(prefix, engine)) == \
            engine.to_prefix(to_expression(tagged, engine))

    #: The ACTUAL divergent spellings, given literally.
    #:
    #: They used to be produced by re-spelling a source string through
    #: `engine.to_tagged`, and since the pure-conversion split that no longer emits them
    #: -- conversion became notation-only, so both dialects agreed and the fixture stopped
    #: producing the case. Measured: with the canonicalisation removed entirely, all 20
    #: parametrised instances stayed GREEN. Feeding the pairs literally restores the test.
    DIVERGENT_PAIRS = [
        (['neg', '*', 'x0', 'x1'], ['<mul>', '-1', 'x0', 'x1', '</mul>']),
        (['/', '-1', 'x0'], ['neg', 'inv', 'x0']),
    ]

    @pytest.mark.parametrize("left,right", DIVERGENT_PAIRS)
    def test_the_constant_count_is_the_same_from_every_dialect(
            self, engine: SimpliPyEngine, left: list, right: list) -> None:
        """The divergent shapes, stated as the quantity that actually
        breaks downstream: how many fitted parameters the skeleton claims."""
        counts = {tuple(engine.to_prefix(to_skeleton(form, engine))).count('<constant>')
                  for form in (left, right)}
        assert len(counts) == 1, f'{left} vs {right}: dialect-dependent count {counts}'

    @pytest.mark.parametrize("left,right", DIVERGENT_PAIRS)
    def test_the_two_spellings_reach_one_state(
            self, engine: SimpliPyEngine, left: list, right: list) -> None:
        """...and the skeletons agree once both are read into the same dialect. This is
        the property the canonicalisation exists for; removing it must turn this red."""
        a = engine.simplify(engine.to_prefix(to_skeleton(left, engine)))
        b = engine.simplify(engine.to_prefix(to_skeleton(right, engine)))
        assert list(a) == list(b), f'{left} -> {a} vs {right} -> {b}'

    #: No corpus row (of the first 120) has skeletons that differ by dialect. The last one held a
    #: negated sum beside a masked number, `-(A + B)/(4*x17)`, whose sum holds `<constant>`s of
    #: its own (the masked exponent and root index): a bare `<constant>` absorbs every constant
    #: factor of its product, a class's orientation sign -1 included, so both dialects give
    #: `<constant> * (A + B)/x17`.
    KNOWN_DIALECT_DEPENDENT: list = []

    @pytest.mark.parametrize('route', ['-(x1 + x2^c)/c', 'c*-(x1 + x2^c)', 'c*(-x1 - x2^c)'])
    def test_a_constant_absorbs_the_orientation_sign_of_a_sum(
            self, engine: SimpliPyEngine, route: str) -> None:
        """A sum holding a `<constant>` beside a bare `<constant>` takes the orientation with
        the fewer signs, whatever route built the product: the constant absorbs the sign."""
        tokens = engine.to_prefix(route.replace('c', '<constant>'))
        assert engine.simplify(tokens) == engine.to_prefix('<constant>*(x1 + x2^<constant>)')
        assert to_skeleton(tokens, engine) == to_skeleton(
            engine.to_prefix('<constant>*(x1 + x2^<constant>)'), engine)

    def test_the_corpus_agrees_across_dialects(self, engine: SimpliPyEngine) -> None:
        corpus = default_corpus()
        disagreeing = []
        for tokens in corpus[:120]:
            prefix, tagged = engine.to_prefix(tokens), engine.to_tagged(tokens)
            # The two skeletons are canonical in DIFFERENT dialects, whose canonical
            # emitters carry different sign/inverse/literal doctrine; a pure conversion
            # between them is notation, not a re-canonicalisation. The invariance claim
            # is about the STATE, so re-simplify the converted one.
            from_tagged = engine.simplify(engine.to_prefix(to_skeleton(tagged, engine)))
            if list(from_tagged) != to_skeleton(prefix, engine):
                disagreeing.append(tokens)
        assert [list(t) for t in disagreeing] == self.KNOWN_DIALECT_DEPENDENT, \
            f'{len(disagreeing)} rows dialect-dependent: {disagreeing}'


class TestSkeletonMasksEveryNumeric:
    """The behaviour the old name hid: EVERY numeric literal, exponents and root
    indices included."""

    def test_pow_exponents_are_masked(self, engine: SimpliPyEngine) -> None:
        assert to_skeleton(['pow', 'x0', '3'], engine) == ['pow', 'x0', '<constant>']

    def test_rootn_indices_are_masked(self, engine: SimpliPyEngine) -> None:
        assert to_skeleton(['rootn', 'x0', '3'], engine) == ['rootn', 'x0', '<constant>']

    def test_the_expression_form_keeps_them(self, engine: SimpliPyEngine) -> None:
        assert to_expression(['pow', 'x0', '3'], engine) == ['pow', 'x0', '3']

    def test_the_placeholder_spellings_fold(self, engine: SimpliPyEngine) -> None:
        """`<c>` and `<constant>` are two spellings of ONE placeholder."""
        assert to_expression(['+', 'x1', '<c>'], engine) == to_expression(['+', 'x1', '<constant>'], engine)


class TestComposition:
    """`to_skeleton` is NOT a third masking path: it is variable/placeholder
    canonicalisation (`to_expression`) followed by the front door
    `engine.mask(..., policy='all')`."""

    @pytest.mark.parametrize("expr", BATTERY)
    def test_skeleton_is_expression_then_mask_all(self, engine: SimpliPyEngine, expr: str) -> None:
        canonical = to_expression(engine.to_prefix(expr), engine)
        assert to_skeleton(engine.to_prefix(expr), engine) == engine.mask(canonical, 'all')


class TestRoundTrips:
    @pytest.mark.parametrize("expr", BATTERY)
    def test_expression_is_idempotent(self, engine: SimpliPyEngine, expr: str) -> None:
        once = to_expression(expr, engine)
        assert to_expression(once, engine) == once

    @pytest.mark.parametrize("expr", BATTERY)
    def test_skeleton_of_the_expression_form_is_the_skeleton(
            self, engine: SimpliPyEngine, expr: str) -> None:
        assert to_skeleton(to_expression(expr, engine), engine) == to_skeleton(expr, engine)


class TestErrorTaxonomy:
    def test_none_maps_to_none(self, engine: SimpliPyEngine) -> None:
        assert to_skeleton(None, engine) is None
        assert to_expression(None, engine) is None

    def test_empty_maps_to_empty(self, engine: SimpliPyEngine) -> None:
        assert to_skeleton([], engine) == []
        assert to_expression([], engine) == []

    @pytest.mark.parametrize("bad", [3, 3.5, {'x': 1}, None.__class__])
    def test_a_non_expression_type_raises_type_error(self, engine: SimpliPyEngine, bad) -> None:
        with pytest.raises(TypeError):
            to_skeleton(bad, engine)

    def test_the_engine_is_required(self) -> None:
        """The canonicalisation is what makes the answer dialect-invariant, so
        there is no engine-free path: a missing engine is a loud TypeError, never
        a silent fall-back to the positional pass."""
        with pytest.raises(TypeError):
            to_skeleton(PREFIX)  # type: ignore[call-arg]

    @pytest.mark.parametrize("bad", [['+', 'x0'], ['add', 'v1', '3.14'], ['+', 'x0', 'inf'],
                                     ['*', '1_000', 'x0']])
    def test_malformed_or_refused_vocabulary_raises_value_error(
            self, engine: SimpliPyEngine, bad: list) -> None:
        with pytest.raises(ValueError):
            to_skeleton(bad, engine)
